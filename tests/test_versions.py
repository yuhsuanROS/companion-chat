"""編輯、重新生成與切換版本。用假模型，不呼叫真的 API。"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.db import BranchError
from app.embed import HashEmbedder
from app.main import create_app
from app.providers.fake import FakeProvider
from test_context import assert_covered, make, say, snapshot


@pytest.fixture
def env(tmp_path):
    cfg, db, _, _ = make(tmp_path)
    db.close()
    fake = FakeProvider()
    with TestClient(create_app(cfg, fake, HashEmbedder())) as client:
        tid = client.post("/api/threads", json={}).json()["id"]
        yield client, fake, client.app.state.db, tid


def post(client, url, body=None):
    with client.stream("POST", url, json=body or {}) as r:
        text = r.read().decode()
        assert r.status_code == 200, text
    return [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")]


def talk(client, tid, *texts):
    for t in texts:
        assert post(client, f"/api/threads/{tid}/messages", {"content": t})[-1]["type"] == "done"


def shown(client, tid):
    return client.get(f"/api/threads/{tid}/messages").json()["messages"]


def ids(client, tid):
    return [m["id"] for m in shown(client, tid)]


def sent(fake):
    """最近一次送給模型的對話（不含人設）。"""
    return [m.text.split("] ", 1)[-1] for m in fake.calls[-1] if m.role in ("user", "assistant")]


def test_edit_creates_a_branch_and_switches_back(env):
    client, fake, db, tid = env
    talk(client, tid, "一", "二", "三")                       # 1..6
    before = snapshot(db)
    evs = post(client, "/api/messages/3/edit", {"content": "二改"})      # 7、8
    assert evs[0]["user_message"]["id"] == 7 and evs[-1]["user_message"]["versions"] == [3, 7]
    assert ids(client, tid) == [1, 2, 7, 8]
    assert "二改" in sent(fake)[-1] and not {"二", "三"} & set(sent(fake))
    talk(client, tid, "四")                                   # 9、10 接在新分支
    assert sent(fake)[-1] == "四" and "三" not in sent(fake)

    data = client.post("/api/messages/3/select").json()       # 切回去，後面原本的對話也回來
    assert [m["id"] for m in data["messages"]] == [3, 4, 5, 6]
    assert ids(client, tid) == [1, 2, 3, 4, 5, 6]
    client.post("/api/messages/7/select")
    assert ids(client, tid) == [1, 2, 7, 8, 9, 10]
    assert snapshot(db)[:6] == before
    assert client.get("/api/threads").json()[0]["message_count"] == 6


def test_regenerate_keeps_old_reply(env):
    client, fake, db, tid = env
    talk(client, tid, "一", "二")
    done = post(client, "/api/messages/4/regenerate")[-1]     # 5
    assert done["message"]["versions"] == [4, 5] and ids(client, tid) == [1, 2, 3, 5]
    assert sent(fake)[-1] == "二" and len(sent(fake)) == 3      # 舊的回覆沒有送出去
    post(client, "/api/messages/2/regenerate")                # 6：中間的回覆，後面的對話留在舊分支
    assert ids(client, tid) == [1, 6]
    client.post("/api/messages/2/select")
    assert ids(client, tid) == [1, 2, 3, 5]                   # 記得先前選的是 5，不是 4


def test_failed_regenerate_changes_nothing(env):
    client, fake, db, tid = env
    talk(client, tid, "一")
    before = [dict(r) for r in db.q("SELECT * FROM messages")]
    fake.fail_next = 1
    ev = post(client, "/api/messages/2/regenerate")[-1]
    assert ev["type"] == "error" and ev["regenerate"]
    assert [dict(r) for r in db.q("SELECT * FROM messages")] == before


def test_failed_edit_can_retry_or_go_back(env):
    client, fake, db, tid = env
    talk(client, tid, "一")
    fake.fail_next = 1
    assert post(client, "/api/messages/1/edit", {"content": "一改"})[-1]["type"] == "error"
    assert [(m["id"], m["status"]) for m in shown(client, tid)] == [(3, "failed")]
    client.post("/api/messages/1/select")
    assert ids(client, tid) == [1, 2]
    assert client.post("/api/messages/3/retry").status_code == 400     # 不在選定的那一條上
    client.post("/api/messages/3/select")
    assert post(client, "/api/messages/3/retry")[-1]["type"] == "done"
    assert ids(client, tid) == [3, 4]


def test_edit_keeps_images(env):
    client, fake, db, tid = env
    name = client.post("/api/uploads", files={"file": ("a.png", b"png", "image/png")}).json()["name"]
    post(client, f"/api/threads/{tid}/messages", {"content": "看", "images": [name]})
    post(client, "/api/messages/1/edit", {"content": "再看"})
    assert shown(client, tid)[0]["images"] == [name] and fake.calls[-1][-1].images
    assert client.post("/api/messages/1/edit", json={"content": "x"}).status_code == 409    # 已經不是選用的版本
    post(client, "/api/messages/3/edit", {"content": ""})                                    # 只剩圖片也可以
    assert client.post("/api/messages/5/edit", json={"content": " ", "images": []}).status_code == 400


def test_bad_targets(env):
    client, fake, db, tid = env
    talk(client, tid, "一")
    assert client.post("/api/messages/2/edit", json={"content": "x"}).status_code == 404
    assert client.post("/api/messages/1/regenerate").status_code == 404
    assert client.post("/api/messages/99/select").status_code == 404
    other = client.post("/api/threads", json={}).json()["id"]
    talk(client, other, "別串")
    assert shown(client, other)[0]["versions"] == [3]         # 兩條對話串的開頭不會被當成同一組


def test_summarized_messages_are_locked(env):
    client, fake, db, tid = env
    talk(client, tid, *[f"{i}" + "內容" * 30 for i in range(40)])
    info = client.get(f"/api/threads/{tid}").json()
    cut = info["context_from"]
    assert cut == info["cut_message_id"] > 0
    assert client.post(f"/api/messages/{cut}/regenerate").status_code == 409
    assert client.post(f"/api/messages/{cut - 1}/edit", json={"content": "x"}).status_code == 409
    count = db.one("SELECT COUNT(*) FROM messages")[0]
    first = cut + 1                                            # 第一則還有原文的訊息可以編輯
    post(client, f"/api/messages/{first}/edit", {"content": "改"})
    assert db.one("SELECT COUNT(*) FROM messages")[0] == count + 2
    assert client.post(f"/api/messages/{first}/select").status_code == 200
    # 之後被摘要，就不能再切換
    talk(client, tid, *["內容" * 60 for _ in range(30)])
    assert client.get(f"/api/threads/{tid}").json()["context_from"] > first
    assert client.post(f"/api/messages/{count + 1}/select").status_code == 409


def test_long_branched_chat_only_uses_selected_path(tmp_path):
    """一邊聊一邊亂改：摘要、檢索索引和送出的內容都不能出現沒選用的版本，舊請求也要能重建。"""
    cfg, db, p, svc = make(tmp_path, retrieval=True)
    tid = db.create_thread("t")
    summarized, sent_ids = [], {}
    extend, save = svc.summarizer.extend, svc._save_request

    async def spy(t, msgs, *a):
        summarized.extend(m["id"] for m in msgs)
        assert all(m["active"] for m in msgs)
        await extend(t, msgs, *a)

    def record(t, uid, prep):
        rid = save(t, uid, prep)
        sent_ids[rid] = [m["id"] for m in prep.history]
        return rid
    svc.summarizer.extend, svc._save_request = spy, record

    async def run():
        for i in range(150):
            await say(svc, tid, f"{i}" + "內容" * 30)
            path = db.context_messages(tid, svc.context_from(db.get_thread(tid)))
            if i % 3 == 0:                       # 重新生成最後一則
                async for _ in svc.start(tid, path[-2]["id"], regenerate=True).follow():
                    pass
            if i % 5 == 0 and len(path) > 4:     # 編輯前面一則
                m = path[-4]
                uid = svc.add_user_message(tid, f"改{i}" + "內容" * 30, [], parent_id=m["parent_id"])
                await say(svc, tid, None, uid)
            if i % 10 == 0 and len(path) > 4:    # 再切回去
                db.select_version(path[-4]["id"])
            msgs = db.all_messages(tid)
            assert [m["parent_id"] for m in msgs] == [0] + [m["id"] for m in msgs[:-1]]    # 前後接得上
    asyncio.run(run())
    cut = db.get_thread(tid)["cut_message_id"]
    active = {m["id"] for m in db.all_messages(tid)}
    inactive = db.all_messages(tid, active=False)
    assert len(inactive) > 50 and min(m["id"] for m in inactive) < cut
    assert_covered(db, tid)
    assert summarized == sorted(i for i in active if i <= cut)
    turns = db.q("SELECT msg_from_id, msg_to_id FROM chunks WHERE kind='history'")
    assert {i for t in turns for i in t} <= active
    for rid, want in sent_ids.items():
        d = svc.request_detail(rid)
        assert d["verified"] and [m["message_id"] for m in d["messages"] if "message_id" in m] == want


def test_switch_during_summary_is_not_mixed(tmp_path):
    """手動整理摘要的途中切換了版本：這次的摘要不採用。"""
    cfg, db, p, svc = make(tmp_path, upper_tokens=100_000, lower_tokens=50_000)
    tid = db.create_thread("t")

    async def run():
        for i in range(20):
            await say(svc, tid, f"{i}" + "內容" * 30)
        svc.add_user_message(tid, "改", [], parent_id=2)
        msgs = db.messages_between(tid, 1, 10)       # 舊分支，已經不是選用的
        assert [m["id"] for m in msgs] == list(range(1, 11))
        with pytest.raises(RuntimeError, match="切換了版本"):
            await svc.summarizer.extend(tid, msgs, 0)
        with pytest.raises(BranchError):
            db.add_message(tid, "user", "x", parent_id=8)
    asyncio.run(run())
    assert db.get_thread(tid)["cut_message_id"] == 0 and not db.summaries(tid)


def test_export_includes_other_versions(env, tmp_path, monkeypatch):
    from app import tools
    client, fake, db, tid = env
    talk(client, tid, "一")
    post(client, "/api/messages/1/edit", {"content": "一改"})
    monkeypatch.setattr(tools, "load_config", lambda: client.app.state.cfg)
    tools.export(tmp_path / "out", tid)
    j = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert [m["id"] for m in j["messages"]] == [3, 4] and [m["id"] for m in j["other_versions"]] == [1, 2]
    assert len(j["pairs"]) == 1
