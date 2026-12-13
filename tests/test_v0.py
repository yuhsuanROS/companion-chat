"""用假模型跑端對端測試，不會呼叫真的 API。  執行：python -m pytest -q"""
import asyncio
import json
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import load_config
from app.main import create_app
from app.embed import HashEmbedder
from app.providers.fake import FakeProvider
from app.providers.openai_responses import OpenAIResponsesProvider
from app.providers import ChatMessage


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "persona.md").write_text("你是 Aki。", encoding="utf-8")
    (data / "profile.md").write_text("角色補充：她叫 Aki。", encoding="utf-8")
    (data / "core.json").write_text(json.dumps(["喜歡貓", {"content": "住在海邊"}], ensure_ascii=False),
                                    encoding="utf-8")
    (data / "retrieval_memories.txt").write_text(
        "1. 使用者最喜歡的食物是味噌拉麵\n2. 使用者養了一隻叫小黑的貓\n3. 使用者在準備期末考\n", encoding="utf-8")
    (data / "documents").mkdir()
    (data / "documents" / "詩.md").write_text("寫給你的詩\n\n月光落在窗台上", encoding="utf-8")
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(f"""
[character]
name = 'Aki'
[paths]
data_dir = '{data.as_posix()}'
core_memory_files = ['profile.md', 'core.json']
[model]
provider = 'fake'
[context]
upper_tokens = 1000
lower_tokens = 600
summary_chunk_tokens = 150
summary_budget_tokens = 60
[retrieval]
embedder = 'hash'
min_similarity = 0.1
max_tokens = 300
""", encoding="utf-8")
    monkeypatch.setenv("CHAT_CONFIG", str(cfg_file))
    cfg = load_config()
    fake = FakeProvider()
    app = create_app(cfg, fake, HashEmbedder())
    with TestClient(app) as client:
        yield client, fake, cfg, app


def events(resp):
    out = []
    for line in resp.iter_lines():
        if line.startswith("data:"):
            out.append(json.loads(line[5:]))
    return out


def send(client, tid, text, images=()):
    with client.stream("POST", f"/api/threads/{tid}/messages", json={"content": text, "images": list(images)}) as r:
        assert r.status_code == 200, r.read()
        return events(r)


def test_chat_flow_and_context_order(env):
    client, fake, cfg, app = env
    tid = client.post("/api/threads", json={"title": "測試"}).json()["id"]
    evs = send(client, tid, "你好")
    types = [e["type"] for e in evs]
    assert "delta" in types and types[-1] == "done"
    assert any(e.get("state") == "thinking" for e in evs)
    send(client, tid, "今天好冷")

    msgs = client.get(f"/api/threads/{tid}/messages").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert all(m["status"] == "ok" for m in msgs)

    call = fake.calls[-1]
    assert call[0].role == "system" and call[0].text == "你是 Aki。"            # [1]
    mem = call[1].text                                                            # [2] 核心記憶：兩個檔案依序合併
    assert call[1].role == "developer" and mem.index("角色補充") < mem.index("1. 喜歡貓") and "2. 住在海邊" in mem
    assert call[1].cache_breakpoint                                               # 斷點 A
    # [4]：使用者訊息帶時間戳，角色的不帶
    import re
    assert re.match(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\] 你好$", call[2].text)
    assert call[2].cache_breakpoint                                               # 斷點 B：[4] 最後一則使用者訊息
    assert not call[3].text.startswith("[")
    assert call[-1].text.endswith("今天好冷") and not call[-1].cache_breakpoint  # [6]
    assert sum(m.cache_breakpoint for m in call) == 2

    usage = client.get("/api/usage").json()
    assert usage["chat"]["n"] == 2 and usage["total"]["cost"] > 0


def test_error_keeps_user_message_and_retry(env):
    client, fake, cfg, app = env
    tid = client.post("/api/threads", json={}).json()["id"]
    fake.fail_next = 1
    evs = send(client, tid, "會失敗的訊息")
    assert evs[-1]["type"] == "error"
    msgs = client.get(f"/api/threads/{tid}/messages").json()["messages"]
    assert len(msgs) == 1 and msgs[0]["status"] == "failed"   # 沒有半截回覆
    with client.stream("POST", f"/api/messages/{msgs[0]['id']}/retry") as r:
        evs = events(r)
    assert evs[-1]["type"] == "done"
    msgs = client.get(f"/api/threads/{tid}/messages").json()["messages"]
    assert [m["status"] for m in msgs] == ["ok", "ok"]


def test_block_truncation_with_summary(env):
    client, fake, cfg, app = env
    tid = client.post("/api/threads", json={}).json()["id"]
    cuts = []
    for i in range(40):
        send(client, tid, f"第{i}則訊息，" + "內容" * 10)
        cuts.append(client.get(f"/api/threads/{tid}").json()["cut_message_id"])
    info = client.get(f"/api/threads/{tid}").json()
    assert info["cut_message_id"] > 0
    assert 1 <= len(info["summaries"]) <= 3   # 舊摘要超過預算會被合併
    # 截斷是一次一大塊，而不是每輪滑動：截斷次數遠少於輪數，每次砍掉好幾則
    changes = [b - a for a, b in zip([0] + cuts, cuts) if b != a]
    print("cuts", cuts)
    assert len(changes) <= 10 and min(changes) >= 4
    call = fake.calls[-1]
    summary_block = [m for m in call if m.role == "developer" and "較早對話的摘要" in m.text]
    assert summary_block, "摘要要放在 [3]"
    first_hist = call[3]
    assert first_hist.role == "user"   # 保留下來的歷史從使用者訊息開始
    # 截掉的舊訊息已建立索引
    db = app.state.db
    assert db.one("SELECT COUNT(*) n FROM chunks WHERE kind='history' AND thread_id=?", (tid,))["n"] > 0
    assert db.get_thread(tid)["indexed_upto_id"] == info["cut_message_id"]
    # 分頁：全部歷史都還能看
    page = client.get(f"/api/threads/{tid}/messages?limit=10").json()
    assert page["has_more"]
    older = client.get(f"/api/threads/{tid}/messages?limit=200&before={page['messages'][0]['id']}").json()
    assert len(older["messages"]) + 10 == 80
    assert client.get("/api/usage").json()["summary"]["n"] >= 1


def test_image_upload(env):
    client, fake, cfg, app = env
    tid = client.post("/api/threads", json={}).json()["id"]
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 20
    name = client.post("/api/uploads", files={"file": ("a.png", png, "image/png")}).json()["name"]
    send(client, tid, "看這張", [name])
    assert fake.calls[-1][-1].images and fake.calls[-1][-1].images[0].mime == "image/png"
    assert client.get(f"/api/images/{name}").content == png
    assert client.get("/api/images/..%2Fchat.sqlite3").status_code == 404


def test_rename_and_threads(env):
    client, *_ = env
    a = client.post("/api/threads", json={"title": "A"}).json()["id"]
    client.post("/api/threads", json={"title": "B"})
    client.patch(f"/api/threads/{a}", json={"title": "A2"})
    titles = {t["title"] for t in client.get("/api/threads").json()}
    assert {"A2", "B"} <= titles


def make_export(path: Path):
    def node(i, parent, role, text, t, children, ctype="text", extra=None):
        msg = {"id": i, "author": {"role": role}, "create_time": t,
               "content": {"content_type": ctype, "parts": text}, "metadata": {}, "recipient": "all"}
        if extra:
            msg.update(extra)
        return {"id": i, "parent": parent, "children": children, "message": msg}
    mapping = {
        "root": {"id": "root", "parent": None, "children": ["s"], "message": None},
        "s": node("s", "root", "system", [""], None, ["u1"]),
        "u1": node("u1", "s", "user", ["嗨"], 1764660000.0, ["a1", "a1b"]),
        "a1": node("a1", "u1", "assistant", ["舊分支"], 1764660010.0, []),
        "a1b": node("a1b", "u1", "assistant", ["看得到的分支"], 1764660020.0, ["th"]),
        "th": node("th", "a1b", "assistant", [""], 1764660021.0, ["u2"], ctype="thoughts"),
        "u2": node("u2", "th", "user", [{"content_type": "image_asset_pointer", "asset_pointer": "file-service://file-ABC"}, "這是貓"],
                   1764660100.0, ["a2"], ctype="multimodal_text"),
        "a2": node("a2", "u2", "assistant", ["好可愛"], 1764660110.0, []),
    }
    conv = {"title": "和 Aki", "create_time": 1764660000.0, "update_time": 1764660110.0,
            "mapping": mapping, "current_node": "a2", "conversation_id": "c-1", "gizmo_id": "g-p-xyz"}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("conversations.json", json.dumps([conv], ensure_ascii=False))
        z.writestr("file-ABC-cat.jpg", b"jpgdata")


def test_import_and_export(env, tmp_path, capsys):
    client, fake, cfg, app = env
    from app import importer, tools
    zp = tmp_path / "export.zip"
    make_export(zp)
    from app.chat import ChatService
    from app.retrieval import make_retrieval
    svc = ChatService(cfg, app.state.db, fake, make_retrieval(cfg, app.state.db, HashEmbedder()))
    importer.main(["import", str(zp), "--project", "g-p-xyz"], service=svc)
    importer.main(["import", str(zp), "--id", "c-1"], service=svc)  # 第二次應略過
    out = capsys.readouterr().out
    assert "已匯入" in out and "略過" in out
    db = app.state.db
    t = db.one("SELECT * FROM threads WHERE source_id='c-1'")
    msgs = db.all_messages(t["id"])
    assert [m["content"] for m in msgs] == ["嗨", "看得到的分支", "這是貓", "好可愛"]
    assert msgs[0]["created_at"].startswith("2025-12-02")
    assert msgs[2]["images"] and (cfg.images_dir / msgs[2]["images"][0]).read_bytes() == b"jpgdata"

    tools.export(tmp_path / "out", t["id"])
    j = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert len(j["pairs"]) == 2 and j["pairs"][0]["assistant"]["content"] == "看得到的分支"
    assert "**Aki**" in next((tmp_path / "out").glob("*.md")).read_text(encoding="utf-8")

    tools.backup(tmp_path / "bk")
    assert list((tmp_path / "bk").glob("chat-*/chat.sqlite3"))


def test_responses_provider_parsing():
    sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in [
        {"type": "response.created"},
        {"type": "response.reasoning_summary_text.delta", "delta": "想一想"},
        {"type": "response.output_text.delta", "delta": "你"},
        {"type": "response.output_text.delta", "delta": "好"},
        {"type": "response.completed", "response": {"usage": {
            "input_tokens": 1000, "input_tokens_details": {"cached_tokens": 800},
            "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 30}}}},
    ])
    seen = {}

    def handler(req: httpx.Request):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    p = OpenAIResponsesProvider("gpt-6-sol", "k", "https://x/v1", "high",
                                extra_body={"prompt_cache_options": {"ttl": "12h"}},
                                transport=httpx.MockTransport(handler))

    async def run():
        return [e async for e in p.stream([ChatMessage("system", "s"), ChatMessage("user", "hi")])]
    evs = asyncio.run(run())
    assert [e.type for e in evs] == ["thinking", "reasoning_delta", "delta", "delta", "done"]
    assert evs[-1].text == "你好" and evs[-1].usage.cached_tokens == 800 and evs[-1].usage.reasoning_tokens == 30
    b = seen["body"]
    assert b["stream"] and b["reasoning"]["effort"] == "high" and b["prompt_cache_options"]["ttl"] == "12h"
    assert b["input"][1]["content"][0] == {"type": "input_text", "text": "hi"}


def test_retrieval_block_position_and_hits(env):
    client, fake, cfg, app = env
    tid = client.post("/api/threads", json={}).json()["id"]
    send(client, tid, "嗨")
    send(client, tid, "晚餐想吃味噌拉麵")
    call = fake.calls[-1]
    block = [m for m in call if m.role == "developer" and "檢索到的相關片段" in m.text]
    assert block, "[5] 應該要有檢索片段"
    i = call.index(block[0])
    assert i == len(call) - 2                       # [5] 在本輪 [6] 之前
    assert call[i - 1].role == "assistant"          # 在 [4] 歷史之後
    assert "味噌拉麵" in block[0].text
    assert not block[0].cache_breakpoint
    stats = client.get("/api/config").json()["retrieval"]
    assert stats["memory"] == 3 and stats["doc"] >= 1


def test_retrieval_sources_update(env):
    client, fake, cfg, app = env
    svc = app.state.service
    svc.retrieval.sync_sources()
    before = svc.retrieval.stats()["memory"]
    import os, time
    f = cfg.retrieval_memories_file
    f.write_text(f.read_text(encoding="utf-8") + "4. 使用者喜歡下雨天\n", encoding="utf-8")
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert svc.retrieval.sync_sources() == 1        # 只算新的那一條
    assert svc.retrieval.stats()["memory"] == before + 1


def test_breakpoint_in_request_body():
    from app.providers.openai_responses import _to_input
    from app.providers.base import ImagePart
    items = _to_input([ChatMessage("developer", "記憶", cache_breakpoint=True),
                       ChatMessage("user", "看圖", [ImagePart("image/png", "AAA")], cache_breakpoint=True),
                       ChatMessage("assistant", "好"), ChatMessage("user", "本輪")],
                      {"mode": "explicit", "ttl": "12h"})
    assert items[0]["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit", "ttl": "12h"}
    assert items[1]["content"][0]["type"] == "input_image"
    assert items[1]["content"][-1]["type"] == "input_text" and "prompt_cache_breakpoint" in items[1]["content"][-1]
    assert "prompt_cache_breakpoint" not in items[3]["content"][-1]
