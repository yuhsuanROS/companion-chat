"""上下文預算、滾動摘要與資料完整性。用假模型，不呼叫真的 API。"""
import asyncio
import json
import re
import sqlite3

import httpx
import pytest

from app.budget import BudgetError, compute_limits, cost_usd
from app.chat import ChatService
from app.config import Config, ContextConfig, ModelConfig, ModelSpec, load_config
from app.context import strip_refs
from app.db import DB
from app.embed import HashEmbedder
from app.providers import ChatMessage, ContextLengthError, ProviderError, Usage
from app.providers.fake import FakeProvider
from app.providers.openai_responses import OpenAIResponsesProvider
from app.retrieval import make_retrieval
from app.tokens import estimate_message


class Model(FakeProvider):
    """可以指定摘要內容、讓某一步失敗，並記下最大的聊天輸入。"""

    def __init__(self):
        super().__init__()
        self.fail_summary = self.fail_merge = False
        self.summary = lambda text: "## 事件經過\n" + "摘" * 60
        self.merge = lambda text: "## 事件經過\n" + "併" * 40
        self.window = None          # 超過就回報 context length 錯誤
        self.max_input = 0
        self.merges: list[str] = []

    async def stream(self, messages, reasoning_effort=None):
        text = messages[-1].text
        size = sum(estimate_message(m.text, len(m.images)) for m in messages)
        if text.startswith("請摘要"):
            if self.fail_summary:
                raise ProviderError("摘要服務暫停", Usage(input_tokens=50))
            override = self.summary(text)
        elif text.startswith("請合併"):
            if self.fail_merge:
                raise ProviderError("合併失敗")
            self.merges.append(text)
            override = self.merge(text)
        else:
            override = None
            if self.window and size > self.window:
                raise ContextLengthError("context_length_exceeded")
            self.max_input = max(self.max_input, size)
        self.calls = self.calls[-1:]
        async for ev in super().stream(messages, reasoning_effort):
            if ev.type == "done" and override is not None:
                ev.text = override
            yield ev


def make(tmp_path, provider=None, spec=None, persona="你是 Aki。", retrieval=False, max_output=100, **ctx):
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True, exist_ok=True)
    (data / "persona.md").write_text(persona, encoding="utf-8")
    args = dict(upper_tokens=3000, lower_tokens=1500, summary_chunk_tokens=600, summary_budget_tokens=400)
    cfg = Config(data, data / "persona.md", [], data / "r.txt", data / "docs",
                 model=ModelConfig(name="m", provider="fake", max_output_tokens=max_output),
                 context=ContextConfig(**{**args, **ctx}), models={"m": spec} if spec else {})
    cfg.retrieval.enabled = retrieval
    db = DB(cfg.db_path)
    provider = provider or Model()
    return cfg, db, provider, ChatService(cfg, db, provider, make_retrieval(cfg, db, HashEmbedder()))


async def say(svc, tid, text, message_id=None):
    uid = message_id or svc.db.add_message(tid, "user", text, status="pending")
    last = None
    async for last in svc.start(tid, uid).follow():
        pass
    await asyncio.sleep(0)
    return last


def snapshot(db):
    return [tuple(r) for r in db.q("SELECT id, thread_id, role, content, images, created_at FROM messages ORDER BY id")]


def assert_covered(db, tid):
    """使用中的摘要剛好接續涵蓋第一則到截斷點，沒有重複也沒有缺口。"""
    cut = db.get_thread(tid)["cut_message_id"]
    ids = [m["id"] for m in db.all_messages(tid) if m["id"] <= cut]
    covered = [i for s in db.summaries(tid) for i in ids if s["from_msg_id"] <= i <= s["to_msg_id"]]
    assert covered == ids


# ---------- 階段 B：預算 ----------
def limits(name="gpt-6-sol", max_output=32000, spec=None, **ctx):
    cfg = Config(None, None, [], None, None, model=ModelConfig(name=name, max_output_tokens=max_output),
                 context=ContextConfig(**ctx), models={name: spec} if spec else {})
    return compute_limits(cfg)


def test_limits_follow_model_spec(tmp_path):
    big = dict(context_window=1_050_000, max_input_tokens=922_000, surcharge_threshold=272_000)
    lim = limits(spec=ModelSpec(**big))
    assert (lim.target, lim.soft, lim.hard) == (120_000, 240_000, 258_400)
    assert limits(spec=ModelSpec(**big), avoid_surcharge=False).hard == 875_900
    small = limits("local", 4096, ModelSpec(context_window=32_768))
    assert small.hard == int((32_768 - 4096) * 0.95) == small.soft
    assert small.target == small.soft // 2 and small.summary + small.retrieval < small.target
    unknown = limits("unknown")
    assert unknown.capacity is None and unknown.hard == 240_000
    with pytest.raises(ValueError, match="max_output_tokens"):
        limits("tiny", 32_000, ModelSpec(context_window=8192))


def test_config_specs_and_legacy_pricing(tmp_path):
    f = tmp_path / "config.toml"
    base = f"[paths]\ndata_dir = '{(tmp_path / 'd').as_posix()}'\n[model]\napi_key = 'secret'\n"
    f.write_text(base, encoding="utf-8")
    cfg = load_config(f)
    u = Usage(input_tokens=1_000_000 // 10, cached_tokens=0, cache_write_tokens=100_000, output_tokens=0)
    assert cost_usd(cfg.spec("gpt-6-sol"), u, cfg.model.ttl_12h) == pytest.approx(0.5)
    long = Usage(input_tokens=300_000, output_tokens=1000)
    assert cost_usd(cfg.spec("gpt-6-sol"), long) == pytest.approx(300_000 * 4e-6 + 1000 * 15e-6)
    f.write_text(base + "[summary_model]\nprovider='openai_chat'\nbase_url='http://127.0.0.1:1/v1'\nname='x'\n"
                 "[models.x]\ncontext_window = 9000\n[pricing]\ninput = 3.0\ncache_write = 6.0\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg.spec("gpt-6-sol").input == 3.0 and cfg.spec("gpt-6-sol").cache_write_12h == 6.0
    assert cfg.spec("gpt-6-sol").context_window == 1_050_000 and cfg.spec("x").context_window == 9000
    assert cfg.summary_model.resolved_api_key == ""      # 金鑰不會送到別的服務


def test_persona_too_large_is_explicit(tmp_path):
    cfg, db, p, svc = make(tmp_path, persona="設" * 5000)
    tid = db.create_thread("t")
    ev = asyncio.run(say(svc, tid, "嗨"))
    assert ev["type"] == "error" and "人設" in ev["error"] and p.max_input == 0


def test_long_message_rejected_then_chat_continues(tmp_path):
    cfg, db, p, svc = make(tmp_path)
    tid = db.create_thread("t")

    async def run():
        assert "分成幾則" in (await say(svc, tid, "長" * 9000))["error"]
        assert (await say(svc, tid, "那算了"))["type"] == "done"
    asyncio.run(run())
    assert p.max_input <= svc.limits.hard
    assert len(db.all_messages(tid)[0]["content"]) == 9000


def test_context_length_error_shrinks_and_retries(tmp_path):
    p = Model()
    cfg, db, p, svc = make(tmp_path, p)
    tid = db.create_thread("t")

    async def run():
        for i in range(12):
            await say(svc, tid, f"{i}" + "內容" * 30)
        p.window = 1000        # 模型實際的視窗比設定小
        return [await say(svc, tid, f"之後{i}" + "內容" * 30) for i in range(20)]
    assert all(e["type"] == "done" for e in asyncio.run(run()))
    failed = db.one("SELECT COUNT(*) FROM requests WHERE status='failed'")[0]
    assert failed >= 1
    assert_covered(db, tid)


def test_exact_count_corrects_low_estimate(tmp_path):
    p = Model()
    cfg, db, p, svc = make(tmp_path, p)
    counted = []

    async def count(messages):      # 實際長度是估算的 1.5 倍
        counted.append(int(sum(estimate_message(m.text) for m in messages) * 1.5))
        return counted[-1]
    p.count_tokens = count
    p.fail_summary = True
    tid = db.create_thread("t")

    async def run():
        for i in range(40):
            assert (await say(svc, tid, f"{i}" + "內容" * 30))["type"] == "done"
    asyncio.run(run())
    assert counted and max(counted) > svc.limits.hard      # 有遇到估太低的情況
    assert db.get_thread(tid)["omit_message_id"] > 0


def test_token_scale_calibration(tmp_path):
    class Heavy(Model):             # 這個模型的 token 是估算的兩倍
        async def stream(self, messages, reasoning_effort=None):
            async for ev in super().stream(messages, reasoning_effort):
                if ev.type == "done":
                    ev.usage.input_tokens *= 2
                yield ev
    cfg, db, p, svc = make(tmp_path, Heavy())
    tid = db.create_thread("t")

    async def run():
        for i in range(60):
            assert (await say(svc, tid, f"{i}" + "內容" * 30))["type"] == "done"
    asyncio.run(run())
    r = svc.db.get_request(db.one("SELECT MAX(id) FROM requests WHERE status='ok'")[0])
    assert abs(r["estimate"] - r["input_tokens"]) < r["input_tokens"] * 0.1
    assert db.one("SELECT MAX(input_tokens) FROM usage WHERE kind='chat'")[0] <= svc.limits.hard * 1.05


# ---------- 階段 C：摘要 ----------
def test_thousands_of_turns(tmp_path):
    cfg, db, p, svc = make(tmp_path)
    tid = db.create_thread("t")
    sent = []

    async def run():
        for i in range(2500):
            text = f"第{i}輪" + "內容" * 25
            sent.append(text)
            assert (await say(svc, tid, text))["type"] == "done"
    asyncio.run(run())
    assert p.max_input <= svc.limits.hard
    msgs = db.all_messages(tid)
    assert len(msgs) == 5000 and [m["content"] for m in msgs if m["role"] == "user"] == sent
    assert_covered(db, tid)
    assert db.one("SELECT COUNT(*) FROM summaries WHERE status='superseded'")[0] > 100   # 舊版本都還在


def test_summary_failure_does_not_block_chat(tmp_path):
    cfg, db, p, svc = make(tmp_path, spec=ModelSpec(context_window=6000))
    tid = db.create_thread("t")
    p.fail_summary = True

    async def run():
        for i in range(150):
            assert (await say(svc, tid, f"{i}" + "內容" * 30))["type"] == "done"
        t = db.get_thread(tid)
        assert t["cut_message_id"] == 0 and t["omit_message_id"] > 0 and "暫停" in t["summary_error"]
        assert t["summary_fails"] == 3                       # 之後先隔一段時間，不會每輪都試
        assert p.max_input <= svc.limits.hard
        detail = svc.request_detail(db.list_requests(tid, 1)[0]["id"])
        assert detail["omitted"]["count"] > 0 and any("暫時沒有載入" in m["text"] for m in detail["messages"])
        # 失敗的摘要請求也記下用量
        assert db.one("SELECT COUNT(*) FROM usage WHERE kind='summary' AND status='failed'")[0] == 3
        # 服務恢復後補上略過的部分
        p.fail_summary = False
        db.x("UPDATE threads SET summary_failed_at='2020-01-01T00:00:00+00:00' WHERE id=?", (tid,))
        assert (await say(svc, tid, "恢復了"))["type"] == "done"
    asyncio.run(run())
    t = db.get_thread(tid)
    assert t["cut_message_id"] >= t["omit_message_id"] and t["summary_error"] is None
    assert_covered(db, tid)


@pytest.mark.parametrize("where", ["merge", "commit"])
def test_interruption_leaves_no_duplicates(tmp_path, where):
    cfg, db, p, svc = make(tmp_path)
    tid = db.create_thread("t")
    if where == "merge":
        p.fail_merge = True
    else:
        real, broken = db._insert_summary, iter([True, True])

        def insert(row):
            sid = real(row)
            if next(broken, False):
                raise RuntimeError("寫入後中斷")
            return sid
        db._insert_summary = insert

    async def run():
        for i in range(120):
            assert (await say(svc, tid, f"{i}" + "內容" * 30))["type"] == "done"
    asyncio.run(run())
    assert db.get_thread(tid)["cut_message_id"] > 0
    assert_covered(db, tid)
    assert p.max_input <= svc.limits.hard


def test_partial_progress_is_kept(tmp_path):
    cfg, db, p, svc = make(tmp_path)
    tid = db.create_thread("t")
    calls = []

    def summary(text):
        calls.append(re.findall(r"^#(\d+) \[", text, re.M))
        if len(calls) == 2:
            raise ProviderError("第二塊失敗")
        return "摘" * 50
    p.summary = summary

    async def run():
        for i in range(60):
            assert (await say(svc, tid, f"{i}" + "內容" * 30))["type"] == "done"
    asyncio.run(run())
    assert calls[0][0] == "1" and calls[2][0] == calls[1][0]     # 第一塊不重做，從第二塊接著做
    assert_covered(db, tid)


def test_agreement_survives_many_compressions(tmp_path):
    """假模型只保留「約定」那幾行；檢查壓縮時讀到的一直是第一層，而且約定沒有掉。"""
    promise = "約好跨年那天一起回顧整年"
    cfg, db, p, svc = make(tmp_path)

    def summary(text):
        keep = [f"- {promise} [#{m}]" for m in re.findall(rf"^#(\d+) \[.*使用者：{promise}", text, re.M)]
        return "\n".join(["## 事件經過", "日常" * 30, "## 約定", *keep])
    p.summary = summary
    p.merge = lambda text: "\n".join(["## 事件經過", "日常" * 10, "## 約定", *re.findall(rf"^- {promise}.*$", text, re.M)])
    tid = db.create_thread("t")

    async def run():
        await say(svc, tid, promise)
        for i in range(700):
            await say(svc, tid, f"{i}" + "內容" * 25)
    asyncio.run(run())
    assert len(p.merges) > 10
    first = db.summaries(tid)[0]
    assert first["from_msg_id"] == 1 and first["level"] == 2 and "[#1]" in first["content"]
    assert all(db.get_summary(i)["level"] == 1 for i in first["source_ids"])
    detail = svc.request_detail(db.list_requests(tid, 1)[0]["id"])
    block = next(m["text"] for m in detail["messages"] if m["block"] == "summary")
    assert block.count(promise) == 1 and "#1]" not in block      # 出處編號不送給模型


def test_edit_and_rebuild_keep_versions(tmp_path):
    cfg, db, p, svc = make(tmp_path, summary_budget_tokens=100_000)
    tid = db.create_thread("t")

    async def run():
        for i in range(40):
            await say(svc, tid, f"{i}" + "內容" * 30)
        before = snapshot(db)
        old = db.summaries(tid)[0]
        new = svc.summarizer.edit(old["id"], "修正後的摘要")
        assert db.summaries(tid)[0]["id"] == new and db.get_summary(old["id"])["superseded_by"] == new
        p.summary = lambda text: "新模型寫的"
        ids = await svc.rebuild_summary(new)
        assert db.get_summary(ids[0])["content"] == "新模型寫的"
        p.fail_summary = True
        with pytest.raises(ProviderError):
            await svc.rebuild_summary(ids[0])
        assert db.get_summary(ids[0])["status"] == "active"      # 重寫失敗，沿用原本的
        assert len(db.summaries(tid, include_superseded=True)) == len(db.summaries(tid)) + 2
        assert snapshot(db) == before
    asyncio.run(run())
    assert_covered(db, tid)


def test_invalid_refs_removed():
    from app.summary import _check_refs
    text, note = _check_refs("約好看海 [#3, #99]\n別的 [#98]", {3})
    assert text == "約好看海 [#3]\n別的" and "#98" in note and "#99" in note
    assert strip_refs("約好看海 [#3, #5]。第（1）點") == "約好看海。第（1）點"


# ---------- 資料完整性 ----------
def test_messages_cannot_be_deleted_or_rewritten(tmp_path):
    cfg, db, p, svc = make(tmp_path)
    tid = db.create_thread("t")
    mid = db.add_message(tid, "user", "原文")
    for sql in ("DELETE FROM messages", "UPDATE messages SET content='x'", "UPDATE messages SET created_at='x'",
                "UPDATE messages SET parent_id=9"):
        with pytest.raises(sqlite3.IntegrityError):
            db.x(sql)
    db.update_message(mid, status="failed", tokens=3)
    assert db.get_message(mid)["content"] == "原文"


def test_upgrade_from_v1(tmp_path):
    path = tmp_path / "chat.sqlite3"
    c = sqlite3.connect(path)
    c.executescript("""
        CREATE TABLE threads (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, source TEXT, source_id TEXT UNIQUE, cut_message_id INTEGER NOT NULL DEFAULT 0,
            overhead_tokens INTEGER, overhead_key TEXT, overhead_est INTEGER, indexed_upto_id INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id INTEGER NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, images TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ok', error TEXT, tokens INTEGER, tokens_src TEXT);
        CREATE TABLE summaries (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id INTEGER NOT NULL,
            from_msg_id INTEGER NOT NULL, to_msg_id INTEGER NOT NULL, from_time TEXT NOT NULL, to_time TEXT NOT NULL,
            content TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE usage (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id INTEGER, message_id INTEGER,
            kind TEXT NOT NULL, model TEXT NOT NULL, created_at TEXT NOT NULL, input_tokens INTEGER NOT NULL DEFAULT 0,
            cached_tokens INTEGER NOT NULL DEFAULT 0, cache_write_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0, reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            cost_usd REAL NOT NULL DEFAULT 0, raw TEXT);""")
    t = "2026-01-01T00:00:00+00:00"
    c.execute("INSERT INTO threads(title, created_at, updated_at, cut_message_id) VALUES ('t',?,?,6)", (t, t))
    for i in range(10):
        c.execute("INSERT INTO messages(thread_id, role, content, created_at) VALUES (1,?,?,?)",
                  ("user" if i % 2 == 0 else "assistant", f"m{i}", t))
    for a, b in [(1, 4), (1, 4), (5, 6), (7, 8)]:      # 重複一份；(7, 8) 寫好了但沒截斷
        c.execute("INSERT INTO summaries(thread_id, from_msg_id, to_msg_id, from_time, to_time, content, created_at) "
                  "VALUES (1,?,?,?,?,'s',?)", (a, b, t, t, t))
    c.commit()
    before = c.execute("SELECT * FROM messages").fetchall()
    c.close()
    for _ in range(2):         # 開第二次不會再升級
        db = DB(path)
        assert [tuple(r)[:len(before[0])] for r in db.q("SELECT * FROM messages")] == before
        assert [r[0] for r in db.q("SELECT parent_id FROM messages ORDER BY id")] == list(range(10))
        assert [(s["from_msg_id"], s["to_msg_id"]) for s in db.summaries(1)] == [(1, 4), (5, 6)]
        assert len(db.summaries(1, include_superseded=True)) == 4
        db.close()
    old = sqlite3.connect(tmp_path / "chat.sqlite3.before-v3")
    assert old.execute("SELECT COUNT(*) FROM summaries").fetchone()[0] == 4
    assert old.execute("PRAGMA user_version").fetchone()[0] == 0


# ---------- 階段 D：組裝與查閱 ----------
def test_request_can_be_reconstructed(tmp_path):
    cfg, db, p, svc = make(tmp_path)
    sent = {}
    real = svc._save_request

    def save(tid, uid, prep):
        rid = real(tid, uid, prep)
        sent[rid] = [(m.role, m.text) for m in prep.messages]
        return rid
    svc._save_request = save
    tid = db.create_thread("t")

    async def run():
        for i in range(80):
            await say(svc, tid, f"{i}" + "內容" * 30)
    asyncio.run(run())
    for rid, messages in sent.items():      # 摘要後來被取代，也還能還原當時的內容
        d = svc.request_detail(rid)
        assert d["verified"] and [(m["role"], m["text"]) for m in d["messages"]] == messages
    order = [k for k, prev in zip([m["block"] for m in d["messages"]], [None] + [m["block"] for m in d["messages"]])
             if k != prev]
    assert order == ["persona", "summary", "recent", "current"]
    cfg.persona_file.write_text("改過的人設", encoding="utf-8")
    assert svc.request_detail(1)["messages"][0]["text"] == "你是 Aki。"


def test_retrieval_failure_and_dedupe(tmp_path):
    cfg, db, p, svc = make(tmp_path, retrieval=True, persona="你是 Aki。使用者養了一隻叫小黑的貓")
    cfg.retrieval.min_similarity = 0.0
    cfg.retrieval_memories_file.write_text("使用者養了一隻叫小黑的貓\n使用者最喜歡味噌拉麵\n", encoding="utf-8")
    tid = db.create_thread("t")

    async def run():
        await say(svc, tid, "小黑和拉麵")
        block = next(m["text"] for m in svc.request_detail(1)["messages"] if m["block"] == "retrieval")
        assert "拉麵" in block and "小黑" not in block         # 人設裡已經有的不重複放

        def broken(*a, **k):
            raise RuntimeError("索引壞了")
        svc.retrieval.build_block = svc.retrieval.index_history = broken
        for i in range(40):
            assert (await say(svc, tid, f"{i}" + "內容" * 30))["type"] == "done"
    asyncio.run(run())
    assert db.get_thread(tid)["cut_message_id"] > db.get_thread(tid)["indexed_upto_id"] == 0


def test_switching_to_smaller_model(tmp_path):
    cfg, db, p, svc = make(tmp_path)
    tid = db.create_thread("t")

    async def run():
        for i in range(30):
            await say(svc, tid, f"{i}" + "內容" * 30)
        before = snapshot(db)
        db.close()
        _, db2, p2, svc2 = make(tmp_path, spec=ModelSpec(context_window=1500), max_output=300)
        assert svc2.limits.hard == 1140
        for i in range(30):
            assert (await say(svc2, tid, f"新{i}" + "內容" * 20))["type"] == "done"
        assert p2.max_input <= 1140 and snapshot(db2)[:len(before)] == before
        assert_covered(db2, tid)
    asyncio.run(run())


def test_provider_errors_and_exact_count():
    def handler(req: httpx.Request):
        body = json.loads(req.content)
        if req.url.path.endswith("/input_tokens"):
            assert "stream" not in body and "prompt_cache_breakpoint" not in json.dumps(body)
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 42})
        if body["input"][0]["content"][0]["text"] == "long":
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded", "message": "too long"}})
        ev = {"type": "response.incomplete", "response": {"incomplete_details": {"reason": "max_output_tokens"},
              "usage": {"input_tokens": 10, "output_tokens": 5}}}
        return httpx.Response(200, text=f"data: {json.dumps(ev)}\n\n")
    p = OpenAIResponsesProvider("m", "k", "https://x/v1", "high", cache_breakpoint={"mode": "explicit"},
                                transport=httpx.MockTransport(handler))

    async def drain(text):
        async for _ in p.stream([ChatMessage("user", text)]):
            pass
    assert asyncio.run(p.count_tokens([ChatMessage("user", "hi", cache_breakpoint=True)])) == 42
    with pytest.raises(ContextLengthError):
        asyncio.run(drain("long"))
    with pytest.raises(ProviderError) as e:
        asyncio.run(drain("short"))
    assert e.value.usage.output_tokens == 5


def test_summary_and_request_api(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import create_app
    cfg, db, p, _ = make(tmp_path)
    db.close()
    with TestClient(create_app(cfg, p, HashEmbedder())) as client:
        tid = client.post("/api/threads", json={}).json()["id"]
        for i in range(40):
            with client.stream("POST", f"/api/threads/{tid}/messages", json={"content": f"{i}" + "內容" * 30}) as r:
                r.read()
        s = client.get(f"/api/threads/{tid}/summaries").json()[0]
        new = client.put(f"/api/summaries/{s['id']}", json={"content": "修正"}).json()
        assert new["kind"] == "manual"
        assert client.put(f"/api/summaries/{s['id']}", json={"content": "x"}).status_code == 404
        assert client.post(f"/api/summaries/{new['id']}/rebuild").status_code == 200
        p.fail_summary = True
        sid = client.get(f"/api/threads/{tid}/summaries").json()[0]["id"]
        assert client.post(f"/api/summaries/{sid}/rebuild").status_code == 502
        reqs = client.get(f"/api/threads/{tid}/requests").json()
        assert len(reqs) == 30 and client.get(f"/api/requests/{reqs[0]['id']}").json()["verified"]
        info = client.get(f"/api/threads/{tid}").json()
        assert 0 < info["context_estimate"] <= info["limits"]["hard"]


# ---------- 介面上改門檻 ----------
def test_context_thresholds_from_ui(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import create_app
    spec = ModelSpec(context_window=1_050_000, max_input_tokens=922_000, surcharge_threshold=272_000)
    cfg, db, p, _ = make(tmp_path, spec=spec, upper_tokens=240_000, lower_tokens=120_000,
                         summary_budget_tokens=30_000)
    db.close()
    with TestClient(create_app(cfg, p, HashEmbedder())) as client:
        s = client.get("/api/settings/context").json()
        assert s["upper_tokens"] == 240_000 and not s["custom"] and s["max_upper"] == 258_400
        assert [x["key"] for x in s["presets"]] == ["lean", "balanced", "standard"]
        for bad in ({"upper_tokens": 60_000, "lower_tokens": 60_000}, {"upper_tokens": 300_000, "lower_tokens": 1000},
                    {"upper_tokens": 300_000, "lower_tokens": 100_000}, {"upper_tokens": 50_000}):
            assert client.put("/api/settings/context", json=bad).status_code == 400
        s = client.put("/api/settings/context", json={"upper_tokens": 120_000, "lower_tokens": 60_000}).json()
        assert s["custom"] and s["limits"]["soft"] == 120_000 and s["limits"]["summary"] == 20_000
        assert client.app.state.service.summarizer.budget == 20_000
    # 重開之後仍然有效
    cfg2, db2, p2, svc2 = make(tmp_path, spec=spec, upper_tokens=240_000, lower_tokens=120_000)
    assert svc2.limits.soft == 120_000 and svc2.context_settings()["default"]["upper_tokens"] == 240_000
    assert svc2.set_context(None, None)["upper_tokens"] == 240_000 and db2.get_setting("context") is None


def test_lowering_threshold_mid_conversation(tmp_path, monkeypatch):
    monkeypatch.setattr("app.budget.MIN_LOWER", 500)
    cfg, db, p, svc = make(tmp_path, upper_tokens=6000, lower_tokens=3000)
    tid = db.create_thread("t")

    async def run():
        for i in range(60):
            await say(svc, tid, f"{i}" + "內容" * 30)
        before = snapshot(db)
        svc.set_context(2000, 1000)
        for i in range(20):
            assert (await say(svc, tid, f"之後{i}" + "內容" * 30))["type"] == "done"
        assert snapshot(db)[:len(before)] == before
    asyncio.run(run())
    assert db.list_requests(tid, 1)[0]["estimate"] <= 2000
    assert_covered(db, tid)


def test_saved_threshold_too_big_for_new_model(tmp_path, monkeypatch):
    monkeypatch.setattr("app.budget.MIN_LOWER", 500)
    cfg, db, p, svc = make(tmp_path)
    svc.set_context(2900, 1400)
    db.close()
    _, db2, _, svc2 = make(tmp_path, spec=ModelSpec(context_window=2000), max_output=200)
    assert svc2.limits.soft <= svc2.limits.hard < 2000      # 存的值放不下，改用設定檔並自動縮小
