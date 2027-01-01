"""選模型與推理強度、OpenAI 相容服務的對接。用假的 HTTP 回應，不呼叫真的 API。"""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import load_config
from app.embed import HashEmbedder
from app.main import create_app
from app.providers import ChatMessage, ImagePart, ProviderError, fit_effort, make_provider
from app.providers.fake import FakeProvider
from app.providers.openai_chat import OpenAIChatProvider

KEYS = ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "MOONSHOT_API_KEY", "LOCAL_KEY")


@pytest.fixture
def config(tmp_path, monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)

    def write(extra="", model=""):
        f = tmp_path / "config.toml"
        f.write_text(f"[paths]\ndata_dir = '{(tmp_path / 'data').as_posix()}'\n[model]\n{model}\n"
                     f"[retrieval]\nembedder = 'hash'\n{extra}", encoding="utf-8")
        return load_config(f)
    return write


def test_options_keep_keys_with_their_service(config, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai")
    cfg = config("[options.mine]\nprovider = 'openai_chat'\nbase_url = 'http://127.0.0.1:1/v1'\nname = 'local'\n"
                 "[options.gpt-astra]\nenabled = false\n",
                 "api_key = 'secret-openai'\nreasoning_effort = 'low'\nextra_body = { service_tier = 'flex' }")
    o = cfg.options
    assert "gpt-astra" not in o and o["gpt-sol"].resolved_api_key == "secret-openai"
    assert o["gpt-sol"].extra_body == {"service_tier": "flex"} and o["gpt-sol"].reasoning_effort == "low"
    assert o["deepseek-flash"].resolved_api_key == "" and o["deepseek-flash"].missing_key == "DEEPSEEK_API_KEY"
    assert o["deepseek-flash"].extra_body == {} and o["deepseek-flash"].cache_breakpoint == {}
    assert o["mine"].resolved_api_key == "" and o["mine"].missing_key == ""
    # 反過來：[model] 是 DeepSeek，GPT 選項仍有自己的金鑰與快取設定，且不重複列出 DeepSeek
    cfg = config(model="provider = 'openai_chat'\nbase_url = 'https://api.deepseek.com/'\nname = 'deepseek-flash'\n"
                       "api_key = 'secret-ds'")
    assert "deepseek-flash" not in cfg.options and cfg.options["kimi-flash"].resolved_api_key == ""
    assert cfg.options["gpt-sol"].resolved_api_key == "env-openai" and cfg.options["gpt-sol"].ttl_12h


def test_fit_effort():
    assert fit_effort("medium", ["none", "low", "high", "max"]) == "high"
    assert fit_effort("none", ["low", "high"]) == "low"
    assert fit_effort("medium", []) == "medium"


def run(p, messages=None, effort=None):
    async def go():
        return [e async for e in p.stream(messages or [ChatMessage("user", "hi")], effort)]
    return asyncio.run(go())


def sse(*chunks, done=True):
    return ": keep-alive\n\n" + "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n" if done else "")


def piece(finish=None, **delta):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def test_requests_for_deepseek_kimi_and_local(config, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds")
    monkeypatch.setenv("MOONSHOT_API_KEY", "ms")
    cfg = config("[options.local]\nprovider = 'openai_chat'\nbase_url = 'http://127.0.0.1:1/v1'\nname = 'local'\n")
    msgs = [ChatMessage("developer", "記憶"), ChatMessage("user", "看", [ImagePart("image/png", "QQ==")])]

    def body(key, effort=None):
        m = cfg.options[key]
        return make_provider(m, cfg.spec(m.name)).build_body(msgs, effort)
    ds, kimi, local = body("deepseek-flash", "medium"), body("kimi-flash", "medium"), body("local")
    assert ds["max_tokens"] == 32000 and ds["reasoning_effort"] == "high" and ds["messages"][0]["role"] == "system"
    assert kimi["max_completion_tokens"] == 32000 and "max_tokens" not in kimi and kimi["reasoning_effort"] == "medium"
    assert kimi["prompt_cache_options"]["ttl"] == "1h" and kimi["messages"][1]["content"][1]["type"] == "image_url"
    assert "reasoning_effort" not in local
    blind = OpenAIChatProvider("m", "", "http://x", vision=False).build_body(msgs)
    assert "看不到圖片" in blind["messages"][1]["content"]


def test_chat_stream_usage_and_incomplete():
    replies = []
    p = OpenAIChatProvider("m", "k", "https://x", transport=httpx.MockTransport(
        lambda req: httpx.Response(200, text=replies.pop(0))))
    usage = {"prompt_tokens": 100, "prompt_cache_hit_tokens": 60, "completion_tokens": 50,
             "prompt_tokens_details": {"cache_write_tokens": 7}}
    replies.append(sse(piece(reasoning_content="想一想"), piece(content="你"), piece("stop", content="好"),
                       {"choices": [], "usage": usage}))
    ev = run(p)
    assert [e.type for e in ev] == ["thinking", "delta", "delta", "done"] and ev[-1].text == "你好"
    u = ev[-1].usage
    assert (u.input_tokens, u.cached_tokens, u.cache_write_tokens, u.output_tokens) == (100, 60, 7, 50)
    assert 0 < u.reasoning_tokens < 50        # 沒有回報推理用量時用估的
    replies.append(sse(piece("length", content="半"), {"choices": [], "usage": usage}))
    with pytest.raises(ProviderError) as e:
        run(p)
    assert e.value.usage.output_tokens == 50
    replies.append(sse(piece(content="半"), done=False))
    with pytest.raises(ProviderError):
        run(p)
    p.missing_key = "DEEPSEEK_API_KEY"
    with pytest.raises(ProviderError, match="DEEPSEEK_API_KEY"):
        run(p)


def test_switch_model_in_ui(config, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k-openai")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k-deepseek")
    made = []

    def fake_make(m, spec=None):
        p = FakeProvider()
        p.model_name = m.name
        made.append((m.name, m.reasoning_effort))
        return p
    monkeypatch.setattr("app.chat.make_provider", fake_make)
    extra = ("[options.small]\nprovider = 'fake'\nname = 'small'\nmax_output_tokens = 1000\n"
             "[options.tiny]\nprovider = 'fake'\nname = 'tiny'\n"
             "[models.small]\ncontext_window = 20000\n[models.tiny]\ncontext_window = 8000\n")

    def say(c, tid):
        with c.stream("POST", f"/api/threads/{tid}/messages", json={"content": "嗨"}) as r:
            return r.read().decode()
    with TestClient(create_app(config(extra), None, HashEmbedder())) as c:
        s = c.get("/api/settings/model")
        assert "k-openai" not in s.text and "k-deepseek" not in s.text
        opts = {o["key"]: o for o in s.json()["options"]}
        assert s.json()["key"] == "default" and opts["default"]["label"] == "GPT-6 Sol"
        assert opts["kimi-flash"]["missing_key"] == "MOONSHOT_API_KEY" and opts["gpt-luna"]["efforts"][0] == "none"

        def put(**b):
            return c.put("/api/settings/model", json=b)
        # 沒有金鑰、不存在、不支援的強度、放不下：都不會改到目前的模型
        for bad in ({"key": "kimi-flash"}, {"key": "nope"}, {"key": "gpt-sol", "effort": "none"}, {"key": "tiny"}):
            assert put(**bad).status_code == 400
        svc = c.app.state.service
        assert svc.provider.model_name == "gpt-6-sol" and c.get("/api/settings/model").json()["key"] == "default"
        tid = c.post("/api/threads", json={}).json()["id"]
        say(c, tid)
        assert put(key="deepseek-flash", effort="max").json()["effort"] == "max"
        assert '"done"' in say(c, tid)
        assert [r["model"] for r in c.get(f"/api/threads/{tid}/requests").json()] == ["deepseek-flash", "gpt-6-sol"]
        assert svc.summarizer.provider is svc.provider
        # 換成小模型時，門檻跟著縮小；換回來就恢復
        c.put("/api/settings/context", json={"upper_tokens": 120000, "lower_tokens": 60000})
        put(key="small")
        assert svc.limits.soft < 20000 and svc.summarizer.chunk_tokens < 12000
        put(key="deepseek-flash", effort="max")
        assert svc.limits.soft == 120000 and svc.summarizer.chunk_tokens == 60000
        svc._locks[tid] = type("L", (), {"locked": lambda self: True})()
        assert put(key="gpt-sol").status_code == 409
    # 重開後仍是選過的模型；選項被拿掉時回到 [model]
    with TestClient(create_app(config(extra), None, HashEmbedder())) as c:
        assert made[-1] == ("deepseek-flash", "max") and c.get("/api/config").json()["model"] == "deepseek-flash"
        assert c.put("/api/settings/model", json={}).json()["key"] == "default"
        c.put("/api/settings/model", json={"key": "deepseek-flash"})
    with TestClient(create_app(config("[options.deepseek-flash]\nenabled = false\n"), None, HashEmbedder())) as c:
        assert c.get("/api/settings/model").json()["key"] == "default" and made[-1][0] == "gpt-6-sol"


def test_separate_summary_model_stays(config, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    cfg = config("[summary_model]\nname = 'gpt-6-luna'\n")
    with TestClient(create_app(cfg, None, HashEmbedder())) as c:
        svc = c.app.state.service
        assert c.put("/api/settings/model", json={"key": "gpt-terra", "effort": "low"}).status_code == 200
        assert svc.provider.model_name == "gpt-6.1-terra" and svc.summarizer.provider.model_name == "gpt-6-luna"
