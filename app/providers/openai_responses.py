"""OpenAI Responses API（串流）。12 小時快取只有 Responses API 支援。"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Callable

import httpx

from .base import ChatMessage, ProviderError, StreamEvent, Usage, api_error


def _to_input(messages: list[ChatMessage], breakpoint: dict | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "assistant":
            items.append({"role": "assistant", "content": [{"type": "output_text", "text": m.text}]})
            continue
        parts: list[dict[str, Any]] = []
        for img in m.images:
            parts.append({"type": "input_image", "image_url": f"data:{img.mime};base64,{img.b64}"})
        text_part: dict[str, Any] = {"type": "input_text", "text": m.text}
        # 斷點要掛在 input_text 上，所以文字放在圖片後面、當作這則訊息的最後一個區塊
        if m.cache_breakpoint and breakpoint:
            text_part["prompt_cache_breakpoint"] = dict(breakpoint)
        parts.append(text_part)
        items.append({"role": m.role, "content": parts})
    return items


def parse_usage(u: dict | None) -> Usage:
    """把 Responses API 的 usage 轉成內部格式。

    cached_tokens 在 input_tokens_details 裡。快取「寫入」token 的欄位名稱官方文件沒有寫死，
    這裡把幾個可能的名稱都找一次；找不到就記 0（費用估算會把那部分當一般輸入計價）。
    """
    u = u or {}
    ind = u.get("input_tokens_details") or {}
    outd = u.get("output_tokens_details") or {}
    write = 0
    for key in ("cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens",
                "cached_write_tokens"):
        if key in ind:
            write = int(ind.get(key) or 0)
            break
        if key in u:
            write = int(u.get(key) or 0)
            break
    return Usage(
        input_tokens=int(u.get("input_tokens") or 0),
        cached_tokens=int(ind.get("cached_tokens") or 0),
        cache_write_tokens=write,
        output_tokens=int(u.get("output_tokens") or 0),
        reasoning_tokens=int(outd.get("reasoning_tokens") or 0),
        raw=u,
    )


class OpenAIResponsesProvider:
    def __init__(self, model: str, api_key: str, base_url: str, reasoning_effort: str,
                 reasoning_summary: str = "", max_output_tokens: int | None = None,
                 extra_body: dict | None = None, timeout: float = 600,
                 cache_breakpoint: dict | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 fit_effort: Callable[[str], str] = str):
        self.model_name = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.reasoning_effort = reasoning_effort
        self.reasoning_summary = reasoning_summary
        self.max_output_tokens = max_output_tokens
        self.extra_body = extra_body or {}
        self.timeout = timeout
        self.cache_breakpoint = cache_breakpoint or {}
        self.transport = transport
        self.fit_effort = fit_effort

    def build_body(self, messages: list[ChatMessage], reasoning_effort: str | None) -> dict:
        reasoning: dict[str, Any] = {"effort": self.fit_effort(reasoning_effort or self.reasoning_effort)}
        if self.reasoning_summary:
            reasoning["summary"] = self.reasoning_summary
        body: dict[str, Any] = {
            "model": self.model_name,
            "input": _to_input(messages, self.cache_breakpoint),
            "reasoning": reasoning,
            "stream": True,
            "store": False,
        }
        if self.max_output_tokens:
            body["max_output_tokens"] = self.max_output_tokens
        body.update(self.extra_body)
        return body

    async def count_tokens(self, messages: list[ChatMessage]) -> int:
        """官方的準確計數（含格式 token 與圖片）。"""
        body = {"model": self.model_name, "input": _to_input(messages)}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(timeout=30, transport=self.transport) as client:
            resp = await client.post(f"{self.base_url}/responses/input_tokens", json=body, headers=headers)
            if resp.status_code >= 400:
                raise api_error(f"HTTP {resp.status_code}: {resp.text[:500]}")
            return int(resp.json()["input_tokens"])

    async def stream(self, messages: list[ChatMessage], reasoning_effort: str | None = None
                     ) -> AsyncIterator[StreamEvent]:
        if not self.api_key:
            raise ProviderError("沒有設定 OPENAI_API_KEY")
        body = self.build_body(messages, reasoning_effort)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        text_parts: list[str] = []
        timeout = httpx.Timeout(self.timeout, connect=30)
        async with httpx.AsyncClient(timeout=timeout, transport=self.transport) as client:
            async with client.stream("POST", f"{self.base_url}/responses", json=body,
                                     headers=headers) as resp:
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode("utf-8", "replace")[:2000]
                    raise api_error(f"HTTP {resp.status_code}: {detail}")
                yield StreamEvent("thinking")
                async for data in _sse_data(resp):
                    t = data.get("type", "")
                    if t == "response.output_text.delta":
                        delta = data.get("delta", "")
                        text_parts.append(delta)
                        yield StreamEvent("delta", delta)
                    elif t in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                        yield StreamEvent("reasoning_delta", data.get("delta", ""))
                    elif t == "response.completed":
                        r = data.get("response") or {}
                        yield StreamEvent("done", "".join(text_parts), parse_usage(r.get("usage")))
                        return
                    elif t == "response.incomplete":
                        r = data.get("response") or {}
                        reason = (r.get("incomplete_details") or {}).get("reason", "unknown")
                        raise ProviderError(f"回覆不完整（{reason}）", parse_usage(r.get("usage")))
                    elif t == "response.failed":
                        r = data.get("response") or {}
                        err = r.get("error") or {}
                        raise api_error(f"{err.get('code', 'failed')}: {err.get('message', '')}",
                                        parse_usage(r.get("usage")))
                    elif t == "error":
                        raise api_error(f"{data.get('code', 'error')}: {data.get('message', '')}")
        raise ProviderError("串流在完成前中斷")


async def _sse_data(resp: httpx.Response):
    buf: list[str] = []
    async for line in resp.aiter_lines():
        if line == "":
            if buf:
                payload = "\n".join(buf)
                buf = []
                if payload.strip() == "[DONE]":
                    return
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    continue
            continue
        if line.startswith("data:"):
            buf.append(line[5:].lstrip())
    if buf:
        try:
            yield json.loads("\n".join(buf))
        except json.JSONDecodeError:
            pass
