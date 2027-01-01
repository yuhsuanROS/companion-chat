"""OpenAI 相容的 Chat Completions：DeepSeek、Kimi、OpenRouter 等雲端服務，以及 llama.cpp / vLLM / Ollama。"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Callable

import httpx

from ..tokens import estimate_text
from .base import ChatMessage, ProviderError, StreamEvent, Usage, api_error


# 這些結束原因代表回覆沒有寫完
_INCOMPLETE = {"length", "content_filter", "insufficient_system_resource", "aborted"}


def parse_usage(u: dict) -> Usage:
    """各家欄位大致相同；快取命中另外認 DeepSeek 的 prompt_cache_hit_tokens。"""
    ind, outd = u.get("prompt_tokens_details") or {}, u.get("completion_tokens_details") or {}
    return Usage(
        input_tokens=int(u.get("prompt_tokens") or 0),
        cached_tokens=int(ind.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or u.get("cached_tokens") or 0),
        cache_write_tokens=int(ind.get("cache_write_tokens") or 0),
        output_tokens=int(u.get("completion_tokens") or 0),
        reasoning_tokens=int(outd.get("reasoning_tokens") or 0),
        raw=u,
    )


class OpenAIChatProvider:
    def __init__(self, model: str, api_key: str, base_url: str, max_output_tokens: int | None = None,
                 extra_body: dict | None = None, timeout: float = 600, reasoning_effort: str = "",
                 show_reasoning: bool = False, vision: bool = True, max_tokens_field: str = "max_tokens",
                 missing_key: str = "", fit_effort: Callable[[str], str] = str,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.model_name = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_output_tokens = max_output_tokens
        self.extra_body = extra_body or {}
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort      # 空字串 = 這個模型不送推理強度
        self.show_reasoning = show_reasoning
        self.vision = vision
        self.max_tokens_field = max_tokens_field
        self.missing_key = missing_key
        self.fit_effort = fit_effort
        self.transport = transport

    def _content(self, m: ChatMessage) -> Any:
        if not m.images:
            return m.text
        if not self.vision:
            return f"{m.text}\n（附圖 {len(m.images)} 張，目前的模型看不到圖片）"
        return [{"type": "text", "text": m.text}] + [
            {"type": "image_url", "image_url": {"url": f"data:{i.mime};base64,{i.b64}"}} for i in m.images]

    def build_body(self, messages: list[ChatMessage], reasoning_effort: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "system" if m.role == "developer" else m.role, "content": self._content(m)}
                         for m in messages],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.max_output_tokens:
            body[self.max_tokens_field] = self.max_output_tokens
        if self.reasoning_effort:
            body["reasoning_effort"] = self.fit_effort(reasoning_effort or self.reasoning_effort)
        body.update(self.extra_body)
        return body

    async def stream(self, messages: list[ChatMessage], reasoning_effort: str | None = None
                     ) -> AsyncIterator[StreamEvent]:
        if self.missing_key:
            raise ProviderError(f"沒有設定 {self.missing_key}")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        parts: list[str] = []
        reasoning: list[str] = []
        usage, finish = Usage(), None
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=30),
                                     transport=self.transport) as client:
            async with client.stream("POST", f"{self.base_url}/chat/completions",
                                     json=self.build_body(messages, reasoning_effort), headers=headers) as resp:
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode("utf-8", "replace")[:2000]
                    raise api_error(f"HTTP {resp.status_code}: {detail}")
                yield StreamEvent("thinking")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    if data.get("error"):
                        raise api_error(json.dumps(data["error"], ensure_ascii=False)[:2000], usage)
                    for ch in data.get("choices") or []:
                        delta = ch.get("delta") or {}
                        thought = delta.get("reasoning_content") or delta.get("reasoning")
                        if thought:
                            reasoning.append(thought)
                            if self.show_reasoning:
                                yield StreamEvent("reasoning_delta", thought)
                        if delta.get("content"):
                            parts.append(delta["content"])
                            yield StreamEvent("delta", delta["content"])
                        finish = ch.get("finish_reason") or finish
                    if data.get("usage"):
                        usage = parse_usage(data["usage"])
        if reasoning and not usage.reasoning_tokens:   # 沒有分開回報推理用量：估一下，免得算進回覆的長度
            usage.reasoning_tokens = min(estimate_text("".join(reasoning)), usage.output_tokens)
        if finish is None:
            raise ProviderError("串流在完成前中斷", usage)
        if finish in _INCOMPLETE:
            raise ProviderError(f"回覆不完整（{finish}）", usage)
        yield StreamEvent("done", "".join(parts), usage)
