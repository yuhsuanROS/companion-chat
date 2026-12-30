"""OpenAI 相容的 Chat Completions（給日後的本地模型，如 llama.cpp / vLLM / Ollama）。"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from .base import ChatMessage, ProviderError, StreamEvent, Usage, api_error


class OpenAIChatProvider:
    def __init__(self, model: str, api_key: str, base_url: str, max_output_tokens: int | None = None,
                 extra_body: dict | None = None, timeout: float = 600):
        self.model_name = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_output_tokens = max_output_tokens
        self.extra_body = extra_body or {}
        self.timeout = timeout

    async def stream(self, messages: list[ChatMessage], reasoning_effort: str | None = None
                     ) -> AsyncIterator[StreamEvent]:
        msgs: list[dict[str, Any]] = []
        for m in messages:
            role = "system" if m.role == "developer" else m.role
            if m.images:
                content: Any = [{"type": "text", "text": m.text}] + [
                    {"type": "image_url", "image_url": {"url": f"data:{i.mime};base64,{i.b64}"}}
                    for i in m.images]
            else:
                content = m.text
            msgs.append({"role": role, "content": content})
        body: dict[str, Any] = {"model": self.model_name, "messages": msgs, "stream": True,
                                "stream_options": {"include_usage": True}}
        if self.max_output_tokens:
            body["max_tokens"] = self.max_output_tokens
        body.update(self.extra_body)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        parts: list[str] = []
        usage = Usage()
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=30)) as client:
            async with client.stream("POST", f"{self.base_url}/chat/completions", json=body,
                                     headers=headers) as resp:
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode("utf-8", "replace")[:2000]
                    raise api_error(f"HTTP {resp.status_code}: {detail}")
                yield StreamEvent("thinking")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        yield StreamEvent("done", "".join(parts), usage)
                        return
                    data = json.loads(payload)
                    if data.get("error"):
                        raise api_error(json.dumps(data["error"], ensure_ascii=False)[:2000], usage)
                    for ch in data.get("choices") or []:
                        d = (ch.get("delta") or {}).get("content")
                        if d:
                            parts.append(d)
                            yield StreamEvent("delta", d)
                    if data.get("usage"):
                        u = data["usage"]
                        usage = Usage(
                            input_tokens=u.get("prompt_tokens", 0),
                            cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                            output_tokens=u.get("completion_tokens", 0), raw=u)
        if parts:
            yield StreamEvent("done", "".join(parts), usage)
        else:
            raise ProviderError("串流在完成前中斷")
