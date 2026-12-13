"""測試用假模型：不花錢，回傳可預期的內容與 usage。"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

from ..tokens import estimate_message
from .base import ChatMessage, ProviderError, StreamEvent, Usage


class FakeProvider:
    model_name = "fake"

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.fail_next = 0
        self.calls: list[list[ChatMessage]] = []

    async def stream(self, messages: list[ChatMessage], reasoning_effort: str | None = None
                     ) -> AsyncIterator[StreamEvent]:
        self.calls.append(messages)
        yield StreamEvent("thinking")
        if self.fail_next:
            self.fail_next -= 1
            yield StreamEvent("delta", "半截")
            raise ProviderError("模擬的 API 錯誤")
        last = messages[-1]
        if last.role == "user" and last.text.startswith("請合併"):
            reply = "（合併後的摘要）"
        elif last.role == "user" and last.text.startswith("請摘要"):
            reply = f"（摘要：共 {sum(1 for ln in last.text.splitlines() if '：' in ln and ln.startswith('['))} 則）"
        else:
            reply = f"收到：{last.text[-20:]}"
        for ch in reply:
            await asyncio.sleep(self.delay)
            yield StreamEvent("delta", ch)
        inp = sum(estimate_message(m.text, len(m.images)) for m in messages)
        yield StreamEvent("done", reply, Usage(input_tokens=inp, cached_tokens=inp // 2,
                                               output_tokens=len(reply) + 10, reasoning_tokens=10))
