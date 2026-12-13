"""模型呼叫抽象層（可攜性需求）。上層只認得 ChatMessage 和 StreamEvent。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol


@dataclass
class ImagePart:
    mime: str
    b64: str


@dataclass
class ChatMessage:
    role: str            # system / developer / user / assistant
    text: str
    images: list[ImagePart] = field(default_factory=list)
    cache_breakpoint: bool = False   # explicit 快取斷點放在這則訊息的結尾


@dataclass
class Usage:
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    raw: dict = field(default_factory=dict)


@dataclass
class StreamEvent:
    type: str            # thinking / reasoning_delta / delta / done / error
    text: str = ""
    usage: Usage | None = None


class Provider(Protocol):
    model_name: str

    def stream(self, messages: list[ChatMessage], reasoning_effort: str | None = None
               ) -> AsyncIterator[StreamEvent]:
        ...


class ProviderError(Exception):
    pass
