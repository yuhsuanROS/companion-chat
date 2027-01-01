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
    """選用方法：async count_tokens(messages) -> int，回傳準確的輸入 token 數。沒有就用本地估算。"""
    model_name: str

    def stream(self, messages: list[ChatMessage], reasoning_effort: str | None = None
               ) -> AsyncIterator[StreamEvent]:
        ...


class ProviderError(Exception):
    """usage：請求雖然失敗，但 API 有回報用量（可能已計費）時帶上。"""

    def __init__(self, message: str, usage: Usage | None = None):
        super().__init__(message)
        self.usage = usage


class ContextLengthError(ProviderError):
    """輸入超過模型的 context window。上層可以縮短後重試。"""


_LENGTH_HINTS = ("context_length_exceeded", "maximum context length", "exceeds the context window",
                 "exceed_context_size", "exceeds the available context size", "context length exceeded",
                 "exceeded model token limit")


def api_error(message: str, usage: Usage | None = None) -> ProviderError:
    """依錯誤內容選類別；各家 API 的說法不同，這裡集中判斷。"""
    low = message.lower()
    cls = ContextLengthError if any(h in low for h in _LENGTH_HINTS) else ProviderError
    return cls(message, usage)
