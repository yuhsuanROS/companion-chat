from __future__ import annotations

from ..config import Config
from .base import ChatMessage, ImagePart, Provider, ProviderError, StreamEvent, Usage  # noqa: F401


def make_provider(cfg: Config) -> Provider:
    m = cfg.model
    if m.provider == "openai_responses":
        from .openai_responses import OpenAIResponsesProvider
        return OpenAIResponsesProvider(m.name, cfg.api_key, m.base_url, m.reasoning_effort,
                                       m.reasoning_summary, m.max_output_tokens, m.extra_body,
                                       m.timeout_seconds, m.cache_breakpoint)
    if m.provider == "openai_chat":
        from .openai_chat import OpenAIChatProvider
        return OpenAIChatProvider(m.name, cfg.api_key, m.base_url, m.max_output_tokens,
                                  m.extra_body, m.timeout_seconds)
    if m.provider == "fake":
        from .fake import FakeProvider
        return FakeProvider(delay=0.02)
    raise ValueError(f"未知的 provider: {m.provider}")
