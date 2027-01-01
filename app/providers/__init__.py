from __future__ import annotations

from ..config import ModelConfig, ModelSpec
from .base import ChatMessage, ContextLengthError, ImagePart, Provider, ProviderError, StreamEvent, Usage  # noqa: F401


EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def fit_effort(effort: str, supported: list[str]) -> str:
    """模型沒有這個推理強度時，改用最接近的（一樣近就選較高的）。不知道支援哪些就照送。"""
    if not supported or effort in supported or effort not in EFFORTS:
        return effort
    want = EFFORTS.index(effort)
    known = [e for e in supported if e in EFFORTS]
    return min(known, key=lambda e: (abs(EFFORTS.index(e) - want), -EFFORTS.index(e)), default=effort)


def make_provider(m: ModelConfig, spec: ModelSpec | None = None) -> Provider:
    spec = spec or ModelSpec()

    def fit(effort: str) -> str:
        return fit_effort(effort, spec.reasoning_efforts)
    if m.provider == "openai_responses":
        from .openai_responses import OpenAIResponsesProvider
        return OpenAIResponsesProvider(m.name, m.resolved_api_key, m.base_url, m.reasoning_effort,
                                       m.reasoning_summary, m.max_output_tokens, m.extra_body,
                                       m.timeout_seconds, m.cache_breakpoint, fit_effort=fit)
    if m.provider == "openai_chat":
        from .openai_chat import OpenAIChatProvider
        return OpenAIChatProvider(m.name, m.resolved_api_key, m.base_url, m.max_output_tokens,
                                  m.extra_body, m.timeout_seconds,
                                  # 不知道模型支不支援推理強度時不送，避免本機模型報錯
                                  reasoning_effort=m.reasoning_effort if spec.reasoning_efforts else "",
                                  show_reasoning=bool(m.reasoning_summary), vision=spec.vision,
                                  max_tokens_field=m.max_tokens_field, missing_key=m.missing_key,
                                  fit_effort=fit)
    if m.provider == "fake":
        from .fake import FakeProvider
        return FakeProvider(delay=0.02)
    raise ValueError(f"未知的 provider: {m.provider}")
