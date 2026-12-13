"""本地 token 估算。只用在 API 還沒回傳 usage 的部分；有 usage 之後一律以 usage 校正。"""
from __future__ import annotations

import re

IMAGE_TOKENS_ESTIMATE = 1100  # 一張圖的粗估值（high detail 約 1k 上下），之後由 usage 吸收誤差

_enc = None
_tried = False


def _encoder():
    global _enc, _tried
    if not _tried:
        _tried = True
        try:
            import tiktoken  # type: ignore
            _enc = tiktoken.get_encoding("o200k_base")
        except Exception:
            _enc = None
    return _enc


_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯]")


def estimate_text(text: str) -> int:
    enc = _encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    cjk = len(_CJK.findall(text))
    other = len(text) - cjk
    return int(cjk * 1.0 + other / 4) + 1


def estimate_message(content: str, n_images: int = 0) -> int:
    # 每則訊息另有少量格式開銷
    return estimate_text(content) + n_images * IMAGE_TOKENS_ESTIMATE + 4
