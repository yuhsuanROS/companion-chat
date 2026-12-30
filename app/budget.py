"""Token Budget Manager：依模型規格與設定，算出每輪輸入可以用多少 token。

四條線（由低到高）：
  target  截斷後要降到的長度（lower_tokens）
  soft    超過就啟動摘要與截斷（upper_tokens）
  hard    無論如何都不送出超過這個長度的請求
  模型真正的輸入上限
soft 和 hard 之間是緩衝：摘要服務暫時失敗時，聊天可以繼續，不會馬上被擋住。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .config import Config, ModelConfig, ModelSpec
from .providers.base import Usage


class BudgetError(Exception):
    """無法在不刪減人設、核心記憶或本輪訊息的前提下放進預算。"""


@dataclass(frozen=True)
class Limits:
    target: int
    soft: int
    hard: int
    summary: int          # 摘要區 [3]
    retrieval: int        # 檢索片段 [5]
    output_reserve: int   # 預留給輸出與推理
    capacity: int | None  # 模型輸入上限扣掉安全邊界；None = 規格未知


def input_capacity(model: ModelConfig, spec: ModelSpec, margin: float) -> int | None:
    """模型實際放得下的輸入：min(最大輸入, 視窗 − 輸出與推理預留)，再扣估算誤差的安全邊界。"""
    reserve = model.max_output_tokens or spec.max_output_tokens or 0
    caps = []
    if spec.context_window:
        caps.append(spec.context_window - reserve)
    if spec.max_input_tokens:
        caps.append(spec.max_input_tokens)
    if not caps:
        return None
    cap = int(min(caps) * (1 - margin))
    if cap <= 0:
        raise ValueError(f"模型 {model.name} 的 context window 是 {spec.context_window}，"
                         f"扣掉預留的輸出 {reserve} 後沒有空間放輸入；請調低 max_output_tokens")
    return cap


def compute_limits(cfg: Config) -> Limits:
    c, model = cfg.context, cfg.model
    spec = cfg.spec(model.name)
    capacity = input_capacity(model, spec, c.safety_margin)
    ceilings = [capacity] if capacity is not None else []
    if spec.surcharge_threshold and c.avoid_surcharge:
        ceilings.append(int(spec.surcharge_threshold * (1 - c.safety_margin)))
    hard = min(ceilings) if ceilings else c.upper_tokens   # 規格未知時，設定的上限就是硬上限
    soft = min(c.upper_tokens, hard)
    # 模型比設定的門檻小：照原本的比例縮放
    target = c.lower_tokens if soft == c.upper_tokens else int(soft * c.lower_tokens / c.upper_tokens)
    retrieval = min(cfg.retrieval.max_tokens, max(target // 2, 1)) if cfg.retrieval.enabled else 0
    return Limits(target=target, soft=soft, hard=hard,
                  summary=min(c.summary_budget_tokens, max(target // 3, 1)),
                  retrieval=retrieval,
                  output_reserve=model.max_output_tokens or spec.max_output_tokens or 0,
                  capacity=capacity)


# 介面上的檔位。數字是整包輸入的上限／截斷後的長度
PRESETS = [
    {"key": "lean", "label": "精簡", "upper_tokens": 64_000, "lower_tokens": 32_000},
    {"key": "balanced", "label": "平衡", "upper_tokens": 120_000, "lower_tokens": 60_000},
    {"key": "standard", "label": "標準", "upper_tokens": 240_000, "lower_tokens": 120_000},
]
MIN_LOWER = 8_000


def ceiling(cfg: Config) -> int | None:
    """upper_tokens 最多能設多少：模型放得下、且不觸發加價的長度。規格未知時回傳 None。"""
    lim = compute_limits(replace(cfg, context=replace(cfg.context, upper_tokens=10**9, lower_tokens=1)))
    return lim.hard if lim.capacity is not None else None


def check_thresholds(cfg: Config, upper: int, lower: int) -> None:
    if lower < MIN_LOWER:
        raise ValueError(f"截斷後的長度至少要 {MIN_LOWER:,}")
    if upper <= lower:
        raise ValueError("上限必須大於截斷後的長度")
    top = ceiling(cfg)
    if top is not None and upper > top:
        raise ValueError(f"上限最多 {top:,}（模型 {cfg.model.name} 的視窗與加價門檻）")


def cost_usd(spec: ModelSpec, u: Usage, ttl_12h: bool = False) -> float:
    write = min(u.cache_write_tokens, max(u.input_tokens - u.cached_tokens, 0))
    plain = max(u.input_tokens - u.cached_tokens - write, 0)
    write_price = spec.cache_write_12h if ttl_12h and spec.cache_write_12h else spec.cache_write
    cost_in = plain * spec.input + u.cached_tokens * spec.cached_read + write * write_price
    cost_out = u.output_tokens * spec.output
    if spec.surcharge_threshold and u.input_tokens > spec.surcharge_threshold:
        cost_in *= spec.surcharge_input
        cost_out *= spec.surcharge_output
    return (cost_in + cost_out) / 1_000_000
