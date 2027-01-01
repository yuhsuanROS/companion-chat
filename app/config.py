"""讀取 config.toml。所有設定集中在這裡。"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_FILE = Path(__file__).resolve().parent / "models.toml"


@dataclass
class ModelConfig:
    provider: str = "openai_responses"
    name: str = "gpt-6-sol"
    reasoning_effort: str = "high"
    reasoning_summary: str = ""
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    max_output_tokens: int = 32000
    timeout_seconds: float = 600
    persona_role: str = "system"
    # explicit 快取斷點的內容（加在 [2] 結尾與 [4] 結尾）；空 dict = 不放斷點（implicit 模式）
    cache_breakpoint: dict[str, Any] = field(default_factory=lambda: {"mode": "explicit", "ttl": "12h"})
    extra_body: dict[str, Any] = field(default_factory=dict)
    api_key_env: str | None = None     # 放金鑰的環境變數；None = OPENAI_API_KEY，空字串 = 不讀環境變數
    max_tokens_field: str = "max_tokens"   # openai_chat 的輸出上限欄位；有些服務改名為 max_completion_tokens

    @property
    def resolved_api_key(self) -> str:
        env = "OPENAI_API_KEY" if self.api_key_env is None else self.api_key_env
        return self.api_key or (os.environ.get(env, "") if env else "")

    @property
    def missing_key(self) -> str:
        """需要金鑰卻沒設定時，回傳該設的環境變數名稱；否則空字串。本機模型可以不用金鑰。"""
        if self.provider == "fake" or self.resolved_api_key:
            return ""
        return self.api_key_env or ("OPENAI_API_KEY" if self.provider == "openai_responses" else "")

    @property
    def ttl_12h(self) -> bool:
        opts = self.extra_body.get("prompt_cache_options") or {}
        return "12h" in (opts.get("ttl"), self.cache_breakpoint.get("ttl"))


@dataclass
class ModelSpec:
    """模型的限制、能力與單價。None 或空的 = 不知道（不猜）。"""
    label: str = ""
    reasoning_efforts: list[str] = field(default_factory=list)   # 可選的推理強度，由低到高
    vision: bool = True                                          # False = 看不懂圖片，附圖改成文字註記
    context_window: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    surcharge_threshold: int | None = None
    surcharge_input: float = 1.0
    surcharge_output: float = 1.0
    input: float = 0.0
    cached_read: float = 0.0
    cache_write: float = 0.0
    cache_write_12h: float = 0.0
    output: float = 0.0


@dataclass
class ContextConfig:
    upper_tokens: int = 240_000
    lower_tokens: int = 120_000
    summary_chunk_tokens: int = 60_000
    summary_budget_tokens: int = 30_000
    summary_reasoning_effort: str = "medium"
    timestamp_format: str = "[%Y-%m-%d %H:%M]"
    timezone: str = "Asia/Taipei"
    safety_margin: float = 0.05        # 本地估算可能有誤差，離模型上限留的比例
    avoid_surcharge: bool = True       # 硬上限也壓在模型的長上下文加價門檻以下


@dataclass
class RetrievalConfig:
    enabled: bool = True
    embedder: str = "qwen3"            # qwen3 / hash（測試用）
    model: str = "Qwen/Qwen3-Embedding-0.6B"
    device: str = ""                   # 空字串=自動；也可填 cpu / cuda
    query_instruction: str = ("Given the latest messages in a conversation, retrieve memories and past "
                              "conversation excerpts that are relevant to them")
    memory_top_k: int = 10             # 記憶條目＋文件，每輪最多幾段（規格 8～12）
    history_top_k: int = 3             # 舊對話每輪最多幾段
    history_neighbors: int = 1         # 撈到舊對話時，前後各帶幾輪
    min_similarity: float = 0.35       # 相似度太低就不放
    max_chunk_tokens: int = 1000       # 單段超過就依段落切
    max_tokens: int = 7000             # [5] 的總長度上限


@dataclass
class Config:
    data_dir: Path
    persona_file: Path
    core_memory_files: list[Path]
    retrieval_memories_file: Path
    documents_dir: Path
    character_name: str = "AI"
    host: str = "127.0.0.1"
    port: int = 8765
    model: ModelConfig = field(default_factory=ModelConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    summary_model: ModelConfig | None = None   # None = 摘要和聊天用同一個模型
    models: dict[str, ModelSpec] = field(default_factory=dict)
    options: dict[str, ModelConfig] = field(default_factory=dict)   # 介面上可以選的模型；不含 [model] 本身

    def spec(self, name: str) -> ModelSpec:
        return self.models.get(name) or ModelSpec()

    @property
    def db_path(self) -> Path:
        return self.data_dir / "chat.sqlite3"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"


def _resolve(base: Path, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else base / path


def _pick(cls, raw: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}


def _load_specs(raw: dict[str, Any], chat_model: str) -> dict[str, ModelSpec]:
    merged: dict[str, dict] = tomllib.loads(MODELS_FILE.read_text(encoding="utf-8")).get("models", {})
    for name, spec in raw.get("models", {}).items():
        merged[name] = {**merged.get(name, {}), **spec}
    pricing = raw.get("pricing")
    if pricing:   # 舊設定相容：[pricing] 是聊天模型的單價，當時的 cache_write 就是實際使用的寫入價
        old = dict(pricing)
        if "cache_write" in old:
            old["cache_write_12h"] = old["cache_write"]
        merged[chat_model] = {**merged.get(chat_model, {}), **old}
    return {name: ModelSpec(**_pick(ModelSpec, spec)) for name, spec in merged.items()}


def _load_summary_model(chat: dict[str, Any], own: dict[str, Any]) -> ModelConfig:
    """只寫要改的欄位，其餘沿用 [model]。換到別的服務時，不沿用金鑰和該服務專屬的欄位。"""
    base = dict(chat)
    if any(k in own and own[k] != chat.get(k, getattr(ModelConfig, k)) for k in ("provider", "base_url")):
        for k in ("api_key", "extra_body"):
            base.pop(k, None)
        base.update(cache_breakpoint={}, api_key_env="", max_tokens_field=ModelConfig.max_tokens_field)
    return ModelConfig(**_pick(ModelConfig, {**base, **own}))


def _service(raw: dict[str, Any]) -> tuple[str, str]:
    return raw.get("provider", ModelConfig.provider), raw.get("base_url", ModelConfig.base_url).rstrip("/")


def _load_options(chat: dict[str, Any], own: dict[str, Any]) -> dict[str, ModelConfig]:
    """介面上可以選的模型：models.toml 內建的，加上 config.toml 的 [options.*]（同名就覆蓋欄位）。

    和 [model] 同一個服務時沿用它的金鑰與快取設定；不同服務只沿用和服務無關的欄位，金鑰不會送錯地方。
    """
    builtin = tomllib.loads(MODELS_FILE.read_text(encoding="utf-8")).get("options", {})
    out: dict[str, ModelConfig] = {}
    for key in [*builtin, *(k for k in own if k not in builtin)]:
        base, mine = builtin.get(key, {}), own.get(key, {})
        if mine.get("enabled") is False:
            continue
        raw = {**base, **mine}
        if not raw.get("name"):
            raise ValueError(f"[options.{key}] 缺少 name（模型名稱）")
        if _service(raw) == _service(chat):
            raw = {**base, **chat, "name": raw["name"], **mine}
        else:
            shared = {k: chat[k] for k in ("reasoning_effort", "max_output_tokens", "timeout_seconds",
                                           "persona_role") if k in chat}
            raw = {"cache_breakpoint": {}, "api_key_env": "", **shared, **raw}
        if (_service(raw), raw["name"]) != (_service(chat), chat.get("name", ModelConfig.name)):
            out[key] = ModelConfig(**_pick(ModelConfig, raw))
    return out


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path or os.environ.get("CHAT_CONFIG", BASE_DIR / "config.toml"))
    raw: dict[str, Any] = {}
    if path.exists():
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    paths = raw.get("paths", {})
    data_dir = Path(paths.get("data_dir", BASE_DIR / "data"))
    core = paths.get("core_memory_files")
    if core is None:  # 舊設定相容：只有 memories_file 時當作核心記憶
        core = [paths.get("memories_file", "core_memories.txt")]
    cfg = Config(
        data_dir=data_dir,
        persona_file=_resolve(data_dir, paths.get("persona_file", "persona.md")),
        core_memory_files=[_resolve(data_dir, c) for c in core],
        retrieval_memories_file=_resolve(data_dir, paths.get("retrieval_memories_file", "retrieval_memories.txt")),
        documents_dir=_resolve(data_dir, paths.get("documents_dir", "documents")),
    )
    cfg.character_name = str(raw.get("character", {}).get("name", cfg.character_name))
    server = raw.get("server", {})
    cfg.host = server.get("host", cfg.host)
    cfg.port = int(server.get("port", cfg.port))
    m = dict(raw.get("model", {}))
    cfg.model = ModelConfig(**_pick(ModelConfig, m))
    if raw.get("summary_model"):
        cfg.summary_model = _load_summary_model(m, raw["summary_model"])
    cfg.context = ContextConfig(**_pick(ContextConfig, raw.get("context", {})))
    cfg.retrieval = RetrievalConfig(**_pick(RetrievalConfig, raw.get("retrieval", {})))
    cfg.models = _load_specs(raw, cfg.model.name)
    cfg.options = _load_options(m, raw.get("options", {}))
    if not 0 <= cfg.context.safety_margin < 0.5:
        raise ValueError("context.safety_margin 必須在 0 到 0.5 之間")
    if cfg.context.lower_tokens >= cfg.context.upper_tokens:
        raise ValueError("context.lower_tokens 必須小於 upper_tokens")
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    return cfg
