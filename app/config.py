"""讀取 config.toml。所有設定集中在這裡。"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent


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


@dataclass
class ContextConfig:
    upper_tokens: int = 240_000
    lower_tokens: int = 120_000
    summary_chunk_tokens: int = 60_000
    summary_budget_tokens: int = 30_000
    summary_reasoning_effort: str = "medium"
    timestamp_format: str = "[%Y-%m-%d %H:%M]"
    timezone: str = "Asia/Taipei"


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
class Pricing:
    input: float = 2.0
    cached_read: float = 0.2
    cache_write: float = 5.0
    output: float = 10.0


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
    pricing: Pricing = field(default_factory=Pricing)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "chat.sqlite3"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def api_key(self) -> str:
        return self.model.api_key or os.environ.get("OPENAI_API_KEY", "")


def _resolve(base: Path, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else base / path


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
    cfg.model = ModelConfig(**{k: v for k, v in m.items() if k in ModelConfig.__dataclass_fields__})
    cfg.context = ContextConfig(**{k: v for k, v in raw.get("context", {}).items()
                                   if k in ContextConfig.__dataclass_fields__})
    cfg.retrieval = RetrievalConfig(**{k: v for k, v in raw.get("retrieval", {}).items()
                                       if k in RetrievalConfig.__dataclass_fields__})
    cfg.pricing = Pricing(**{k: v for k, v in raw.get("pricing", {}).items()
                             if k in Pricing.__dataclass_fields__})
    if cfg.context.lower_tokens >= cfg.context.upper_tokens:
        raise ValueError("context.lower_tokens 必須小於 upper_tokens")
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    return cfg
