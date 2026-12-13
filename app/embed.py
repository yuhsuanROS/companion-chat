"""Embedding 抽象層。正式用本地 Qwen3-Embedding-0.6B；測試用不需模型的雜湊版本。"""
from __future__ import annotations

import hashlib
import threading
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class Qwen3Embedder:
    """sentence-transformers 載入 Qwen3-Embedding。查詢要加 query 提示，文件不用（官方用法）。

    第一次使用時才載入模型（約 1.2GB，會從 Hugging Face 下載到快取資料夾），CPU 就能跑。
    """

    def __init__(self, model: str = "Qwen/Qwen3-Embedding-0.6B", device: str | None = None,
                 batch_size: int = 16, query_instruction: str = ""):
        self.name = model
        self.device = device
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._model = None
        self._lock = threading.Lock()
        self.dim = 0

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer  # 延遲匯入：沒用到檢索就不需要裝 torch
                import torch
                # 明確用 float32：模型預設的 bfloat16 在很多 CPU 上非常慢
                self._model = SentenceTransformer(self.name, device=self.device,
                                                  model_kwargs={"torch_dtype": torch.float32})
                self.dim = self._model.get_sentence_embedding_dimension()
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 1), dtype=np.float32)
        m = self._load()
        v = m.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=len(texts) > 64)
        return v.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        m = self._load()
        if self.query_instruction:
            v = m.encode([text], prompt=f"Instruct: {self.query_instruction}\nQuery:",
                         normalize_embeddings=True, convert_to_numpy=True)
        else:
            v = m.encode([text], prompt_name="query", normalize_embeddings=True, convert_to_numpy=True)
        return v[0].astype(np.float32)


class HashEmbedder:
    """測試用：字元二元組雜湊成向量。內容相近的文字相似度較高，但沒有語意。"""

    name = "hash"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = "".join(text.split())
        for i in range(len(t) - 1):
            h = int.from_bytes(hashlib.md5(t[i:i + 2].encode()).digest()[:4], "little")
            v[h % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._one(text)
