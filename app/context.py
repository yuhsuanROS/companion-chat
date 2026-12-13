"""上下文組裝（F4）、時間戳（F3）、長度估算與截斷規劃（F5）。

固定順序：
  [1] 角色設定  [2] 核心記憶  [3] 摘要  [4] 歷史原文（使用者訊息帶時間戳）  [5] 檢索（v1，未實作）  [6] 本輪使用者訊息
每輪會變的東西都在最後，前面維持相同前綴以命中快取。
"""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import Config
from .db import DB
from .providers import ChatMessage, ImagePart
from .tokens import estimate_message, estimate_text

MEMORY_HEADER = "## 核心記憶\n以下是關於使用者、以及你們之間一定要記得的事情：\n\n"
SUMMARY_HEADER = ("## 較早對話的摘要\n以下是這段對話中較早部分的摘要，"
                  "原文已不在上下文中。依時間先後排列：\n\n")


class _FileCache:
    def __init__(self):
        self._cache: dict[Path, tuple[float, str]] = {}

    def read(self, path: Path, loader) -> str:
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            return ""
        hit = self._cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        text = loader(path)
        self._cache[path] = (mtime, text)
        return text


def _load_persona(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").strip()


def _load_memories(path: Path) -> str:
    raw = path.read_text(encoding="utf-8-sig").strip()
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("memories") or data.get("saved_memories") or list(data.values())
        lines = []
        for i, item in enumerate(data, 1):
            if isinstance(item, dict):
                item = item.get("content") or item.get("text") or item.get("memory") or json.dumps(item, ensure_ascii=False)
            lines.append(f"{i}. {str(item).strip()}")
        return "\n".join(lines)
    return raw


@dataclass
class FixedBlocks:
    messages: list[ChatMessage]
    key: str          # 指紋：內容變了就要重新校正
    estimate: int     # 本地估算的 token 數


class ContextBuilder:
    def __init__(self, cfg: Config, db: DB):
        self.cfg = cfg
        self.db = db
        self.tz = ZoneInfo(cfg.context.timezone)
        self._files = _FileCache()

    # ---- 時間 ----
    def local_time(self, iso_utc: str) -> datetime:
        return datetime.fromisoformat(iso_utc).astimezone(self.tz)

    def stamp(self, iso_utc: str) -> str:
        return self.local_time(iso_utc).strftime(self.cfg.context.timestamp_format)

    # ---- [1][2][3] ----
    def persona(self) -> str:
        return self._files.read(self.cfg.persona_file, _load_persona)

    def memories(self) -> str:
        """[2] 核心記憶：依序合併 core_memory_files（例如角色設定補充、挑出的核心條目）。"""
        files = [p for p in self.cfg.core_memory_files if p.exists()]
        parts = []
        for p in files:
            text = self._files.read(p, _load_memories)
            if not text:
                continue
            parts.append(f"### {p.stem}\n{text}" if len(files) > 1 else text)
        return "\n\n".join(parts)

    def summary_text(self, thread_id: int) -> str:
        parts = []
        for s in self.db.summaries(thread_id):
            a = self.local_time(s["from_time"]).strftime("%Y-%m-%d")
            b = self.local_time(s["to_time"]).strftime("%Y-%m-%d")
            span = a if a == b else f"{a} ～ {b}"
            parts.append(f"### {span}\n{s['content'].strip()}")
        return "\n\n".join(parts)

    def fixed_blocks(self, thread_id: int) -> FixedBlocks:
        msgs: list[ChatMessage] = []
        persona = self.persona()
        if persona:
            msgs.append(ChatMessage(self.cfg.model.persona_role, persona))
        mem = self.memories()
        if mem:
            msgs.append(ChatMessage("developer", MEMORY_HEADER + mem))
        if msgs:
            # 斷點 A：[1][2] 結尾。所有對話串共用、截斷後也還在，換串或截斷時仍可命中
            msgs[-1].cache_breakpoint = True
        summ = self.summary_text(thread_id)
        if summ:
            msgs.append(ChatMessage("developer", SUMMARY_HEADER + summ))
        h = hashlib.sha256()
        for m in msgs:
            h.update(m.role.encode() + b"\0" + m.text.encode("utf-8") + b"\0")
        est = sum(estimate_message(m.text) for m in msgs)
        return FixedBlocks(msgs, h.hexdigest()[:16], est)

    # ---- [4][6] ----
    def model_text(self, msg: dict) -> str:
        """送給模型的文字：只有使用者訊息加時間戳，角色的訊息不加。"""
        if msg["role"] == "user":
            return f"{self.stamp(msg['created_at'])} {msg['content']}"
        return msg["content"]

    def message_tokens(self, msg: dict) -> int:
        if msg.get("tokens"):
            return int(msg["tokens"])
        return estimate_message(self.model_text(msg), len(msg.get("images") or []))

    def load_image(self, name: str) -> ImagePart | None:
        path = self.cfg.images_dir / name
        if not path.exists():
            return None
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        return ImagePart(mime, base64.b64encode(path.read_bytes()).decode("ascii"))

    def to_chat(self, msg: dict) -> ChatMessage:
        images = []
        if msg["role"] == "user":
            for name in msg.get("images") or []:
                img = self.load_image(name)
                if img:
                    images.append(img)
        return ChatMessage(msg["role"], self.model_text(msg), images)

    # ---- 長度 ----
    def overhead(self, thread: dict, fixed: FixedBlocks) -> int:
        """[1][2][3] 的 token 數：優先用上一次 usage 校正出的值。"""
        if thread.get("overhead_tokens") is None:
            return fixed.estimate
        if thread.get("overhead_key") == fixed.key:
            return int(thread["overhead_tokens"])
        # 內容改了（例如摘要新增、人設修改）：用估算差值平移
        return int(thread["overhead_tokens"]) + fixed.estimate - int(thread.get("overhead_est") or 0)

    def plan_cut(self, overhead: int, history: list[dict], extra: int = 0) -> int | None:
        """整包超過上限時，回傳要截斷到哪一則（含）的 message id；不需截斷回傳 None。

        history 的最後一則是本輪使用者訊息，一定保留。截斷點選在「下一則是使用者訊息」的位置，
        讓保留下來的歷史從使用者開頭。
        """
        c = self.cfg.context
        sizes = [self.message_tokens(m) for m in history]
        total = overhead + extra + sum(sizes)   # extra：預留給 [5] 檢索片段
        if total <= c.upper_tokens:
            return None
        reserve = min(8000, c.lower_tokens // 20)  # 預留給新摘要的空間
        target = c.lower_tokens - reserve
        remaining = total
        cut_idx = None
        for i in range(len(history) - 1):
            remaining -= sizes[i]
            nxt = history[i + 1]
            if nxt["role"] == "user":
                cut_idx = i
                if remaining <= target:
                    break
        if cut_idx is None:
            return None
        return history[cut_idx]["id"]


def transcript(builder: ContextBuilder, msgs: list[dict]) -> str:
    """摘要用的逐字稿：兩邊都標時間，方便摘要保留日期。"""
    lines = []
    for m in msgs:
        who = "使用者" if m["role"] == "user" else builder.cfg.character_name
        t = builder.local_time(m["created_at"]).strftime("%Y-%m-%d %H:%M")
        extra = f"（附圖 {len(m['images'])} 張）" if m.get("images") else ""
        lines.append(f"[{t}] {who}：{m['content']}{extra}")
    return "\n\n".join(lines)


def split_chunks(builder: ContextBuilder, msgs: list[dict], max_tokens: int) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    size = 0
    for m in msgs:
        t = estimate_text(m["content"]) + 20
        if cur and size + t > max_tokens:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(m)
        size += t
    if cur:
        chunks.append(cur)
    return chunks
