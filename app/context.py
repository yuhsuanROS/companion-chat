"""上下文組裝（F4）、時間戳（F3）、長度估算與截斷規劃（F5）。

固定順序：
  [1] 角色設定  [2] 核心記憶  [3] 摘要  [4] 歷史原文（使用者訊息帶時間戳）  [5] 檢索  [6] 本輪使用者訊息
每輪會變的東西都在最後，前面維持相同前綴以命中快取。
"""
from __future__ import annotations

import base64
import json
import mimetypes
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import Config
from .db import DB
from .providers import ChatMessage, ImagePart
from .tokens import estimate_message, estimate_text

MEMORY_HEADER = "## 核心記憶\n以下是關於使用者、以及你們之間一定要記得的事情：\n\n"
SUMMARY_HEADER = ("## 較早對話的摘要\n以下是這段對話中較早部分的摘要，"
                  "原文已不在上下文中。依時間先後排列，前後不一致時以較新的為準：\n\n")

# 摘要裡的來源標記，例如 [#12] 或 [#12, #15]。資料庫保留以便查證，送給模型時拿掉，免得角色學著寫
REFS = re.compile(r"\s*[\[［(（]\s*#\d+(?:\s*[,，、\-–～~]?\s*#?\d+)*\s*[\]］)）]")


def strip_refs(text: str) -> str:
    return REFS.sub("", text)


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
    estimate: int     # 本地估算的 token 數
    sizes: dict[str, int] = field(default_factory=dict)        # 各區塊的估算
    summary_ids: list[int] = field(default_factory=list)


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

    def render_summary(self, s: dict) -> str:
        a = self.local_time(s["from_time"]).strftime("%Y-%m-%d")
        b = self.local_time(s["to_time"]).strftime("%Y-%m-%d")
        return f"### {a if a == b else f'{a} ～ {b}'}\n{strip_refs(s['content']).strip()}"

    def summary_block(self, thread_id: int, max_tokens: int | None = None) -> tuple[str, list[int]]:
        """[3] 的文字與用到的摘要。壓縮一直失敗、長度超過 max_tokens 時，先不放最舊的幾段（資料仍保留）。"""
        parts, ids, used = [], [], 0
        for s in reversed(self.db.summaries(thread_id)):
            text = self.render_summary(s)
            used += estimate_text(text)
            if max_tokens is not None and parts and used > max_tokens:
                break
            parts.append(text)
            ids.append(s["id"])
        return "\n\n".join(reversed(parts)), ids[::-1]

    def fixed_blocks(self, thread_id: int, summary_max: int | None = None) -> FixedBlocks:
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
        summ, summary_ids = self.summary_block(thread_id, summary_max)
        if summ:
            msgs.append(ChatMessage("developer", SUMMARY_HEADER + summ))
        sizes = {"persona": estimate_message(persona) if persona else 0,
                 "core_memory": estimate_message(MEMORY_HEADER + mem) if mem else 0,
                 "summary": estimate_message(SUMMARY_HEADER + summ) if summ else 0}
        return FixedBlocks(msgs, sum(sizes.values()), sizes, summary_ids)

    # ---- [4][6] ----
    def model_text(self, msg: dict) -> str:
        """送給模型的文字：只有使用者訊息加時間戳，角色的訊息不加。"""
        if msg["role"] == "user":
            return f"{self.stamp(msg['created_at'])} {msg['content']}"
        return msg["content"]

    def estimate_message(self, msg: dict) -> int:
        return estimate_message(self.model_text(msg), len(msg.get("images") or []))

    def message_tokens(self, msg: dict, scale: float = 1.0) -> int:
        """API 回報過的長度直接用；本地估算的乘上校正倍率。"""
        if msg.get("tokens") and msg.get("tokens_src") == "usage":
            return int(msg["tokens"])
        return round((msg.get("tokens") or self.estimate_message(msg)) * scale)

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
    @staticmethod
    def scale(thread: dict) -> float:
        """本地估算要乘的倍率，由上一次 usage 校正。截斷、改人設或換模型後仍然適用。"""
        return float(thread.get("token_scale") or 1.0)

    def calibrate(self, actual_input: int, history: list[dict], other_estimate: int) -> float:
        """actual_input：API 回報的整包輸入；other_estimate：歷史以外的本地估算（未校正）。"""
        known = sum(self.message_tokens(m) for m in history if m.get("tokens_src") == "usage")
        guessed = other_estimate + sum(self.message_tokens(m) for m in history if m.get("tokens_src") != "usage")
        return min(3.0, max(0.5, (actual_input - known) / max(guessed, 1)))

    def plan_cut(self, overhead: int, history: list[dict], sizes: list[int], limit: int, target: int,
                 extra: int = 0) -> int | None:
        """整包超過 limit 時，回傳要截斷到哪一則（含）的 message id；不需截斷回傳 None。

        history 的最後一則是本輪使用者訊息，一定保留。截斷點選在「下一則是使用者訊息」的位置，
        讓保留下來的歷史從使用者開頭。
        """
        fixed = overhead + extra                # extra：預留給 [5] 檢索片段
        remaining = fixed + sum(sizes)
        if remaining <= limit:
            return None
        # 預留給新摘要的空間。固定區塊很大時，至少留一半的剩餘空間給原文，免得每輪都在截斷
        target = max(target - min(8000, target // 20), fixed + max(limit - fixed, 0) // 2)
        cut_idx = None
        for i in range(len(history) - 1):
            remaining -= sizes[i]
            if history[i + 1]["role"] == "user":
                cut_idx = i
                if remaining <= target:
                    break
        return None if cut_idx is None else history[cut_idx]["id"]


def transcript(builder: ContextBuilder, msgs: list[dict]) -> str:
    """摘要用的逐字稿：兩邊都標時間，方便摘要保留日期；行首的 #編號 讓摘要可以標出處。"""
    lines = []
    for m in msgs:
        who = "使用者" if m["role"] == "user" else builder.cfg.character_name
        t = builder.local_time(m["created_at"]).strftime("%Y-%m-%d %H:%M")
        extra = f"（附圖 {len(m['images'])} 張）" if m.get("images") else ""
        lines.append(f"#{m['id']} [{t}] {who}：{m['content']}{extra}")
    return "\n\n".join(lines)


def split_chunks(builder: ContextBuilder, msgs: list[dict], max_tokens: int) -> list[list[dict]]:
    """切成每塊不超過 max_tokens，切點落在使用者訊息之前。單一輪就超過時自成一塊。"""
    turns: list[list[dict]] = []
    for m in msgs:
        if not turns or m["role"] == "user":
            turns.append([])
        turns[-1].append(m)
    chunks: list[list[dict]] = []
    size = 0
    for turn in turns:
        t = sum(estimate_text(m["content"]) + 30 for m in turn)
        if chunks and size + t <= max_tokens:
            chunks[-1].extend(turn)
            size += t
        else:
            chunks.append(list(turn))
            size = t
    return chunks
