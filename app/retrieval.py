"""F14 檢索：非核心記憶、documents 資料夾的文件、各對話串已截掉的舊訊息，
各算一個 embedding 存進 SQLite；每輪用本輪訊息（加角色上一則）查出最相關的幾段，放在 [5]。
規模很小（幾千段），逐一算相似度即可，不另外架向量資料庫。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .db import DB, now_utc
from .embed import Embedder
from .tokens import estimate_text

log = logging.getLogger("retrieval")

RETRIEVAL_HEADER = ("## 檢索到的相關片段\n以下是系統依這一輪的訊息，自動從記憶和過去的對話裡找出來的片段，"
                    "可能不完整，只是幫助你回想，不需要逐條回應。")


def split_long(text: str, max_tokens: int) -> list[str]:
    """單段超過上限時依段落切；單一段落還是太長就硬切。"""
    if estimate_text(text) <= max_tokens:
        return [text]
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        cand = f"{cur}\n\n{p}" if cur else p
        if cur and estimate_text(cand) > max_tokens:
            out.append(cur)
            cur = p
        else:
            cur = cand
        while estimate_text(cur) > max_tokens:
            # 大約以字數切（中文約 1 字 1 token）
            cut = max(1, int(len(cur) * max_tokens / estimate_text(cur)))
            out.append(cur[:cut])
            cur = cur[cut:]
    if cur.strip():
        out.append(cur)
    return out


def parse_memory_entries(path: Path) -> list[str]:
    """記憶檔：.json 是字串陣列（或含 content/text 的物件陣列）；.txt/.md 一行一條，行首編號會去掉。"""
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("memories") or data.get("saved_memories") or list(data.values())
        items = []
        for it in data:
            if isinstance(it, dict):
                it = it.get("content") or it.get("text") or it.get("memory") or ""
            if str(it).strip():
                items.append(str(it).strip())
        return items
    items = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:\d+[.、)]|[-*•])\s*", "", line).strip()
        if line:
            items.append(line)
    return items


@dataclass
class Hit:
    chunk_id: int
    kind: str
    score: float


class RetrievalIndex:
    def __init__(self, cfg: Config, db: DB, embedder: Embedder):
        self.cfg = cfg
        self.rc = cfg.retrieval
        self.db = db
        self.embedder = embedder
        self._lock = threading.RLock()
        self._matrix: np.ndarray | None = None
        self._ids: np.ndarray | None = None
        self._kinds: list[str] = []
        self._sources_sig: str | None = None

    # ---------- 靜態來源：記憶條目與文件 ----------
    def _source_files(self) -> list[Path]:
        files = []
        if self.cfg.retrieval_memories_file.exists():
            files.append(self.cfg.retrieval_memories_file)
        d = self.cfg.documents_dir
        if d.exists():
            files += sorted(p for p in d.rglob("*") if p.suffix.lower() in (".md", ".txt") and p.is_file())
        return files

    def _signature(self) -> str:
        h = hashlib.sha1()
        for p in self._source_files():
            st = p.stat()
            h.update(f"{p}|{st.st_mtime_ns}|{st.st_size}\n".encode())
        return h.hexdigest()

    def _static_items(self) -> list[tuple[str, str, str]]:
        """回傳 [(kind, source, text)]。"""
        items: list[tuple[str, str, str]] = []
        maxt = self.rc.max_chunk_tokens
        for entry in parse_memory_entries(self.cfg.retrieval_memories_file):
            for part in split_long(entry, maxt):
                items.append(("memory", self.cfg.retrieval_memories_file.name, part))
        d = self.cfg.documents_dir
        for p in self._source_files():
            if p == self.cfg.retrieval_memories_file:
                continue
            rel = p.relative_to(d).as_posix() if d in p.parents else p.name
            text = p.read_text(encoding="utf-8-sig").strip()
            for part in split_long(text, maxt):
                items.append(("doc", rel, part))
        return items

    def sync_sources(self, force: bool = False) -> int:
        """記憶檔或文件有變動時更新索引。內容沒變的段落不重算 embedding。回傳新增段數。"""
        with self._lock:
            sig = self._signature()
            if not force and sig == self._sources_sig:
                return 0
            items = self._static_items()
            want = {}
            for kind, source, text in items:
                key = hashlib.sha1(f"{kind}\0{source}\0{text}".encode()).hexdigest()
                want[key] = (kind, source, text)
            have = {r["key"]: r["id"] for r in self.db.q(
                "SELECT id, key FROM chunks WHERE kind IN ('memory','doc') AND model=?", (self.embedder.name,))}
            stale = [cid for k, cid in have.items() if k not in want]
            new = [(k, v) for k, v in want.items() if k not in have]
            if stale:
                self.db.x(f"DELETE FROM chunks WHERE id IN ({','.join('?' * len(stale))})", stale)
            if new:
                vecs = self.embedder.embed_documents([v[2] for _, v in new])
                for (key, (kind, source, text)), vec in zip(new, vecs):
                    self._insert(kind=kind, key=key, source=source, text=text, vec=vec)
            # 換了 embedding 模型時，舊模型算的向量一律清掉
            self.db.x("DELETE FROM chunks WHERE kind IN ('memory','doc') AND model<>?", (self.embedder.name,))
            self._sources_sig = sig
            if stale or new:
                self._matrix = None
                log.info("記憶/文件索引更新：新增 %d、移除 %d", len(new), len(stale))
            return len(new)

    # ---------- 已截掉的舊訊息 ----------
    def index_history(self, thread_id: int) -> int:
        """把這條對話串「已截斷但還沒建索引」的訊息切成一輪一段（使用者＋角色的回覆）。"""
        with self._lock:
            t = self.db.get_thread(thread_id)
            start = t.get("indexed_upto_id") or 0
            cut = t["cut_message_id"]
            if cut <= start:
                return 0
            msgs = self.db.q("SELECT * FROM messages WHERE thread_id=? AND active=1 AND id>? AND id<=? ORDER BY id",
                             (thread_id, start, cut))
            turns: list[list] = []
            for m in msgs:
                if not turns or (m["role"] == "user" and turns[-1][-1]["role"] == "assistant"):
                    turns.append([])
                turns[-1].append(m)
            # 上次建到一半中斷留下的段落，先清掉再重建（索引可以隨時從原文重算）
            self.db.x("DELETE FROM chunks WHERE kind='history' AND thread_id=? AND msg_from_id>?", (thread_id, start))
            row = self.db.one("SELECT MAX(turn_index) m FROM chunks WHERE kind='history' AND thread_id=?",
                              (thread_id,))
            turn = (row["m"] if row and row["m"] is not None else -1)
            texts, metas = [], []
            for group in turns:
                turn += 1
                body = self.turn_text(group)
                for part in split_long(body, self.rc.max_chunk_tokens):
                    texts.append(part)
                    metas.append((turn, group[0]["id"], group[-1]["id"], group[0]["created_at"]))
            if texts:
                vecs = self.embedder.embed_documents(texts)
                for text, (ti, a, b, when), vec in zip(texts, metas, vecs):
                    self._insert(kind="history", key=f"h{thread_id}:{a}:{b}:{hashlib.sha1(text.encode()).hexdigest()[:16]}", thread_id=thread_id,
                                 turn_index=ti, msg_from_id=a, msg_to_id=b, time=when, text=text, vec=vec)
                self._matrix = None
            self.db.x("UPDATE threads SET indexed_upto_id=? WHERE id=?", (cut, thread_id))
            return len(texts)

    def turn_text(self, group) -> str:
        lines = []
        for m in group:
            who = "使用者" if m["role"] == "user" else self.cfg.character_name
            img = "（附圖）" if m["images"] not in (None, "", "[]") else ""
            lines.append(f"{who}：{m['content']}{img}")
        return "\n".join(lines)

    def _insert(self, *, kind: str, key: str, text: str, vec: np.ndarray, source: str | None = None,
                thread_id: int | None = None, turn_index: int | None = None, msg_from_id: int | None = None,
                msg_to_id: int | None = None, time: str | None = None):
        self.db.x("""INSERT OR REPLACE INTO chunks(kind, key, source, thread_id, turn_index, msg_from_id, msg_to_id,
                     time, text, tokens, model, embedding, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (kind, key, source, thread_id, turn_index, msg_from_id, msg_to_id, time, text,
                   estimate_text(text), self.embedder.name, np.asarray(vec, np.float32).tobytes(), now_utc()))

    # ---------- 查詢 ----------
    def _load_matrix(self):
        if self._matrix is None:
            rows = self.db.q("SELECT id, kind, embedding FROM chunks WHERE model=?", (self.embedder.name,))
            if rows:
                self._matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                self._ids = np.array([r["id"] for r in rows])
                self._kinds = [r["kind"] for r in rows]
            else:
                self._matrix = np.zeros((0, 1), np.float32)
                self._ids = np.array([], dtype=np.int64)
                self._kinds = []
        return self._matrix

    def search(self, query: str) -> list[Hit]:
        with self._lock:
            mat = self._load_matrix()
            if not len(mat) or not query.strip():
                return []
            q = self.embedder.embed_query(query)
            scores = mat @ q
            order = np.argsort(-scores)
            mem, hist = [], []
            for i in order:
                s = float(scores[i])
                if s < self.rc.min_similarity:
                    break
                kind = self._kinds[i]
                if kind in ("memory", "doc") and len(mem) < self.rc.memory_top_k:
                    mem.append(Hit(int(self._ids[i]), kind, s))
                elif kind == "history" and len(hist) < self.rc.history_top_k:
                    hist.append(Hit(int(self._ids[i]), kind, s))
                if len(mem) >= self.rc.memory_top_k and len(hist) >= self.rc.history_top_k:
                    break
            return mem + hist

    def build_block(self, query: str, local_time, max_tokens: int | None = None,
                    already: str = "") -> tuple[str, list[Hit]]:
        """組出 [5] 的文字與實際用到的片段。local_time: ISO UTC → datetime（當地時區）。沒有命中就回傳空字串。

        already：上下文裡已經有的文字（人設、核心記憶）。內容完全重複的片段不再放一次。
        """
        hits = self.search(query)
        if not hits:
            return "", []
        budget = self.rc.max_tokens if max_tokens is None else max_tokens
        used_hits: list[Hit] = []
        seen_texts: set[str] = set()
        used = estimate_text(RETRIEVAL_HEADER)
        mem_lines, doc_parts, hist_parts = [], [], []
        seen_turns: set[tuple[int, int]] = set()
        for h in hits:
            c = self.db.one("SELECT * FROM chunks WHERE id=?", (h.chunk_id,))
            if not c:
                continue
            if c["kind"] != "history":
                if c["text"] in already or c["text"] in seen_texts:
                    continue
                seen_texts.add(c["text"])
            if c["kind"] == "memory":
                piece = f"- {c['text']}"
            elif c["kind"] == "doc":
                piece = f"《{c['source']}》\n{c['text']}"
            else:
                # 舊對話：連前後各 N 輪一起帶出
                n = self.rc.history_neighbors
                rows = self.db.q("""SELECT * FROM chunks WHERE kind='history' AND thread_id=?
                                    AND turn_index BETWEEN ? AND ? ORDER BY turn_index, id""",
                                 (c["thread_id"], c["turn_index"] - n, c["turn_index"] + n))
                lines, last_turn = [], None
                for r in rows:
                    tk = (r["thread_id"], r["turn_index"])
                    if tk in seen_turns and r["turn_index"] != last_turn:
                        continue
                    seen_turns.add(tk)
                    if r["turn_index"] != last_turn:
                        lines.append(f"[{local_time(r['time']).strftime('%Y-%m-%d %H:%M')}]")
                        last_turn = r["turn_index"]
                    lines.append(r["text"])
                if not lines:
                    continue
                th = self.db.get_thread(c["thread_id"])
                piece = f"（對話串「{th['title'] if th else c['thread_id']}」）\n" + "\n".join(lines)
            t = estimate_text(piece)
            if used + t > budget:
                continue
            used += t
            used_hits.append(h)
            {"memory": mem_lines, "doc": doc_parts}.get(c["kind"], hist_parts).append(piece)
        parts = [RETRIEVAL_HEADER]
        if mem_lines:
            parts.append("### 記憶\n" + "\n".join(mem_lines))
        if doc_parts:
            parts.append("### 文件\n" + "\n\n".join(doc_parts))
        if hist_parts:
            parts.append("### 過去的對話\n" + "\n\n".join(hist_parts))
        if len(parts) == 1:
            return "", []
        return "\n\n".join(parts), used_hits

    def stats(self) -> dict:
        rows = self.db.q("SELECT kind, COUNT(*) n FROM chunks GROUP BY kind")
        return {r["kind"]: r["n"] for r in rows}


def make_retrieval(cfg: Config, db: DB, embedder: Embedder | None = None) -> RetrievalIndex | None:
    rc = cfg.retrieval
    if not rc.enabled:
        return None
    if embedder is None:
        from .embed import HashEmbedder, Qwen3Embedder
        embedder = HashEmbedder() if rc.embedder == "hash" else Qwen3Embedder(rc.model, rc.device or None,
                                                                         query_instruction=rc.query_instruction)
    return RetrievalIndex(cfg, db, embedder)
