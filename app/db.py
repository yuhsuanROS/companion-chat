"""SQLite 存取層。每則訊息寫入後立刻 commit（F2）。"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    title           TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    source          TEXT,            -- 'chatgpt' 表示匯入
    source_id       TEXT UNIQUE,     -- ChatGPT conversation id，避免重複匯入
    cut_message_id  INTEGER NOT NULL DEFAULT 0,  -- id <= 這個值的訊息已被截斷，不再送進模型
    overhead_tokens INTEGER,         -- 上一次請求校正出的「人設+記憶+摘要+誤差」token 數
    overhead_key    TEXT,            -- 校正時人設/記憶/摘要的指紋
    overhead_est    INTEGER,         -- 校正時那三塊的本地估算值（換內容時用來平移）
    indexed_upto_id INTEGER NOT NULL DEFAULT 0   -- 已截斷的訊息中，建好檢索索引到哪一則
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   INTEGER NOT NULL REFERENCES threads(id),
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    images      TEXT NOT NULL DEFAULT '[]',   -- JSON 陣列，images 資料夾裡的檔名
    created_at  TEXT NOT NULL,                -- UTC ISO 8601；顯示與送模型時轉台北時間
    status      TEXT NOT NULL DEFAULT 'ok',   -- ok / pending / failed（只有使用者訊息會 pending/failed）
    error       TEXT,
    tokens      INTEGER,                      -- 這則訊息在輸入中大約占多少 token
    tokens_src  TEXT                          -- 'usage'（由 API 回傳推得）或 'estimate'
);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id, id);

CREATE TABLE IF NOT EXISTS summaries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id     INTEGER NOT NULL REFERENCES threads(id),
    from_msg_id   INTEGER NOT NULL,
    to_msg_id     INTEGER NOT NULL,
    from_time     TEXT NOT NULL,
    to_time       TEXT NOT NULL,
    content       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_summaries_thread ON summaries(thread_id, id);

CREATE TABLE IF NOT EXISTS chunks (           -- F14 檢索索引
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    kind         TEXT NOT NULL,      -- memory（非核心記憶條目）/ doc（documents 資料夾）/ history（已截掉的舊訊息）
    key          TEXT NOT NULL UNIQUE,
    source       TEXT,               -- 檔名
    thread_id    INTEGER,
    turn_index   INTEGER,            -- 舊對話：在該對話串裡是第幾輪（用來帶出前後輪）
    msg_from_id  INTEGER,
    msg_to_id    INTEGER,
    time         TEXT,               -- 舊對話：這一輪的時間（UTC）
    text         TEXT NOT NULL,
    tokens       INTEGER,
    model        TEXT NOT NULL,      -- 算 embedding 的模型
    embedding    BLOB NOT NULL,      -- float32 陣列，已正規化
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_turn ON chunks(kind, thread_id, turn_index);

CREATE TABLE IF NOT EXISTS usage (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id          INTEGER,
    message_id         INTEGER,          -- 對應的使用者訊息
    kind               TEXT NOT NULL,    -- chat / summary
    model              TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    input_tokens       INTEGER NOT NULL DEFAULT 0,
    cached_tokens      INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens      INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens   INTEGER NOT NULL DEFAULT 0,
    cost_usd           REAL NOT NULL DEFAULT 0,
    raw                TEXT
);
"""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(threads)")}
        if "indexed_upto_id" not in cols:  # 從第一版資料庫升級
            self.conn.execute("ALTER TABLE threads ADD COLUMN indexed_upto_id INTEGER NOT NULL DEFAULT 0")
        # 程式上次中斷時還在等回覆的訊息，改成 failed 讓使用者可以重送
        self.conn.execute(
            "UPDATE messages SET status='failed', error='伺服器重啟，回覆中斷' WHERE status='pending'")

    def close(self):
        self.conn.close()

    # ---- 共用 ----
    def q(self, sql: str, args: tuple | list = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, args).fetchall()

    def one(self, sql: str, args: tuple | list = ()) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, args).fetchone()

    def x(self, sql: str, args: tuple | list = ()) -> int:
        with self._lock:
            cur = self.conn.execute(sql, args)
            return cur.lastrowid

    # ---- threads ----
    def create_thread(self, title: str, source: str | None = None, source_id: str | None = None,
                      created_at: str | None = None) -> int:
        t = created_at or now_utc()
        return self.x("INSERT INTO threads(title, created_at, updated_at, source, source_id) "
                      "VALUES (?,?,?,?,?)", (title, t, t, source, source_id))

    def list_threads(self) -> list[dict]:
        rows = self.q("""
            SELECT t.*, (SELECT COUNT(*) FROM messages m WHERE m.thread_id=t.id) AS message_count
            FROM threads t ORDER BY t.updated_at DESC, t.id DESC""")
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: int) -> dict | None:
        r = self.one("SELECT * FROM threads WHERE id=?", (thread_id,))
        return dict(r) if r else None

    def rename_thread(self, thread_id: int, title: str):
        self.x("UPDATE threads SET title=? WHERE id=?", (title, thread_id))

    def touch_thread(self, thread_id: int):
        self.x("UPDATE threads SET updated_at=? WHERE id=?", (now_utc(), thread_id))

    def set_cut(self, thread_id: int, cut_message_id: int):
        self.x("UPDATE threads SET cut_message_id=? WHERE id=?", (cut_message_id, thread_id))

    def set_overhead(self, thread_id: int, tokens: int, key: str, est: int):
        self.x("UPDATE threads SET overhead_tokens=?, overhead_key=?, overhead_est=? WHERE id=?",
               (tokens, key, est, thread_id))

    # ---- messages ----
    def add_message(self, thread_id: int, role: str, content: str, images: list[str] | None = None,
                    status: str = "ok", created_at: str | None = None, tokens: int | None = None,
                    tokens_src: str | None = None) -> int:
        mid = self.x(
            "INSERT INTO messages(thread_id, role, content, images, created_at, status, tokens, tokens_src) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (thread_id, role, content, json.dumps(images or [], ensure_ascii=False),
             created_at or now_utc(), status, tokens, tokens_src))
        return mid

    def update_message(self, message_id: int, **fields: Any):
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.x(f"UPDATE messages SET {cols} WHERE id=?", (*fields.values(), message_id))

    def get_message(self, message_id: int) -> dict | None:
        r = self.one("SELECT * FROM messages WHERE id=?", (message_id,))
        return _msg(r) if r else None

    def page_messages(self, thread_id: int, before_id: int | None, limit: int) -> list[dict]:
        if before_id:
            rows = self.q("SELECT * FROM messages WHERE thread_id=? AND id<? ORDER BY id DESC LIMIT ?",
                          (thread_id, before_id, limit))
        else:
            rows = self.q("SELECT * FROM messages WHERE thread_id=? ORDER BY id DESC LIMIT ?",
                          (thread_id, limit))
        return [_msg(r) for r in reversed(rows)]

    def context_messages(self, thread_id: int, cut_id: int, upto_id: int | None = None) -> list[dict]:
        """尚未被截斷、狀態不是 pending 的訊息（失敗的使用者訊息仍算說過的話）。"""
        sql = "SELECT * FROM messages WHERE thread_id=? AND id>?"
        args: list[Any] = [thread_id, cut_id]
        if upto_id is not None:
            sql += " AND id<=?"
            args.append(upto_id)
        rows = self.q(sql + " ORDER BY id", args)
        return [_msg(r) for r in rows]

    def all_messages(self, thread_id: int) -> list[dict]:
        return [_msg(r) for r in self.q("SELECT * FROM messages WHERE thread_id=? ORDER BY id", (thread_id,))]

    # ---- summaries ----
    def add_summary(self, thread_id: int, from_id: int, to_id: int, from_time: str, to_time: str,
                    content: str) -> int:
        return self.x("INSERT INTO summaries(thread_id, from_msg_id, to_msg_id, from_time, to_time, content, created_at) "
                      "VALUES (?,?,?,?,?,?,?)", (thread_id, from_id, to_id, from_time, to_time, content, now_utc()))

    def replace_summaries(self, thread_id: int, ids: list[int], from_id: int, to_id: int,
                          from_time: str, to_time: str, content: str):
        """把幾段舊摘要換成一段合併後的摘要（同一個交易內完成）。"""
        with self._lock:
            self.conn.execute("BEGIN")
            try:
                qs = ",".join("?" for _ in ids)
                self.conn.execute(f"DELETE FROM summaries WHERE thread_id=? AND id IN ({qs})", (thread_id, *ids))
                self.conn.execute(
                    "INSERT INTO summaries(thread_id, from_msg_id, to_msg_id, from_time, to_time, content, created_at) "
                    "VALUES (?,?,?,?,?,?,?)", (thread_id, from_id, to_id, from_time, to_time, content, now_utc()))
                # 讓合併後的摘要排在最前面：id 取被刪除者中最小的
                new_id = self.conn.execute("SELECT last_insert_rowid()").fetchone()[0]
                self.conn.execute("UPDATE summaries SET id=? WHERE id=?", (min(ids), new_id))
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    def summaries(self, thread_id: int) -> list[dict]:
        return [dict(r) for r in self.q("SELECT * FROM summaries WHERE thread_id=? ORDER BY id", (thread_id,))]

    # ---- usage ----
    def add_usage(self, **u: Any) -> int:
        cols = ", ".join(u)
        qs = ", ".join("?" for _ in u)
        return self.x(f"INSERT INTO usage({cols}) VALUES ({qs})", tuple(u.values()))


def _msg(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["images"] = json.loads(d.get("images") or "[]")
    return d
