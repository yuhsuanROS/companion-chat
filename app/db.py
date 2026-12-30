"""SQLite 存取層。每則訊息寫入後立刻 commit（F2）。

原始訊息只新增：資料庫的 trigger 會擋下刪除訊息、或改動訊息內容的操作。
編輯和重新生成也是新增一則：每則訊息用 parent_id 記住上一則是誰，同一個 parent 底下的幾則互為版本。
active=1 的訊息就是目前選定的那一條；上下文、摘要、檢索和畫面都只看它。
新增的訊息 id 一定比 parent 大，所以選定的那一條照 id 排序就是對話順序。
摘要也只新增：被取代的摘要改成 status='superseded'，不刪除。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import zlib
from contextlib import contextmanager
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
    token_scale     REAL,            -- 本地 token 估算的校正倍率（由 API 的 usage 算出）
    indexed_upto_id INTEGER NOT NULL DEFAULT 0,  -- 已截斷的訊息中，建好檢索索引到哪一則
    omit_message_id INTEGER NOT NULL DEFAULT 0,  -- 摘要還沒寫成、暫時不送的訊息到哪一則（之後會補摘要）
    summary_error     TEXT,                      -- 最近一次摘要失敗的原因；成功後清空
    summary_fails     INTEGER NOT NULL DEFAULT 0,
    summary_failed_at TEXT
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
    tokens_src  TEXT,                         -- 'usage'（由 API 回傳推得）或 'estimate'
    parent_id   INTEGER,                      -- 上一則訊息；0 = 對話的開頭
    chosen      INTEGER NOT NULL DEFAULT 1,   -- 同一個 parent 底下，選用的是不是這個版本
    active      INTEGER NOT NULL DEFAULT 1    -- 是否在目前選定的那一條上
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
    created_at    TEXT NOT NULL,
    level         INTEGER NOT NULL DEFAULT 1,       -- 1 = 直接來自原文；2 以上 = 由較低層壓縮
    status        TEXT NOT NULL DEFAULT 'active',   -- active / superseded
    superseded_by INTEGER,                          -- 被哪一段摘要取代
    source_ids    TEXT NOT NULL DEFAULT '[]',       -- 壓縮自哪些摘要（level 2 以上）
    kind          TEXT NOT NULL DEFAULT 'auto',     -- auto / manual（使用者修正過）
    model         TEXT,                             -- 寫摘要的模型；NULL = 舊版留下的
    prompt_version TEXT,
    note          TEXT                              -- 檢查時發現的問題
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
    raw                TEXT,
    status             TEXT NOT NULL DEFAULT 'ok'   -- ok / failed（請求失敗，但 API 有回報用量）
);

CREATE TABLE IF NOT EXISTS requests (          -- 每次聊天請求實際送出的內容
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   INTEGER NOT NULL,
    message_id  INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    model       TEXT NOT NULL,
    status      TEXT NOT NULL,                 -- pending / ok / failed
    error       TEXT,
    estimate    INTEGER NOT NULL,              -- 送出前估計的輸入 token 數
    blocks      TEXT NOT NULL,                 -- JSON：各區塊的估計 token 數
    limits      TEXT NOT NULL,                 -- JSON：當時的預算
    layout      TEXT NOT NULL,                 -- JSON：依序排列的 blob 或訊息編號
    summary_ids TEXT NOT NULL DEFAULT '[]',
    chunk_ids   TEXT NOT NULL DEFAULT '[]',
    omitted     TEXT,                          -- JSON：暫時沒送的訊息範圍
    digest      TEXT NOT NULL,                 -- 整包內容的雜湊，用來確認重建結果與當時一致
    usage_id    INTEGER
);
CREATE INDEX IF NOT EXISTS idx_requests_thread ON requests(thread_id, id);

CREATE TABLE IF NOT EXISTS settings (          -- 在介面上改的設定，蓋過 config.toml
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blobs (             -- 人設、記憶、摘要、檢索片段的內容；相同內容只存一份
    hash  TEXT PRIMARY KEY,
    data  BLOB NOT NULL                        -- zlib 壓縮的 UTF-8
);

CREATE TRIGGER IF NOT EXISTS messages_no_delete BEFORE DELETE ON messages
BEGIN SELECT RAISE(ABORT, '原始訊息不可刪除'); END;
CREATE TRIGGER IF NOT EXISTS messages_no_rewrite
BEFORE UPDATE OF id, thread_id, role, content, images, created_at ON messages
BEGIN SELECT RAISE(ABORT, '原始訊息不可修改'); END;
"""

# 要等舊資料庫補完欄位才能建立
SCHEMA_AFTER_COLUMNS = """
CREATE INDEX IF NOT EXISTS idx_messages_parent ON messages(parent_id);
CREATE TRIGGER IF NOT EXISTS messages_no_reparent
BEFORE UPDATE OF parent_id ON messages WHEN OLD.parent_id IS NOT NULL
BEGIN SELECT RAISE(ABORT, '訊息的前後關係不可修改'); END;
"""

SCHEMA_VERSION = 3

# 舊資料庫要補的欄位（只加欄位，不動既有資料）
NEW_COLUMNS = {
    "threads": ["token_scale REAL", "indexed_upto_id INTEGER NOT NULL DEFAULT 0", "omit_message_id INTEGER NOT NULL DEFAULT 0",
                "summary_error TEXT", "summary_fails INTEGER NOT NULL DEFAULT 0", "summary_failed_at TEXT"],
    "summaries": ["level INTEGER NOT NULL DEFAULT 1", "status TEXT NOT NULL DEFAULT 'active'",
                  "superseded_by INTEGER", "source_ids TEXT NOT NULL DEFAULT '[]'",
                  "kind TEXT NOT NULL DEFAULT 'auto'", "model TEXT", "prompt_version TEXT", "note TEXT"],
    "messages": ["parent_id INTEGER", "chosen INTEGER NOT NULL DEFAULT 1", "active INTEGER NOT NULL DEFAULT 1"],
    "usage": ["status TEXT NOT NULL DEFAULT 'ok'"],
}


class BranchError(Exception):
    """這則訊息現在不能編輯、重新生成或切換版本。"""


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
        self._migrate()
        # 程式上次中斷時還在等回覆的訊息，改成 failed 讓使用者可以重送
        self.conn.execute(
            "UPDATE messages SET status='failed', error='伺服器重啟，回覆中斷' WHERE status='pending'")
        self.conn.execute("UPDATE requests SET status='failed', error='伺服器重啟，回覆中斷' WHERE status='pending'")

    def _migrate(self):
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        upgrade = version < SCHEMA_VERSION and "messages" in tables
        if upgrade:   # 改動舊資料庫之前，先留一份完整備份
            target = self.path.with_name(f"{self.path.name}.before-v{SCHEMA_VERSION}")
            if not target.exists():
                tmp = target.with_name(target.name + ".tmp")
                dst = sqlite3.connect(str(tmp))
                self.conn.backup(dst)
                dst.close()
                tmp.replace(target)
        self.conn.executescript(SCHEMA)
        for table, cols in NEW_COLUMNS.items():
            have = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for col in cols:
                if col.split()[0] not in have:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
        if upgrade:
            with self.tx():
                if version < 2:
                    self._retire_duplicate_summaries()
                # 舊版的對話都是一直線：上一則就是同一條對話串裡的前一個 id
                self.conn.execute("""UPDATE messages SET parent_id=COALESCE((SELECT MAX(p.id) FROM messages p
                    WHERE p.thread_id=messages.thread_id AND p.id<messages.id), 0) WHERE parent_id IS NULL""")
                self.conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        else:
            self.conn.execute(f"PRAGMA user_version={max(version, SCHEMA_VERSION)}")
        self.conn.executescript(SCHEMA_AFTER_COLUMNS)

    def _retire_duplicate_summaries(self):
        """舊版在中斷後重送會留下範圍重複的摘要。保留涵蓋較廣（相同時較新）的那一段，其餘標為已取代。"""
        # 摘要寫好了、截斷點卻沒移動：那段原文還會照常送出，摘要就不該同時出現
        self.conn.execute("""UPDATE summaries SET status='superseded', note='升級時發現原文尚未截斷'
            WHERE from_msg_id > (SELECT cut_message_id FROM threads t WHERE t.id=summaries.thread_id)""")
        for t in self.conn.execute("SELECT DISTINCT thread_id FROM summaries WHERE status='active'").fetchall():
            kept: list[sqlite3.Row] = []
            for r in self.conn.execute("SELECT * FROM summaries WHERE thread_id=? AND status='active' "
                                       "ORDER BY to_msg_id - from_msg_id DESC, id DESC", (t[0],)).fetchall():
                cover = next((k for k in kept if k["from_msg_id"] <= r["from_msg_id"]
                              and r["to_msg_id"] <= k["to_msg_id"]), None)
                if cover is None:
                    kept.append(r)
                else:
                    self.conn.execute("UPDATE summaries SET status='superseded', superseded_by=?, "
                                      "note='升級時發現範圍重複' WHERE id=?", (cover["id"], r["id"]))

    def close(self):
        self.conn.close()

    @contextmanager
    def tx(self):
        """一起成功或一起取消。"""
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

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
            SELECT t.*, (SELECT COUNT(*) FROM messages m WHERE m.thread_id=t.id AND m.active=1) AS message_count
            FROM threads t ORDER BY t.updated_at DESC, t.id DESC""")
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: int) -> dict | None:
        r = self.one("SELECT * FROM threads WHERE id=?", (thread_id,))
        return dict(r) if r else None

    def rename_thread(self, thread_id: int, title: str):
        self.x("UPDATE threads SET title=? WHERE id=?", (title, thread_id))

    def touch_thread(self, thread_id: int):
        self.x("UPDATE threads SET updated_at=? WHERE id=?", (now_utc(), thread_id))

    def set_omit(self, thread_id: int, message_id: int):
        self.x("UPDATE threads SET omit_message_id=? WHERE id=?", (message_id, thread_id))

    def set_summary_failure(self, thread_id: int, error: str | None):
        if error is None:
            self.x("UPDATE threads SET summary_error=NULL, summary_fails=0, summary_failed_at=NULL WHERE id=?",
                   (thread_id,))
        else:
            self.x("UPDATE threads SET summary_error=?, summary_fails=summary_fails+1, summary_failed_at=? "
                   "WHERE id=?", (error[:500], now_utc(), thread_id))

    def set_token_scale(self, thread_id: int, scale: float):
        self.x("UPDATE threads SET token_scale=? WHERE id=?", (scale, thread_id))

    # ---- messages ----
    def add_message(self, thread_id: int, role: str, content: str, images: list[str] | None = None,
                    status: str = "ok", created_at: str | None = None, tokens: int | None = None,
                    tokens_src: str | None = None, parent_id: int | None = None) -> int:
        """新增一則訊息並選用它。不給 parent_id 就接在目前的最後一則後面。

        給了 parent_id 而它後面已經有訊息時，就是新版本：原本的那些留在資料庫，改成未選用。
        """
        with self.tx():
            last = self.last_message_id(thread_id)
            if parent_id is None:
                parent_id = last
            elif parent_id != last:
                self._check_branch(thread_id, parent_id)
            mid = self.conn.execute(
                "INSERT INTO messages(thread_id, role, content, images, created_at, status, tokens, tokens_src, "
                "parent_id) VALUES (?,?,?,?,?,?,?,?,?)",
                (thread_id, role, content, json.dumps(images or [], ensure_ascii=False),
                 created_at or now_utc(), status, tokens, tokens_src, parent_id)).lastrowid
            if parent_id != last:
                self._activate(thread_id, parent_id, mid)
        return mid

    # ---- 版本 ----
    def last_message_id(self, thread_id: int) -> int:
        r = self.one("SELECT id FROM messages WHERE thread_id=? AND active=1 ORDER BY id DESC LIMIT 1", (thread_id,))
        return r["id"] if r else 0

    def _check_branch(self, thread_id: int, parent_id: int):
        """只能在還沒摘要的地方換版本：摘要涵蓋的原文固定是同一條，才不會和後面接不上。"""
        t = self.get_thread(thread_id)
        if parent_id < max(t["cut_message_id"], t["omit_message_id"]):
            raise BranchError("這則訊息已經整理進摘要，不能再換版本")
        if parent_id and not self.one("SELECT 1 FROM messages WHERE id=? AND thread_id=? AND active=1",
                                      (parent_id, thread_id)):
            raise BranchError("這則訊息不在目前選定的對話裡")

    def _activate(self, thread_id: int, parent_id: int, message_id: int):
        """在 parent 底下改選 message_id，後面接著它上次選用的那一條。"""
        c = self.conn
        c.execute("UPDATE messages SET chosen=(id=?) WHERE thread_id=? AND parent_id=?",
                  (message_id, thread_id, parent_id))
        c.execute("UPDATE messages SET active=0 WHERE thread_id=? AND id>? AND active=1", (thread_id, parent_id))
        c.execute("""WITH RECURSIVE path(id) AS (SELECT ? UNION ALL
                     SELECT m.id FROM messages m JOIN path ON m.parent_id=path.id WHERE m.chosen=1)
                     UPDATE messages SET active=1 WHERE id IN (SELECT id FROM path)""", (message_id,))

    def select_version(self, message_id: int):
        with self.tx():
            m = self.get_message(message_id)
            if not m["active"]:
                self._check_branch(m["thread_id"], m["parent_id"])
                self._activate(m["thread_id"], m["parent_id"], message_id)

    def versions(self, messages: list[dict]) -> dict[int, list[int]]:
        """每則訊息的所有版本 id（含自己），依新增順序。"""
        parents = list({m["parent_id"] for m in messages})
        groups: dict[tuple, list[int]] = {}
        for r in self.q(f"SELECT id, thread_id, parent_id FROM messages WHERE parent_id IN "
                        f"({','.join('?' * len(parents))}) ORDER BY id", parents):
            groups.setdefault((r["thread_id"], r["parent_id"]), []).append(r["id"])
        return {m["id"]: groups[m["thread_id"], m["parent_id"]] for m in messages}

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
            rows = self.q("SELECT * FROM messages WHERE thread_id=? AND active=1 AND id<? ORDER BY id DESC LIMIT ?",
                          (thread_id, before_id, limit))
        else:
            rows = self.q("SELECT * FROM messages WHERE thread_id=? AND active=1 ORDER BY id DESC LIMIT ?",
                          (thread_id, limit))
        return [_msg(r) for r in reversed(rows)]

    def context_messages(self, thread_id: int, cut_id: int, upto_id: int | None = None) -> list[dict]:
        """目前選定的那一條上，尚未被截斷的訊息（失敗的使用者訊息仍算說過的話）。"""
        sql = "SELECT * FROM messages WHERE thread_id=? AND active=1 AND id>?"
        args: list[Any] = [thread_id, cut_id]
        if upto_id is not None:
            sql += " AND id<=?"
            args.append(upto_id)
        rows = self.q(sql + " ORDER BY id", args)
        return [_msg(r) for r in rows]

    def all_messages(self, thread_id: int, active: bool = True) -> list[dict]:
        """目前選定的那一條；active=False 則是其他沒選用的版本。"""
        return [_msg(r) for r in self.q("SELECT * FROM messages WHERE thread_id=? AND active=? ORDER BY id",
                                        (thread_id, int(active)))]

    def messages_between(self, thread_id: int, from_id: int, to_id: int) -> list[dict]:
        """從 to_id 沿著 parent 往回走到 from_id。那一條後來沒被選用，也還是同樣的結果。"""
        return [_msg(r) for r in self.q("""
            WITH RECURSIVE path(id, parent_id) AS (
                SELECT id, parent_id FROM messages WHERE id=? AND thread_id=?
                UNION ALL SELECT m.id, m.parent_id FROM messages m JOIN path ON m.id=path.parent_id WHERE m.id>=?)
            SELECT m.* FROM messages m JOIN path ON m.id=path.id ORDER BY m.id""", (to_id, thread_id, from_id))]

    # ---- summaries ----
    def summaries(self, thread_id: int, include_superseded: bool = False) -> list[dict]:
        where = "" if include_superseded else " AND status='active'"
        rows = self.q(f"SELECT * FROM summaries WHERE thread_id=?{where} ORDER BY from_msg_id, id", (thread_id,))
        return [_summary(r) for r in rows]

    def get_summary(self, summary_id: int) -> dict | None:
        r = self.one("SELECT * FROM summaries WHERE id=?", (summary_id,))
        return _summary(r) if r else None

    def _insert_summary(self, row: dict[str, Any]) -> int:
        row = {**row, "created_at": now_utc(), "source_ids": json.dumps(row.get("source_ids") or [])}
        return self.conn.execute(f"INSERT INTO summaries({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                                 tuple(row.values())).lastrowid

    def commit_summary(self, row: dict[str, Any], expected_cut: int):
        """寫入新摘要並把截斷點移到它的結尾，在同一個交易內完成。

        expected_cut 是開始摘要時的截斷點；期間若被別的程序移動過，就整個取消，避免重複或漏掉。
        """
        with self.tx():
            if not self.get_message(row["to_msg_id"])["active"]:
                raise RuntimeError("摘要期間切換了版本，這次的結果不採用")
            cur = self.conn.execute("UPDATE threads SET cut_message_id=? WHERE id=? AND cut_message_id=?",
                                    (row["to_msg_id"], row["thread_id"], expected_cut))
            if cur.rowcount != 1:
                raise RuntimeError("摘要期間截斷點已被其他程序更新，這次的結果不採用")
            self._insert_summary(row)

    def supersede_summaries(self, old_ids: list[int], new_rows: list[dict[str, Any]]) -> list[int]:
        """用新摘要取代舊摘要。舊的保留在資料庫，只改狀態。"""
        with self.tx():
            new_ids = [self._insert_summary(r) for r in new_rows]
            for old in old_ids:
                cur = self.conn.execute("UPDATE summaries SET status='superseded', superseded_by=? "
                                        "WHERE id=? AND status='active'", (new_ids[0], old))
                if cur.rowcount != 1:
                    raise RuntimeError(f"摘要 {old} 已經被取代")
            return new_ids

    # ---- 介面設定 ----
    def get_setting(self, key: str):
        r = self.one("SELECT value FROM settings WHERE key=?", (key,))
        return json.loads(r["value"]) if r else None

    def set_setting(self, key: str, value) -> None:
        if value is None:
            self.x("DELETE FROM settings WHERE key=?", (key,))
        else:
            self.x("INSERT INTO settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                   (key, json.dumps(value)))

    # ---- 實際送出的內容 ----
    def put_blob(self, text: str) -> str:
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.x("INSERT OR IGNORE INTO blobs(hash, data) VALUES (?,?)", (h, zlib.compress(text.encode("utf-8"))))
        return h

    def get_blob(self, h: str) -> str:
        r = self.one("SELECT data FROM blobs WHERE hash=?", (h,))
        return zlib.decompress(r["data"]).decode("utf-8") if r else ""

    def add_request(self, **r: Any) -> int:
        for k in ("blocks", "limits", "layout", "summary_ids", "chunk_ids", "omitted"):
            if r.get(k) is not None:
                r[k] = json.dumps(r[k], ensure_ascii=False)
        return self.x(f"INSERT INTO requests({', '.join(r)}) VALUES ({', '.join('?' * len(r))})", tuple(r.values()))

    def finish_request(self, request_id: int, status: str, error: str | None = None, usage_id: int | None = None):
        self.x("UPDATE requests SET status=?, error=?, usage_id=? WHERE id=?", (status, error, usage_id, request_id))

    def get_request(self, request_id: int) -> dict | None:
        r = self.one("""SELECT r.*, u.input_tokens, u.cached_tokens, u.cache_write_tokens, u.output_tokens,
                        u.reasoning_tokens, u.cost_usd FROM requests r LEFT JOIN usage u ON u.id=r.usage_id
                        WHERE r.id=?""", (request_id,))
        return _request(r) if r else None

    def list_requests(self, thread_id: int, limit: int) -> list[dict]:
        rows = self.q("""SELECT r.*, u.input_tokens, u.cached_tokens, u.cache_write_tokens, u.output_tokens,
                         u.reasoning_tokens, u.cost_usd FROM requests r LEFT JOIN usage u ON u.id=r.usage_id
                         WHERE r.thread_id=? ORDER BY r.id DESC LIMIT ?""", (thread_id, limit))
        return [_request(r) for r in rows]

    # ---- usage ----
    def add_usage(self, **u: Any) -> int:
        cols = ", ".join(u)
        qs = ", ".join("?" for _ in u)
        return self.x(f"INSERT INTO usage({cols}) VALUES ({qs})", tuple(u.values()))


def _msg(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["images"] = json.loads(d.get("images") or "[]")
    return d


def _summary(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["source_ids"] = json.loads(d.get("source_ids") or "[]")
    return d


def _request(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in ("blocks", "limits", "layout", "summary_ids", "chunk_ids", "omitted"):
        d[k] = json.loads(d[k]) if d.get(k) else None
    return d
