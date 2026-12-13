"""產生回覆的流程：截斷與摘要（F5/F11）→ 組裝（F4）→ 串流（F8）→ 存檔（F2）→ 用量（F10）。

產生回覆在背景 task 裡跑，手機斷線也會跑完並存檔；手機重新連上時可以接回串流。
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .context import ContextBuilder, split_chunks, transcript
from .db import DB, now_utc
from .providers import ChatMessage, Provider, ProviderError, Usage
from .retrieval import RetrievalIndex
from .tokens import estimate_message, estimate_text

log = logging.getLogger("chat")

SUMMARY_SYSTEM = """你是對話紀錄的摘要助手。使用者會給你一段「使用者」和「{name}」之間較早的對話原文，這段原文即將從{name}的上下文中移除，你寫的摘要會取代它，讓{name}之後還記得發生過什麼。

請用繁體中文寫摘要，要求：
- 依時間先後敘述，保留具體日期（YYYY-MM-DD）。
- 保留：發生的事件、使用者的近況與情緒變化、雙方的約定與承諾、對彼此的稱呼、反覆出現的梗或話題、關係上的轉折、使用者提到的重要人事物。
- 只根據原文，不要推測或捏造；不確定的不要寫。
- 用第三人稱（「使用者」「{name}」）敘述，條列或短段落皆可。
- 長度約為原文的 3%～5%，最多 4000 字。"""


MERGE_SYSTEM = """你是對話紀錄的摘要助手。使用者會給你幾段依時間排列的舊摘要，請把它們合併改寫成一段更精簡的摘要，供{name}之後回想用。

要求：繁體中文；依時間先後；保留具體日期、重要事件、約定與承諾、稱呼、關係轉折；越久遠的細節可以越概括，但不要丟掉重要的事；不要捏造。長度不超過 {limit} 字。"""


@dataclass
class Job:
    thread_id: int
    user_message_id: int
    events: list[dict] = field(default_factory=list)
    done: bool = False
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    async def emit(self, ev: dict):
        async with self.cond:
            self.events.append(ev)
            if ev["type"] in ("done", "error"):
                self.done = True
            self.cond.notify_all()

    async def follow(self):
        i = 0
        while True:
            async with self.cond:
                while i >= len(self.events) and not self.done:
                    await self.cond.wait()
                batch = self.events[i:]
                i = len(self.events)
                finished = self.done
            for ev in batch:
                yield ev
            if finished and i >= len(self.events):
                return


def cost_usd(cfg: Config, u: Usage) -> float:
    p = cfg.pricing
    write = min(u.cache_write_tokens, max(u.input_tokens - u.cached_tokens, 0))
    plain = max(u.input_tokens - u.cached_tokens - write, 0)
    return (plain * p.input + u.cached_tokens * p.cached_read + write * p.cache_write
            + u.output_tokens * p.output) / 1_000_000


class ChatService:
    def __init__(self, cfg: Config, db: DB, provider: Provider, retrieval: "RetrievalIndex | None" = None):
        self.cfg = cfg
        self.db = db
        self.provider = provider
        self.retrieval = retrieval
        self.ctx = ContextBuilder(cfg, db)
        self.jobs: dict[int, Job] = {}
        self._tasks: set[asyncio.Task] = set()

    def running(self, thread_id: int) -> Job | None:
        job = self.jobs.get(thread_id)
        return job if job and not job.done else None

    # ---- 對外入口 ----
    def start(self, thread_id: int, user_message_id: int) -> Job:
        if self.running(thread_id):
            raise RuntimeError("這條對話串正在產生回覆")
        self.db.update_message(user_message_id, status="pending", error=None)
        job = Job(thread_id, user_message_id)
        self.jobs[thread_id] = job
        task = asyncio.create_task(self._run(job))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    # ---- 主要流程 ----
    async def _run(self, job: Job):
        tid, uid = job.thread_id, job.user_message_id
        try:
            await job.emit({"type": "status", "state": "preparing"})
            await self.maybe_truncate(tid, uid, job)

            thread = self.db.get_thread(tid)
            fixed = self.ctx.fixed_blocks(tid)
            history = self.db.context_messages(tid, thread["cut_message_id"], upto_id=uid)
            past, current = history[:-1], history[-1]
            past_chat = [self.ctx.to_chat(m) for m in past]
            # 斷點 B：[4] 的結尾（最後一則使用者訊息；斷點要掛在 input_text 上，角色的回覆是 output_text）
            for cm in reversed(past_chat):
                if cm.role == "user":
                    cm.cache_breakpoint = True
                    break

            # [5] 檢索片段：每輪都不同，放在斷點之後
            retrieval_text, n_hits = "", 0
            if self.retrieval is not None:
                await job.emit({"type": "status", "state": "retrieving"})
                prev_reply = next((m["content"] for m in reversed(past) if m["role"] == "assistant"), "")
                query = f"{prev_reply}\n{current['content']}".strip()
                await asyncio.to_thread(self.retrieval.sync_sources)
                retrieval_text, hits = await asyncio.to_thread(
                    self.retrieval.build_block, query, self.ctx.local_time)
                n_hits = len(hits)
            middle = [ChatMessage("developer", retrieval_text)] if retrieval_text else []
            messages = fixed.messages + past_chat + middle + [self.ctx.to_chat(current)]

            await job.emit({"type": "status", "state": "thinking"})
            final_text, usage = "", None
            async for ev in self.provider.stream(messages):
                if ev.type == "delta":
                    await job.emit({"type": "delta", "text": ev.text})
                elif ev.type == "reasoning_delta":
                    await job.emit({"type": "reasoning", "text": ev.text})
                elif ev.type == "done":
                    final_text, usage = ev.text, ev.usage or Usage()
            if usage is None:
                raise ProviderError("沒有收到完成事件")
            if not final_text.strip():
                raise ProviderError("模型回覆是空的")

            # 回覆完整收到才寫入（不留半截）
            vis_out = max(usage.output_tokens - usage.reasoning_tokens, 0)
            aid = self.db.add_message(tid, "assistant", final_text,
                                      tokens=vis_out or None, tokens_src="usage" if vis_out else None)
            self.db.update_message(uid, status="ok", error=None)
            self.record_usage(tid, uid, "chat", usage)
            # 校正：整包輸入 − 歷史各則 = 人設+記憶+摘要（含格式開銷與估算誤差）
            if usage.input_tokens:
                hist_tokens = sum(self.ctx.message_tokens(m) for m in history)
                if retrieval_text:
                    hist_tokens += estimate_message(retrieval_text)
                self.db.set_overhead(tid, max(usage.input_tokens - hist_tokens, 0), fixed.key, fixed.estimate)
            self.db.touch_thread(tid)
            await job.emit({"type": "done", "message": self.with_time(self.db.get_message(aid)),
                            "user_message": self.with_time(self.db.get_message(uid)),
                            "usage": {"input": usage.input_tokens, "cached": usage.cached_tokens,
                                      "output": usage.output_tokens,
                                      "cache_write": usage.cache_write_tokens, "retrieved": n_hits,
                                      "cost_usd": round(cost_usd(self.cfg, usage), 5)}})
        except Exception as e:  # noqa: BLE001
            log.exception("產生回覆失敗")
            msg = str(e) or e.__class__.__name__
            self.db.update_message(uid, status="failed", error=msg[:2000])
            await job.emit({"type": "error", "error": msg,
                            "user_message": self.with_time(self.db.get_message(uid))})

    def with_time(self, m: dict | None) -> dict | None:
        if m:
            m["local_time"] = self.ctx.local_time(m["created_at"]).strftime("%Y-%m-%d %H:%M")
        return m

    # ---- F5 + F11 ----
    async def maybe_truncate(self, tid: int, uid: int, job: Job | None = None) -> bool:
        thread = self.db.get_thread(tid)
        fixed = self.ctx.fixed_blocks(tid)
        history = self.db.context_messages(tid, thread["cut_message_id"], upto_id=uid)
        extra = self.cfg.retrieval.max_tokens if self.retrieval is not None else 0
        cut_id = self.ctx.plan_cut(self.ctx.overhead(thread, fixed), history, extra)
        if cut_id is None:
            return False
        removed = [m for m in history if m["id"] <= cut_id]
        if job:
            await job.emit({"type": "status", "state": "summarizing", "count": len(removed)})
        await self.summarize(tid, removed)
        self.db.set_cut(tid, cut_id)
        log.info("thread %s 截斷到訊息 %s（移除 %d 則）", tid, cut_id, len(removed))
        if self.retrieval is not None:
            if job:
                await job.emit({"type": "status", "state": "indexing"})
            await asyncio.to_thread(self.retrieval.index_history, tid)
        return True

    async def summarize(self, tid: int, removed: list[dict]):
        """把被砍掉的那塊交給模型摘要；太長就分段，每段各成一條摘要。全部成功才回傳。"""
        chunks = split_chunks(self.ctx, removed, self.cfg.context.summary_chunk_tokens)
        results = []
        for chunk in chunks:
            prev = self.ctx.summary_text(tid)
            if results:
                prev = (prev + "\n\n" if prev else "") + "\n\n".join(r[2] for r in results)
            msgs = [ChatMessage("system", SUMMARY_SYSTEM.replace("{name}", self.cfg.character_name))]
            if prev:
                msgs.append(ChatMessage("developer", "先前已經寫好的摘要（只用來銜接，不要重複）：\n\n" + prev[-12000:]))
            msgs.append(ChatMessage("user", "請摘要以下對話原文：\n\n" + transcript(self.ctx, chunk)))
            text, usage = await self._collect(msgs)
            self.record_usage(tid, None, "summary", usage)
            results.append((chunk[0], chunk[-1], text))
        for first, last, text in results:
            self.db.add_summary(tid, first["id"], last["id"], first["created_at"], last["created_at"], text)
        await self.condense_summaries(tid)

    async def condense_summaries(self, tid: int):
        """摘要區超過預算時，把最新一段以外的舊摘要合併成一段。"""
        budget = self.cfg.context.summary_budget_tokens
        if estimate_text(self.ctx.summary_text(tid)) <= budget:
            return
        rows = self.db.summaries(tid)
        if len(rows) < 2:
            return
        old = rows[:-1]
        body = "\n\n".join(f"### {r['from_time'][:10]} ～ {r['to_time'][:10]}\n{r['content']}" for r in old)
        limit = max(200, budget // 3)
        msgs = [ChatMessage("system", MERGE_SYSTEM.replace("{name}", self.cfg.character_name).format(limit=limit)),
                ChatMessage("user", "請合併以下摘要：\n\n" + body)]
        text, usage = await self._collect(msgs)
        self.record_usage(tid, None, "summary", usage)
        self.db.replace_summaries(tid, [r["id"] for r in old], old[0]["from_msg_id"], old[-1]["to_msg_id"],
                                  old[0]["from_time"], old[-1]["to_time"], text)

    async def _collect(self, msgs: list[ChatMessage]) -> tuple[str, Usage]:
        text, usage = "", Usage()
        async for ev in self.provider.stream(msgs, self.cfg.context.summary_reasoning_effort):
            if ev.type == "done":
                text, usage = ev.text, ev.usage or Usage()
        if not text.strip():
            raise ProviderError("摘要失敗：模型回覆是空的")
        return text.strip(), usage

    async def compact(self, tid: int) -> int:
        """手動把對話串截到門檻內（例如匯入很長的舊紀錄後）。回傳截斷次數。"""
        last = self.db.one("SELECT id FROM messages WHERE thread_id=? ORDER BY id DESC LIMIT 1", (tid,))
        if not last:
            return 0
        n = 0
        while await self.maybe_truncate(tid, last["id"]):
            n += 1
            if n > 50:
                break
        return n

    def record_usage(self, tid: int | None, uid: int | None, kind: str, u: Usage):
        self.db.add_usage(thread_id=tid, message_id=uid, kind=kind, model=self.provider.model_name,
                          created_at=now_utc(), input_tokens=u.input_tokens, cached_tokens=u.cached_tokens,
                          cache_write_tokens=u.cache_write_tokens, output_tokens=u.output_tokens,
                          reasoning_tokens=u.reasoning_tokens, cost_usd=cost_usd(self.cfg, u),
                          raw=json.dumps(u.raw, ensure_ascii=False))

    def usage_summary(self) -> dict[str, Any]:
        def agg(where: str = "", args: tuple = ()) -> dict:
            r = self.db.one(f"""SELECT COUNT(*) n, COALESCE(SUM(input_tokens),0) input,
                COALESCE(SUM(cached_tokens),0) cached, COALESCE(SUM(cache_write_tokens),0) cache_write,
                COALESCE(SUM(output_tokens),0) output, COALESCE(SUM(reasoning_tokens),0) reasoning,
                COALESCE(SUM(cost_usd),0) cost FROM usage {where}""", args)
            d = dict(r)
            d["cost"] = round(d["cost"], 4)
            return d
        tz = self.cfg.context.timezone
        # SQLite 沒有時區函式；台北固定 UTC+8、無夏令時間
        offset = "+8 hours" if tz == "Asia/Taipei" else "+0 hours"
        days = [dict(r) for r in self.db.q(f"""
            SELECT date(created_at, '{offset}') day, COUNT(*) n, SUM(input_tokens) input,
                   SUM(cached_tokens) cached, SUM(cache_write_tokens) cache_write,
                   SUM(output_tokens) output, ROUND(SUM(cost_usd), 4) cost
            FROM usage GROUP BY day ORDER BY day DESC LIMIT 60""")]
        months = [dict(r) for r in self.db.q(f"""
            SELECT strftime('%Y-%m', created_at, '{offset}') month, COUNT(*) n, ROUND(SUM(cost_usd), 4) cost
            FROM usage GROUP BY month ORDER BY month DESC""")]
        recent = [dict(r) for r in self.db.q("""
            SELECT u.id, u.thread_id, u.kind, u.created_at, u.input_tokens, u.cached_tokens,
                   u.cache_write_tokens, u.output_tokens, u.reasoning_tokens, ROUND(u.cost_usd, 5) cost
            FROM usage u ORDER BY u.id DESC LIMIT 50""")]
        return {"total": agg(), "chat": agg("WHERE kind='chat'"), "summary": agg("WHERE kind='summary'"),
                "days": days, "months": months, "recent": recent}
