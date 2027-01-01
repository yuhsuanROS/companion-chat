"""產生回覆的流程：截斷與摘要（F5/F11）→ 組裝（F4）→ 串流（F8）→ 存檔（F2）→ 用量（F10）。

摘要、檢索、建索引都是輔助：失敗時記錄下來、照常回覆，不會擋住聊天。
產生回覆在背景 task 裡跑，手機斷線也會跑完並存檔；手機重新連上時可以接回串流。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

import httpx

from .budget import PRESETS, BudgetError, ceiling, check_thresholds, compute_limits, cost_usd
from .config import Config, ModelConfig
from .context import ContextBuilder, FixedBlocks
from .db import DB, now_utc
from .providers import ChatMessage, ContextLengthError, Provider, ProviderError, Usage, fit_effort, make_provider
from .retrieval import RetrievalIndex
from .summary import Summarizer
from .tokens import estimate_message

log = logging.getLogger("chat")

@dataclass
class Job:
    thread_id: int
    user_message_id: int
    regenerate: bool = False      # 這則已經有回覆，要多產生一個版本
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


@dataclass
class Prepared:
    """一次請求要送出的內容，以及怎麼組成的。"""
    messages: list[ChatMessage]
    layout: list[dict]
    fixed: FixedBlocks
    history: list[dict]
    sizes: list[int]          # history 各則的 token 數（已校正）
    overhead: int             # 人設＋核心記憶＋摘要（已校正）
    retrieval_tokens: int
    retrieval_estimate: int   # 校正前的估算
    estimate: int
    blocks: dict[str, int]
    chunk_ids: list[int]
    omitted: dict | None


def digest(messages: list[ChatMessage]) -> str:
    h = hashlib.sha256()
    for m in messages:
        for part in (m.role, m.text, *(i.b64 for i in m.images)):
            h.update(part.encode("utf-8") + b"\0")
        h.update(b"\1")
    return h.hexdigest()


class ChatService:
    def __init__(self, cfg: Config, db: DB, provider: Provider | None = None,
                 retrieval: "RetrievalIndex | None" = None,
                 summary_provider: Provider | None = None):
        self.cfg = cfg
        self.db = db
        self.retrieval = retrieval
        self.ctx = ContextBuilder(cfg, db)
        self.defaults = (cfg.context.upper_tokens, cfg.context.lower_tokens)   # config.toml 的值
        self.options = {"default": cfg.model, **cfg.options}    # 介面上可以選的模型；default 是 config.toml 的 [model]
        self.model_key = "default"
        if provider is None:      # 有指定 provider（測試）時，就不套用介面上選過的模型
            self._restore_model()
            provider = make_provider(cfg.model, cfg.spec(cfg.model.name))
            if cfg.summary_model and summary_provider is None:
                summary_provider = make_provider(cfg.summary_model, cfg.spec(cfg.summary_model.name))
        self.provider = provider
        self._load_thresholds()
        self.limits = compute_limits(cfg)
        self.summary_provider = summary_provider or provider
        self.summarizer = Summarizer(cfg, db, self.ctx, self.summary_provider, self.limits.summary,
                                     lambda tid, u, status: self.record_usage(tid, None, "summary", u, status))
        self._locks: dict[int, asyncio.Lock] = {}
        if self.limits.capacity is None:
            log.warning("不知道模型 %s 的 context window，只用 upper_tokens 當上限。"
                        "可在 config.toml 加上 [models.\"%s\"]", cfg.model.name, cfg.model.name)
        self.jobs: dict[int, Job] = {}
        self._tasks: set[asyncio.Task] = set()

    def busy(self) -> bool:
        """有回覆或摘要正在進行。這時不能換模型或改門檻，不然用量會記到別的模型上。"""
        return any(not j.done for j in self.jobs.values()) or any(x.locked() for x in self._locks.values())

    def running(self, thread_id: int) -> Job | None:
        job = self.jobs.get(thread_id)
        return job if job and not job.done else None

    # ---- 對外入口 ----
    def start(self, thread_id: int, user_message_id: int, regenerate: bool = False) -> Job:
        """regenerate：原本的回覆留著，新的完整收到後才換過去；失敗就維持原狀。"""
        if self.running(thread_id):
            raise RuntimeError("這條對話串正在產生回覆")
        if not regenerate:
            self.db.update_message(user_message_id, status="pending", error=None)
        job = Job(thread_id, user_message_id, regenerate)
        self.jobs[thread_id] = job
        task = asyncio.create_task(self._run(job))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    def add_user_message(self, tid: int, content: str, images: list[str], parent_id: int | None = None) -> int:
        """先寫入再呼叫 API（F2）。給 parent_id 就是編輯出來的新版本。"""
        uid = self.db.add_message(tid, "user", content, images, status="pending", parent_id=parent_id)
        self.db.update_message(uid, tokens=self.ctx.estimate_message(self.db.get_message(uid)), tokens_src="estimate")
        self.db.touch_thread(tid)
        return uid

    # ---- 主要流程 ----
    async def _run(self, job: Job):
        tid, uid = job.thread_id, job.user_message_id
        try:
            await job.emit({"type": "status", "state": "preparing", "regenerate": job.regenerate,
                            "user_message": self.view([self.db.get_message(uid)])[0]})
            for attempt in range(2):
                await self.maybe_truncate(tid, uid, job)
                await self._index_history(tid, job)
                prep = await self._assemble(tid, uid, job)
                rid = self._save_request(tid, uid, prep)
                started = False
                try:
                    await job.emit({"type": "status", "state": "thinking"})
                    final_text, usage = "", None
                    async for ev in self.provider.stream(prep.messages):
                        if ev.type == "delta":
                            started = True
                            await job.emit({"type": "delta", "text": ev.text})
                        elif ev.type == "reasoning_delta":
                            await job.emit({"type": "reasoning", "text": ev.text})
                        elif ev.type == "done":
                            final_text, usage = ev.text, ev.usage or Usage()
                    if usage is None:
                        raise ProviderError("沒有收到完成事件")
                    if not final_text.strip():
                        raise ProviderError("模型回覆是空的", usage)
                    break
                except Exception as e:
                    spent = getattr(e, "usage", None)
                    usage_id = (self.record_usage(tid, uid, "chat", spent, "failed")
                                if spent and spent.input_tokens else None)
                    self.db.finish_request(rid, "failed", str(e)[:2000], usage_id)
                    if (isinstance(e, ContextLengthError) and attempt == 0 and not started
                            and self._shrink(tid, prep)):
                        log.warning("模型回報輸入過長（估計 %d），縮短後重試", prep.estimate)
                        continue
                    raise

            # 回覆完整收到才寫入（不留半截）
            vis_out = max(usage.output_tokens - usage.reasoning_tokens, 0)
            aid = self.db.add_message(tid, "assistant", final_text,
                                      tokens=vis_out or None, tokens_src="usage" if vis_out else None,
                                      parent_id=uid)
            self.db.update_message(uid, status="ok", error=None)
            self.db.finish_request(rid, "ok", usage_id=self.record_usage(tid, uid, "chat", usage))
            if usage.input_tokens:   # 用實際數字校正本地估算
                self.db.set_token_scale(tid, self.ctx.calibrate(usage.input_tokens, prep.history,
                                                                prep.fixed.estimate + prep.retrieval_estimate))
            self.db.touch_thread(tid)
            user_message, message = self.view([self.db.get_message(uid), self.db.get_message(aid)])
            await job.emit({"type": "done", "message": message, "user_message": user_message,
                            "context_from": self.context_from(self.db.get_thread(tid)),
                            "usage": {"input": usage.input_tokens, "cached": usage.cached_tokens,
                                      "output": usage.output_tokens,
                                      "cache_write": usage.cache_write_tokens, "retrieved": len(prep.chunk_ids),
                                      "cost_usd": round(self._cost(self.cfg.model, usage), 5)},
                            "request_id": rid})
        except Exception as e:  # noqa: BLE001
            if isinstance(e, BudgetError):
                log.warning("%s", e)
            else:
                log.exception("產生回覆失敗")
            msg = str(e) or e.__class__.__name__
            if not job.regenerate:
                self.db.update_message(uid, status="failed", error=msg[:2000])
            await job.emit({"type": "error", "error": msg, "regenerate": job.regenerate,
                            "user_message": self.view([self.db.get_message(uid)])[0]})

    @staticmethod
    def context_from(thread: dict) -> int:
        """id 大於這個值的訊息，原文還在上下文裡，也才能編輯、重新生成或切換版本。"""
        return max(thread["cut_message_id"], thread["omit_message_id"])

    def view(self, messages: list[dict]) -> list[dict]:
        """補上畫面要用的欄位：當地時間、是否在上下文裡、有哪些版本。全部要在同一條對話串。"""
        if not messages:
            return []
        start = self.context_from(self.db.get_thread(messages[0]["thread_id"]))
        versions = self.db.versions(messages)
        for m in messages:
            m["local_time"] = self.ctx.local_time(m["created_at"]).strftime("%Y-%m-%d %H:%M")
            m["in_context"] = m["id"] > start
            m["versions"] = versions[m["id"]]
        return messages

    # ---- 模型與推理強度（介面上可以選）----
    def _pick_model(self, key: str, effort: str | None) -> ModelConfig:
        if key not in self.options:
            raise ValueError(f"沒有這個模型選項：{key}")
        model = self.options[key]
        if effort is None or effort == model.reasoning_effort:
            return model
        if effort not in self.cfg.spec(model.name).reasoning_efforts:
            raise ValueError(f"{model.name} 不支援推理強度 {effort}")
        return replace(model, reasoning_effort=effort)

    def _restore_model(self):
        saved = self.db.get_setting("model")
        if not saved:
            return
        try:
            self.cfg.model = self._pick_model(saved["key"], saved.get("effort"))
            self.model_key = saved["key"]
        except (ValueError, KeyError, TypeError) as e:
            log.warning("介面上選的模型已經不能用，改用 config.toml 的 [model]：%s", e)

    def model_settings(self) -> dict:
        def info(key: str, m: ModelConfig) -> dict:
            spec = self.cfg.spec(m.name)
            efforts = spec.reasoning_efforts
            return {"key": key, "name": m.name, "label": spec.label or m.name,
                    "service": httpx.URL(m.base_url).host if m.provider != "fake" else "", "efforts": efforts,
                    "effort": fit_effort(m.reasoning_effort, efforts) if efforts else None,
                    "missing_key": m.missing_key, "input": spec.input, "output": spec.output}
        options = [info(k, m) for k, m in self.options.items()]
        current = info(self.model_key, self.cfg.model)
        return {"options": options, "key": self.model_key, "effort": current["effort"],
                "custom": self.db.get_setting("model") is not None,
                "summary_model": self.cfg.summary_model.name if self.cfg.summary_model else None}

    def set_model(self, key: str | None, effort: str | None = None) -> dict:
        """換模型，下一輪生效。對話、摘要和記憶都沿用。key 給 None 就回到 config.toml 的 [model]。"""
        model = self._pick_model(key or "default", effort)
        if model.missing_key:
            raise ValueError(f"要先在伺服器設定環境變數 {model.missing_key}，再重新啟動")
        provider = make_provider(model, self.cfg.spec(model.name))
        compute_limits(replace(self.cfg, model=model))      # 放不下就在這裡拋出例外，什麼都還沒改
        if self.summary_provider is self.provider:
            self.summary_provider = provider
        self.cfg.model, self.provider, self.model_key = model, provider, key or "default"
        self.db.set_setting("model", {"key": key, "effort": effort} if key else None)
        self._load_thresholds()
        self.limits = compute_limits(self.cfg)
        self.summarizer.configure(self.summary_provider, self.limits.summary)
        return self.model_settings()

    # ---- 上下文門檻（介面上可以改）----
    def _load_thresholds(self):
        """套用介面上存的門檻；沒有、或目前的模型放不下，就用 config.toml 的值。"""
        upper, lower = self.defaults
        saved = self.db.get_setting("context")
        if saved:
            try:
                check_thresholds(self.cfg, saved["upper_tokens"], saved["lower_tokens"])
                upper, lower = saved["upper_tokens"], saved["lower_tokens"]
            except (ValueError, KeyError, TypeError) as e:
                log.warning("介面上設定的上下文門檻不適用目前的模型，改用 config.toml 的值：%s", e)
        self.cfg.context = replace(self.cfg.context, upper_tokens=upper, lower_tokens=lower)

    def context_settings(self) -> dict:
        c = self.cfg.context
        upper, lower = c.upper_tokens, c.lower_tokens
        return {"upper_tokens": upper, "lower_tokens": lower,
                "default": {"upper_tokens": self.defaults[0], "lower_tokens": self.defaults[1]},
                "custom": self.db.get_setting("context") is not None, "max_upper": ceiling(self.cfg),
                "presets": [p for p in PRESETS if (ceiling(self.cfg) or 10**9) >= p["upper_tokens"]],
                "limits": asdict(self.limits)}

    def set_context(self, upper: int | None, lower: int | None) -> dict:
        """改門檻，下一輪生效。都給 None 就回到 config.toml 的值。截斷是在下一輪送出前做，不會動到原文。"""
        if upper is None and lower is None:
            self.db.set_setting("context", None)
            upper, lower = self.defaults
        else:
            check_thresholds(self.cfg, upper, lower)
            self.db.set_setting("context", {"upper_tokens": upper, "lower_tokens": lower})
        self.cfg.context = replace(self.cfg.context, upper_tokens=upper, lower_tokens=lower)
        self.limits = compute_limits(self.cfg)
        self.summarizer.budget = self.limits.summary
        return self.context_settings()

    # ---- 組裝（F4）----
    def _fixed(self, tid: int) -> FixedBlocks:
        return self.ctx.fixed_blocks(tid, self.limits.summary * 2)

    def _window(self, thread: dict, uid: int) -> list[dict]:
        """目前會送出的原文：截斷點（或暫時略過的位置）之後，到本輪訊息為止。"""
        return self.db.context_messages(thread["id"], self.context_from(thread), upto_id=uid)

    def _measure(self, thread: dict, fixed: FixedBlocks, history: list[dict]) -> tuple[float, int, list[int]]:
        """回傳（校正倍率、固定區塊的 token 數、歷史各則的 token 數）。"""
        scale = self.ctx.scale(thread)
        return scale, round(fixed.estimate * scale), [self.ctx.message_tokens(m, scale) for m in history]

    def context_info(self, tid: int) -> dict:
        """給畫面顯示：目前的長度與預算、摘要狀態。"""
        thread, fixed = self.db.get_thread(tid), self._fixed(tid)
        history = self.db.context_messages(tid, self.context_from(thread))
        _, overhead, sizes = self._measure(thread, fixed, history)
        return {"context_estimate": overhead + sum(sizes), "upper_tokens": self.limits.soft,
                "lower_tokens": self.limits.target, "limits": asdict(self.limits),
                "summaries": self.db.summaries(tid)}

    async def _assemble(self, tid: int, uid: int, job: Job | None) -> Prepared:
        lim = self.limits
        correction = 0     # 準確計數比估算多出的部分
        while True:
            thread, fixed = self.db.get_thread(tid), self._fixed(tid)
            history = self._window(thread, uid)
            scale, overhead, sizes = self._measure(thread, fixed, history)
            overhead += correction
            current = history[-1]
            if overhead + sizes[-1] > lim.hard:
                if overhead > lim.hard // 2:
                    raise BudgetError(f"人設、核心記憶與摘要約 {overhead:,} tokens，加上本輪訊息超過輸入上限 "
                                      f"{lim.hard:,}。請縮短人設或核心記憶，或換成視窗較大的模型")
                raise BudgetError(f"這則訊息約 {sizes[-1]:,} tokens，超過輸入上限 {lim.hard:,}，請分成幾則送出")
            if overhead + sum(sizes) > lim.hard:
                # 摘要還沒寫成，但已經到硬上限：先不送最舊的一段，之後補摘要
                omit = self.ctx.plan_cut(overhead, history, sizes, lim.hard, lim.target, lim.retrieval)
                self.db.set_omit(tid, omit)
                log.warning("thread %s 暫時略過到訊息 %s，等待補摘要", tid, omit)
                continue

            text, chunk_ids = await self._retrieve(history, fixed, lim.hard - overhead - sum(sizes), job)
            retrieval_estimate = estimate_message(text) if text else 0
            retrieval_tokens = round(retrieval_estimate * scale)
            layout = [{"type": "blob", "name": name, "role": m.role, "hash": self.db.put_blob(m.text)}
                      for name, m in zip([n for n, size in fixed.sizes.items() if size], fixed.messages)]
            messages = list(fixed.messages)
            omitted = None
            if thread["omit_message_id"] > thread["cut_message_id"]:
                skipped = self.db.context_messages(tid, thread["cut_message_id"], thread["omit_message_id"])
                omitted = {"from": skipped[0]["id"], "to": skipped[-1]["id"], "count": len(skipped)}
                a, b = (self.ctx.local_time(skipped[i]["created_at"]).strftime("%Y-%m-%d %H:%M") for i in (0, -1))
                note = f"（系統註記：{a} 到 {b} 的 {len(skipped)} 則對話還沒整理好，這次暫時沒有載入。）"
                messages.append(ChatMessage("developer", note))
                layout.append({"type": "blob", "name": "note", "role": "developer", "hash": self.db.put_blob(note)})
            past = [self.ctx.to_chat(m) for m in history[:-1]]
            # 斷點 B：[4] 的結尾（最後一則使用者訊息；斷點要掛在 input_text 上，角色的回覆是 output_text）
            for cm in reversed(past):
                if cm.role == "user":
                    cm.cache_breakpoint = True
                    break
            messages += past
            if past:
                layout.append({"type": "messages", "from": history[0]["id"], "to": history[-2]["id"]})
            if text:     # [5] 每輪都不同，放在斷點之後
                messages.append(ChatMessage("developer", text))
                layout.append({"type": "blob", "name": "retrieval", "role": "developer",
                               "hash": self.db.put_blob(text)})
            messages.append(self.ctx.to_chat(current))
            layout.append({"type": "messages", "from": current["id"], "to": current["id"]})
            estimate = overhead + sum(sizes) + retrieval_tokens
            prep = Prepared(messages, layout, fixed, history, sizes, overhead, retrieval_tokens, retrieval_estimate,
                            estimate, {**{k: round(v * scale) for k, v in fixed.sizes.items()}, 
                                       "recent": sum(sizes[:-1]), "retrieval": retrieval_tokens,
                                       "current": sizes[-1]}, chunk_ids, omitted)
            if correction or estimate < min(lim.soft, int(lim.hard * 0.95)):
                return prep
            exact = await self._count(messages)
            if exact is None or exact <= lim.hard:
                if exact is not None:
                    prep.estimate = exact
                return prep
            correction = exact - estimate   # 估得太低：用準確數字再排一次

    async def _count(self, messages: list[ChatMessage]) -> int | None:
        """接近上限時才向 API 要準確的 token 數；不支援或失敗就沿用估算。"""
        count = getattr(self.provider, "count_tokens", None)
        if count is None:
            return None
        try:
            return await count(messages)
        except Exception as e:  # noqa: BLE001
            log.warning("無法取得準確的 token 數，沿用估算：%s", e)
            return None

    async def _retrieve(self, history: list[dict], fixed: FixedBlocks, room: int,
                        job: Job | None) -> tuple[str, list[int]]:
        max_tokens = min(self.limits.retrieval, room - 10)
        if self.retrieval is None or max_tokens < 50:
            return "", []
        if job:
            await job.emit({"type": "status", "state": "retrieving"})
        prev_reply = next((m["content"] for m in reversed(history[:-1]) if m["role"] == "assistant"), "")
        query = f"{prev_reply}\n{history[-1]['content']}".strip()
        already = f"{self.ctx.persona()}\n{self.ctx.memories()}"
        try:
            await asyncio.to_thread(self.retrieval.sync_sources)
            text, hits = await asyncio.to_thread(self.retrieval.build_block, query, self.ctx.local_time,
                                                 max_tokens, already)
        except Exception:  # noqa: BLE001
            log.exception("檢索失敗，這一輪不放檢索片段")
            return "", []
        return text, [h.chunk_id for h in hits]

    async def _index_history(self, tid: int, job: Job | None = None):
        thread = self.db.get_thread(tid)
        if self.retrieval is None or thread["indexed_upto_id"] >= thread["cut_message_id"]:
            return
        if job:
            await job.emit({"type": "status", "state": "indexing"})
        try:
            await asyncio.to_thread(self.retrieval.index_history, tid)
        except Exception:  # noqa: BLE001
            log.exception("建立舊對話索引失敗，下一輪再試")

    def _shrink(self, tid: int, prep: Prepared) -> bool:
        """模型說輸入太長：把要送的原文再縮短約三成。"""
        limit = int(prep.estimate * 0.7)
        omit = self.ctx.plan_cut(prep.overhead, prep.history, prep.sizes, limit, int(limit * 0.8),
                                 prep.retrieval_tokens)
        if omit is None:
            return False
        self.db.set_omit(tid, omit)
        return True

    # ---- 每輪實際送出的內容 ----
    def _save_request(self, tid: int, uid: int, p: Prepared) -> int:
        return self.db.add_request(
            thread_id=tid, message_id=uid, created_at=now_utc(), model=self.provider.model_name, status="pending",
            estimate=p.estimate, blocks=p.blocks, limits=asdict(self.limits), layout=p.layout,
            summary_ids=p.fixed.summary_ids, chunk_ids=p.chunk_ids, omitted=p.omitted, digest=digest(p.messages))

    def request_detail(self, request_id: int) -> dict | None:
        """重建某一輪送出的完整內容。verified 表示和當時的雜湊一致。"""
        r = self.db.get_request(request_id)
        if not r:
            return None
        messages, items = [], []
        for part in r.pop("layout"):
            if part["type"] == "blob":
                m = ChatMessage(part["role"], self.db.get_blob(part["hash"]))
                messages.append(m)
                items.append({"block": part["name"], "role": m.role, "text": m.text, "images": []})
            else:
                for row in self.db.messages_between(r["thread_id"], part["from"], part["to"]):
                    m = self.ctx.to_chat(row)
                    messages.append(m)
                    items.append({"block": "current" if row["id"] == r["message_id"] else "recent",
                                  "role": m.role, "text": m.text, "message_id": row["id"],
                                  "images": row["images"] if m.images else []})
        r["verified"] = digest(messages) == r["digest"]
        r["messages"] = items
        return r

    # ---- 截斷與摘要（F5 + F11）----
    def _summary_paused(self, thread: dict) -> bool:
        """連續失敗三次以上就隔一段時間再試，免得每輪都多等一次。"""
        n = thread["summary_fails"]
        if n < 3 or not thread["summary_failed_at"]:
            return False
        wait = min(5 * 2 ** (n - 3), 60) * 60
        failed = datetime.fromisoformat(thread["summary_failed_at"])
        return (datetime.now(timezone.utc) - failed).total_seconds() < wait

    async def maybe_truncate(self, tid: int, uid: int, job: Job | None = None, strict: bool = False) -> bool:
        """需要時把較舊的原文換成摘要。回傳截斷點是否有移動。

        摘要失敗時，strict=False 只記錄下來，讓聊天繼續；strict=True（手動執行）會拋出例外。
        """
        async with self._locks.setdefault(tid, asyncio.Lock()):
            thread = self.db.get_thread(tid)
            if not strict and self._summary_paused(thread):
                return False
            cut = thread["cut_message_id"]
            window = self._window(thread, uid)
            _, overhead, sizes = self._measure(thread, self._fixed(tid), window)
            upto = self.ctx.plan_cut(overhead, window, sizes, self.limits.soft, self.limits.target,
                                     self.limits.retrieval)
            if upto is None and thread["omit_message_id"] > cut:
                upto = thread["omit_message_id"]      # 之前略過、還沒補摘要的部分
            if upto is None:
                return False
            removed = self.db.context_messages(tid, cut, upto)

            async def progress(count: int):
                if job:
                    await job.emit({"type": "status", "state": "summarizing", "count": count})
            try:
                await self.summarizer.extend(tid, removed, cut, progress)
                self.db.set_summary_failure(tid, None)
                log.info("thread %s 截斷到訊息 %s（移除 %d 則）", tid, upto, len(removed))
            except Exception as e:  # noqa: BLE001
                log.warning("thread %s 摘要失敗，原文保留：%s", tid, e)
                self.db.set_summary_failure(tid, str(e) or e.__class__.__name__)
                if strict:
                    raise
                return self.db.get_thread(tid)["cut_message_id"] != cut
            await self._condense(tid)
            return True

    async def _condense(self, tid: int):
        try:
            await self.summarizer.condense(tid)
        except Exception as e:  # noqa: BLE001
            log.warning("thread %s 壓縮舊摘要失敗，沿用原本的摘要：%s", tid, e)

    async def compact(self, tid: int) -> int:
        """手動把對話串截到門檻內（例如匯入很長的舊紀錄後）。回傳截斷次數。"""
        last = self.db.last_message_id(tid)
        if not last:
            return 0
        n = 0
        while n < 50 and await self.maybe_truncate(tid, last, strict=True):
            n += 1
        await self._index_history(tid)
        return n

    async def rebuild_summary(self, summary_id: int) -> list[int]:
        s = self.summarizer.active(summary_id)
        async with self._locks.setdefault(s["thread_id"], asyncio.Lock()):
            ids = await self.summarizer.rebuild(summary_id)
            await self._condense(s["thread_id"])
            return ids

    # ---- 用量（F10）----
    def _cost(self, model, u: Usage) -> float:
        return cost_usd(self.cfg.spec(model.name), u, model.ttl_12h)

    def record_usage(self, tid: int | None, uid: int | None, kind: str, u: Usage, status: str = "ok") -> int:
        summary = kind == "summary"
        provider = self.summary_provider if summary else self.provider
        model = (self.cfg.summary_model or self.cfg.model) if summary else self.cfg.model
        return self.db.add_usage(
            thread_id=tid, message_id=uid, kind=kind, model=provider.model_name, created_at=now_utc(),
            input_tokens=u.input_tokens, cached_tokens=u.cached_tokens, cache_write_tokens=u.cache_write_tokens,
            output_tokens=u.output_tokens, reasoning_tokens=u.reasoning_tokens, cost_usd=self._cost(model, u),
            raw=json.dumps(u.raw, ensure_ascii=False), status=status)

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
