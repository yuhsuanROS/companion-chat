"""FastAPI 入口。手機只負責顯示，所有組裝、存檔、API 呼叫都在這裡。"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
from dataclasses import asdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .chat import ChatService
from .config import Config, load_config
from .db import DB, BranchError
from .embed import Embedder
from .providers import Provider
from .retrieval import make_retrieval
from .summary import SummaryError

STATIC = Path(__file__).parent / "static"
ALLOWED_IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024


class NewThread(BaseModel):
    title: str = "新的對話"


class Rename(BaseModel):
    title: str


class SummaryEdit(BaseModel):
    content: str


class ContextSettings(BaseModel):
    upper_tokens: int | None = None   # 兩個都不給 = 回到 config.toml 的值
    lower_tokens: int | None = None


class ModelChoice(BaseModel):
    key: str | None = None            # 不給 = 回到 config.toml 的 [model]
    effort: str | None = None         # 不給 = 用那個選項的預設


class SendBody(BaseModel):
    content: str = ""
    images: list[str] = []


class EditBody(BaseModel):
    content: str = ""
    images: list[str] | None = None   # 不給 = 沿用原本的附圖


def create_app(cfg: Config | None = None, provider: Provider | None = None,
               embedder: Embedder | None = None) -> FastAPI:
    cfg = cfg or load_config()
    db = DB(cfg.db_path)
    retrieval = make_retrieval(cfg, db, embedder)
    service = ChatService(cfg, db, provider, retrieval)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        warm = None
        if retrieval is not None:
            # 開機時先在背景載入 embedding 模型、同步記憶與文件的索引，第一則訊息就不用等
            async def _warm():
                try:
                    await asyncio.to_thread(retrieval.sync_sources)
                except Exception:  # noqa: BLE001
                    logging.getLogger("retrieval").exception("建立索引失敗")
            warm = asyncio.create_task(_warm())
        yield
        if warm:
            warm.cancel()
        db.close()

    app = FastAPI(title=cfg.character_name, lifespan=lifespan)
    app.state.cfg, app.state.db, app.state.service = cfg, db, service

    def sse(job):
        async def gen():
            async for ev in job.follow():
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def thread_or_404(tid: int) -> dict:
        t = db.get_thread(tid)
        if not t:
            raise HTTPException(404, "找不到對話串")
        return t

    # ---- 對話串（F12）----
    @app.get("/api/threads")
    def list_threads():
        threads = db.list_threads()
        for t in threads:
            t["running"] = service.running(t["id"]) is not None
        return threads

    @app.post("/api/threads")
    def new_thread(body: NewThread):
        tid = db.create_thread(body.title.strip() or "新的對話")
        return db.get_thread(tid)

    @app.patch("/api/threads/{tid}")
    def rename_thread(tid: int, body: Rename):
        thread_or_404(tid)
        db.rename_thread(tid, body.title.strip() or "未命名")
        return db.get_thread(tid)

    @app.get("/api/threads/{tid}")
    def thread_info(tid: int):
        t = thread_or_404(tid)
        job = service.running(tid)
        t.update(running=job is not None, replying_to=job.user_message_id if job else None,
                 context_from=service.context_from(t), **service.context_info(tid))
        return t

    # ---- 訊息（F1）----
    @app.get("/api/threads/{tid}/messages")
    def messages(tid: int, before: int | None = None, after: int | None = None, limit: int = 50):
        """往前分頁用 before；after 則是目前選定的那一條上，這個編號之後的全部訊息（換版本後重新載入用）。"""
        thread_or_404(tid)
        if after is not None:
            return {"messages": service.view(db.context_messages(tid, after)), "has_more": False}
        limit = max(1, min(limit, 200))
        rows = db.page_messages(tid, before, limit + 1)
        has_more = len(rows) > limit
        return {"messages": service.view(rows[-limit:]), "has_more": has_more}

    def check_content(content: str, images: list[str]):
        if not content.strip() and not images:
            raise HTTPException(400, "訊息是空的")
        for name in images:
            if "/" in name or "\\" in name or not (cfg.images_dir / name).exists():
                raise HTTPException(400, f"找不到圖片 {name}")

    @app.post("/api/threads/{tid}/messages")
    async def send(tid: int, body: SendBody):
        thread_or_404(tid)
        check_content(body.content, body.images)
        if service.running(tid):
            raise HTTPException(409, "上一則還在回覆中")
        return sse(service.start(tid, service.add_user_message(tid, body.content, body.images)))

    # ---- 編輯、重新生成、切換版本：都是新增或改選，原本的訊息不動 ----
    def branchable(mid: int, role: str | None = None) -> dict:
        m = db.get_message(mid)
        if not m or (role and m["role"] != role):
            raise HTTPException(404, "找不到訊息")
        if service.running(m["thread_id"]):
            raise HTTPException(409, "回覆中，稍後再試")
        return m

    @app.post("/api/messages/{mid}/edit")
    async def edit_message(mid: int, body: EditBody):
        """把使用者訊息存成新版本，並從這裡重新產生回覆。"""
        m = branchable(mid, "user")
        images = m["images"] if body.images is None else body.images
        check_content(body.content, images)
        if not m["active"]:
            raise HTTPException(409, "這則訊息不在目前選定的對話裡")
        try:
            uid = service.add_user_message(m["thread_id"], body.content, images, parent_id=m["parent_id"])
        except BranchError as e:
            raise HTTPException(409, str(e))
        return sse(service.start(m["thread_id"], uid))

    @app.post("/api/messages/{mid}/regenerate")
    async def regenerate(mid: int):
        """替一則回覆多產生一個版本。"""
        m = branchable(mid, "assistant")
        prev = db.get_message(m["parent_id"]) if m["parent_id"] else None
        if not m["active"]:
            raise HTTPException(409, "這則訊息不在目前選定的對話裡")
        if not prev or prev["role"] != "user":
            raise HTTPException(400, "這則回覆前面沒有你的訊息，不能重新生成")
        if prev["id"] <= service.context_from(db.get_thread(m["thread_id"])):
            raise HTTPException(409, "這則訊息已經整理進摘要，不能再換版本")
        return sse(service.start(m["thread_id"], prev["id"], regenerate=True))

    @app.post("/api/messages/{mid}/select")
    async def select_version(mid: int):
        """改用這個版本，連同它後面原本的對話。回傳從這則開始的訊息。"""
        m = branchable(mid)
        try:
            db.select_version(mid)
        except BranchError as e:
            raise HTTPException(409, str(e))
        return {"messages": service.view(db.context_messages(m["thread_id"], m["parent_id"]))}

    @app.post("/api/messages/{mid}/retry")
    async def retry(mid: int):
        m = db.get_message(mid)
        if not m or m["role"] != "user":
            raise HTTPException(404, "找不到訊息")
        if m["status"] != "failed":
            raise HTTPException(400, "這則訊息沒有失敗")
        if db.last_message_id(m["thread_id"]) != mid:
            raise HTTPException(400, "只能重送最後一則訊息")
        if service.running(m["thread_id"]):
            raise HTTPException(409, "上一則還在回覆中")
        return sse(service.start(m["thread_id"], mid))

    @app.get("/api/threads/{tid}/stream")
    async def attach(tid: int):
        """手機斷線重連時接回進行中的串流。"""
        job = service.running(tid)
        if not job:
            raise HTTPException(404, "沒有進行中的回覆")
        return sse(job)

    @app.post("/api/threads/{tid}/compact")
    async def compact(tid: int):
        thread_or_404(tid)
        if service.running(tid):
            raise HTTPException(409, "回覆中，稍後再試")
        try:
            n = await service.compact(tid)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"摘要失敗，原文沒有變動：{e}")
        return {"truncations": n, "thread": db.get_thread(tid)}

    # ---- 摘要（F11）----
    @app.get("/api/threads/{tid}/summaries")
    def list_summaries(tid: int, all: bool = False):
        """all=true 連同已被取代的舊版本。"""
        thread_or_404(tid)
        return db.summaries(tid, include_superseded=all)

    def editable(sid: int) -> dict:
        try:
            s = service.summarizer.active(sid)
        except SummaryError as e:
            raise HTTPException(404, str(e))
        if service.running(s["thread_id"]):
            raise HTTPException(409, "回覆中，稍後再試")
        return s

    @app.put("/api/summaries/{sid}")
    async def edit_summary(sid: int, body: SummaryEdit):
        editable(sid)
        try:
            return db.get_summary(service.summarizer.edit(sid, body.content))
        except SummaryError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/summaries/{sid}/rebuild")
    async def rebuild_summary(sid: int):
        """從原文重寫（會呼叫摘要模型）。"""
        editable(sid)
        try:
            ids = await service.rebuild_summary(sid)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"重寫失敗，沿用原本的摘要：{e}")
        return [db.get_summary(i) for i in ids]

    # ---- 每輪實際送出的內容 ----
    @app.get("/api/threads/{tid}/requests")
    def list_requests(tid: int, limit: int = 30):
        thread_or_404(tid)
        return db.list_requests(tid, max(1, min(limit, 200)))

    @app.get("/api/requests/{rid}")
    def request_detail(rid: int):
        r = service.request_detail(rid)
        if not r:
            raise HTTPException(404, "找不到這次請求")
        return r

    # ---- 圖片（F13）----
    @app.post("/api/uploads")
    async def upload(file: UploadFile = File(...)):
        ext = Path(file.filename or "").suffix.lower() or ".jpg"
        if ext not in ALLOWED_IMAGE:
            raise HTTPException(400, "只接受 png / jpg / webp / gif")
        data = await file.read()
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(400, "圖片超過 20MB")
        name = f"{secrets.token_hex(8)}{'.jpg' if ext == '.jpeg' else ext}"
        (cfg.images_dir / name).write_bytes(data)
        return {"name": name}

    @app.get("/api/images/{name}")
    def image(name: str):
        path = (cfg.images_dir / name).resolve()
        if path.parent != cfg.images_dir.resolve() or not path.exists():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    # ---- 用量（F10）----
    @app.get("/api/usage")
    def usage():
        return service.usage_summary()

    # ---- 人設與記憶狀態（F6，唯讀檢視）----
    @app.get("/api/config")
    def config_status():
        return {"character_name": cfg.character_name, "model": cfg.model.name, "provider": cfg.model.provider,
                "persona_file": str(cfg.persona_file), "persona_chars": len(service.ctx.persona()),
                "core_memory_files": [str(p) for p in cfg.core_memory_files],
                "core_memory_chars": len(service.ctx.memories()),
                "retrieval": retrieval.stats() if retrieval else None,
                "limits": asdict(service.limits)}

    # ---- 上下文門檻 ----
    @app.get("/api/settings/context")
    def get_context_settings():
        return service.context_settings()

    @app.put("/api/settings/context")
    async def put_context_settings(body: ContextSettings):
        if (body.upper_tokens is None) != (body.lower_tokens is None):
            raise HTTPException(400, "上限和截斷後的長度要一起設定")
        if service.busy():
            raise HTTPException(409, "有回覆或摘要正在產生，稍後再試")
        try:
            return service.set_context(body.upper_tokens, body.lower_tokens)
        except ValueError as e:
            raise HTTPException(400, str(e))

    # ---- 模型與推理強度 ----
    @app.get("/api/settings/model")
    def get_model_settings():
        return service.model_settings()

    @app.put("/api/settings/model")
    async def put_model_settings(body: ModelChoice):
        if service.busy():
            raise HTTPException(409, "有回覆或摘要正在產生，稍後再試")
        try:
            return service.set_model(body.key, body.effort)
        except ValueError as e:
            raise HTTPException(400, str(e))

    # ---- 前端 ----
    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/sw.js")
    def sw():
        return FileResponse(STATIC / "sw.js", media_type="text/javascript",
                            headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main():
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
