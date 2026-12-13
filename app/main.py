"""FastAPI 入口。手機只負責顯示，所有組裝、存檔、API 呼叫都在這裡。"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .chat import ChatService
from .config import Config, load_config
from .db import DB
from .embed import Embedder
from .providers import Provider, make_provider
from .retrieval import make_retrieval

STATIC = Path(__file__).parent / "static"
ALLOWED_IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024


class NewThread(BaseModel):
    title: str = "新的對話"


class Rename(BaseModel):
    title: str


class SendBody(BaseModel):
    content: str = ""
    images: list[str] = []


def create_app(cfg: Config | None = None, provider: Provider | None = None,
               embedder: Embedder | None = None) -> FastAPI:
    cfg = cfg or load_config()
    db = DB(cfg.db_path)
    retrieval = make_retrieval(cfg, db, embedder)
    service = ChatService(cfg, db, provider or make_provider(cfg), retrieval)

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
        fixed = service.ctx.fixed_blocks(tid)
        hist = db.context_messages(tid, t["cut_message_id"])
        est = service.ctx.overhead(t, fixed) + sum(service.ctx.message_tokens(m) for m in hist)
        t.update(running=service.running(tid) is not None, summaries=db.summaries(tid),
                 context_estimate=est, upper_tokens=cfg.context.upper_tokens,
                 lower_tokens=cfg.context.lower_tokens)
        return t

    # ---- 訊息（F1）----
    @app.get("/api/threads/{tid}/messages")
    def messages(tid: int, before: int | None = None, limit: int = 50):
        t = thread_or_404(tid)
        limit = max(1, min(limit, 200))
        rows = db.page_messages(tid, before, limit + 1)
        has_more = len(rows) > limit
        rows = rows[-limit:]
        for m in rows:
            m["in_context"] = m["id"] > t["cut_message_id"]
            m["local_time"] = service.ctx.local_time(m["created_at"]).strftime("%Y-%m-%d %H:%M")
        return {"messages": rows, "has_more": has_more}

    @app.post("/api/threads/{tid}/messages")
    async def send(tid: int, body: SendBody):
        thread_or_404(tid)
        if not body.content.strip() and not body.images:
            raise HTTPException(400, "訊息是空的")
        for name in body.images:
            if "/" in name or "\\" in name or not (cfg.images_dir / name).exists():
                raise HTTPException(400, f"找不到圖片 {name}")
        if service.running(tid):
            raise HTTPException(409, "上一則還在回覆中")
        # 先寫入再呼叫 API（F2）
        uid = db.add_message(tid, "user", body.content, body.images, status="pending")
        msg = db.get_message(uid)
        msg["tokens"] = service.ctx.message_tokens(msg)
        db.update_message(uid, tokens=msg["tokens"], tokens_src="estimate")
        db.touch_thread(tid)
        return sse(service.start(tid, uid))

    @app.post("/api/messages/{mid}/retry")
    async def retry(mid: int):
        m = db.get_message(mid)
        if not m or m["role"] != "user":
            raise HTTPException(404, "找不到訊息")
        if m["status"] != "failed":
            raise HTTPException(400, "這則訊息沒有失敗")
        last = db.one("SELECT id FROM messages WHERE thread_id=? ORDER BY id DESC LIMIT 1", (m["thread_id"],))
        if last["id"] != mid:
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
        n = await service.compact(tid)
        return {"truncations": n, "thread": db.get_thread(tid)}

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
                "upper_tokens": cfg.context.upper_tokens, "lower_tokens": cfg.context.lower_tokens}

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
