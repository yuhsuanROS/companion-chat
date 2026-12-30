"""維運工具：匯出、備份、預先截斷。

  python -m app.tools export <輸出資料夾> [--thread N]   # 每條對話串各輸出一份 .md 和 .json
  python -m app.tools backup <備份資料夾>                 # SQLite 線上備份 + 複製圖片
  python -m app.tools compact <對話串編號>                # 把太長的對話串先截斷並摘要（會呼叫 API）
  python -m app.tools summaries <對話串編號> [--all]      # 列出摘要；--all 連同已被取代的版本
  python -m app.tools rebuild-summary <摘要編號>          # 從原文重寫一段摘要（會呼叫 API）
  python -m app.tools edit-summary <摘要編號> <文字檔>    # 用檔案內容修正一段摘要
  python -m app.tools threads                            # 列出對話串
  python -m app.tools reindex                            # 重建檢索索引
  python -m app.tools search "查詢文字"                  # 試查檢索結果（調參數用）
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

from .config import load_config
from .context import ContextBuilder
from .db import DB


def _safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", name).strip("_")[:60] or "thread"


def pairs(messages: list[dict]) -> list[dict]:
    """依原本順序配成「使用者 → 角色」的一組；連續同一方的訊息合併。給日後微調用。"""
    turns: list[dict] = []
    for m in messages:
        if turns and turns[-1]["role"] == m["role"]:
            turns[-1]["content"] += "\n\n" + m["content"]
            turns[-1]["images"] += m["images"]
        else:
            turns.append({"role": m["role"], "content": m["content"], "images": list(m["images"]),
                          "created_at": m["created_at"]})
    out, pending = [], None
    for t in turns:
        if t["role"] == "user":
            pending = t
        elif pending is not None:
            out.append({"user": pending, "assistant": t})
            pending = None
    return out


def export(out_dir: Path, thread_id: int | None = None):
    cfg = load_config()
    db = DB(cfg.db_path)
    ctx = ContextBuilder(cfg, db)
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = [db.get_thread(thread_id)] if thread_id else db.list_threads()
    for t in threads:
        msgs = [m for m in db.all_messages(t["id"]) if m["status"] == "ok" or m["role"] == "assistant"]
        base = out_dir / f"{t['id']:03d}_{_safe(t['title'])}"
        lines = [f"# {t['title']}", ""]
        for m in msgs:
            who = "我" if m["role"] == "user" else cfg.character_name
            when = ctx.local_time(m["created_at"]).strftime("%Y-%m-%d %H:%M")
            lines.append(f"**{who}** · {when}")
            lines.append("")
            lines.append(m["content"])
            for img in m["images"]:
                lines.append(f"![]({cfg.images_dir / img})")
            lines.append("")
        base.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
        data = {
            "thread": {"id": t["id"], "title": t["title"], "created_at": t["created_at"]},
            "summaries": db.summaries(t["id"], include_superseded=True),
            "messages": [{"id": m["id"], "parent_id": m["parent_id"], "role": m["role"], "content": m["content"], "images": m["images"],
                          "created_at": m["created_at"],
                          "local_time": ctx.local_time(m["created_at"]).isoformat()} for m in msgs],
            "pairs": pairs(msgs),
            # 編輯或重新生成前的其他版本；parent_id 是它接在哪一則後面
            "other_versions": [{k: m[k] for k in ("id", "parent_id", "role", "content", "images", "created_at", "status")}
                               for m in db.all_messages(t["id"], active=False)],
        }
        base.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已匯出 {base.name}（{len(msgs)} 則）")
    db.close()


def backup(dest: Path):
    """用 SQLite 線上備份 API，伺服器開著也不會複製到寫到一半的檔案。"""
    cfg = load_config()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = dest / f"chat-{stamp}"
    target.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(cfg.db_path))
    dst = sqlite3.connect(str(target / "chat.sqlite3"))
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    shutil.copytree(cfg.images_dir, target / "images", dirs_exist_ok=True)
    for f in (cfg.persona_file, *cfg.core_memory_files, cfg.retrieval_memories_file):
        if f.exists():
            shutil.copy2(f, target / f.name)
    if cfg.documents_dir.exists():
        shutil.copytree(cfg.documents_dir, target / cfg.documents_dir.name, dirs_exist_ok=True)
    print(f"已備份到 {target}")


def make_service(db=None, provider=None, embedder=None):
    from .chat import ChatService
    from .providers import make_provider
    from .retrieval import make_retrieval
    cfg = load_config()
    db = db or DB(cfg.db_path)
    summary_provider = make_provider(cfg.summary_model) if cfg.summary_model and provider is None else None
    return ChatService(cfg, db, provider or make_provider(cfg.model), make_retrieval(cfg, db, embedder),
                       summary_provider)


async def compact(thread_id: int, svc=None):
    svc = svc or make_service()
    n = await svc.compact(thread_id)
    print(f"對話串 #{thread_id} 截斷 {n} 次")


def reindex(force: bool = True, svc=None):
    """重建檢索索引：記憶條目、documents 資料夾、所有對話串已截掉的舊訊息。"""
    svc = svc or make_service()
    if svc.retrieval is None:
        print("config 裡 retrieval.enabled = false")
        return
    n = svc.retrieval.sync_sources(force=force)
    h = sum(svc.retrieval.index_history(t["id"]) for t in svc.db.list_threads())
    print(f"記憶/文件新增 {n} 段，舊對話新增 {h} 段；目前索引：{svc.retrieval.stats()}")


def list_summaries(thread_id: int, include_all: bool, svc):
    for s in svc.db.summaries(thread_id, include_superseded=include_all):
        state = "" if s["status"] == "active" else f"（已被 {s['superseded_by'] or '-'} 取代）"
        print(f"=== 摘要 {s['id']}{state}  訊息 {s['from_msg_id']}～{s['to_msg_id']}  "
              f"第 {s['level']} 層  {s['model'] or '舊版'}{'  手動修正' if s['kind'] == 'manual' else ''}")
        if s["note"]:
            print(f"註記：{s['note']}")
        print(s["content"] + "\n")


def search(query: str, svc=None):
    """在終端機試查檢索結果，用來調整 min_similarity 等參數。"""
    svc = svc or make_service()
    svc.retrieval.sync_sources()
    for h in svc.retrieval.search(query):
        c = svc.db.one("SELECT kind, source, text FROM chunks WHERE id=?", (h.chunk_id,))
        print(f"[{h.score:.3f}] {c['kind']:7} {c['text'][:80].replace(chr(10), ' ')}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("export")
    pe.add_argument("out")
    pe.add_argument("--thread", type=int)
    pb = sub.add_parser("backup")
    pb.add_argument("dest")
    pc = sub.add_parser("compact")
    pc.add_argument("thread", type=int)
    pl = sub.add_parser("summaries")
    pl.add_argument("thread", type=int)
    pl.add_argument("--all", action="store_true")
    pr = sub.add_parser("rebuild-summary")
    pr.add_argument("summary", type=int)
    pd = sub.add_parser("edit-summary")
    pd.add_argument("summary", type=int)
    pd.add_argument("file")
    sub.add_parser("threads")
    sub.add_parser("reindex")
    ps = sub.add_parser("search")
    ps.add_argument("query")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        export(Path(a.out), a.thread)
    elif a.cmd == "backup":
        backup(Path(a.dest))
    elif a.cmd == "compact":
        asyncio.run(compact(a.thread))
    elif a.cmd == "summaries":
        list_summaries(a.thread, a.all, make_service())
    elif a.cmd == "rebuild-summary":
        ids = asyncio.run(make_service().rebuild_summary(a.summary))
        print(f"已重寫，新的摘要編號：{ids}")
    elif a.cmd == "edit-summary":
        new = make_service().summarizer.edit(a.summary, Path(a.file).read_text(encoding="utf-8-sig"))
        print(f"已修正，新的摘要編號：{new}")
    elif a.cmd == "reindex":
        reindex()
    elif a.cmd == "search":
        search(a.query)
    elif a.cmd == "threads":
        cfg = load_config()
        db = DB(cfg.db_path)
        for t in db.list_threads():
            print(f"#{t['id']:<4} {t['message_count']:>6} 則  {t['title']}")
        db.close()


if __name__ == "__main__":
    main()
