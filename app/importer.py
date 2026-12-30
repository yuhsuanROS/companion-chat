"""F7：匯入 ChatGPT 匯出的 ZIP（只讀取，不修改、不解壓）。

解析方式：從 current_node 沿 parent 往上走到根，再反轉，得到畫面上看得到的那條分支
（與 extract_chat.py 相同的思路）。每段對話各成一條對話串，保留原時間戳。

用法：
  python -m app.importer list  <export.zip> [--search 關鍵字]
  python -m app.importer import <export.zip> --id <conversation_id> [--id ...]
  python -m app.importer import <export.zip> --project <g-p-...>      # 匯入某個 Project 裡的全部對話
  python -m app.importer import <export.zip> --title "關鍵字"          # 標題包含關鍵字的全部對話
  加 --dry-run 只顯示會匯入什麼

匯入後，超過上限門檻的部分會立刻截斷、摘要（會呼叫 API）並建立檢索索引。
加 --no-compact 可以先只匯入，之後再用 python -m app.tools compact <編號> 處理。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .context import ContextBuilder
from .db import DB

SKIP_CONTENT = {"thoughts", "reasoning_recap", "code", "execution_output", "tether_browsing_display",
                "tether_quote", "user_editable_context", "system_error", "computer_output"}


def load_conversations(zf: zipfile.ZipFile) -> list[dict]:
    names = [n for n in zf.namelist()
             if re.fullmatch(r"(?:.*/)?conversations(?:-\d+)?\.json", n)]
    if not names:
        raise SystemExit("ZIP 裡找不到 conversations.json")
    convs: list[dict] = []
    for n in sorted(names):
        data = json.loads(zf.read(n).decode("utf-8"))
        convs.extend(data if isinstance(data, list) else data.get("conversations", []))
    return convs


def project_id(c: dict) -> str:
    """新版匯出把 Project id 放在 conversation_template_id，舊版在 gizmo_id。"""
    for k in ("gizmo_id", "conversation_template_id"):
        v = c.get(k) or ""
        if v.startswith("g-p-"):
            return v
    return ""


def conv_id(c: dict) -> str:
    return c.get("conversation_id") or c.get("id") or ""


def visible_path(conv: dict) -> list[dict]:
    mapping = conv.get("mapping") or {}
    node_id = conv.get("current_node")
    path = []
    seen = set()
    while node_id and node_id in mapping and node_id not in seen:
        seen.add(node_id)
        node = mapping[node_id]
        if node.get("message"):
            path.append(node["message"])
        node_id = node.get("parent")
    path.reverse()
    return path


def _ts(v, fallback: float | None) -> float | None:
    try:
        return float(v) if v is not None else fallback
    except (TypeError, ValueError):
        return fallback


def extract_messages(conv: dict) -> list[dict]:
    """回傳 [{role, content, time(unix), image_pointers:[...]}]，只保留看得到的使用者與助理訊息。"""
    out = []
    last_t = _ts(conv.get("create_time"), None)
    for m in visible_path(conv):
        role = (m.get("author") or {}).get("role")
        if role not in ("user", "assistant"):
            continue
        meta = m.get("metadata") or {}
        if meta.get("is_visually_hidden_from_conversation") or meta.get("is_user_system_message"):
            continue
        if role == "assistant" and m.get("recipient", "all") != "all":
            continue
        content = m.get("content") or {}
        ctype = content.get("content_type")
        if ctype in SKIP_CONTENT:
            continue
        texts, pointers = [], []
        for p in content.get("parts") or []:
            if isinstance(p, str):
                texts.append(p)
            elif isinstance(p, dict):
                if p.get("content_type") == "image_asset_pointer" and p.get("asset_pointer"):
                    pointers.append(p["asset_pointer"])
                elif isinstance(p.get("text"), str):
                    texts.append(p["text"])
        if ctype not in (None, "text", "multimodal_text") and not texts:
            continue
        text = "\n".join(t for t in texts if t).strip()
        if not text and not pointers:
            continue
        t = _ts(m.get("create_time"), last_t)
        last_t = t
        out.append({"role": role, "content": text, "time": t, "image_pointers": pointers})
    return out


def _iso(t: float | None) -> str:
    if t is None:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")


def _find_asset(zf: zipfile.ZipFile, pointer: str) -> str | None:
    file_id = pointer.split("://", 1)[-1]
    for n in zf.namelist():
        base = PurePosixPath(n).name
        if base.startswith(file_id) and not n.endswith("/"):
            return n
    return None


def import_conversation(db: DB, ctx: ContextBuilder, zf: zipfile.ZipFile, conv: dict) -> tuple[int, int, int]:
    cid = conv_id(conv)
    if db.one("SELECT id FROM threads WHERE source_id=?", (cid,)):
        return 0, 0, 0
    msgs = extract_messages(conv)
    title = conv.get("title") or "匯入的對話"
    created = _iso(_ts(conv.get("create_time"), msgs[0]["time"] if msgs else None))
    tid = db.create_thread(title, source="chatgpt", source_id=cid, created_at=created)
    n_img = missing = 0
    for m in msgs:
        names = []
        for ptr in m["image_pointers"]:
            entry = _find_asset(zf, ptr)
            if not entry:
                missing += 1
                continue
            ext = PurePosixPath(entry).suffix.lower() or ".png"
            name = f"import_{ptr.split('://', 1)[-1]}{ext}"
            dest = ctx.cfg.images_dir / name
            if not dest.exists():
                dest.write_bytes(zf.read(entry))
            names.append(name)
            n_img += 1
        if m["role"] == "assistant":
            names = []  # 助理產生的圖片不放進歷史（v0 只支援使用者附圖）
        mid = db.add_message(tid, m["role"], m["content"], names, created_at=_iso(m["time"]))
        row = db.get_message(mid)
        db.update_message(mid, tokens=ctx.estimate_message(row), tokens_src="estimate")
    last_time = msgs[-1]["time"] if msgs else None
    db.x("UPDATE threads SET updated_at=? WHERE id=?",
         (_iso(_ts(conv.get("update_time"), last_time)), tid))
    return tid, len(msgs), missing


def main(argv: list[str] | None = None, service=None):
    ap = argparse.ArgumentParser(description="匯入 ChatGPT 匯出")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list")
    pl.add_argument("zip")
    pl.add_argument("--search", default="")
    pi = sub.add_parser("import")
    pi.add_argument("zip")
    pi.add_argument("--id", action="append", default=[])
    pi.add_argument("--project", action="append", default=[])
    pi.add_argument("--title", action="append", default=[])
    pi.add_argument("--dry-run", action="store_true")
    pi.add_argument("--no-compact", action="store_true")
    a = ap.parse_args(argv)

    with zipfile.ZipFile(a.zip) as zf:
        convs = load_conversations(zf)
        if a.cmd == "list":
            print(f"{'conversation_id':38} {'project':40} {'建立時間':16} 則數  標題")
            for c in sorted(convs, key=lambda c: c.get("create_time") or 0):
                title = c.get("title") or ""
                if a.search and a.search not in title:
                    continue
                t = datetime.fromtimestamp(c.get("create_time") or 0).strftime("%Y-%m-%d %H:%M")
                n = len(extract_messages(c))
                print(f"{conv_id(c):38} {(project_id(c) or '-'):40} {t:16} {n:5} {title}")
            return

        chosen = [c for c in convs if conv_id(c) in a.id
                  or (project_id(c) and project_id(c) in a.project)
                  or any(k in (c.get("title") or "") for k in a.title)]
        if not chosen:
            sys.exit("沒有符合條件的對話。先用 list 查 conversation_id。")
        chosen.sort(key=lambda c: c.get("create_time") or 0)
        if a.dry_run:
            for c in chosen:
                print(f"會匯入：{c.get('title')}（{len(extract_messages(c))} 則）")
            return
        from .tools import compact, make_service
        svc = service or make_service()
        imported = []
        for c in chosen:
            tid, n, missing = import_conversation(svc.db, svc.ctx, zf, c)
            if not tid:
                print(f"略過（已匯入過）：{c.get('title')}")
            else:
                imported.append(tid)
                extra = f"，{missing} 張圖片在 ZIP 裡找不到" if missing else ""
                print(f"已匯入：{c.get('title')} → 對話串 #{tid}，{n} 則{extra}")
        if a.no_compact:
            print("\n已略過截斷與摘要。之後執行 python -m app.tools compact <對話串編號>。")
            return
        for tid in imported:
            print(f"對話串 #{tid}：檢查長度、摘要超過門檻的部分並建立索引…")
            asyncio.run(compact(tid, svc))


if __name__ == "__main__":
    main()
