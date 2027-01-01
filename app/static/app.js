"use strict";
const $ = (s) => document.querySelector(s);
const state = {
  threadId: null, threads: [], oldestId: null, hasMore: false, loadingMore: false,
  busy: false, name: "Chat", pendingImages: [], cutId: 0, contextFrom: 0, lastDay: null, firstDay: null,
};
const scroller = $("#scroller"), list = $("#messages"), input = $("#input"), sendBtn = $("#send");

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}

// ---------- 對話串 ----------
async function loadThreads() {
  state.threads = await api("/api/threads");
  renderThreadList();
}
function renderThreadList() {
  const ul = $("#thread-list");
  ul.innerHTML = "";
  for (const t of state.threads) {
    const li = document.createElement("li");
    if (t.id === state.threadId) li.className = "active";
    li.innerHTML = `<div class="t"></div><div class="s"></div>`;
    li.querySelector(".t").textContent = t.title;
    li.querySelector(".s").textContent =
      `${t.message_count} 則 · ${fmtDate(t.updated_at)}${t.source === "chatgpt" ? " · 匯入" : ""}${t.running ? " · 回覆中" : ""}`;
    li.onclick = () => { closeAside(); openThread(t.id); };
    ul.appendChild(li);
  }
}
async function newThread() {
  const title = prompt("新對話串的名稱", "新的對話");
  if (title === null) return;
  const t = await api("/api/threads", { method: "POST", body: JSON.stringify({ title }) });
  await loadThreads();
  closeAside();
  openThread(t.id);
}
async function renameThread() {
  if (!state.threadId) return;
  const cur = state.threads.find((t) => t.id === state.threadId);
  const title = prompt("改名", cur ? cur.title : "");
  if (!title) return;
  await api(`/api/threads/${state.threadId}`, { method: "PATCH", body: JSON.stringify({ title }) });
  await loadThreads();
  setTitle();
}
function setTitle() {
  const t = state.threads.find((t) => t.id === state.threadId);
  $("#thread-title").textContent = t ? t.title : state.name;
  document.title = t ? `${t.title} · ${state.name}` : state.name;
}

async function openThread(id) {
  state.threadId = id;
  try { localStorage.setItem("thread", String(id)); } catch {}
  list.innerHTML = "";
  state.oldestId = null; state.hasMore = false; state.lastDay = null; state.firstDay = null;
  setTitle(); renderThreadList();
  const info = await api(`/api/threads/${id}`);
  if (id !== state.threadId) return;
  state.cutId = info.cut_message_id; state.contextFrom = info.context_from;
  await loadPage(true);
  if (info.running && id === state.threadId) attachStream(info.replying_to);
}

// ---------- 訊息（F1：往上捲動分頁載入）----------
async function loadPage(initial) {
  if (state.loadingMore) return;
  state.loadingMore = true;
  $("#loading-more").hidden = initial;
  const tid = state.threadId;
  const q = state.oldestId ? `?before=${state.oldestId}&limit=50` : "?limit=50";
  try {
    const data = await api(`/api/threads/${tid}/messages${q}`);
    if (tid !== state.threadId) return;
    state.hasMore = data.has_more;
    if (!data.messages.length) { $("#empty").hidden = !initial || list.children.length > 0; return; }
    $("#empty").hidden = true;
    const prevHeight = scroller.scrollHeight, prevTop = scroller.scrollTop;
    const frag = document.createDocumentFragment();
    let day = null;
    for (const m of data.messages) {
      const d = m.local_time.slice(0, 10);
      if (d !== day) { frag.appendChild(dayDivider(d)); day = d; }
      frag.appendChild(renderMsg(m));
      if (m.id === state.cutId) frag.appendChild(cutDivider());
    }
    // 接縫：上一頁最早那天如果和這頁最後一天相同，移除重複的日期分隔
    if (!initial && state.firstDay === day) {
      const firstDiv = list.querySelector(".day-divider");
      if (firstDiv) firstDiv.remove();
    }
    state.firstDay = data.messages[0].local_time.slice(0, 10);
    if (initial) state.lastDay = day;
    list.prepend(frag);
    state.oldestId = data.messages[0].id;
    refreshActions();
    if (initial) scrollToBottom();
    else scroller.scrollTop = prevTop + (scroller.scrollHeight - prevHeight);
  } finally {
    state.loadingMore = false;
    $("#loading-more").hidden = true;
  }
}
new IntersectionObserver((entries) => {
  if (entries[0].isIntersecting && state.hasMore && !state.loadingMore) loadPage(false);
}, { root: scroller, rootMargin: "600px 0px 0px 0px" }).observe($("#top-sentinel"));

function dayDivider(d) {
  const el = document.createElement("div");
  el.className = "day-divider"; el.textContent = d; el.dataset.day = d;
  return el;
}
function cutDivider() {
  const el = document.createElement("div");
  el.className = "cut-divider"; el.textContent = "以上已摘要，原文不在角色的上下文裡";
  return el;
}
function renderMsg(m) {
  const el = document.createElement("div");
  el.className = `msg ${m.role}` + (m.id && m.id <= state.cutId ? " out" : "") + (m.status === "failed" ? " failed" : "");
  el.dataset.id = m.id; el.dataset.day = (m.local_time || "").slice(0, 10);
  const b = document.createElement("div");
  b.className = "bubble";
  for (const img of m.images || []) {
    const i = document.createElement("img");
    i.loading = "lazy"; i.src = `/api/images/${encodeURIComponent(img)}`; i.alt = "";
    b.appendChild(i);
  }
  if (m.content) {
    if (m.role === "assistant") { const span = document.createElement("span"); setRich(span, m.content); b.appendChild(span); }
    else b.appendChild(document.createTextNode(m.content));
  }
  el.appendChild(b);
  const meta = document.createElement("div");
  meta.className = "meta";
  const time = document.createElement("span");
  time.className = "time";
  time.textContent = (m.local_time || "").slice(11, 16) + (m.status === "pending" ? " · 等待回覆" : "");
  meta.appendChild(time);
  if (m.id) addActions(el, meta, m);
  el.appendChild(meta);
  if (m.status === "failed") addRetry(el, m);
  return el;
}

// ---------- 複製、編輯、重新生成、切換版本 ----------
const ICONS = {
  copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15H4V5a1 1 0 011-1h10v1"/>',
  done: '<path d="M5 13l4 4L19 7"/>',
  edit: '<path d="M4 20h4L19 9l-4-4L4 16z"/>',
  redo: '<path d="M20 11a8 8 0 10-2.3 6.3M20 4v7h-7"/>',
  prev: '<path d="M15 5l-7 7 7 7"/>',
  next: '<path d="M9 5l7 7-7 7"/>',
};
function iconBtn(icon, label, onclick, cls = "") {
  const b = document.createElement("button");
  b.className = `act ${cls}`; b.title = label; b.setAttribute("aria-label", label);
  b.innerHTML = `<svg viewBox="0 0 24 24">${ICONS[icon]}</svg>`;
  b.onclick = (e) => { e.stopPropagation(); onclick(b); };
  return b;
}
function addActions(el, meta, m) {
  const versions = m.versions || [m.id];
  if (versions.length > 1) {
    const i = versions.indexOf(m.id), pager = document.createElement("span");
    pager.className = "pager";
    const prev = iconBtn("prev", "上一個版本", () => selectVersion(m, versions[i - 1]), "branch");
    const next = iconBtn("next", "下一個版本", () => selectVersion(m, versions[i + 1]), "branch");
    prev.disabled = i === 0; next.disabled = i === versions.length - 1;
    pager.append(prev, `${i + 1} / ${versions.length}`, next);
    meta.appendChild(pager);
  }
  const acts = document.createElement("span");
  acts.className = "acts";
  if (m.content) acts.appendChild(iconBtn("copy", "複製文字", (b) => copyText(m.content, b)));
  if (m.role === "user") acts.appendChild(iconBtn("edit", "編輯", () => startEdit(el, m), "branch"));
  else acts.appendChild(iconBtn("redo", "重新生成", () => regenerate(m), "branch"));
  meta.appendChild(acts);
}
// 最後兩則一直顯示按鈕；其他的滑過或點一下才出現。已經整理進摘要的不能再換版本
function refreshActions() {
  const els = [...list.querySelectorAll(".msg")];
  els.forEach((el, i) => {
    el.classList.toggle("tail", i >= els.length - 2);
    el.classList.toggle("locked", +el.dataset.id <= state.contextFrom);
  });
}
list.addEventListener("click", (e) => {
  const el = e.target.closest(".msg");
  if (!el || e.target.closest("button,textarea,a") || String(getSelection())) return;
  const on = !el.classList.contains("show");
  list.querySelectorAll(".msg.show").forEach((x) => x.classList.remove("show"));
  el.classList.toggle("show", on);
});

async function copyText(text, btn) {
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; } catch {
    // 不是 HTTPS（例如用區網 IP 開）時沒有剪貼簿 API，改用舊的方法
    const t = document.createElement("textarea");
    t.value = text; t.readOnly = true; t.style.cssText = "position:fixed;top:0;opacity:0";
    document.body.appendChild(t); t.select(); t.setSelectionRange(0, text.length);
    try { ok = document.execCommand("copy"); } catch {}
    t.remove();
  }
  if (!ok) return notice("複製失敗，請長按文字選取");
  const svg = btn.querySelector("svg");
  svg.innerHTML = ICONS.done;
  setTimeout(() => (svg.innerHTML = ICONS.copy), 1200);
}

function startEdit(el, m) {
  if (state.busy || el.querySelector(".editor")) return;
  const box = document.createElement("div");
  box.className = "editor";
  box.innerHTML = `<textarea></textarea><div class="hint">會存成新版本並重新回覆，原本的對話仍保留。</div>
    <div class="row-btns"><button class="pill ghost">取消</button><button class="pill">送出</button></div>`;
  const ta = box.querySelector("textarea"), [cancel, ok] = box.querySelectorAll("button");
  const fit = () => { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight + 2, window.innerHeight * 0.5) + "px"; };
  const close = () => { box.remove(); el.classList.remove("editing"); };
  const submit = () => {
    const content = ta.value.trim();
    if (state.busy || (!content && !(m.images || []).length)) return;
    submitEdit(m, content);
  };
  ta.value = m.content; ta.oninput = fit;
  cancel.onclick = close; ok.onclick = submit;
  ta.onkeydown = (e) => {
    if (e.isComposing) return;
    if (e.key === "Escape") close();
    else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); submit(); }
  };
  el.classList.add("editing");
  el.querySelector(".bubble").after(box);
  fit(); ta.focus();
}
async function submitEdit(m, content) {
  dropAfter(m.parent_id);
  const el = appendLive({ id: 0, role: "user", content, images: m.images, local_time: nowLocal(), status: "pending" });
  scrollToBottom();
  await runStream(`/api/messages/${m.id}/edit`, { content }, el, { from: m.parent_id });
}
async function regenerate(m) {
  if (state.busy) return;
  dropAfter(m.parent_id);
  await runStream(`/api/messages/${m.id}/regenerate`, null, null, { from: m.parent_id, regenerate: true });
}
async function selectVersion(m, id) {
  if (state.busy) return;
  const tid = state.threadId;
  state.busy = true;
  try {
    const data = await api(`/api/messages/${id}/select`, { method: "POST" });
    if (tid !== state.threadId) return;
    dropAfter(m.parent_id);
    data.messages.forEach(appendLive);
    const el = list.querySelector(`.msg[data-id="${id}"]`);
    if (el) el.scrollIntoView({ block: "nearest" });
  } catch (e) { notice(e.message); } finally { state.busy = false; }
}
// 移除某則之後的畫面，準備換成另一個版本
function dropAfter(id) {
  while (list.lastElementChild) {
    const x = list.lastElementChild;
    if (x.classList.contains("msg") && +x.dataset.id && +x.dataset.id <= id) break;
    if (x.classList.contains("cut-divider")) break;
    x.remove();
  }
  const days = list.querySelectorAll(".day-divider");
  state.lastDay = days.length ? days[days.length - 1].dataset.day : null;
}
async function reloadAfter(id) {
  const tid = state.threadId;
  const data = await api(`/api/threads/${tid}/messages?after=${id}`);
  if (tid !== state.threadId) return;
  dropAfter(id);
  data.messages.forEach(appendLive);
}
let noticeTimer = 0;
function notice(text) {
  const el = $("#notice");
  el.textContent = text; el.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => (el.hidden = true), 5000);
}
function addRetry(el, m) {
  el.classList.add("failed");
  el.querySelectorAll(".err,.retry").forEach((x) => x.remove());
  const e = document.createElement("div");
  e.className = "err"; e.textContent = `送出失敗：${m.error || "未知錯誤"}`;
  el.appendChild(e);
  const isLast = !el.nextElementSibling || !list.contains(el.nextElementSibling);
  const btn = document.createElement("button");
  btn.className = "retry"; btn.textContent = "重送";
  btn.onclick = () => retry(m.id, el);
  el.appendChild(btn);
  if (!isLast) btn.hidden = true;
}
// 角色的回覆：只轉換 **粗體**，其餘照原文顯示（先跳脫 HTML，避免內容被當成標籤）
function esc(t) { return String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function setRich(el, text) {
  el.innerHTML = esc(text).replace(/\*\*([^*\n][^*]*?)\*\*/g, "<strong>$1</strong>");
}
function scrollToBottom() { scroller.scrollTop = scroller.scrollHeight; }
function nearBottom() { return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120; }

function appendLive(m) {
  const d = m.local_time.slice(0, 10);
  if (d !== state.lastDay) { list.appendChild(dayDivider(d)); state.lastDay = d; }
  const el = renderMsg(m);
  list.appendChild(el);
  $("#empty").hidden = true;
  // 新訊息出現後，舊的失敗訊息就不能再重送
  list.querySelectorAll(".retry").forEach((b) => { if (!el.contains(b)) b.hidden = true; });
  refreshActions();
  return el;
}

// ---------- 送出與串流（F8 / F9）----------
function nowLocal() {
  const d = new Date(), p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
async function send() {
  if (state.busy || !state.threadId) return;
  if (state.pendingImages.some((p) => !p.name)) return alert("圖片還在上傳");
  const content = input.value.trim();
  const images = state.pendingImages.map((p) => p.name);
  if (!content && !images.length) return;
  input.value = ""; autosize();
  state.pendingImages = []; renderPreviews();
  const tempEl = appendLive({ id: 0, role: "user", content, images, local_time: nowLocal(), status: "pending" });
  scrollToBottom();
  await runStream(`/api/threads/${state.threadId}/messages`, { content, images }, tempEl);
}
async function retry(mid, el) {
  if (state.busy) return;
  el.classList.remove("failed");
  el.querySelectorAll(".err,.retry").forEach((x) => x.remove());
  await runStream(`/api/messages/${mid}/retry`, null, el);
}
async function attachStream(mid) {
  if (state.busy) return;
  dropAfter(mid);      // 重新生成時，畫面上可能還有舊的回覆
  await runStream(`/api/threads/${state.threadId}/stream`, undefined, list.querySelector(`.msg[data-id="${mid}"]`),
                  { method: "GET" });
}

function thinkingBubble() {
  const el = document.createElement("div");
  el.className = "msg assistant live";
  el.innerHTML = `<div class="reasoning" hidden></div><div class="bubble"><span class="thinking"><span class="dots"><span></span><span></span><span></span></span><span class="label">思考中</span></span></div><div class="meta"></div>`;
  list.appendChild(el);
  return el;
}

// from：編輯或重新生成時，這則之後的畫面已經換掉，失敗時要從伺服器重新載入
async function runStream(url, body, userEl, { method = "POST", from = null, regenerate = false } = {}) {
  state.busy = true; sendBtn.disabled = true; list.classList.add("busy");
  const tid = state.threadId;
  const live = thinkingBubble();
  if (nearBottom()) scrollToBottom();
  const label = live.querySelector(".label"), bubble = live.querySelector(".bubble"), reasoning = live.querySelector(".reasoning");
  const started = Date.now();
  let phase = "思考中", text = "", finished = false;
  const timer = setInterval(() => {
    if (!text) label.textContent = `${phase} ${Math.round((Date.now() - started) / 1000)} 秒`;
  }, 1000);
  let accepted = false;
  const fail = async (msg, userMsg) => {
    live.remove();
    if (regenerate || (from !== null && !accepted)) {   // 沒有產生新版本：回到原本的對話
      notice(regenerate ? `重新生成失敗，保留原本的回覆：${msg}` : `編輯沒有送出：${msg}`);
      if (from !== null) await reloadAfter(from).catch(() => {});
      return;
    }
    if (!userEl) return;
    if (userMsg) { userEl.replaceWith(renderMsg(userMsg)); refreshActions(); }   // 帶出編輯與版本按鈕
    else addRetry(userEl, { id: +userEl.dataset.id, error: msg });
  };
  try {
    const res = await fetch(url, { method, headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : body === null ? "{}" : JSON.stringify(body) });
    if (!res.ok) {
      let msg = res.statusText; try { msg = (await res.json()).detail || msg; } catch {}
      throw new Error(msg);
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const line = chunk.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        const ev = JSON.parse(line.slice(5));
        if (tid !== state.threadId) continue;
        if (ev.type === "status") {
          if (ev.user_message) {      // 伺服器已經存好這則訊息
            accepted = true;
            if (ev.regenerate) { regenerate = true; from = ev.user_message.id; }
            else if (userEl) userEl.dataset.id = ev.user_message.id;
          }
          phase = { summarizing: `整理較早的對話（${ev.count} 則）`, indexing: "建立記憶索引",
                    retrieving: "回想中", preparing: "準備中" }[ev.state] || "思考中";
        } else if (ev.type === "reasoning") {
          reasoning.hidden = false; reasoning.textContent += ev.text;
        } else if (ev.type === "delta") {
          const stick = nearBottom();
          if (!text) bubble.textContent = "";
          text += ev.text; setRich(bubble, text);
          if (stick) scrollToBottom();
        } else if (ev.type === "done") {
          finished = true;
          state.contextFrom = ev.context_from;
          if (userEl && ev.user_message) userEl.replaceWith(renderMsg(ev.user_message));
          live.remove();
          const m = ev.message;
          const stick = nearBottom();
          appendLive(m);
          if (stick) scrollToBottom();
        } else if (ev.type === "error") {
          finished = true;
          await fail(ev.error, ev.user_message);
        }
      }
    }
    if (!finished) throw new Error("連線中斷，回覆可能還在伺服器上產生，稍後重新整理看看");
  } catch (e) {
    if (tid === state.threadId) await fail(e.message);
  } finally {
    clearInterval(timer);
    state.busy = false; sendBtn.disabled = false; list.classList.remove("busy");
    loadThreads().catch(() => {});
  }
}

// ---------- 圖片（F13）----------
$("#file").addEventListener("change", async (e) => {
  for (const f of e.target.files) {
    const item = { url: URL.createObjectURL(f), name: null };
    state.pendingImages.push(item); renderPreviews();
    const fd = new FormData(); fd.append("file", f);
    try {
      const res = await fetch("/api/uploads", { method: "POST", body: fd });
      if (!res.ok) throw new Error((await res.json()).detail);
      item.name = (await res.json()).name;
    } catch (err) {
      alert(`圖片上傳失敗：${err.message}`);
      state.pendingImages = state.pendingImages.filter((p) => p !== item);
    }
    renderPreviews();
  }
  e.target.value = "";
});
function renderPreviews() {
  const box = $("#previews"); box.innerHTML = "";
  for (const p of state.pendingImages) {
    const d = document.createElement("div");
    d.className = "preview" + (p.name ? "" : " uploading");
    d.innerHTML = `<img alt=""><button aria-label="移除">✕</button>`;
    d.querySelector("img").src = p.url;
    d.querySelector("button").onclick = () => { state.pendingImages = state.pendingImages.filter((x) => x !== p); renderPreviews(); };
    box.appendChild(d);
  }
}

// ---------- 用量（F10）----------
const usd = (n) => "$" + (n || 0).toFixed(n >= 10 ? 2 : 3);
const k = (n) => (n || 0) >= 1000 ? ((n / 1000).toFixed(n >= 100000 ? 0 : 1) + "K") : String(n || 0);
async function openUsage() {
  $("#usage").hidden = false;
  const body = $("#usage-body");
  body.textContent = "載入中…";
  const tid = state.threadId;
  const [u, info, reqs] = await Promise.all([api("/api/usage"),
    tid ? api(`/api/threads/${tid}`) : null, tid ? api(`/api/threads/${tid}/requests?limit=20`) : []]);
  const t = u.total;
  const month = u.months[0];
  const hit = t.input ? Math.round((t.cached / t.input) * 100) : 0;
  let html = `<div class="cards">
    <div class="card"><div class="k">累計費用</div><div class="v">${usd(t.cost)}</div></div>
    <div class="card"><div class="k">本月（${month ? month.month : "-"}）</div><div class="v">${usd(month ? month.cost : 0)}</div></div>
    <div class="card"><div class="k">請求次數</div><div class="v">${t.n}</div></div>
    <div class="card"><div class="k">快取命中</div><div class="v">${hit}%</div></div></div>`;
  if (info) {
    const pct = Math.min(100, Math.round((info.context_estimate / info.upper_tokens) * 100));
    html += `<h4>這條對話串的上下文</h4><div class="ctxbar"><div style="width:${pct}%"></div></div>
      <div class="small">約 ${k(info.context_estimate)} / 上限 ${k(info.upper_tokens)}（超過時一次砍回 ${k(info.lower_tokens)}）· 摘要 ${info.summaries.length} 段</div>`;
    if (info.summary_error) html += `<div class="small warn">最近一次摘要失敗：${esc(info.summary_error)}。原文都還在，之後會自動重試。</div>`;
    if (info.summaries.length) html += `<details><summary>查看摘要</summary>` + info.summaries.map((s) =>
      `<h5>${fmtDate(s.from_time)} ～ ${fmtDate(s.to_time)}（編號 ${s.id}${s.kind === "manual" ? "，手動修正" : ""}）</h5><pre>${esc(s.content)}</pre>`).join("") + `</details>`;
    if (reqs.length) html += `<h4>每輪實際送出的內容（點一列查看）</h4><table><tr><th>時間</th><th>估計</th><th>實際</th><th>快取讀</th><th>輸出</th><th>費用</th></tr>` +
      reqs.map((r) => `<tr class="link" data-req="${r.id}"><td>${fmtDate(r.created_at, true)}${r.status === "failed" ? " ✕" : ""}</td><td>${k(r.estimate)}</td><td>${r.input_tokens == null ? "-" : k(r.input_tokens)}</td><td>${k(r.cached_tokens)}</td><td>${k(r.output_tokens)}</td><td>${usd(r.cost_usd)}</td></tr>`).join("") + `</table>`;
  }
  html += `<h4>模型</h4><div id="model-settings" class="small">載入中…</div>`;
  html += `<h4>上下文長度</h4><div id="ctx-settings" class="small">載入中…</div>`;
  html += `<h4>累計 token</h4><table><tr><th></th><th>輸入</th><th>快取讀</th><th>快取寫</th><th>輸出</th><th>費用</th></tr>
    <tr><td>聊天</td><td>${k(u.chat.input)}</td><td>${k(u.chat.cached)}</td><td>${k(u.chat.cache_write)}</td><td>${k(u.chat.output)}</td><td>${usd(u.chat.cost)}</td></tr>
    <tr><td>摘要</td><td>${k(u.summary.input)}</td><td>${k(u.summary.cached)}</td><td>${k(u.summary.cache_write)}</td><td>${k(u.summary.output)}</td><td>${usd(u.summary.cost)}</td></tr></table>`;
  html += `<h4>每日</h4><table><tr><th>日期</th><th>次數</th><th>輸入</th><th>快取讀</th><th>輸出</th><th>費用</th></tr>` +
    u.days.map((d) => `<tr><td>${d.day.slice(5)}</td><td>${d.n}</td><td>${k(d.input)}</td><td>${k(d.cached)}</td><td>${k(d.output)}</td><td>${usd(d.cost)}</td></tr>`).join("") + `</table>`;
  html += `<h4>最近的請求</h4><table><tr><th>時間</th><th>類型</th><th>輸入</th><th>快取讀</th><th>輸出</th><th>費用</th></tr>` +
    u.recent.map((r) => `<tr><td>${fmtDate(r.created_at, true)}</td><td>${r.kind === "chat" ? "聊天" : "摘要"}</td><td>${k(r.input_tokens)}</td><td>${k(r.cached_tokens)}</td><td>${k(r.output_tokens)}</td><td>${usd(r.cost)}</td></tr>`).join("") + `</table>`;
  html += `<p class="small">費用依模型規格表的單價估算，請以服務商的帳單為準。</p>`;
  body.innerHTML = html;
  renderModelSettings().catch((e) => ($("#model-settings").textContent = e.message));
  renderContextSettings().catch((e) => ($("#ctx-settings").textContent = e.message));
  body.querySelectorAll("[data-req]").forEach((el) => (el.onclick = () =>
    openRequest(el.dataset.req).catch((e) => (body.textContent = e.message))));
}

// 模型與推理強度。選單來自伺服器的 models.toml 與 config.toml；金鑰只留在伺服器
const EFFORTS = { none: "關閉", minimal: "最低", low: "低", medium: "中", high: "高", xhigh: "很高", max: "最高" };
async function renderModelSettings() {
  const box = $("#model-settings");
  const s = await api("/api/settings/model");
  const cur = s.options.find((o) => o.key === s.key);
  box.innerHTML = `<div class="opts col">` + s.options.map((o) => `<label class="opt${o.missing_key ? " off" : ""}">
      <input type="radio" name="model" value="${esc(o.key)}" ${o.key === s.key ? "checked" : ""} ${o.missing_key ? "disabled" : ""}>
      <span>${esc(o.label)}${o.key === "default" ? "（設定檔預設）" : ""}<span class="small"> ${o.missing_key ? `需要設定 ${esc(o.missing_key)}`
        : o.input || o.output ? `輸入 $${o.input} · 輸出 $${o.output}` : ""}</span></span></label>`).join("") + `</div>
    <div class="custom-row"><label for="effort">推理強度</label> <select id="effort"></select></div>
    <div>價格是每百萬 tokens 的美元。下一則訊息起生效，對話、摘要和記憶都沿用；換模型後第一則要重建快取，會比較貴。</div>
    <div id="model-privacy"></div>
    ${s.summary_model ? `<div>摘要固定用 ${esc(s.summary_model)}，不受這裡影響。</div>` : ""}
    <div class="row-btns"><button class="pill" id="model-save">套用</button></div><div id="model-msg"></div>`;
  const pick = () => s.options.find((o) => o.key === box.querySelector("[name=model]:checked").value);
  const sync = () => {
    const o = pick(), sel = $("#effort"), on = o === cur ? s.effort : o.effort;
    sel.innerHTML = o.efforts.length ? o.efforts.map((e) => `<option value="${esc(e)}" ${e === on ? "selected" : ""}>${EFFORTS[e] || esc(e)}</option>`).join("")
      : `<option value="">依設定檔</option>`;
    sel.disabled = !o.efforts.length;
    $("#model-privacy").innerHTML = o.service && o.service !== cur.service
      ? `<span class="warn">套用後，角色設定、記憶和對話內容會改送到 ${esc(o.service)}。</span>` : "";
  };
  box.querySelectorAll("[name=model]").forEach((r) => (r.onchange = sync));
  sync();
  $("#model-save").onclick = async () => {
    const o = pick();
    try {
      await api("/api/settings/model", { method: "PUT", body: JSON.stringify({ key: o.key, effort: $("#effort").value || null }) });
      await Promise.all([renderModelSettings(), renderContextSettings()]);
      $("#model-msg").textContent = `已套用 ${o.label}`;
    } catch (e) { $("#model-msg").innerHTML = `<span class="warn">${esc(e.message)}</span>`; }
  };
}

// 上下文門檻：檔位或自訂。數字越大，逐字記得的近期對話越多，每輪也越貴
async function renderContextSettings() {
  const box = $("#ctx-settings");
  const s = await api("/api/settings/context");
  const match = s.presets.find((p) => p.upper_tokens === s.upper_tokens && p.lower_tokens === s.lower_tokens);
  const opts = s.presets.map((p) => `<label class="opt"><input type="radio" name="ctxp" value="${p.key}" ${match === p ? "checked" : ""}>
      ${p.label}（${k(p.upper_tokens)} / ${k(p.lower_tokens)}）</label>`).join("") +
    `<label class="opt"><input type="radio" name="ctxp" value="custom" ${match ? "" : "checked"}> 自訂</label>`;
  box.innerHTML = `<div>每輪最多送出 ${k(s.upper_tokens)}，超過時把較舊的對話換成摘要，降到 ${k(s.lower_tokens)}。數字越大，角色逐字記得的近期對話越多，每輪也越貴。</div>
    <div class="opts">${opts}</div>
    <div class="custom-row" ${match ? "hidden" : ""}>上限 <input id="ctx-upper" type="number" inputmode="numeric" step="1000" value="${s.upper_tokens}">
      截斷後 <input id="ctx-lower" type="number" inputmode="numeric" step="1000" value="${s.lower_tokens}"></div>
    <div>${s.max_upper ? `目前的模型上限最多 ${k(s.max_upper)}。` : ""}設定檔的預設是 ${k(s.default.upper_tokens)} / ${k(s.default.lower_tokens)}。
      調低後，下一輪會先整理一次較早的對話，原文都會保留。</div>
    <div class="row-btns"><button class="pill" id="ctx-save">套用</button>${s.custom ? `<button class="pill ghost" id="ctx-reset">回到預設</button>` : ""}</div>
    <div id="ctx-msg"></div>`;
  const custom = box.querySelector(".custom-row");
  box.querySelectorAll("[name=ctxp]").forEach((r) => (r.onchange = () => (custom.hidden = r.value !== "custom")));
  const save = async (payload) => {
    try {
      await api("/api/settings/context", { method: "PUT", body: JSON.stringify(payload) });
      openUsage();
    } catch (e) { $("#ctx-msg").innerHTML = `<span class="warn">${esc(e.message)}</span>`; }
  };
  $("#ctx-save").onclick = () => {
    const v = box.querySelector("[name=ctxp]:checked").value;
    const p = s.presets.find((x) => x.key === v);
    save(p ? { upper_tokens: p.upper_tokens, lower_tokens: p.lower_tokens }
           : { upper_tokens: Math.round(+$("#ctx-upper").value), lower_tokens: Math.round(+$("#ctx-lower").value) });
  };
  if (s.custom) $("#ctx-reset").onclick = () => save({});
}

const BLOCKS = { persona: "角色設定", core_memory: "核心記憶", summary: "摘要", note: "系統註記", recent: "近期原文",
                 retrieval: "檢索片段", current: "本輪訊息" };
async function openRequest(id) {
  const body = $("#usage-body");
  body.textContent = "載入中…";
  const r = await api(`/api/requests/${id}`);
  const groups = [];
  for (const m of r.messages) {
    if (!groups.length || groups[groups.length - 1].block !== m.block) groups.push({ block: m.block, items: [] });
    groups[groups.length - 1].items.push(m);
  }
  let html = `<button class="pill" id="req-back">返回</button><h4>${fmtDate(r.created_at, true)} · ${esc(r.model)}</h4>
    <div class="small">估計 ${k(r.estimate)} · 實際 ${r.input_tokens == null ? "未回報" : k(r.input_tokens)} · 輸入上限 ${k(r.limits.hard)} · 預留輸出 ${k(r.limits.output_reserve)}</div>`;
  if (r.error) html += `<div class="small warn">${esc(r.error)}</div>`;
  if (!r.verified) html += `<div class="small warn">設定或圖片後來有變動，以下內容和當時送出的不完全相同。</div>`;
  if (r.omitted) html += `<div class="small warn">有 ${r.omitted.count} 則還沒摘要的訊息這次沒有送出（編號 ${r.omitted.from}～${r.omitted.to}）。</div>`;
  html += groups.map((g) => `<details><summary>${BLOCKS[g.block] || g.block}${g.block in r.blocks ? `（約 ${k(r.blocks[g.block])}）` : ""}${g.items.length > 1 ? ` · ${g.items.length} 則` : ""}</summary>` +
    g.items.map((m) => `<pre>${m.block === "recent" ? `【${m.role === "user" ? "使用者" : esc(state.name)}】` : ""}${esc(m.text)}${m.images.length ? `\n（附圖 ${m.images.length} 張）` : ""}</pre>`).join("") + `</details>`).join("");
  body.innerHTML = html;
  $("#req-back").onclick = () => openUsage().catch((e) => (body.textContent = e.message));
}

// ---------- 雜項 ----------
function fmtDate(iso, withTime) {
  const d = new Date(iso), p = (n) => String(n).padStart(2, "0");
  const s = `${d.getMonth() + 1}/${d.getDate()}`;
  return withTime ? `${s} ${p(d.getHours())}:${p(d.getMinutes())}` : s;
}
function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, window.innerHeight * 0.4) + "px"; }
function closeAside() { document.querySelectorAll("aside").forEach((a) => (a.hidden = true)); }

input.addEventListener("input", autosize);
input.addEventListener("keydown", (e) => {
  // 桌機：Enter 送出、Shift+Enter 換行；手機輸入法組字中不送出
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !matchMedia("(pointer: coarse)").matches) {
    e.preventDefault(); send();
  }
});
sendBtn.onclick = send;
$("#btn-threads").onclick = () => { $("#drawer").hidden = false; loadThreads(); };
$("#btn-new").onclick = newThread;
$("#thread-title").onclick = renameThread;
$("#btn-usage").onclick = () => openUsage().catch((e) => ($("#usage-body").textContent = e.message));
document.querySelectorAll("[data-close]").forEach((el) => (el.onclick = closeAside));
document.addEventListener("visibilitychange", async () => {
  // 回到前景時：如果回覆在背景已經完成，重新載入；仍在產生就接回串流
  if (document.visibilityState !== "visible" || state.busy || !state.threadId) return;
  const info = await api(`/api/threads/${state.threadId}`).catch(() => null);
  if (!info) return;
  if (info.running) openThread(state.threadId);
  else {
    const last = [...list.querySelectorAll(".msg")].pop();
    const data = await api(`/api/threads/${state.threadId}/messages?limit=1`).catch(() => null);
    if (data && data.messages[0] && (!last || +last.dataset.id !== data.messages[0].id)) openThread(state.threadId);
  }
});

if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});

(async function init() {
  try { state.name = (await api("/api/config")).character_name || state.name; } catch {}
  await loadThreads();
  let saved = null;
  try { saved = +localStorage.getItem("thread"); } catch {}
  let target = state.threads.find((t) => t.id === saved) || state.threads[0];
  if (!target) {
    target = await api("/api/threads", { method: "POST", body: JSON.stringify({ title: state.name }) });
    await loadThreads();
  }
  openThread(target.id);
})();
