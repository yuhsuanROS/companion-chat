# Companion Chat

一個自架的長期陪伴型聊天系統：角色設定、核心記憶、自動摘要與本地向量檢索，讓同一個角色能跨越很長的對話還記得你們之間發生過的事。

手機只負責顯示；組裝上下文、存檔、呼叫模型都在自己的電腦上做。角色名字、設定和記憶全部放在 `data_dir`，不在程式碼裡。

```text
手機（瀏覽器 / 加到主畫面）
   │  Tailscale（HTTPS，tailscale serve）
   ▼
自己的電腦  FastAPI（127.0.0.1:8765）
   ├─ app/context.py   組裝 [1]人設 [2]核心記憶 [3]摘要 [4]歷史；分塊截斷
   ├─ app/retrieval.py [5]檢索：本地 Qwen3-Embedding-0.6B，向量存在 SQLite
   ├─ app/chat.py      串流、存檔、摘要、用量
   ├─ app/providers/   模型呼叫抽象層（Responses API / OpenAI 相容 / 假模型）
   └─ SQLite + images/ （config.toml 的 data_dir）
   │
   ▼
OpenAI Responses API（gpt-6-sol，reasoning high，12h explicit 快取）
```

每一輪送出的那一包：

```text
[1] 角色設定                           ┐
[2] 核心記憶（可多個檔依序合併）       ┘← 斷點 A：所有對話串共用，截斷後也還在
[3] 摘要                                 只在截斷時改變
[4] 歷史原文（使用者訊息帶時間戳）       ← 斷點 B：放在 [4] 最後一則使用者訊息上
[5] 檢索片段：其餘記憶、文件、舊對話     每輪不同，斷點之後，照一般輸入價、不收寫入費
[6] 本輪使用者訊息（可附圖片）
```

## 功能

| 編號 | 做法 |
| --- | --- |
| F1 無限聊天框 | `GET /api/threads/{id}/messages?before=` 每次 50 則，往上捲動自動載入；`content-visibility` 讓長歷史捲動順 |
| F2 持久化 | 使用者訊息在呼叫 API **之前**就寫入；回覆完整收到才寫入。SQLite WAL + `synchronous=FULL` |
| F3 時間戳 | 存 UTC，送模型時轉成 `timezone` 設定的時區，只在使用者訊息前加 `[2026-12-02 14:55]`；角色的回覆不加 |
| F4 組裝順序 | 如上圖；explicit 快取斷點放在 [2] 和 [4] 的結尾 |
| F5 分塊截斷 | 整包估計值（含預留給 [5] 的 7K）超過上限 240K，就一次砍到下限 120K 以下，切點落在使用者訊息之前 |
| F6 角色設定與核心記憶 | 角色設定一個檔、核心記憶可以多個檔依序合併，以修改時間判斷，**改檔後下一輪生效**，不用重啟 |
| F7 匯入 | `python -m app.importer`：沿 `current_node` 取可見分支，保留原時間戳，附圖一起匯入；**匯入時就把超過門檻的部分摘要並建立索引**；重複匯入會略過 |
| F8 串流 | SSE；等待時顯示「思考中 N 秒」，截斷時顯示「整理較早的對話」 |
| F9 錯誤 | 失敗時使用者訊息標為失敗、顯示錯誤與「重送」；不留半截回覆。伺服器重啟時中斷的訊息也會變成可重送 |
| F10 用量 | 每次請求記錄輸入 / 快取讀 / 快取寫 / 輸出 / 推理 token 與估算費用；右上角圖示看累計、每日、每月 |
| F11 截斷摘要 | 被砍掉的那塊交給模型摘要（太長就分段），接在 [3] 後面；摘要寫好才真的截斷 |
| F12 多條對話串 | 左上角選單新開、切換；點標題改名。每條有自己的歷史、摘要、截斷進度 |
| F13 圖片 | 可一次附多張；存在 `images/`，和文字一起送給模型，也留在歷史裡 |
| F14 檢索 | 見下方「檢索怎麼運作」 |

另外有一個**摘要預算**機制：**摘要預算**。摘要區 [3] 每截斷一次就變長，累積久了會吃掉 120K，最後又變成每輪都在砍。所以摘要總長超過 `summary_budget_tokens`（預設 30K）時，會把較舊的幾段合併重寫成一段。這只會在截斷時發生，不會額外讓快取失效。

## 檢索怎麼運作（F14）

| 來源 | 切法 | 每輪最多 |
| --- | --- | --- |
| `retrieval_memories.txt`（核心以外的記憶條目） | 一條一段 | 記憶＋文件合計 10 段 |
| `documents\` 資料夾的 .md/.txt（例如信件、日記） | 依段落切，每段約 1,000 tokens 以內 | （同上） |
| 各對話串已截掉的舊訊息 | 一輪一段（使用者＋角色的回覆） | 3 段，每段連前後各一輪帶出 |

- 查詢內容是「角色上一則回覆＋本輪訊息」。還在原文視窗裡的訊息不會被撈到，因為只有已截斷的訊息才會進索引。
- 相似度低於 `min_similarity` 的不放，[5] 總長最多 7K tokens。
- 向量存在 SQLite 的 `chunks` 表，每次查詢逐一算 cosine，幾千段只要幾毫秒。
- 記憶檔或文件改了，下一輪會自動更新索引，內容沒變的段落不會重算。截斷時，被砍掉的那塊會在摘要後馬上建立索引。
- 參數都在 `config.toml` 的 `[retrieval]`。

另外做了：匯出 Markdown / JSON（含配對好的 `pairs`）、SQLite 線上備份、手機斷線時回覆在伺服器上照樣完成並存檔、回到前景時自動接回串流。

## 安裝（Windows）

需要 Python 3.11 以上。

```bat
cd 你放這個資料夾的位置
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy config.example.toml config.toml
setx OPENAI_API_KEY "sk-..."
```

接著在 `config.toml` 的 `[character]` 填角色名字，再把資料放進 `data_dir`（預設是這個資料夾底下的 `data\`）：

| 檔案 | 內容 | 位置 |
| --- | --- | --- |
| `persona.md` | 角色設定（system prompt） | [1] |
| `profile.md` | 角色或使用者的補充資料 | [2] 常駐 |
| `core_memories.txt` | 一定要記得的記憶條目，一行一條 | [2] 常駐 |
| `retrieval_memories.txt` | 其餘的記憶條目，一行一條 | [5] 檢索 |
| `documents\` | 信件、日記等較長的文件（.md/.txt） | [5] 檢索 |

檔名都可以在 `config.toml` 的 `[paths]` 改。

啟動：

```bat
.venv\Scripts\python -m app.main
```

第一次啟動時會從 Hugging Face 下載 Qwen3-Embedding-0.6B（約 1.2GB），並在背景替記憶條目和文件建立索引。CPU 就跑得動，幾百條大概要幾分鐘，之後只會重算有變動的條目。檢索效果可以先在終端機試：

```bat
.venv\Scripts\python -m app.tools search "還記得我們上次聊的那本書嗎"
```

它會列出每一段的相似度分數，用來調整 `min_similarity`。

## 手機連線（Tailscale）

後端只聽 `127.0.0.1`，不對外開 port。用 Tailscale 把它提供給自己的 tailnet，並自動加上 HTTPS（「加到主畫面」需要 HTTPS）：

```bat
tailscale serve --bg 8765
```

手機裝 Tailscale、登入同一個帳號，打開 `https://<電腦名稱>.<tailnet>.ts.net`，再從瀏覽器選單「加到主畫面」。

## 匯入 ChatGPT 舊紀錄

```bat
.venv\Scripts\python -m app.importer list  "D:\...\chatgpt-export.zip" --search 關鍵字
.venv\Scripts\python -m app.importer import "D:\...\chatgpt-export.zip" --id <原本對話的 id> --project <g-p-開頭的 Project id>
```

`list` 會列出每段對話的 id、所屬 Project、則數、標題。`--id` 可重複、`--project` 會匯入該 Project 裡全部對話、`--title` 用標題關鍵字。先加 `--dry-run` 確認。ZIP 只讀不改。

匯入後會馬上檢查長度：超過 240K 的部分會截斷、分段摘要，並建立檢索索引，所以**需要先設好 API key**，也會花一次摘要費用。很長的對話會分成多段摘要。想先只匯入、之後再處理，就加 `--no-compact`，之後再執行：

```bat
.venv\Scripts\python -m app.tools compact <對話串編號>
```

換了 embedding 模型或索引出問題時，執行 `python -m app.tools reindex` 重建全部索引。

## 開機自動啟動、當掉自動重啟

1. 關閉睡眠：`powercfg /change standby-timeout-ac 0`
2. 工作排程器 → 建立工作：
   - 觸發程序：「系統啟動時」
   - 動作：啟動程式 `scripts\run_server.bat`（「開始位置」填這個資料夾）
   - 勾選「不論使用者登入與否均執行」
   - `run_server.bat` 本身是迴圈，程式結束 5 秒後會再啟動；記錄在 `logs\server.log`
3. Tailscale 安裝後預設就是開機啟動的服務；`tailscale serve --bg` 的設定會保留。

## 備份

```bat
.venv\Scripts\python -m app.tools backup "E:\backup\chat"
```

用 SQLite 的線上備份 API，伺服器開著也安全，會連同 `images/`、角色設定與記憶檔一起複製到 `chat-<時間>` 資料夾。建議用工作排程器每天跑 `scripts\backup.bat`，讓 3-2-1 流程備份這個**備份資料夾**，而不是直接複製正在使用的 `chat.sqlite3`。

## 匯出

```bat
.venv\Scripts\python -m app.tools export "D:\chat-export"
```

每條對話串各一份 `.md`（好讀）和 `.json`。JSON 裡的 `pairs` 依原順序把「使用者 → 角色」配成一組，連續同一方的訊息會合併，之後微調本地模型可以直接用。

## 換模型（可攜性）

`config.toml` 的 `[model]`：

- `provider = "openai_responses"`：正式使用。
- `provider = "openai_chat"`，`base_url` 指向本地伺服器（如 `http://127.0.0.1:8080/v1`）：OpenAI 相容的本地模型。
- `provider = "fake"`：不花錢的假模型，測試介面用。

新增其他 API 只要在 `app/providers/` 實作一個有 `stream()` 的類別。

## 測試

```bash
pip install pytest
python -m pytest -q
```

用假模型和不需下載模型的雜湊 embedding 跑完整流程（10 項）：聊天、組裝順序與兩個快取斷點、錯誤與重送、分塊截斷＋摘要＋建索引、[5] 的位置與命中、記憶檔變動時的增量更新、圖片、多串、匯入時自動摘要（含分支與附圖）、匯出、備份、Responses API 串流解析與斷點欄位。

## 第一次使用時要核對的事

1. **快取設定**：照官方[提示快取說明](https://developers.openai.com/api/docs/guides/prompt-caching)，送 `prompt_cache_options: {mode: "explicit", ttl: "12h"}`，斷點寫成 `prompt_cache_breakpoint: {mode: "explicit", ttl: "12h"}`，掛在 input_text 上。usage 裡的快取寫入欄位是 `input_tokens_details.cache_write_tokens`，程式已經會讀。第一次呼叫後，看用量頁的「快取寫」有沒有數字。第二輪的「快取讀」應該接近上一輪的輸入量。
2. **單價**：`[pricing]`，用帳單核對後修改。
3. **檢索門檻**：`min_similarity = 0.35` 是估計的起始值，先用 `tools search` 看實際分數再調整。
