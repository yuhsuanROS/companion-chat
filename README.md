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
模型 API：OpenAI（預設 gpt-6-sol）、DeepSeek、Kimi 或任何 OpenAI 相容服務，介面上可切換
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
| F5 分塊截斷 | 整包估計值（含預留給 [5] 的 7K）超過上限 240K，就一次砍到下限 120K 以下，切點落在使用者訊息之前。模型的視窗較小時自動縮小，見「Token 預算」 |
| F6 角色設定與核心記憶 | 角色設定一個檔、核心記憶可以多個檔依序合併，以修改時間判斷，**改檔後下一輪生效**，不用重啟 |
| F7 匯入 | `python -m app.importer`：沿 `current_node` 取可見分支，保留原時間戳，附圖一起匯入；**匯入時就把超過門檻的部分摘要並建立索引**；重複匯入會略過 |
| F8 串流 | SSE；等待時顯示「思考中 N 秒」，截斷時顯示「整理較早的對話」 |
| F9 錯誤 | 失敗時使用者訊息標為失敗、顯示錯誤與「重送」；不留半截回覆。伺服器重啟時中斷的訊息也會變成可重送 |
| F10 用量 | 每次請求記錄輸入 / 快取讀 / 快取寫 / 輸出 / 推理 token 與估算費用，失敗但有回報用量的也算；右上角圖示看累計、每日、每月，以及**每一輪實際送出的完整內容** |
| F11 滾動摘要 | 被砍掉的那塊交給模型寫成分節摘要，接在 [3] 後面；失敗不影響聊天，見「滾動摘要」 |
| F12 多條對話串 | 左上角選單新開、切換；點標題改名。每條有自己的歷史、摘要、截斷進度 |
| F13 圖片 | 可一次附多張；存在 `images/`，和文字一起送給模型，也留在歷史裡 |
| 編輯與重新生成 | 每則訊息下方可以複製文字、編輯自己的訊息、重新生成角色的回覆，並用「‹ 1 / 2 ›」切換版本，見「編輯、重新生成與版本」 |
| 選模型 | 在介面上切換模型與推理強度，見「選模型與推理強度」 |
| F14 檢索 | 見下方「檢索怎麼運作」 |

## Token 預算

模型的 context window、輸出上限、加價門檻和單價寫在 `app/models.toml`，可以在 `config.toml` 用 `[models.'模型名稱']` 覆蓋或新增。程式依此算出三條線（括號是 `gpt-6-sol` 與預設設定的數字）：

| 線 | 意思 | 怎麼算 |
| --- | --- | --- |
| target（120K） | 截斷後降到這裡 | `lower_tokens`，模型較小時等比例縮小 |
| soft（240K） | 超過就摘要並截斷 | `upper_tokens` 和 hard 取較小的 |
| hard（258K） | 不送出超過這個長度的請求 | 視窗扣掉 `max_output_tokens`、最大輸入、加價門檻，取最小的，再留 5% 誤差 |

- 平常用本地估算，並以每次 API 回報的 usage 校正。接近上限時，OpenAI 的模型會先呼叫計數端點取得準確數字。
- 空間不夠時的順序：先縮減檢索片段，再把最舊的原文換成摘要。角色設定和核心記憶不會被刪減，放不下時會直接顯示錯誤。
- API 仍回報輸入過長時，自動縮短後重試一次。
- 不在規格表裡的模型，就只用 `upper_tokens` 當上限，啟動時會在記錄裡提醒。

**在介面上改門檻**：右上角用量頁的「上下文長度」可以選檔位（精簡 64K/32K、平衡 120K/60K、標準 240K/120K）或自訂數值，下一輪生效。設定存在資料庫，會蓋過 `config.toml` 的 `upper_tokens`／`lower_tokens`，按「回到預設」就恢復設定檔的值。數字越大，角色逐字記得的近期對話越多，每輪也越貴。調低後的下一輪會先整理一次較早的對話，原文都會保留。

## 滾動摘要

- **原始訊息不會被動到**。摘要和截斷只改變「送給模型的內容」；資料庫也用 trigger 擋下刪除或改寫訊息的操作。
- **內容**：分成事件經過、人物與關係、約定、未完成的話題、情緒與原因、偏好與修正，每條附出處的訊息編號，方便查證。送給模型時會拿掉編號。
- **兩層**：第一層直接來自原文，寫好就不變。摘要區超過 `summary_budget_tokens`（30K）時，把較舊的幾段壓縮成第二層，而且從第一層重寫，不會拿壓縮過的結果反覆壓縮。只有第一層累積到一次讀不完（約 200K tokens）時，才會改用上一層的內容。
- **舊版本都保留**，只標成已取代。
- **失敗時**：原文照常送出，下一輪再試；連續失敗三次後，間隔 5～60 分鐘再試。如果一直失敗到硬上限，會暫時不送最舊的一段，並在上下文裡註明，等摘要恢復後補上。

```bat
.venv\Scripts\python -m app.tools summaries 1 --all          # 對話串 1 的所有摘要，含舊版本
.venv\Scripts\python -m app.tools rebuild-summary 12         # 從原文重寫第 12 段（會呼叫 API）
.venv\Scripts\python -m app.tools edit-summary 12 fixed.txt  # 用檔案內容修正第 12 段
```

想用不同的模型寫摘要，在 `config.toml` 加 `[summary_model]`。

## 編輯、重新生成與版本

- **舊版本一律保留**。編輯和重新生成都是新增一則訊息，原本的訊息和它後面的對話改成「未選用」，隨時可以切換回去。
- 每則訊息用 `parent_id` 記住上一則是誰，同一則後面的幾個選擇就是互相的版本。切換時，後面會接上那個版本原本的對話。
- **送給模型的內容、摘要和檢索都只看目前選定的那一條**。
- 只能在還沒整理成摘要的近期訊息上操作。更早的訊息只能複製文字：摘要是依當時選定的那一條寫的，換了版本就會對不上。
- 重新生成時，新的回覆完整收到後才會換過去；失敗就維持原本的回覆。每次編輯或重新生成都會多一次 API 費用。
- 編輯會沿用原本的附圖，時間戳是送出編輯的時間。
- 匯出的 `.md` 和 `pairs` 只有選定的那一條；其他版本放在 `.json` 的 `other_versions`。

## 從舊版升級

第一次啟動時會自動升級資料庫。升級前會在同一個資料夾留下完整備份 `chat.sqlite3.before-v3`，之後只新增欄位和資料表。舊版在中斷後可能留下範圍重複的摘要，這些會標成已取代。

- 舊的 `[pricing]` 仍然有效，會當成目前聊天模型的單價。換模型時請把它拿掉，改用規格表。
- 要退回舊版程式，請還原那份備份；舊版不認得「已取代」的摘要和「未選用」的訊息版本，直接開新資料庫會把它們也送出去。

## 檢索怎麼運作（F14）

| 來源 | 切法 | 每輪最多 |
| --- | --- | --- |
| `retrieval_memories.txt`（核心以外的記憶條目） | 一條一段 | 記憶＋文件合計 10 段 |
| `documents\` 資料夾的 .md/.txt（例如信件、日記） | 依段落切，每段約 1,000 tokens 以內 | （同上） |
| 各對話串已截掉的舊訊息 | 一輪一段（使用者＋角色的回覆） | 3 段，每段連前後各一輪帶出 |

- 查詢內容是「角色上一則回覆＋本輪訊息」。還在原文視窗裡的訊息不會被撈到，因為只有已截斷的訊息才會進索引。角色設定或核心記憶裡已有的文字也不會重複放。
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

## 選模型與推理強度

右上角用量頁的「模型」可以直接切換，下一則訊息起生效，重開後也會記得。對話、摘要和記憶都沿用。內建的選項：

| 模型 | 金鑰的環境變數 | 可選的推理強度 |
| --- | --- | --- |
| `config.toml` 的 `[model]`（預設 `gpt-6-sol`） | `OPENAI_API_KEY` | 依模型 |
| GPT-6.3 Astra、GPT-6.2 Sol | `OPENAI_API_KEY` | 低～最高 |
| GPT-6.1 Terra、GPT-6 Luna | `OPENAI_API_KEY` | 關閉～最高 |
| DeepSeek V4.1 Flash | `DEEPSEEK_API_KEY` | 關閉、低、高、最高 |
| Kimi K3.2 Flash | `MOONSHOT_API_KEY` | 低～最高（不能關閉） |

設好環境變數（Windows 用 `setx DEEPSEEK_API_KEY "sk-..."`）並重新啟動，那個選項就可以選。金鑰只留在伺服器，不會送到瀏覽器。

**要用其他模型**，在 `config.toml` 加一段就會出現在選單裡。只要是 OpenAI 相容的 API 都可以，例如 OpenRouter、Ollama、llama.cpp、vLLM：

```toml
[options.my-model]
provider = 'openai_chat'
base_url = 'http://127.0.0.1:11434/v1'
name = 'my-model'
# api_key_env = 'MY_API_KEY'             # 雲端服務才需要
# max_tokens_field = 'max_completion_tokens'  # 有些服務的輸出上限用這個欄位

[models.'my-model']
context_window = 131072                  # 不寫就不知道上限，只用 [context] 的門檻
# reasoning_efforts = ['low', 'medium', 'high']  # 支援推理強度才寫，介面上就能選
# vision = false                         # 看不懂圖片時，附圖改成文字註記
# input = 0.0                            # 單價，每百萬 tokens 的美元
# output = 0.0
```

- **換到別家服務，角色設定、記憶和對話內容就會送到那一家。** 介面上套用前會提醒。
- 快取不能跨模型共用，換模型後的第一則要重新處理整包輸入，會比較貴。
- 摘要預設跟著聊天模型走；設了 `[summary_model]` 就固定用那個。
- 回覆因為長度上限或服務中斷而沒寫完時，會當成失敗並可重送，不會存下半截。推理強度開得很高時如果常遇到，調高 `max_output_tokens`。
- 模型的思考內容預設不顯示；想看就把 `reasoning_summary` 設成 `'auto'`。
- DeepSeek 的費用用尖峰價估算，離峰時實際只要一半。

內建選項寫在 `app/models.toml`。要修改或隱藏，在 `config.toml` 用同樣的名稱覆蓋，例如 `[options.kimi-flash]` 加 `enabled = false`。Kimi 的中國站帳號要把 `base_url` 改成 `https://api.moonshot.cn/v1`。

新增其他 API 只要在 `app/providers/` 實作一個有 `stream()` 的類別。

## 測試

```bash
pip install pytest
python -m pytest -q
```

用假模型和不需下載模型的雜湊 embedding 跑完整流程。`test_v0.py`：聊天、組裝順序與兩個快取斷點、錯誤與重送、分塊截斷＋摘要＋建索引、[5] 的位置與命中、記憶檔變動時的增量更新、圖片、多串、匯入時自動摘要（含分支與附圖）、匯出、備份、Responses API 串流解析與斷點欄位。`test_context.py`：預算計算、數千輪對話、摘要失敗與中斷、壓縮不走樣、送出內容的重建、舊資料庫升級。`test_models.py`：選模型與推理強度、金鑰不會送到別的服務、DeepSeek／Kimi 的請求格式與串流解析。`test_versions.py`：編輯、重新生成、切換版本，以及它們和摘要、檢索的配合。

假模型只能驗證流程。摘要寫得好不好，要用真的模型看過才知道。

## 第一次使用時要核對的事

1. **快取設定**：照官方[提示快取說明](https://developers.openai.com/api/docs/guides/prompt-caching)，送 `prompt_cache_options: {mode: "explicit", ttl: "12h"}`，斷點寫成 `prompt_cache_breakpoint: {mode: "explicit", ttl: "12h"}`，掛在 input_text 上。usage 裡的快取寫入欄位是 `input_tokens_details.cache_write_tokens`，程式已經會讀。第一次呼叫後，看用量頁的「快取寫」有沒有數字。第二輪的「快取讀」應該接近上一輪的輸入量。
2. **單價**：`app/models.toml` 的數字用帳單核對，有出入就在 `config.toml` 的 `[models.*]` 修改。
3. **檢索門檻**：`min_similarity = 0.35` 是估計的起始值，先用 `tools search` 看實際分數再調整。
