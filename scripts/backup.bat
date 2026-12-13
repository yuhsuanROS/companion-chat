@echo off
REM 線上備份資料庫與圖片。把目的地改成你的外接硬碟或 Google Drive 同步資料夾。
chcp 65001 >nul
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m app.tools backup "backups"
