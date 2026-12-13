@echo off
REM 啟動後端；程式當掉時 5 秒後自動重啟。給「工作排程器」在開機時執行。
chcp 65001 >nul
cd /d "%~dp0.."
:loop
".venv\Scripts\python.exe" -m app.main >> "logs\server.log" 2>&1
echo [%date% %time%] server exited with %errorlevel%, restarting in 5s >> "logs\server.log"
timeout /t 5 /nobreak >nul
goto loop
