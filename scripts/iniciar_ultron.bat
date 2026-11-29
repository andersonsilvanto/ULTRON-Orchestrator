@echo off
chcp 65001 >nul
title ULTRON - Multi-Agent Orchestrator
cd /d "%~dp0\.."

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo [ULTRON] Arquivo .env criado a partir do .env.example.
    )
)

echo [ULTRON] Iniciando servidor local na porta 8000...
start "ULTRON Gateway" /min ".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000

timeout /t 3 /nobreak >nul
start "" "http://127.0.0.1:8000/ui"

echo [ULTRON] Interface HUD aberta em http://127.0.0.1:8000/ui
echo [ULTRON] Pressione qualquer tecla para fechar esta janela (o servidor continuara rodando minimizado).
pause >nul
