@echo off
title ISL Vision - Real-Time Indian Sign Language Recognition
echo =====================================================================
echo   Real-Time Indian Sign Language (ISL) Recognition System
echo   Starting server at http://localhost:8000
echo =====================================================================
echo.
"%~dp0.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
