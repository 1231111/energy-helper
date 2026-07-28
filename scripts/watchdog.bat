@echo off
title AI Meeting Tool Watchdog
echo =========================================
echo   Watchdog — 服务守护进程
echo   每 30 秒检查一次健康，3 次失败自动重启
echo =========================================
powershell -ExecutionPolicy Bypass -File "%~dp0watchdog.ps1"
pause
