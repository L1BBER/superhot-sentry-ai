@echo off
setlocal
cd /d "%~dp0"
title Close all SUPERHOT Sentry AI processes
chcp 65001 >nul 2>nul

echo Closing current and previous SUPERHOT Sentry AI versions...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\close_all_bots.ps1"

echo.
echo Done. The SUPERHOT game itself was not closed.
pause
exit /b 0
