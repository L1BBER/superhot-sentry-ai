@echo off
setlocal
cd /d "%~dp0"
title SUPERHOT Sentry AI - automatic setup
chcp 65001 >nul 2>nul

where powershell.exe >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Windows PowerShell was not found.
    echo This launcher requires Windows 10 or Windows 11.
    echo.
    pause
    exit /b 1
)

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\bootstrap.ps1"
set "BOOTSTRAP_EXIT=%ERRORLEVEL%"

if not "%BOOTSTRAP_EXIT%"=="0" (
    echo.
    echo Installation or launch failed.
    echo Open install_log.txt in this folder for details.
    echo.
    pause
)

exit /b %BOOTSTRAP_EXIT%
