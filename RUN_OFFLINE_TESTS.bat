@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul 2>nul
set "PY=%LOCALAPPDATA%\SHSentryAI\py311\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Середовище ще не встановлене. Спочатку запусти START_BOT.bat.
    pause
    exit /b 1
)
"%PY%" -m compileall -q superhot_sentry tools main.py
if errorlevel 1 goto :failed
for %%T in (test_v460.py test_v461.py test_v470.py test_v480.py test_v490.py test_v500.py test_v510.py test_v520.py test_v530.py) do (
    "%PY%" "tools\%%T"
    if errorlevel 1 goto :failed
)
echo.
echo Усі профільні офлайн-тести пройдено.
pause
exit /b 0
:failed
echo.
echo Тести завершилися з помилкою.
pause
exit /b 1
