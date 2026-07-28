@echo off
setlocal
chcp 65001 >nul 2>&1
cd /d "%~dp0"

echo.
echo ========================================
echo   Energy Storage Edge Agent
echo   Intent + Voice + DB + Knowledge QA
echo ========================================
echo.

REM Check Python via py launcher
where py >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set PYTHON=py
    goto :found_python
)
where python >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set PYTHON=python
    goto :found_python
)
echo [ERROR] Python not found. Please install Python 3.11+.
pause
exit /b 1

:found_python

REM Check .env
if not exist ".env" (
    echo [ERROR] .env file not found.
    pause
    exit /b 1
)

REM Create venv if not exists
if not exist ".venv" (
    echo [1/3] Creating virtual environment...
    %PYTHON% -m venv .venv
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to create venv.
        pause
        exit /b 1
    )
    call .venv\Scripts\activate.bat
    echo [2/3] Installing dependencies...
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

REM Read PORT from .env (default 8100)
set PORT=8100
for /f "usebackq tokens=1,* delims==" %%A in (`.env`) do (
    if /i "%%A"=="PORT" set PORT=%%B
)

echo [3/3] Starting server...
echo.
echo   API:     http://localhost:%PORT%
echo   Docs:    http://localhost:%PORT%/docs
echo   Health:  http://localhost:%PORT%/health
echo.

REM Warn if configured port already in use
netstat -ano | findstr ":%PORT%" | findstr "LISTENING" >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [WARN] Port %PORT% is already in use.
    echo        Close the old process first, or you will see bind error 10048.
    echo        Tip: netstat -ano ^| findstr :%PORT%
    echo.
)

set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
.venv\Scripts\python -m app.main
