@echo off
REM Restart Ollama with Intel Arc iGPU (Vulkan) enabled.
REM Root cause: Ollama drops integrated GPU unless OLLAMA_IGPU_ENABLE=1

setx OLLAMA_IGPU_ENABLE 1 >nul
setx OLLAMA_VULKAN 1 >nul
setx OLLAMA_KEEP_ALIVE 30m >nul

set OLLAMA_IGPU_ENABLE=1
set OLLAMA_VULKAN=1
set OLLAMA_KEEP_ALIVE=30m

echo Stopping Ollama...
taskkill /F /IM "ollama app.exe" /T >nul 2>&1
taskkill /F /IM ollama.exe /T >nul 2>&1
timeout /t 2 /nobreak >nul

set "OLLAMA_EXE="
where ollama >nul 2>&1 && for /f "delims=" %%i in ('where ollama') do set "OLLAMA_EXE=%%i"
if "%OLLAMA_EXE%"=="" set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA_EXE%" (
  echo [ERROR] Ollama not found. Install Ollama or set OLLAMA_EXE env var.
  exit /b 1
)

echo Starting ollama serve with IGPU...
start "" "%OLLAMA_EXE%" serve
timeout /t 4 /nobreak >nul

echo Warming qwen2.5:1.5b ...
"%OLLAMA_EXE%" run qwen2.5:1.5b "ping" >nul
"%OLLAMA_EXE%" ps
echo.
echo Done. Expect PROCESSOR = GPU. If still CPU, reboot once then run this again.
