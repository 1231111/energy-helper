@echo off
setlocal
cd /d "%~dp0\.."

echo [Piper] install package + download zh_CN-huayan-medium ...
call .venv\Scripts\activate.bat
pip install -U piper-tts
if errorlevel 1 (
  echo [WARN] piper-tts install failed. C engine will stay unavailable.
  exit /b 1
)

set OUT=models\tts\piper
if not exist "%OUT%" mkdir "%OUT%"

set BASE=https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/zh/zh_CN/huayan/medium
set VOICE=zh_CN-huayan-medium

echo Downloading %VOICE%.onnx ...
powershell -NoProfile -Command "Invoke-WebRequest -Uri '%BASE%/%VOICE%.onnx' -OutFile '%OUT%\%VOICE%.onnx'"
powershell -NoProfile -Command "Invoke-WebRequest -Uri '%BASE%/%VOICE%.onnx.json' -OutFile '%OUT%\%VOICE%.onnx.json'"

if exist "%OUT%\%VOICE%.onnx" (
  echo [OK] Model ready: %OUT%\%VOICE%.onnx
  echo Restart start.bat, then choose C on the page.
) else (
  echo [ERROR] Download failed. Place files manually under %OUT%
  exit /b 1
)
