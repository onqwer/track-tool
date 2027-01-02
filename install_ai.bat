@echo off
rem Optional: local AI for prompt editing (Ollama). Nothing is sent to the internet when editing.
cd /d "%~dp0"
set MODEL=gemma4:e4b
if not "%TRACKTOOL_OLLAMA_MODEL%"=="" set MODEL=%TRACKTOOL_OLLAMA_MODEL%
where ollama >nul 2>&1
if errorlevel 1 (
  echo Ollama is not installed.
  echo 1. Download and install it from https://ollama.com/download
  echo 2. Run this file again.
  pause
  exit /b 1
)
echo Downloading model %MODEL% (about 6.6 GB; for a smaller PC set TRACKTOOL_OLLAMA_MODEL=qwen3:4b, 2.5 GB, only once)...
ollama pull %MODEL% || (echo [ERROR] Model download failed & pause & exit /b 1)
echo [OK] Local AI ready. Start TrackTool with run.bat.
pause
