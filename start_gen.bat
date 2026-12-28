@echo off
rem Starts the local ACE-Step 1.5 API server at http://127.0.0.1:8001 (keep this window open).
cd /d "%~dp0ace-step" || (echo Run install_gen.bat first & pause & exit /b 1)
if exist start_api_server.bat (
  call start_api_server.bat
) else (
  set ACESTEP_API_HOST=127.0.0.1
  uv run acestep-api
)
pause
