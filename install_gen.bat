@echo off
rem Optional: song generation with ACE-Step 1.5 (open source, MIT). NVIDIA GPU recommended.
rem Installs into the "ace-step" folder next to TrackTool, with its own environment (uv).
cd /d "%~dp0"
where uv >nul 2>&1
if errorlevel 1 (
  echo Installing uv (Python package manager used by ACE-Step)...
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" || goto :fail
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where git >nul 2>&1
if errorlevel 1 (
  echo Git is not installed. Either install Git from https://git-scm.com/download/win and run this again,
  echo or download the Windows portable package ACE-Step-1.5.7z from https://github.com/ACE-Step/ACE-Step-1.5
  echo and extract it into a folder named "ace-step" next to this file.
  pause
  exit /b 1
)
if not exist ace-step (
  git clone https://github.com/ACE-Step/ACE-Step-1.5.git ace-step || goto :fail
)
cd ace-step
uv sync || goto :fail
echo.
echo [OK] ACE-Step installed. Run start_gen.bat before using the "5. Generate" tab.
echo      Models (several GB) download automatically on first start.
pause
exit /b 0
:fail
echo [ERROR] ACE-Step install failed. See the messages above.
pause
exit /b 1
