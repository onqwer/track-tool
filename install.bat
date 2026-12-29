@echo off
setlocal
cd /d "%~dp0"
set PY=
for %%V in (3.12 3.11 3.13 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V
  )
)
if not defined PY (
  python -c "import sys" >nul 2>&1 && set PY=python
)
if not defined PY (
  echo [ERROR] Python 3.10-3.13 not found. Install it from https://www.python.org/downloads/windows/
  echo         and tick "Add python.exe to PATH" during setup.
  pause
  exit /b 1
)
echo Using: %PY%
if not exist .venv (
  %PY% -m venv .venv || goto :fail
)
call .venv\Scripts\activate.bat || goto :fail
python -m pip install --upgrade pip || goto :fail
python -m pip install -r requirements.txt || goto :fail
echo.
echo [OK] Installation finished. Double-click run.bat to start TrackTool.
where nvidia-smi >nul 2>&1 && (
  echo.
  echo NVIDIA graphics card found. Run install_gpu.bat once before run.bat,
  echo or track separation will be many times slower.
)
pause
exit /b 0
:fail
echo [ERROR] Installation failed. See the messages above.
pause
exit /b 1
