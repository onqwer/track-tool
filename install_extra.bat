@echo off
rem Optional: note analysis (Spotify Basic Pitch, runs on ONNX, no TensorFlow). Run after install.bat.
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run install.bat first & pause & exit /b 1)
python -m pip install -r requirements-extra.txt || goto :fail
python -m pip install --no-deps basic-pitch==0.4.0 || goto :fail
python -m pip install --no-deps tinysoundfont==0.3.7 || goto :fail
python -c "from tracktool.notes import _model; _model(); print('[OK] Note analysis ready')" || goto :fail
pause
exit /b 0
:fail
echo [ERROR] Extra install failed.
pause
exit /b 1
