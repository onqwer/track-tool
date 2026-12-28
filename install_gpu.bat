@echo off
rem Optional: NVIDIA GPU acceleration. Run after install.bat.
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run install.bat first & pause & exit /b 1)
python -m pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
pause
