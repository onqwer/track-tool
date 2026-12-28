@echo off
rem Builds dist\TrackTool\TrackTool.exe (folder is large, about 1-2 GB because of PyTorch).
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run install.bat first & pause & exit /b 1)
python -m pip install pyinstaller
pyinstaller --noconfirm --clean tracktool.spec
echo.
echo Done: dist\TrackTool\TrackTool.exe
pause
