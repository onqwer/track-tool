@echo off
rem Optional: note analysis (Spotify Basic Pitch, runs on ONNX, no TensorFlow) and chords (SheetSage2). Run after install.bat.
rem Run again after install_gpu.bat: torchaudio has to match torch.
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run install.bat first & pause & exit /b 1)
python -m pip install -r requirements-extra.txt || goto :fail
python -m pip install --no-deps basic-pitch==0.4.0 || goto :fail
python -m pip install --no-deps tinysoundfont==0.3.7 || goto :fail
python -m pip install --no-deps beat-this==1.1.0 || goto :fail
python -m pip install --no-deps muscriptor==0.4.0 || goto :fail
for /f %%V in ('python -c "import torch; print(2,min(int(torch.__version__.split(chr(46))[1]),11),sep=chr(46))"') do set TA=%%V
python -m pip install --no-deps "torchaudio==%TA%.*" || goto :fail
python -c "import torchaudio, mir_eval, pretty_midi; print('[OK] Chord model ready to download')" || goto :fail
python -c "from tracktool.notes import _model; _model(); print('[OK] Note analysis ready')" || goto :fail
pause
exit /b 0
:fail
echo [ERROR] Extra install failed.
pause
exit /b 1
