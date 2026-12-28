# PyInstaller 설정 (build_exe.bat가 사용). 윈도우 실기 빌드는 아직 검증 전.
from PyInstaller.utils.hooks import collect_all, copy_metadata

datas, binaries, hidden = [("tracktool/assets", "tracktool/assets")], [], []
for pkg in ["gradio", "gradio_client", "safehttpx", "groovy", "demucs", "librosa", "soundfile",
            "lameenc", "julius", "einops", "sphn", "safetensors", "huggingface_hub", "transformers",
            "tokenizers", "yt_dlp", "imageio_ffmpeg", "basic_pitch", "onnxruntime", "pretty_midi", "mir_eval"]:
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hidden += h
    except Exception:
        pass
for pkg in ["gradio", "gradio_client", "torch", "demucs", "librosa", "huggingface_hub", "tqdm", "numpy", "transformers",
            "tokenizers", "safetensors", "regex", "requests", "filelock", "packaging", "pyyaml"]:
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

a = Analysis(["TrackTool.py"], datas=datas, binaries=binaries, hiddenimports=hidden,
             module_collection_mode={"gradio": "py"})
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="TrackTool", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="TrackTool")
