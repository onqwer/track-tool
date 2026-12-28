"""자동 트랙 구성과 링크 받기 테스트 (인터넷 없이 내 컴퓨터 안의 임시 서버로 검사).
   python tests/test_auto_fetch.py
"""
import http.server
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.fetch import FetchError, fetch, to_wav  # noqa: E402
from tracktool.plan import analyze_stems, apply_plan, plan_markdown  # noqa: E402
from tracktool.separate import separate_auto  # noqa: E402


def stems_fixture(d: Path, sr=44100, sec=12.0):
    t = np.arange(int(sr * sec)) / sr
    rng = np.random.default_rng(0)
    kick = np.zeros_like(t)
    for k in np.arange(0, sec, 0.5):
        i = int(k * sr); n = min(int(0.15 * sr), len(t) - i); tt = np.arange(n) / sr
        kick[i:i + n] += np.sin(2 * np.pi * (60 + 80 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 18)
    mel = 0.3 * np.sin(2 * np.pi * 440 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
    parts = {
        "drums": 0.5 * kick,
        "bass": 0.3 * np.sin(2 * np.pi * 55 * t),
        "other": 0.08 * np.sin(2 * np.pi * 330 * t),
        "vocals": mel,
        "guitar": 0.004 * rng.standard_normal(len(t)),  # 새어 들어온 작은 소리
        "piano": np.zeros_like(t),                       # 무음
    }
    out = {}
    for k, v in parts.items():
        out[k] = save_audio(np.stack([v, v]), sr, d / f"{k}.wav", "float")
    return out


def serve(directory: Path):
    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(directory), **kw)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/watch"):  # 확장자 없는 '스트리밍 페이지' 흉내
                data = (directory / "song.mp3").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            super().do_GET()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def run():
    tmp = Path(tempfile.mkdtemp(prefix="tracktool_auto_"))
    raw = stems_fixture(tmp / "raw")
    stats = analyze_stems(raw)
    print(plan_markdown(stats))
    keep = {s.name for s in stats if s.keep}
    assert keep == {"drums", "bass", "other", "vocals"}, keep
    final = apply_plan(raw, list(keep), tmp / "final")
    assert set(final) == keep
    # 합친 뒤에도 전체 소리는 그대로여야 함
    total_raw = sum(load_audio(p)[0] for p in raw.values())
    total_new = sum(load_audio(p)[0] for p in final.values())
    assert np.max(np.abs(total_raw - total_new)) < 1e-5
    # 직접 바꾸기: 보컬도 합치기
    final2 = apply_plan(raw, ["drums", "bass"], tmp / "final")
    assert set(final2) == {"drums", "bass", "other"} and not (tmp / "final" / "vocals.wav").exists()
    print("자동 구성·합치기·직접 바꾸기 통과")

    # 자동 분리 전체 경로 (학습 안 된 시험 모델로 코드 경로만 확인)
    from demucs.pretrained import get_model
    song_wav = tmp / "song.wav"
    save_audio(sum(load_audio(p)[0] for p in raw.values()) * 0.5, 44100, song_wav, "wav")
    st, rw, ss = separate_auto(song_wav, tmp / "auto", model=get_model("demucs_unittest"))
    print("자동 분리 경로:", list(rw), "→", list(st))

    # 링크 받기: mp3/m4a 만들어 로컬 서버로 제공
    to_wav(song_wav, tmp / "tmp.wav")
    import subprocess
    from tracktool.fetch import ffmpeg_exe
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(song_wav), str(tmp / "song.mp3")], check=True)
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(song_wav), "-c:a", "aac", str(tmp / "song.m4a")], check=True)
    a, sr = load_audio(tmp / "song.m4a")  # soundfile이 못 읽는 형식 → ffmpeg 변환 경로
    assert a.shape[0] == 2 and abs(a.shape[1] / sr - 12) < 0.1
    srv = serve(tmp)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    w1, t1 = fetch(f"{base}/song.mp3", tmp / "dl")
    print("직접 주소 받기:", w1.name, f"{load_audio(w1)[0].shape[1] / 44100:.1f}초")
    w2, t2 = fetch(f"{base}/watch?v=abc", tmp / "dl2")   # yt-dlp 경로
    print("yt-dlp 경로 받기:", w2.name, f"{load_audio(w2)[0].shape[1] / 44100:.1f}초")
    for bad in ["https://open.spotify.com/track/xyz", "https://www.melon.com/song/detail.htm?songId=1",
                "https://music.apple.com/kr/album/x", "ftp://example.com/a.mp3"]:
        try:
            fetch(bad, tmp / "x")
            raise AssertionError("막혀야 함: " + bad)
        except FetchError as e:
            print("  차단 확인:", str(e)[:50])
    srv.shutdown()
    print("\n모든 테스트 통과. 결과 폴더:", tmp)


if __name__ == "__main__":
    run()
