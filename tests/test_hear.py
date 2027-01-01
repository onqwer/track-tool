"""음표를 누르면 그 음이 들리게: 화면에 주는 파일 주소와 바이트 자리가 맞는지.
   python tests/test_hear.py
"""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tracktool import app  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
import test_flex as F  # noqa: E402  같은 합성 곡


def ask(state, t, **more):
    return json.loads(app.do_hear(state, json.dumps({"dir": Path(state["dir"]).name, "t": t, "key": "k", "n": 7, **more})))


def cut(path, r, s, n):
    """화면이 하듯 바이트로 잘라 읽는다."""
    b = Path(path).read_bytes()[r["at"] + s * r["ch"] * 4:][:n * r["ch"] * 4]
    return np.frombuffer(b, "<f4").reshape(-1, r["ch"]).T


def test_track_sound():
    d, stems = F.song("hear_song")
    state = {"dir": str(d), "stems": dict(stems)}
    for t, p in stems.items():
        r = ask(state, t)
        a, sr = load_audio(p)
        assert (r["sr"], r["ch"], r["frames"], r["n"], r["key"]) == (sr, a.shape[0], a.shape[1], 7, "k") and "error" not in r, r
        assert np.array_equal(cut(p, r, 1000, 500), a[:, 1000:1500]) and Path(p).name in r["url"] and "notes" not in r


def test_played_sound():
    """악기로 바꾼 트랙은 연주한 소리와, 연주에서 그 음이 있는 자리를 준다. 원본 재생이면 원래 소리."""
    d, stems = F.song("hear_played")
    state = {"dir": str(d), "stems": dict(stems)}
    app.do_score(state)
    sets = {k: [0, 0, False, False, "piano" if k == "guitar" else "", {}] for k in stems}
    r = ask(state, "guitar", set=sets, grid=1)
    assert "error" not in r and "/play/" in r["url"] and r["notes"], r
    f = next((d / "play").glob("guitar.*.wav"))
    a, sr = load_audio(f)
    s, e, p = r["notes"][0]
    x = cut(f, r, int(s * sr), int((e - s) * sr))
    assert np.array_equal(x, a[:, int(s * sr):int(s * sr) + x.shape[1]]) and np.abs(x).max() > 1e-3
    assert "/stems/" in ask(state, "guitar", raw=True)["url"]


def test_bad_asks():
    d, stems = F.song("hear_bad")
    state = {"dir": str(d), "stems": dict(stems)}
    assert app.do_hear(state, "x") == "" and "error" in ask(state, "없음") and "error" in ask({**state, "stems": {}}, "guitar")
    assert "error" in json.loads(app.do_hear(state, json.dumps({"dir": "other", "t": "guitar"})))


def test_wav_shapes():
    """fact 같은 다른 칸이 앞에 있어도, 확장형 머리말이어도 소리 자리를 찾는다. 모르는 모양은 거절한다."""
    tmp = Path(tempfile.mkdtemp())
    x = np.arange(20, dtype="<f4").reshape(-1, 2)
    chunk = lambda k, b: k + struct.pack("<I", len(b)) + b + b"\0" * (len(b) % 2)  # noqa: E731
    fmt = struct.pack("<HHIIHH", 3, 2, 48000, 48000 * 8, 8, 32)
    ext = struct.pack("<HHIIHHHHIH14s", 0xFFFE, 2, 48000, 48000 * 8, 8, 32, 22, 32, 3, 3, b"\0" * 14)
    for f in (fmt, ext):
        body = b"WAVE" + chunk(b"LIST", b"abc") + chunk(b"fmt ", f) + chunk(b"fact", b"1234") + chunk(b"data", x.tobytes())
        (tmp / "a.wav").write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        r = app._wav_data(tmp / "a.wav")
        assert (r["sr"], r["ch"], r["frames"]) == (48000, 2, 10) and np.array_equal(cut(tmp / "a.wav", r, 0, 10).T, x)
    save_audio(np.zeros((2, 100)), 44100, tmp / "b.wav", "wav16")
    (tmp / "c.wav").write_bytes(b"RIFF")
    for bad in ("b.wav", "c.wav"):
        try:
            app._wav_data(tmp / bad)
        except ValueError:
            continue
        raise AssertionError(bad)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("통과:", name)
