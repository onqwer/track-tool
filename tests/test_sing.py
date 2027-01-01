"""노래 음표 모델(sing.py): 조각 나누기와 끝 자르기, 노트 만들기에 들어가는 길, 못 쓸 때. python tests/test_sing.py
모델이 models 폴더(TRACKTOOL_MODELS)에 이미 있으면 진짜로도 듣는다. 없으면 그 시험만 건너뛴다."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"

from tracktool import score as S, sing as A  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402
from tracktool.mega import default_folder  # noqa: E402

SR = A.SR


def voice(notes, seconds):
    """(시작, 끝, 음)을 배음 있는 소리로"""
    y = np.zeros(int(seconds * SR), np.float32)
    for s, e, p in notes:
        t = np.arange(int((e - s) * SR)) / SR
        f = 440 * 2 ** ((p - 69) / 12) * (1 + .004 * np.sin(2 * np.pi * 5.5 * t))
        x = sum(np.sin(2 * np.pi * k * np.cumsum(f) / SR) / k ** 1.5 for k in range(1, 9)) * np.minimum(1, np.minimum(t, t[::-1]) / .03) * .2
        y[int(s * SR):int(s * SR) + len(x)] += x.astype(np.float32)
    return y


def test_pieces():
    y = voice([(1, 2, 60), (4, 44, 62)], 45)
    got = A._pieces(y)
    assert all(len(x) <= A.LONGEST * SR for _, x in got) and len(got) >= 3
    for at, x in got:  # 조각은 원래 소리의 그 자리이고 겹치지 않는다
        i = int(round(at * SR))
        assert np.array_equal(x, y[i:i + len(x)])
    assert all(a + len(x) / SR <= b + 1e-6 for (a, x), (b, _) in zip(got, got[1:]))
    assert A._pieces(np.zeros(SR // 50, np.float32)) == []


def test_trim():
    y = voice([(1, 2, 60)], 4)
    (s, e, p), = A.trim(y, [(1., 3.5, 60.2)])
    assert s == 1 and abs(e - 2) < .05 and p == 60.2
    assert A.trim(y, [(1.2, 1.5, 60.)]) == [(1.2, 1.5, 60.)]


def test_sings():
    from tracktool.voices import ROLE_KO
    yes = ["vocals", "lead-vocal", "back-vocal", "vocals-copy1", "vocals-2", "vocals-1-2", "vocals-pick", "vocals-rest-1", "other-ai-vocals", "vocals-ai-rest",
           "vocals-ai-rest-2", "other-ai-lead-vocal-copy2", "vocals-1-copy1", *(f"vocals-{k}" for k in ROLE_KO)]
    no = ["bass", "bass-1", "drums-1", "other-ai-piano", "vocals-ai-piano", "vocals-ai-drums", "synth-melody", "part1", "other"]
    assert [k for k in yes if not S.sings(k)] == [] and [k for k in no if S.sings(k)] == []


def test_build():
    """노트 만들기가 노래 모델을 쓰고, 실패하면 기본 방법으로 끝까지 가고, 예전 노트는 알려만 준다."""
    d = Path(tempfile.mkdtemp())
    t = np.arange(SR * 6) / SR
    tone = lambda f: sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 6)) * np.exp(-3 * (t % 1)) * .2  # noqa: E731
    st = {k: str(save_audio(np.stack([tone(f)] * 2).astype("f4"), SR, d / "stems" / f"{k}.wav", "float")) for k, f in (("bass", 82.4), ("lead-vocal", 330))}
    of = lambda s, k: [n for n in s["notes"] if n["t"] == k]  # noqa: E731
    first = S.build_score(st, d)
    assert "sung" not in first and "sung_by" not in first and S.old_ear(st, d) == ""
    keep = A.off, A.listen
    A.off = lambda: False
    try:
        assert S.old_ear(st, d) == "edited"
        A.listen = lambda tracks, progress=None: {k: [(.5, 1.25, 64), (2., 9., 66), (5.99, 6.2, 67)] for k in tracks}
        s = S.build_score(st, d)
        assert [(n["s"], n["e"], n["p"]) for n in of(s, "lead-vocal")] == [(.5, 1.25, 64), (2., 6., 66)]
        assert all(.2 <= n["v"] <= 1 for n in of(s, "lead-vocal"))
        assert of(s, "bass") == of(first, "bass") and s["sung"] == 1 and S.old_ear(st, d) == ""

        # 소리가 있는데 모델이 하나도 못 적은 트랙은 예전 답을 지킨다
        A.listen = lambda tracks, progress=None: {k: [] for k in tracks}
        s = S.build_score(st, d)
        assert s["notes"] == first["notes"] and of(s, "lead-vocal") and "sung_by" not in s

        # 더 나눈 노래 조각도 노래 모델이 듣는다. 악기는 듣지 않는다
        bits = {"vocals-1": st["lead-vocal"], "lead-vocal-melody": st["lead-vocal"], "bass-1": st["bass"]}
        asked = []
        A.listen = lambda tracks, progress=None: asked.extend(tracks) or {k: [(.5, 1.25, 64)] for k in tracks}
        s = S.build_score(bits, Path(tempfile.mkdtemp()))
        assert asked == ["vocals-1", "lead-vocal-melody"] and [n["p"] for n in of(s, "vocals-1")] == [64]

        def broken(tracks, progress=None):
            raise A.Unavailable("받지 못했어요.")
        A.listen = broken
        s = S.build_score(st, d)
        assert s["notes"] == first["notes"] and s["sung_by"] == "기본: 받지 못했어요." and "sung" not in s and S.old_ear(st, d) == "edited"
    finally:
        A.off, A.listen = keep


def test_real():
    if not (default_folder() / A.URL.rsplit("/", 1)[-1]).is_file():
        print("  모델 없음: 건너뜀")
        return
    want = [(.5, 1., 60), (1., 1.6, 64), (2., 2.6, 67), (2.6, 3.4, 65)]
    keep, A.off = A.off, lambda: False
    try:
        y = voice(want, 4)
        got, again = (A.listen({"vocals": y})["vocals"] for _ in range(2))
    finally:
        A.off = keep
    assert got == again  # 모델 안에 무작위가 있어도 답은 늘 같다
    assert [n[2] for n in got] == [n[2] for n in want], got
    assert all(abs(a[0] - b[0]) < .05 for a, b in zip(got, want)), got


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("OK", name)
