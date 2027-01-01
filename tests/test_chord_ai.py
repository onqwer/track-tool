"""화음 모델(chord_ai.py) 테스트. 모델은 받지 않고 가짜 모델로 본다.   python tests/test_chord_ai.py"""
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import chord_ai as C, chords as K, score as S  # noqa: E402

KINDS = ("maj", "min", "dim", "aug", "maj7", "min7", "7", "hdim7", "dim7", "minmaj7", "sus2", "sus4", "sus4(b7)", "maj6", "min6")  # 모델이 낼 수 있는 모든 화음
TURN = {"maj": ("/2", "/3", "/5"), "min": ("/2", "/b3", "/5"), "maj7": ("/3", "/5", "/7"), "min7": ("/b3", "/5", "/b7"), "7": ("/3", "/5", "/b7")}


class Fake:
    """2초마다 바뀌는 곡의 화음을 창의 시각으로 답한다. 곡 전체의 시각은 소리에 적어 둔 값으로 안다."""
    def transcribe(self, y, sampling_rate, output_dir, dtype, prompts, overlap_seconds, lookahead_seconds):
        at, sec = float(y[0]) * 1000, len(y) / sampling_rate
        rows = [(max(2 * i - at, 0), min(2 * i + 2 - at, sec), ("C:maj", "A:min7/b3")[i % 2]) for i in range(int(at // 2), int((at + sec) / 2) + 1)]
        d = Path(output_dir)
        (d / "chord.lab").write_text("".join(f"{a:.3f}\t{b:.3f}\t{n}\n" for a, b, n in rows if b > a))
        (d / "beat.lab").write_text("".join(f"{t - at:.3f}\t1\n" for t in np.arange(np.ceil(at * 2) / 2, at + sec, .5)))
        for k in ("downbeat", "key"):
            (d / f"{k}.lab").write_text("")


def song(sec):
    return (np.arange(int(sec * C.SR)) / C.SR / 1000).astype("f8")


def test_names():
    for i, r in enumerate(K.SHARP):
        for k in KINDS:
            for t in (*TURN.get(k, ()), ""):
                got = C.parse(f"{r}:{k}{t}")
                assert got and got[0] == i and got[1] in K.TONES, (r, k, t, got)
                assert S.parse_chord(K.chord_name(*got)) == got
                easy = S.EASY.get(got[1], got[1])
                assert easy in K.TONES
    assert C.parse("N") is None and C.parse("X") is None and C.parse("Bb:sus4(b7)") == (10, "7sus4") and C.parse("Eb") == (3, "")
    js = (Path(S.__file__).parent / "assets" / "score.js").read_text(encoding="utf-8")
    assert all(f'["{k}", ' in js for k in K.TONES), "화음 고르는 칸에 없는 이름이 있다"


def test_windows():
    """겹쳐 들어도 이음매에 빈틈·겹침·빠진 박이 없다."""
    for sec in (7.0, 40.0, 41.0, 70.0, 123.4):
        got = C.listen(Fake(), song(sec))
        beats = [b[0] for b in got["beat"]]
        assert np.allclose(beats, np.arange(0, sec, .5)[:len(beats)], atol=.002) and len(beats) == len(np.arange(0, sec, .5)), (sec, len(beats))
        assert all(type(x) is float for r in got["chord"] for x in r[:2]), sec
        c = C.tidy(got["chord"])
        assert c[0]["start"] == 0 and abs(c[-1]["end"] - sec) < .01 and all(abs(a["end"] - b["start"]) < .003 for a, b in zip(c, c[1:])), (sec, c)
        assert [(x["root"], x["shape"]) for x in c] == [((0, ""), (9, "m7"))[i % 2] for i in range(len(c))] and len(c) == int(np.ceil(sec / 2)), (sec, len(c))


def test_tidy():
    got = C.tidy([(0, 1, "N"), (1, 2, "G:7"), (2, 3, "G:7/3"), (3, 3.01, "C:maj"), (3.01, 4, "N"), (4, 5, "G:7")])
    assert [(c["start"], c["end"], c["shape"]) for c in got] == [(1, 3, "7"), (4, 5, "7")], got


def test_off():
    """모델이 없거나 꺼져 있으면 다른 오류가 아니라 ChordsUnavailable이다. 그러면 build_score가 기본 방법을 쓴다."""
    os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"
    try:
        C.find(np.ones(48000) * .1, 24000)
        raise AssertionError("오류가 나야 한다")
    except C.ChordsUnavailable:
        pass
    finally:
        del os.environ["TRACKTOOL_BASIC_CHORDS"]
    assert C.find(np.zeros(48000), 24000) == []

    class Broken:
        def transcribe(self, *a, **k):
            raise KeyError("x")
    real, C.resample = C.resample, lambda y, sr: y
    try:
        C.find(np.ones(48000) * .1, 24000, model=Broken())
        raise AssertionError("오류가 나야 한다")
    except C.ChordsUnavailable:
        pass
    finally:
        C.resample = real


if __name__ == "__main__":
    for fn in (test_names, test_windows, test_tidy, test_off):
        fn()
        print("통과", fn.__name__)
    print("모든 테스트 통과")
