"""박자표·마디 첫 박·두 배/절반 빠르기(tracktool/meter.py, M3) 시험. python tests/test_meter.py  (몇 초)

사람이 적은 정답으로 잰 값은 tests/measure_meter.py(When in Rome·Groove MIDI를 따로 받아야 함)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import meter as M  # noqa: E402

FAIL = []


def ok(cond, what):
    print(("  ok  " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def song(meters, bpm=100, pick=0, seed=0):
    """마디마다 박자를 주는 합성 곡: 첫 박에 킥·베이스·화음, 그 밖의 박에 스네어, 반 박마다 하이햇, 선율."""
    rng = np.random.default_rng(seed)
    spb = 60 / bpm
    notes, at = [], pick
    roots = [0, 9, 5, 7]
    for b, m in enumerate(meters):
        r = roots[(b // 2) % 4]
        for k in range(m):
            t = (at + k) * spb
            notes.append({"t": "drums", "s": t, "e": t + .1, "p": 36 if k == 0 else 38 if k % 2 or m in (3, 5, 7) else 42, "v": .8})
            notes.append({"t": "drums", "s": t + spb / 2, "e": t + spb / 2 + .05, "p": 42, "v": .3})
        notes.append({"t": "bass", "s": at * spb, "e": (at + m - .2) * spb, "p": 36 + r, "v": .8})
        for iv in (0, 4 if r in (0, 5, 7) else 3, 7):
            notes.append({"t": "piano", "s": at * spb, "e": (at + m) * spb, "p": 60 + (r + iv) % 12, "v": .6})
        for k in range(m * 2):
            if rng.random() < .5:
                notes.append({"t": "vocals", "s": (at + k / 2) * spb, "e": (at + k / 2 + .45) * spb, "p": 72 + int(rng.choice([0, 2, 4, 7])), "v": .7})
        at += m
    return notes, np.arange(at + 2) * spb


def test_meters():
    print("3·4·5·6·7박과 못갖춘마디")
    for m, pick in ((3, 0), (4, 1), (5, 2), (6, 0), (7, 3)):
        notes, beats = song([m] * 16, pick=pick, seed=m)
        got = M.find_meter(notes, beats)
        ok((got["meter"], got["bar"], got["scale"], got["shift"]) == (m, pick % m, 1.0, 0.0),
           f"{m}박, 첫 박 {pick}: {got['meter']}박, 첫 박 {got['bar']}, 확신 {got['sure']}")


def test_units():
    print("박이 두 배·절반·반 박 밀려 잡힌 경우")
    notes, beats = song([4] * 16, bpm=100, seed=1)
    for name, b, want in (("두 배", np.sort(np.concatenate([beats, (beats[:-1] + beats[1:]) / 2])), (0.5, 0.0)),
                          ("절반", beats[::2], (2.0, 0.0)), ("반 박", (beats[:-1] + beats[1:]) / 2, (1.0, 0.5))):
        got = M.find_meter(notes, b)
        nb = M.fix_beats(b, got["scale"], got["shift"])
        down = nb[got["bar"]] if got["bar"] < len(nb) else -1
        ok((got["scale"], got["shift"]) == want and got["meter"] == 4 and np.min(np.abs(beats[::4] - down)) < 0.15,
           f"{name}: scale {got['scale']}, shift {got['shift']}, {got['meter']}박, 첫 박 {down:.2f}초")


def test_change_and_edges():
    print("박자가 바뀌는 곡, 빈 곡")
    notes, beats = song([4] * 16 + [3] * 16, seed=2)
    got = M.find_meter(notes, beats)
    ch = [c for c in got["changes"] if c["meter"] == 3]
    ok(got["meter"] in (3, 4) and bool(ch) and abs(ch[0]["beat"] - 64) <= 16, f"4박→3박: 바뀌는 자리 {[(c['beat'], c['meter']) for c in got['changes']]}")
    ok(M.find_meter([], np.arange(20) * .5)["sure"] == 0.0, "음이 없으면 4박, 확신 0")
    ok(M.fix_beats(np.arange(5.0), 0.5).tolist() == [0, 2, 4] and len(M.fix_beats(np.arange(5.0), 2.0)) == 9, "박 고치기")


if __name__ == "__main__":
    t0 = time.time()
    test_meters()
    test_units()
    test_change_and_edges()
    print(f"{time.time() - t0:.1f}초, 실패 {len(FAIL)}개")
    sys.exit(1 if FAIL else 0)
