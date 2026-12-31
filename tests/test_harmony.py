"""음표로 화음 찾기(tracktool/harmony.py, M2) 시험. python tests/test_harmony.py  (1초 안)

사람이 단 정답으로 잰 값은 tests/measure_harmony.py(When in Rome을 따로 받아야 함)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import harmony as H  # noqa: E402

FAIL = []
BEATS = list(np.arange(200) * 0.5)


def ok(cond, what):
    print(("  ok  " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def bar_of(at, root, steps, bass=None, melody=()):
    """한 마디(4박) 화음: 베이스(주면 그 음), 가운데 화음, 선율(박 번호, 음) 목록."""
    t = at * 0.5
    ns = [{"t": "bass", "s": t, "e": t + 2.0, "p": 36 + ((root if bass is None else bass) % 12), "v": .8}]
    ns += [{"t": "piano", "s": t, "e": t + 2.0, "p": 60 + (root + s) % 12, "v": .6} for s in steps]
    ns += [{"t": "vocals", "s": (at + b) * 0.5, "e": (at + b) * 0.5 + d, "p": p, "v": .7} for b, p, d in melody]
    return ns


def at_bar(found, m):
    return next((c for c in found if c["beats"][0] <= m * 4 < c["beats"][1]), None)


def test_progression():
    print("C-Am-F-G7, 지나가는 음과 자리바꿈")
    notes = (bar_of(0, 0, (0, 4, 7), melody=[(0, 76, .5), (1.5, 77, .2), (2, 79, .5)])  # 지나가는 음 F
             + bar_of(4, 9, (0, 3, 7))
             + bar_of(8, 5, (0, 4, 7), bass=9)  # F/A
             + bar_of(12, 7, (0, 4, 7, 10)))
    got = H.find_harmony(notes, BEATS, 0, 4, key=(0, "major"))
    names = [at_bar(got, m)["name"] for m in range(4)]
    ok(names == ["C", "Am", "F/A", "G7"], f"화음 {names}")
    ok([c["beats"][0] for c in got] == [0, 4, 8, 12], "마디 첫 박에서 바뀜")
    ok(all(0 <= c["sure"] <= 1 for c in got) and got[0]["end"] == 2.0, "확신 0~1, 끝은 초")


def test_shapes():
    print("더한 화음 틀: m7b5, dim7, sus2, 6, add9, sus4, maj7, m7, dim")
    want = {"m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9), "sus2": (0, 2, 7), "6": (0, 4, 7, 9), "add9": (0, 2, 4, 7),
            "sus4": (0, 5, 7), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "dim": (0, 3, 6)}
    good = []
    for i, (sh, steps) in enumerate(want.items()):
        root = (2 + 5 * i) % 12
        got = H.find_harmony(bar_of(0, root, steps), BEATS, 0, 4)
        good.append(len(got) == 1 and (got[0]["root"], got[0]["shape"]) == (root, sh))
        if not good[-1]:
            print("    ", sh, [c["name"] for c in got])
    ok(all(good), f"{sum(good)}/{len(good)} 틀")


def test_edges():
    print("빈 곡, 드럼만, 쉬는 박")
    ok(H.find_harmony([], BEATS) == [], "음이 없으면 빈 목록")
    drums = [{"t": "drums", "s": i * .5, "e": i * .5 + .1, "p": 36} for i in range(16)]
    ok(H.find_harmony(drums, BEATS) == [], "드럼만 있으면 빈 목록")
    got = H.find_harmony(bar_of(0, 0, (0, 4, 7)) + bar_of(8, 7, (0, 4, 7)), BEATS, 0, 4)
    ok([c["name"] for c in got] == ["C", "G"] and got[0]["beats"] == (0, 4), f"쉬는 마디는 빠짐 {[c['name'] for c in got]}")


if __name__ == "__main__":
    t0 = time.time()
    test_progression()
    test_shapes()
    test_edges()
    print(f"{time.time() - t0:.1f}초, 실패 {len(FAIL)}개")
    sys.exit(1 if FAIL else 0)
