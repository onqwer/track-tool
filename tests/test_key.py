"""곡의 조성(tracktool/key.py, M1) 시험. python tests/test_key.py  (몇 초)

사람이 단 정답으로 잰 값은 tests/measure_key.py(When in Rome을 따로 받아야 함)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import key as K  # noqa: E402

FAIL = []


def ok(cond, what):
    print(("  ok  " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


MAJ = [0, 2, 4, 5, 7, 9, 11]
MIN = [0, 2, 3, 5, 7, 8, 11]  # 화성 단음계(이끈음)


def song(tonic, mode, bars=8, start=0, seed=0, beats=None):
    """I-IV-V-I(단조는 i-iv-V-i)를 되풀이하는 4/4 곡: 베이스, 화음, 음계 선율. 박 0.5초."""
    rng = np.random.default_rng(seed)
    sc = MAJ if mode == "major" else MIN
    third = 4 if mode == "major" else 3
    prog = [(0, third), (5, third), (7, 4), (0, third)]
    notes = []
    for b in range(bars):
        root, th = prog[b % 4]
        at = (start + b * 4) * 0.5
        r = tonic + root
        notes.append({"t": "bass", "s": at, "e": at + 2.0, "p": 36 + r % 12, "v": .8})
        for iv in (0, th, 7):
            notes.append({"t": "piano", "s": at, "e": at + 2.0, "p": 60 + (r + iv) % 12, "v": .6})
        for k in range(4):
            d = sc[int(rng.integers(0, 7))]
            notes.append({"t": "vocals", "s": at + k * .5, "e": at + k * .5 + .45, "p": 72 + (tonic + d) % 12, "v": .7})
    return notes


def test_all_keys():
    print("24개 조: 단순한 곡의 조를 모두 맞힘")
    beats = list(np.arange(80) * 0.5)
    good = 0
    for t in range(12):
        for m in ("major", "minor"):
            got = K.find_key(song(t, m, seed=t), beats, 0, 4)
            good += (got["tonic"], got["mode"]) == (t, m)
    ok(good == 24, f"24개 중 {good}개")


def test_modulation():
    print("C장조 8마디 뒤 G장조 8마디: 구간이 바뀜")
    beats = list(np.arange(80) * 0.5)
    notes = song(0, "major", 8) + song(7, "major", 8, start=32, seed=1)
    got = K.find_key(notes, beats, 0, 4)
    secs = got["sections"]
    ok(secs[0]["name"] == "C major" and secs[-1]["name"] == "G major", f"처음 {secs[0]['name']}, 끝 {secs[-1]['name']}")
    change = next(s["start"] for s in secs if s["name"] == "G major")
    ok(abs(change - 16.0) <= 4.0, f"바뀌는 자리 {change}초(정답 16초, ±2마디)")
    ok(all(0 <= s["sure"] <= 1 for s in secs) and 0 <= got["sure"] <= 1, "확신은 0~1")
    ok(all(a["end"] == b["start"] for a, b in zip(secs, secs[1:])), "구간이 빈틈없이 이어짐")


def test_edges():
    print("빈 곡, 드럼만, 조표")
    beats = list(np.arange(20) * 0.5)
    ok(K.find_key([], beats) is None, "음이 없으면 None")
    drums = [{"t": "drums", "s": i * .5, "e": i * .5 + .1, "p": 36} for i in range(16)]
    ok(K.find_key(drums, beats) is None, "드럼만 있으면 None")
    ok(K.fifths(9, "minor") == 0 and K.fifths(7, "major") == 1 and K.fifths(5, "major") == -1 and K.fifths(2, "minor") == -1,
       "조표 샵·플랫 수")
    got = K.find_key(song(9, "minor") + drums, list(np.arange(80) * 0.5))
    ok(got["name"] == "A minor" and got["fifths"] == 0, f"드럼이 섞여도 {got['name']}")


if __name__ == "__main__":
    t0 = time.time()
    test_all_keys()
    test_modulation()
    test_edges()
    print(f"{time.time() - t0:.1f}초, 실패 {len(FAIL)}개")
    sys.exit(1 if FAIL else 0)
