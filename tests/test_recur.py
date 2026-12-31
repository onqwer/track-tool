"""반복되는 마디로 고칠 곳 찾기(tracktool/recur.py, M4) 시험. python tests/test_recur.py  (1초 안)

POP909로 잰 값은 PR 글에. 여기는 합성 곡: 같은 리프 12마디(4박, 박 0.5초)."""
import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import recur as R  # noqa: E402

FAIL = []
BEATS = list(np.arange(60) * 0.5)
RIFF = [(0, 40), (0.5, 43), (1, 45), (1.5, 47), (2, 45), (2.5, 43), (3, 40), (3.5, 38)]  # (박, 음높이)


def ok(cond, what):
    print(("  ok  " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def riff(bars, shift=None, t="bass"):
    shift = shift or {}
    return [{"t": t, "s": (m * 4 + b) * 0.5, "e": (m * 4 + b) * 0.5 + 0.22, "p": p + shift.get(m, 0), "v": .8}
            for m in bars for b, p in RIFF]


def test_missing_and_fake():
    print("빠진 음과 가짜 음")
    notes = riff(range(12))
    gone = next(i for i, n in enumerate(notes) if n["s"] == (5 * 4 + 1.5) * 0.5)
    want = notes.pop(gone)  # 6번째 마디의 넷째 음을 뺀다
    notes.append({"t": "bass", "s": (7 * 4 + 2.25) * 0.5, "e": (7 * 4 + 2.25) * 0.5 + .2, "p": 52, "v": .5})  # 가짜 음
    before = copy.deepcopy(notes)
    got = R.suggest(notes, BEATS, 0, 4)
    ok(notes == before, "넘겨받은 음표를 바꾸지 않음")
    adds = [(round(a["s"], 3), a["p"]) for a in got["add"]]
    ok(adds == [(round(want["s"], 3), want["p"])], f"빠진 음 하나를 제자리에 {adds}")
    ok(got["add"] and 0 < got["add"][0]["sure"] <= 1 and len(got["add"][0]["from"]) >= R.MIN_REPEATS, "확신과 근거 마디")
    ok([d["i"] for d in got["doubt"]] == [len(notes) - 1], f"가짜 음 하나 {[d['i'] for d in got['doubt']]}")


def test_transposed_and_variation():
    print("옮긴 조의 반복, 일부러 다르게 친 마디")
    notes = riff(range(12), shift={m: 5 for m in range(6, 12)})  # 뒤 6마디는 4도 위로
    notes.pop(next(i for i, n in enumerate(notes) if n["s"] == (9 * 4 + 3) * 0.5))
    got = R.suggest(notes, BEATS, 0, 4)
    ok([(round(a["s"], 2), a["p"]) for a in got["add"]] == [(round((9 * 4 + 3) * 0.5, 2), 45)], f"옮긴 조에서도 빠진 음 {[(a['s'], a['p']) for a in got['add']]}")
    clean = riff(range(12)) + [{"t": "bass", "s": (11 * 4 + b) * 0.5, "e": (11 * 4 + b) * 0.5 + .2, "p": 50 + k, "v": .8}
                               for k, b in enumerate((0.25, 0.75, 1.25))]  # 끝 마디에 꾸밈을 더한 변주
    got = R.suggest(clean, BEATS, 0, 4)
    ok(len(got["add"]) == 0, f"변주 없는 마디들에 넣자는 음 없음 {len(got['add'])}")
    other = riff(range(8)) + [{"t": "bass", "s": (8 * 4 + b) * 0.5, "e": (8 * 4 + b) * 0.5 + .4, "p": 60 + b * 2, "v": .8} for b in range(4)]
    got = R.suggest(other, BEATS, 0, 4)
    ok(not [d for d in got["doubt"] if d["bar"] == 8], "반복이 없는 마디는 건드리지 않음")


def test_edges():
    print("빈 곡, 드럼, 반복이 적은 곡")
    ok(R.suggest([], BEATS) == {"add": [], "doubt": []}, "빈 곡")
    drums = [{"t": "drums", "s": i * .5, "e": i * .5 + .1, "p": 36, "v": .8} for i in range(48)]
    ok(R.suggest(drums, BEATS) == {"add": [], "doubt": []}, "드럼은 보지 않음")
    few = riff(range(3))
    few.pop(3)
    ok(R.suggest(few, BEATS)["add"] == [], f"반복이 {R.MIN_REPEATS}번이 안 되면 내지 않음")


if __name__ == "__main__":
    t0 = time.time()
    test_missing_and_fake()
    test_transposed_and_variation()
    test_edges()
    print(f"{time.time() - t0:.1f}초, 실패 {len(FAIL)}개")
    sys.exit(1 if FAIL else 0)
