"""음악 규칙으로 음의 그럴듯함(tracktool/prior.py, M5) 시험. python tests/test_prior.py  (1초 안)

POP909로 잰 값은 tests/measure_prior.py. 여기는 근거마다 한 가지씩 바꾼 작은 곡."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import prior as PR  # noqa: E402

FAIL = []
KEY = (0, "major")


def ok(cond, what):
    print(("  ok  " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def n(t, s, p, d=0.45, v=0.8):
    return {"t": t, "s": s, "e": s + d, "p": p, "v": v}


def line(ps, t="vocals"):
    return [n(t, i * 0.5, p) for i, p in enumerate(ps)]


def test_each_reason():
    print("근거마다: 튀는 음, 음역, 조, 화음, 배음, 샌 음, 옥타브")
    sc = PR.score_notes(line([60, 62, 64, 76, 65, 67]), "vocals", KEY)
    ok(sc[3] < min(sc[:3] + sc[4:]) - 1, f"선율에서 한 옥타브 튄 음이 가장 낮음 {sc}")
    sc = PR.score_notes(line([40, 43, 45, 18], "bass"), "bass", KEY)
    ok(sc[3] < sc[0] - 2, f"베이스 음역 밖(F#0) {sc}")
    sc = PR.score_notes(line([60, 62, 64, 66, 67]), "vocals", KEY)
    ok(sc[3] < sc[2], f"조 밖의 음(F#)이 조 안의 음보다 낮음 {sc}")
    chords = [{"start": 0, "end": 10, "root": 0, "shape": ""}]
    sc = PR.score_notes(line([60, 62, 64]), "vocals", KEY, chords)
    ok(sc[0] > sc[1] and sc[2] > sc[1], f"화음 음(C·E)이 화음 밖 음(D)보다 높음 {sc}")
    notes = [n("piano", 0, 48, 1.0, 0.9), n("vocals", 0, 60, 0.4, 0.4), n("vocals", 1, 60, 0.4, 0.4)]
    sc = PR.score_notes(notes, "vocals", KEY)
    ok(sc[0] < sc[1], f"더 센 C3의 배음 자리(C4)에 같이 울린 음이 낮음 {sc}")
    notes = [n("piano", 0, 64), n("vocals", 0, 64), n("vocals", 1, 64)]
    sc = PR.score_notes(notes, "vocals", KEY)
    ok(sc[0] < sc[1], f"옆 트랙과 같은 때·같은 높이의 음이 낮음 {sc}")
    notes = [n("piano", 0, 60), n("piano", 0, 72), n("piano", 1, 72)]
    sc = PR.score_notes(notes, "piano", KEY)
    ok(sc[1] < sc[2], f"같은 때 옥타브 아래 음이 있는 음이 낮음 {sc}")


def test_switches_and_edges():
    print("근거 끄기, 빈 트랙, 조를 주지 않을 때")
    notes = line([60, 62, 64, 76, 65, 67])
    flat = PR.score_notes(notes, "vocals", KEY, use=())
    ok(len(set(flat)) == 1 and abs(flat[0] - PR.WEIGHTS["bias"]) < 1e-9, "근거를 모두 끄면 모두 같은 값")
    no_leap = PR.score_notes(notes, "vocals", KEY, use=tuple(f for f in PR.FEATS if f != "leap"))
    ok(no_leap[3] > PR.score_notes(notes, "vocals", KEY)[3], "leap만 끄면 튄 음의 점수가 오름")
    ok(PR.score_notes(notes, "없는 트랙", KEY) == [], "없는 트랙은 빈 목록")
    ok(len(PR.score_notes(notes, "vocals")) == len(notes), "조를 주지 않으면 음표로 어림")


if __name__ == "__main__":
    t0 = time.time()
    test_each_reason()
    test_switches_and_edges()
    print(f"{time.time() - t0:.1f}초, 실패 {len(FAIL)}개")
    sys.exit(1 if FAIL else 0)
