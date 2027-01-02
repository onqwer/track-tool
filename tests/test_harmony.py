"""화음·이웃 음으로 새어 든 음 옮기기(3차 E4) 테스트. python tests/test_harmony.py

합성 소리는 옮기는 장치가 도는지 보는 것일 뿐 효과의 근거가 아니다. 효과는 실제 자료로
tests/measure_harmony.py 와 tests/measure_real.py --method tests/method_harmony.py 로 잰다."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import harmony as H  # noqa: E402

SR = 44100
SEC = 6.0
T = np.arange(int(SR * SEC)) / SR
OK = []


def tone(midi, a, b, amp=0.2, decay=1.5, bright=0.7, seed=0):
    """배음이 있는 음 하나(현을 뜯은 소리처럼 줄어듦), 채널마다 조금 다른 크기."""
    f0 = 440 * 2 ** ((midi - 69) / 12)
    on = (T >= a) & (T < b)
    t = T[on] - a
    y = np.zeros_like(T)
    y[on] = sum(bright ** (h - 1) * np.sin(2 * np.pi * h * f0 * t + h) for h in range(1, 9) if h * f0 < 8000) * np.exp(-t * decay)
    y[on] *= np.minimum(1, t / 0.005) * np.minimum(1, (b - a - t) / 0.01)
    g = np.random.default_rng(seed + midi).uniform(0.8, 1.0, 2)
    return amp * g[:, None] * y[None]


def song():
    """건반은 화음(C-Am-F-G), 기타는 화음 위 가락, 베이스는 근음. 박 0.5초."""
    prog = [(60, 64, 67), (57, 60, 64), (53, 57, 60), (55, 59, 62)]
    roots = [36, 33, 29, 31]
    melody = [72, 76, 79, 76, 69, 72, 76, 72, 65, 69, 72, 77, 67, 71, 74, 79]
    keys, gtr, bass = np.zeros((2, len(T))), np.zeros((2, len(T))), np.zeros((2, len(T)))
    notes = {"piano": [], "electric-guitar": [], "bass": []}
    for bar in range(3):
        for c in range(4):
            t0 = bar * 2.0 + c * 0.5
            if t0 >= SEC:
                break
            for p in prog[c]:
                keys += tone(p, t0, t0 + 0.5, 0.12, bright=0.5)
                notes["piano"].append((t0, t0 + 0.5, p, 0.6))
            bass += tone(roots[c], t0, t0 + 0.5, 0.3, bright=0.4)
            notes["bass"].append((t0, t0 + 0.5, roots[c], 0.8))
            for k in range(4):
                q = melody[(c * 4 + k) % 16]
                s = t0 + k * 0.125
                gtr += tone(q, s, s + 0.125, 0.15, decay=4, bright=0.8)
                notes["electric-guitar"].append((s, s + 0.125, q, 0.7))
    return {"piano": keys, "electric-guitar": gtr, "bass": bass}, notes


def leak(true, frac=0.4):
    """분리 모델처럼: 건반 소리의 일부가 2~5초에 기타 트랙으로, 기타의 일부가 건반으로 샌다. 합은 원곡 그대로."""
    est = {k: v.copy() for k, v in true.items()}
    w = ((T > 2) & (T < 5)).astype(float)
    a, b = frac * true["piano"] * w, 0.25 * true["electric-guitar"] * w
    est["electric-guitar"] += a - b
    est["piano"] += b - a
    return est


def sdr(t, e):
    return 10 * np.log10((t ** 2).sum() / ((t - e) ** 2).sum())


def check(name, cond, info=""):
    print(("통과 " if cond else "실패 ") + name + (f" — {info}" if info else ""))
    OK.append(bool(cond))


def part(name):
    return name


def main():
    t0 = time.time()
    true, notes = song()
    est = leak(true)
    mix = sum(est.values())

    # 1) 받은 음표로 옮기기
    new, rep = H.move(est, SR, notes=notes, chords=False)
    check("트랙의 합이 그대로", np.abs(sum(new.values()) - mix).max() < 1e-6, f"최대 차 {np.abs(sum(new.values()) - mix).max():.1e}")
    before = {k: sdr(true[k], est[k]) for k in true if k != "bass"}
    after = {k: sdr(true[k], new[k]) for k in before}
    rate = H.owner_rate(rep["moves"], true, part, SR)
    info = ", ".join(f"{k} {before[k]:.1f}→{after[k]:.1f}dB" for k in before)
    check("음표를 받으면 건반·기타가 정답에 가까워짐", after["piano"] > before["piano"] + 1 and after["electric-guitar"] > before["electric-guitar"] + 1, info)
    check("옮긴 소리의 80% 넘게 맞는 주인에게", rate["right"] > 0.8, f"맞음 {rate['right']:.0%}, 잘못 뺌 {rate['back']:.0%}")
    ch = ((new["bass"] - est["bass"]) ** 2).sum() / (est["bass"] ** 2).sum()
    check("베이스는 거의 그대로(바뀐 양 0.5% 아래)", ch < 0.005, f"{ch:.2%}")

    # 2) Basic Pitch 없이 배음 합으로 추정
    new2, rep2 = H.move(est, SR, chords=False)
    r2 = H.owner_rate(rep2["moves"], true, part, SR)
    a2 = {k: sdr(true[k], new2[k]) for k in before}
    check("음표 없이도 합이 그대로", np.abs(sum(new2.values()) - mix).max() < 1e-6)
    print("   (참고, 근거 아님) 추정 음:", ", ".join(f"{k} {before[k]:.1f}→{a2[k]:.1f}dB" for k in before), f"맞는 주인 {r2['right']:.0%}")

    # 3) 샌 소리가 없으면 거의 옮기지 않는다
    new3, rep3 = H.move(true, SR, notes=notes, chords=False)
    moved = max(rep3["share"].values(), default=0)
    check("깨끗한 트랙은 거의 그대로(옮긴 몫 3% 아래)", moved < 0.03, f"가장 많이 옮긴 트랙 {moved:.1%}")

    # 4) 드럼은 기본으로 건드리지 않고, 화음을 찾는 길도 돈다
    rng = np.random.default_rng(1)
    drum = np.zeros((2, len(T)))
    for s in np.arange(0, SEC, 0.25):
        i = int(s * SR)
        n = min(4000, len(T) - i)
        drum[:, i:i + n] += 0.3 * rng.normal(size=(2, n)) * np.exp(-np.arange(n) / 600)
    with_drum = {**est, "drums": drum}
    beats = list(np.arange(0, SEC, 0.5))
    new4, rep4 = H.move(with_drum, SR, chords=None, beats=beats)
    check("드럼 트랙은 그대로", np.array_equal(new4["drums"], drum))
    check("드럼이 있어도 합이 그대로", np.abs(sum(new4.values()) - sum(with_drum.values())).max() < 1e-6)
    names = [f"{'C C# D D# E F F# G G# A A# B'.split()[c['root']]}{c['shape']}" for c in rep4["chords"]]
    print("   찾은 화음:", " ".join(names[:8]))

    # 5) 화음 무게
    w = H.chord_weight([{"start": 0, "end": 1, "root": 0, "shape": ""}], np.array([0.5, 1.5]), np.array([60, 61, 64]))
    check("화음 구성음 1, 아닌 음 0.5, 화음 밖 순간 1", w.tolist() == [[1, 1], [H.OFF_CHORD, 1], [1, 1]])

    # 6) 맞는 주인 비율 재기
    d = {("electric-guitar", "piano"): true["piano"] * 0.3}
    r = H.owner_rate(d, true, part, SR)
    check("정답 건반을 건반으로 옮기면 맞음이 90% 넘음", r["right"] > 0.9, f"{r['right']:.0%}")

    sec = time.time() - t0
    check("1분 안에 끝남", sec < 60, f"{sec:.1f}초")
    print(f"{sum(OK)}/{len(OK)} 통과")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
