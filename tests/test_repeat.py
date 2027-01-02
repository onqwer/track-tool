"""되풀이 마디로 되찾기(tracktool/repeat.py)의 동작 시험. python tests/test_repeat.py

합성 자료는 **동작 확인용**이다(합이 그대로인지, 되풀이가 없으면 안 바뀌는지, 옮기는 양에 상한이 있는지).
품질 근거가 아니다. 품질은 PC에서 tests/measure_real.py로 실제 녹음을 잰다(repeat.py 첫머리 참고)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import repeat as RP  # noqa: E402

SR = RP.SR
BEAT = 0.5          # 120 BPM
BARS = 8
N = int(SR * BEAT * 4 * BARS)
T = np.arange(N) / SR
BEATS = list(np.arange(0, BARS * 4) * BEAT)


def env(at, dur, decay):
    x = np.zeros(N)
    i = int(at * SR)
    k = min(int(dur * SR), N - i)
    x[i:i + k] = np.exp(-np.arange(k) / SR / decay)
    return x


def tone(f, at, dur, decay=0.3, harm=(1, .5, .3, .2)):
    e = env(at, dur, decay)
    return e * sum(a * np.sin(2 * np.pi * f * (h + 1) * T) for h, a in enumerate(harm))


def song(seed, repeat=True):
    """드럼·베이스·기타는 마디마다 되풀이(repeat=False면 마디마다 다름), 보컬은 4마디째부터."""
    g = np.random.default_rng(seed)
    d, b, gt, v = (np.zeros(N) for _ in range(4))
    pat = None
    for m in range(BARS):
        if pat is None or not repeat:
            pat = dict(kick=g.random(8) < .5, bf=g.choice([41.2, 55, 61.7, 73.4]), gf=g.choice([196, 247, 294, 330, 392], 4),
                       noise=g.standard_normal(int(.05 * SR)))
        s = m * 4 * BEAT
        for i in range(8):
            if pat["kick"][i] or i == 0:
                t0 = s + i * BEAT / 2
                d += tone(60, t0, .2, .08, (1,))
                j = int(t0 * SR)
                d[j:j + len(pat["noise"])] += .3 * pat["noise"][:N - j]
        b += .6 * tone(pat["bf"], s, 4 * BEAT, .8, (1, .4))
        for i, f in enumerate(pat["gf"]):
            gt += .4 * tone(f, s + i * BEAT, BEAT, .4)
        if m >= 4:
            for i in range(4):
                v += .3 * tone(g.uniform(300, 600), s + i * BEAT, BEAT, 1.0, (1, .6, .4, .3, .2))
    true = {"drums": d, "bass": b, "guitar": gt, "vocals": v}
    return {k: np.stack([x, x * .9]).astype(np.float32) for k, x in true.items()}


def leak(true, bars=(5, 6), amount=.7):
    """정해진 마디에서 기타의 amount만큼이 보컬로 샌 분리 결과(합은 원곡과 같다)."""
    w = np.zeros(N, np.float32)
    for m in bars:
        w[int(m * 4 * BEAT * SR):int((m + 1) * 4 * BEAT * SR)] = amount
    sep = {k: x.copy() for k, x in true.items()}
    sep["guitar"] = true["guitar"] * (1 - w)
    sep["vocals"] = true["vocals"] + true["guitar"] * w
    return sep


def sdr(t, e):
    return 10 * np.log10((t ** 2).sum() / (((t - e) ** 2).sum() + 1e-12))


def check(name, ok, info=""):
    print(("통과 " if ok else "실패 ") + name + (f"  ({info})" if info else ""))
    return ok


def main():
    t0 = time.time()
    oks = []
    true = song(1)
    mix = sum(true.values())
    sep = leak(true)
    got = RP.recover(sep, mix, BEATS)
    err = np.abs(sum(got.values()) - sum(sep.values())).max()
    oks.append(check("합이 그대로", err < 1e-4, f"최대 차 {err:.1e}"))
    oks.append(check("되풀이를 찾음", RP.LAST["repeated"] >= 6, f"{RP.LAST}"))
    g0, g1 = sdr(true["guitar"], sep["guitar"]), sdr(true["guitar"], got["guitar"])
    v0, v1 = sdr(true["vocals"], sep["vocals"]), sdr(true["vocals"], got["vocals"])
    oks.append(check("샌 기타가 돌아옴(동작 확인)", g1 > g0 + 1, f"기타 {g0:.2f}→{g1:.2f}dB, 보컬 {v0:.2f}→{v1:.2f}dB"))
    d0 = sdr(true["drums"], sep["drums"])
    d1 = sdr(true["drums"], got["drums"])
    oks.append(check("상관없는 드럼은 거의 그대로", abs(d1 - d0) < 1 or d1 > 30, f"{d0:.1f}→{d1:.1f}dB"))

    clean = RP.recover(true, mix, BEATS)
    oks.append(check("샌 소리가 없으면 거의 안 옮김", RP.LAST["moved"] < .01, f"옮긴 양 {RP.LAST['moved'] * 100:.2f}%"))

    other = song(2, repeat=False)
    omix = sum(other.values())
    osep = leak(other)
    same = RP.recover(osep, omix, BEATS)
    diff = max(float(np.abs(same[k] - osep[k]).max()) for k in osep)
    oks.append(check("되풀이 없는 곡은 바꾸지 않음", diff == 0, f"되풀이 마디 {RP.LAST['repeated']}, 최대 바뀜 {diff:.1e}"))

    zero = RP.recover(sep, mix, BEATS, limit=0.0)
    diff = max(float(np.abs(zero[k] - sep[k]).max()) for k in sep)
    oks.append(check("상한 0이면 안 바뀜", diff == 0))
    for k in sep:  # 주는 쪽은 LIMIT 이상 잃지 않는다(STFT 겹침 오차 여유 10%)
        e0, e1 = float((sep[k] ** 2).sum()), float((got[k] ** 2).sum())
        oks.append(check(f"{k}: 잃는 양에 상한", e1 >= (1 - RP.LIMIT) ** 2 * e0 * .9, f"에너지 {e1 / e0:.2f}배"))

    short = {k: x[:, :7 * SR] for k, x in sep.items()}  # 7초, 박도 직접 찾는 길
    out = RP.raw(short, sum(short.values()))
    err = np.abs(sum(out.values()) - sum(short.values())).max()
    oks.append(check("7초·박 찾기 길(raw)도 합이 그대로", err < 1e-4, f"{RP.LAST}"))
    oks.append(check("1분 안", time.time() - t0 < 60, f"{time.time() - t0:.1f}초"))
    print("모두 통과" if all(oks) else "실패 있음")
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    main()
