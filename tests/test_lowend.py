"""400Hz 아래 베이스·나머지 가르기(tracktool/lowend.py, CLOUD_TASKS E9) 시험. python tests/test_lowend.py

규칙: 합은 그대로, 세기 0이면 그대로, 베이스나 나머지가 없으면 그대로, 400Hz 위는 그대로.
합성 자료(근거 아님, 방법이 뜻대로 움직이는지만): 이어지는 베이스 음과 그 배음 사이에 놓인 낮은 화음을 서로 새게 섞고 되찾는지.
실제 녹음으로 고를지는 PC가 tests/measure_lowend.py로 정한다."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import lowend as L  # noqa: E402

SR = 44100


def tone(f0s, sec, harm, rng, decay=1.5):
    """음마다 f0와 배음(1/h), 음 시작마다 줄어드는 세기. 좌우 같게."""
    n = int(SR * sec / len(f0s))
    t = np.arange(n) / SR
    out = []
    for f in f0s:
        x = sum(np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6)) / h for h in range(1, harm + 1) if f * h < 2000)
        out.append(x * np.exp(-decay * t))
    y = np.concatenate(out).astype(np.float32) * .2
    return np.stack([y, y])


def sdr(t, e):
    return 10 * np.log10((t ** 2).sum() / ((t - e) ** 2).sum())


def lowpass(x, hz):
    X = np.fft.rfft(x, axis=1)
    X[:, np.fft.rfftfreq(x.shape[1], 1 / SR) > hz] = 0
    return np.fft.irfft(X, x.shape[1], axis=1).astype(np.float32)


def scene(seed):
    rng = np.random.default_rng(seed)
    bass = tone([41.2, 55.0, 61.7, 49.0, 41.2, 73.4, 65.4, 55.0], 8, 8, rng)
    chords = [[138.6, 174.6, 207.7], [116.5, 146.8, 174.6], [103.8, 130.8, 155.6], [123.5, 155.6, 185.0]]  # 베이스 배음 사이에 놓인 음
    keys = sum(tone([c[k] for c in chords], 8, 3, rng, decay=.6) for k in range(3)) * .7
    n = min(bass.shape[1], keys.shape[1])
    bass, keys = bass[:, :n], keys[:, :n]
    lb, lk = lowpass(bass, 400), lowpass(keys, 400)
    est = {"bass": bass - .3 * lb + .25 * lk, "other": keys + .3 * lb - .25 * lk,
           "drums": np.zeros_like(bass) + rng.normal(0, 1e-3, bass.shape).astype(np.float32)}
    return {"bass": bass, "other": keys}, est


def test_rules():
    true, est = scene(0)
    total = sum(est.values())
    got = L.split(est, SR)
    assert np.abs(sum(got.values()) - total).max() < 1e-4, "합은 그대로"
    assert np.array_equal(got["drums"], est["drums"]), "드럼은 그대로"
    assert all(np.array_equal(L.split(est, SR, 0)[k], est[k]) for k in est), "세기 0"
    assert all(np.array_equal(L.split({"bass": est["bass"], "drums": est["drums"]}, SR)[k], est[k]) for k in ("bass", "drums"))
    d = got["bass"] - est["bass"]
    up = ((d - lowpass(d, 500)) ** 2).sum() / (d ** 2).sum()
    assert up < 1e-4, f"500Hz 위는 거의 그대로(바뀐 몫의 에너지 {up:.1e})"  # 칸마다 다른 몫이라 창 번짐은 남는다
    three = dict(est, keys=est["other"] * .5, other=est["other"] * .5)
    got3 = L.split(three, SR)
    assert np.abs(sum(got3.values()) - sum(three.values())).max() < 1e-4, "나머지 쪽 트랙이 여럿이어도 합은 그대로"
    print("규칙 통과: 합 그대로, 세기 0·트랙 없음·드럼 그대로, 500Hz 위로 번진 몫 -40dB 아래")


def test_pitch():
    rng = np.random.default_rng(1)
    x = tone([41.2, 55.0, 73.4, 98.0], 4, 6, rng)
    X = L._stft(x).mean(0)
    f = np.fft.rfftfreq(L.N_FFT, 1 / SR)
    lo = f < L.TOP
    f0 = L.pitch(np.abs(X[lo]), f[lo])
    hop = L.HOP / SR
    want = np.array([41.2, 55.0, 73.4, 98.0])
    mid = [int((i + .5) / 4 * 4 / hop) for i in range(4)]
    cents = 1200 * np.abs(np.log2(f0[mid] / want))
    assert (cents < 50).all(), (f0[mid], cents)
    print(f"음높이: 음 가운데 4곳 오차 최대 {cents.max():.0f}센트")


def test_scene():
    rows = []
    for sd in range(3):
        true, est = scene(sd)
        got = L.split(est, SR)
        rows.append([sdr(true[k], got[k]) - sdr(true[k], est[k]) for k in ("bass", "other")])
    d = np.array(rows)
    print(f"합성 장면 3개: 베이스 {d[:, 0].mean():+.2f}dB, 나머지 {d[:, 1].mean():+.2f}dB (근거 아님)")
    assert (d > 0).all(), d


if __name__ == "__main__":
    t = time.time()
    test_rules()
    test_pitch()
    test_scene()
    print(f"{time.time() - t:.1f}초, 통과")
