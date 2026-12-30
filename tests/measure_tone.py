"""트랙에서 뽑은 소리로 '새 음'을 연주할 때 원래 톤과 얼마나 닮았는지 잰다(외부 소스 없이).

정답을 아는 악기를 만들어 한 곡(배우는 곡)을 연주하고, 그 트랙만 보고 만든 악기로 다른 곡(새 곡: 배우는 곡에 없던
음높이·세기가 섞임)을 연주한다. 같은 악기로 새 곡을 연주한 정답과 로그 멜 거리(dB)로 견준다. 작을수록 닮았다.
정답 악기는 실제 악기의 두 가지 성질을 넣었다: 세게 칠수록 밝아짐, 몸통 울림(음높이와 상관없이 고정된 공명).
값을 정하는 데는 씨앗 0~2, 확인에는 씨앗 3~5만 쓴다.  실행: python tests/measure_tone.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tracktool.play as play  # noqa: E402
from tracktool.play import SYNTHS, Sampled, Synth, hz, match_tone, perform  # noqa: E402

SR = 44100
INSTS = {  # 이름: (음역, 몸통 공명 Hz, 줄어드는 빠르기)
    "bass": ((28, 55), (180, 700, 2400), 1.2),
    "guitar": ((45, 76), (250, 1100, 3200), 2.0),
}


def body(f, peaks):
    g = 0.15 + sum(1 / (1 + ((f - c) / (0.25 * c)) ** 2) for c in peaks)
    return g / (1 + (f / 6000) ** 2)


def play_true(notes, seconds, inst):
    _, peaks, fall = INSTS[inst]
    x = np.arange(int(seconds * SR)) / SR
    out = np.zeros(len(x))
    for s, e, p, v in notes:
        a, b = int(s * SR), min(int((e + 0.08) * SR), len(x))
        u = x[a:b] - s
        f0, w = hz(p), np.zeros(b - a)
        tilt = 2.3 - 1.4 * v  # 세게 칠수록 높은 배음이 커진다
        for k in range(1, int(9000 / f0) + 1):
            f = f0 * k
            w += k ** -tilt * body(f, peaks) * np.exp(-fall * (1 + f / 2000) * u) * np.sin(2 * np.pi * f * u + k)
        env = np.minimum(1, u / 0.004) * np.clip((e + 0.08 - x[a:b]) / 0.08, 0, 1)
        out[a:b] += v * w * env
    out *= 0.3 / (np.abs(out).max() + 1e-9)
    return np.stack([out, out]).astype(np.float32)


def song(rng, lo, hi, scale, n=48):
    """음표 n개. scale이 있으면 그 음계의 음만 쓴다(배우는 곡). 가끔 두 음이 겹친다."""
    pool = [p for p in range(lo, hi + 1) if scale is None or p % 12 in scale]
    notes, t = [], 0.2
    for _ in range(n):
        d = rng.choice([0.25, 0.4, 0.6])
        v = float(rng.uniform(0.25, 1.0))
        notes.append((t, t + d, int(rng.choice(pool)), v))
        if rng.random() < 0.15:
            notes.append((t, t + d, int(rng.choice(pool)), float(rng.uniform(0.25, 1.0))))
        t += d + 0.05
    return notes, t + 0.5


def melbank(n_fft=2048, n_mels=64):
    f = np.fft.rfftfreq(n_fft, 1 / SR)
    mel = lambda q: 2595 * np.log10(1 + q / 700)  # noqa: E731
    edges = 700 * (10 ** (np.linspace(mel(30), mel(16000), n_mels + 2) / 2595) - 1)
    fb = np.zeros((n_mels, len(f)))
    for i in range(n_mels):
        a, c, b = edges[i:i + 3]
        fb[i] = np.clip(np.minimum((f - a) / (c - a), (b - f) / (b - c)), 0, None)
    return fb


FB = melbank()


def logmel(y):
    m = y.mean(0)
    fr = np.stack([m[i:i + 2048] * np.hanning(2048) for i in range(0, len(m) - 2048, 512)])
    return 10 * np.log10(FB @ (np.abs(np.fft.rfft(fr, axis=1)) ** 2).T + 1e-10)


def distance(new, truth):
    """소리 나는 칸에서 로그 멜 차이의 평균(dB). 크기는 먼저 맞춘다."""
    new = new * np.sqrt((truth ** 2).mean() / max((new ** 2).mean(), 1e-12))
    a, b = logmel(new), logmel(truth)
    loud = b.max(0) > b.max() - 50
    return float(np.abs(np.maximum(a, b.max() - 60) - np.maximum(b, b.max() - 60))[:, loud].mean())


def run(seeds, ways):
    res = {k: [] for k in ways}
    for inst, ((lo, hi), _, _) in INSTS.items():
        for seed in seeds:
            rng = np.random.default_rng(seed)
            train, t1 = song(rng, lo, hi, {0, 2, 4, 5, 7, 9, 11})
            test, t2 = song(rng, lo, hi, None, 32)
            src, truth = play_true(train, t1, inst), play_true(test, t2, inst)
            for name, make in ways.items():
                res[name].append(distance(make(src, train, test, t2), truth))
    return {k: round(float(np.mean(v)), 2) for k, v in res.items()}


def ways():
    def sampled(layers):
        def f(src, train, test, sec):
            keep, play.VEL = play.VEL, (play.VEL if layers else 0.0)  # 한 겹 = 0.7.2처럼 가장 가까운 높이만 본다
            try:
                v = Sampled(src, train, SR)
                if not layers:
                    v.layers = {p: [z] for p, z in v.zones.items()}
                return perform(test, sec, SR, v)
            finally:
                play.VEL = keep
        return f

    def eq(f):
        return lambda src, train, test, sec: match_tone(f(src, train, test, sec), src, test, train, SR)

    def synth(src, train, test, sec):  # 가장 닮은 내장 신스를 정답 대신 원래 트랙으로 고른다
        best = min(SYNTHS, key=lambda k: distance(perform(train, len(src[0]) / SR, SR, Synth(k, SR)), src))
        return perform(test, sec, SR, Synth(best, SR))

    return {"뽑은 소리 한 겹(0.7.2)": sampled(False), "뽑은 소리 세기 층": sampled(True),
            "세기 층 + 톤 맞춤": eq(sampled(True)), "가장 닮은 신스": synth, "신스 + 톤 맞춤": eq(synth)}


if __name__ == "__main__":
    w = ways()
    print("정하는 씨앗 0~2:", run(range(3), w))
    print("확인 씨앗 3~5:", run(range(3, 6), w))
