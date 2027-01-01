"""신스 여러 대가 서로 다른 선율을 겹쳐 연주하는 시험 곡을 만든다(정답: 라인마다의 음표와 소리). 자료를 받지 않고 계산으로만 만든다.
python tests/make_lines.py <나갈 폴더> [고르기|확인] [곡 수]   고르기와 확인은 씨앗이 달라 곡도 음색도 겹치지 않는다
곡마다 <번호>.npz: mix(2×샘플), line_0…(라인마다의 소리), notes(시작, 끝, 음, 라인), kind(라인의 종류)"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, lfilter

SR = 44100
SCALE = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}
KINDS = ["counter", "pluck", "arp", "pad", "stab", "low"]


def voice(rng, kind):
    """음색 하나: 파형, 밝기, 커지는 시간, 꺼지는 모양, 어긋난 겹침, 좌우 자리, 잔향"""
    wave = rng.choice(["saw", "square", "pulse", "tri", "fm"])
    slow = {"pad": (.05, .6), "lead": (.005, .05), "counter": (.005, .08)}.get(kind, (.002, .01))
    return dict(wave=wave, wide=bool(rng.random() < {"pad": .7, "stab": .5}.get(kind, .2)), cut=float(rng.uniform(700, 7000) if kind != "low" else rng.uniform(300, 1200)), env=float(rng.uniform(0, 3)),
                attack=float(rng.uniform(*slow)), decay=float(rng.uniform(.08, .35) if kind in ("pluck", "arp") else rng.uniform(1, 6)),
                detune=float(rng.choice([0, rng.uniform(4, 14)])), pan=float(rng.choice([0, 0, rng.uniform(-.8, .8)])), width=float(rng.uniform(.1, .5)),
                fm=(float(rng.choice([1, 2, 3, 3.5])), float(rng.uniform(.5, 4))), vib=float(rng.choice([0, rng.uniform(5, 25)])) if kind in ("lead", "counter") else 0.,
                release=float(rng.uniform(.03, .25)), wet=float(rng.uniform(0, .25)), gain=float(10 ** (rng.uniform(-9, 0) / 20)))


def tone(v, pitch, length, rng):
    """(2×샘플). 넓은 소리는 왼쪽과 오른쪽의 어긋남과 위상이 다르다."""
    n = int((length + v["release"] * 3) * SR)
    t = np.arange(n) / SR
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    bend = f0 * 2 ** (v["vib"] * np.minimum(t / .4, 1) * np.sin(2 * np.pi * 5.5 * t) / 1200)
    turn = np.cumsum(bend) / SR
    k = np.arange(1, int(min(16000 / f0, 50)) + 1)
    a = {"saw": 1 / k, "square": (k % 2) / k, "pulse": np.sin(np.pi * k * .2) / k, "tri": (k % 2) / k ** 2, "fm": 1 / k}[v["wave"]]
    x = np.arange(4097) / 4096 * 2 * np.pi
    dull, bright = ((a / np.sqrt(1 + (k * f0 / c) ** 4)) @ np.sin(k[:, None] * x) for c in (v["cut"], v["cut"] * (1 + v["env"])))
    fade = np.exp(-t / .15)
    hold = np.minimum(t / v["attack"], 1) * np.exp(-t / v["decay"]) * np.where(t < length, 1, np.exp(-(t - length) / v["release"]))
    hold *= np.minimum((n - np.arange(n)) / 200, 1)

    def one(cents):
        ph = turn * 2 ** (cents / 1200) + rng.uniform()
        if v["wave"] == "fm":
            ph = 2 * np.pi * ph
            return np.sin(ph + v["fm"][1] * np.exp(-t / max(v["decay"], .1)) * np.sin(v["fm"][0] * ph))
        at = (ph % 1) * 4096
        i = at.astype(int)
        r = at - i
        return (1 - fade) * (dull[i] * (1 - r) + dull[i + 1] * r) + fade * (bright[i] * (1 - r) + bright[i + 1] * r)

    d = v["detune"] or (8 if v["wide"] else 0)
    if v["wide"]:
        return np.stack([one(-d) + one(d * .6), one(d) + one(-d * .6)]) * hold / 2
    y = (one(-d) + one(d)) / 2 * hold if d else one(0) * hold
    return np.stack([y, y])


def compose(rng, kinds, bars=16):
    """라인마다 [(시작 박, 길이 박, 음)]. 네 마디 악구를 만들고 되풀이하며 조금씩 바꾼다."""
    scale = SCALE[rng.choice(["major", "minor"])]
    root = int(rng.integers(0, 12))
    deg = lambda d, o: 12 * (o + d // 7) + root + scale[d % 7]  # noqa: E731
    prog = rng.choice([0, 3, 4, 5, 2], 4)
    prog[0] = 0
    out = []
    for kind in kinds:
        octave = {"lead": 6, "counter": 5, "pluck": int(rng.integers(5, 7)), "arp": int(rng.integers(5, 7)), "pad": 5, "stab": 5, "low": 3}[kind]
        phrase = []
        for bar in range(4):
            c = int(prog[bar])
            if kind in ("lead", "counter"):
                b, d = 0., c + int(rng.choice([0, 2, 4]))
                while b < 4:
                    L = float(rng.choice([.5, .5, 1, 1, 1.5, 2] if kind == "lead" else [1, 1.5, 2, 3]))
                    L = min(L, 4 - b)
                    if rng.random() > .15:
                        phrase.append((bar * 4 + b, L * .95, deg(d, octave)))
                    b += L
                    d = int(np.clip(d + rng.choice([-2, -1, -1, 1, 1, 2, 4, -4]), c - 3, c + 7))
            elif kind in ("arp", "pluck"):
                step = .25 if kind == "arp" else .5
                shape = rng.permutation([0, 2, 4, 7]) if bar == 0 else shape  # noqa: F821
                on = np.ones(int(4 / step), bool) if kind == "arp" else rng.random(8) > .35 if bar == 0 else on  # noqa: F821
                phrase += [(bar * 4 + i * step, step * .9, deg(c + int(shape[i % 4]), octave)) for i in range(int(4 / step)) if on[i]]
            elif kind == "stab":
                hit = rng.random(8) > .55 if bar == 0 else hit  # noqa: F821
                phrase += [(bar * 4 + i * .5, .45, deg(c + x, octave)) for i in range(8) if hit[i] for x in (0, 2, 4)]
            elif kind == "pad":
                phrase += [(bar * 4., 3.9, deg(c + x, octave)) for x in (0, 2, 4)]
            else:
                phrase += [(bar * 4 + b, .45, deg(c, octave)) for b in np.arange(0, 4, .5)]
        line = []
        rest = int(rng.integers(0, 4)) if len(out) else -1  # 네 마디 가운데 한 번은 쉬는 라인도 있다
        for r in range(bars // 4):
            if r != rest or rng.random() < .5:
                line += [(r * 16 + b, L, p) for b, L, p in phrase]
        out.append(line)
    return out


def song(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    kinds = ["lead"] + [str(x) for x in rng.choice(KINDS, n - 1, replace=False)]
    beat = 60 / float(rng.uniform(85, 140))
    lines = compose(rng, kinds)
    size = int((64 * beat + 2) * SR)
    sounds, notes = [], []
    for i, (kind, line) in enumerate(zip(kinds, lines)):
        v, y = voice(rng, kind), np.zeros((2, size))
        made = {}
        for b, L, p in line:
            at, sec = b * beat + float(rng.normal(0, .004)), L * beat
            at = max(at, 0)
            x = made.setdefault((p, round(sec, 3)), tone(v, p, sec, rng)) * float(rng.uniform(.7, 1))
            s = int(at * SR)
            y[:, s:s + x.shape[1]] += x[:, :size - s]
            notes.append((at, at + sec, p, i))
        y *= v["gain"] / (np.sqrt((y ** 2).mean()) + 1e-9) * .05
        a = (v["pan"] + 1) * np.pi / 4
        y = np.stack([np.cos(a) * y[0], np.sin(a) * y[1]]) * np.sqrt(2)
        ir = rng.standard_normal((2, int(.9 * SR))) * np.exp(-np.arange(int(.9 * SR)) / (.2 * SR))
        ir = lfilter([1], [1, -.6], ir) / np.sqrt((ir ** 2).sum(1, keepdims=True))
        y = y + v["wet"] * np.stack([fftconvolve(y.mean(0), r)[:size] for r in ir])
        sounds.append(y.astype(np.float32))
    return np.array(sounds), np.array(sorted(notes)), kinds


if __name__ == "__main__":
    out, part, count = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "고르기", int(sys.argv[3]) if len(sys.argv) > 3 else 12
    out.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        y, notes, kinds = song({"고르기": 1000, "확인": 5000}[part] + i)
        np.savez(out / f"{i:02d}.npz", mix=y.sum(0), notes=notes, kind=kinds, **{f"line_{j}": x for j, x in enumerate(y)})
        print(i, kinds, len(notes), "음", y.shape[2] // SR, "초", flush=True)
