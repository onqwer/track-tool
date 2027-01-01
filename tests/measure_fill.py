"""큰 판이 통째로 놓친 구간만 작은 판으로 메운다. 정답 없이 고른다: 0.5초마다 작은 판의 소리가 큰 판보다 GATE dB 넘게 크면 작은 판을 쓴다.
python measure_fill.py 정답폴더 큰판폴더 작은판폴더
GATE는 재는 곡을 뺀 나머지 곡의 평균으로만 고른다(한 곡 빼고 고르기). 트랙은 드럼·보컬·베이스를 저마다 고르고, 나머지 = 원곡 - 셋."""
import sys
from pathlib import Path

import numpy as np

from measure_blend import load, sdr

STEP, GATES, KEYS = 22050, (3, 6, 10, 15, 20, 99), "dvb"  # 99는 메우지 않음


def fill(big, small, gate, mix):
    """0.5초마다 고르고 0.1초쯤 부드럽게 넘긴다. 곡에서 큰 판·작은 판 모두 작은 구간(원곡보다 -35dB 아래)은 건드리지 않는다."""
    n = big.shape[1]
    k = -(-n // STEP)
    e = lambda x: np.array([(x[:, i * STEP:(i + 1) * STEP] ** 2).mean() for i in range(k)]) + 1e-12  # noqa: E731
    b, s, m = e(big), e(small), e(mix)
    on = (10 * np.log10(s / b) > gate) & (10 * np.log10(s / m) > -35)
    w = np.repeat(on.astype(np.float32), STEP)[:n]
    w = np.convolve(np.pad(w, 2205, mode="edge"), np.hanning(4411) / np.hanning(4411).sum(), "valid")[:n]
    return big + w * (small - big), int(on.sum())


def main(true_dir, big_dir, small_dir):
    names = sorted(set.intersection(*[{p.name for p in Path(d).glob("*.npz")} for d in (true_dir, big_dir, small_dir)]))
    table, used, kept = {}, {}, []
    for n in names:
        T, B, S = load(Path(true_dir) / n), load(Path(big_dir) / n), load(Path(small_dir) / n)
        if min(np.sqrt((T[k] ** 2).mean()) for k in "db") <= 3e-3:
            continue
        kept.append(n)
        mix = T["mix"] if "mix" in T else sum(T[k] for k in "dvbo")
        for g in GATES:
            got = {k: fill(B[k], S[k], g, mix) for k in KEYS}
            used[n, g] = {k: got[k][1] for k in KEYS}
            table[n, g] = {k: sdr(T[k], got[k][0]) for k in KEYS} | {"o": sdr(T["o"], mix - sum(got[k][0] for k in KEYS))}
    mean = lambda g, k, skip=None: np.mean([table[n, g][k] for n in kept if n != skip])  # noqa: E731
    print(len(kept), "곡. 드럼 / 보컬 / 베이스 / 나머지 평균 SDR")
    for g in GATES:
        print(f"문턱 {g:2d}dB", "  ".join(f"{mean(g, k):6.2f}" for k in "dvbo"), " 메운 구간", {k: sum(used[n, g][k] for n in kept) for k in KEYS})
    rows = []
    for n in kept:  # 문턱 하나를 네 트랙 평균으로 고른다
        g = max(GATES, key=lambda g: sum(mean(g, k, n) for k in "dvbo"))
        rows.append([table[n, g][k] - table[n, 99][k] for k in "dvbo"])
    r = np.array(rows)
    pick = np.random.default_rng(0).integers(0, len(r), (4000, len(r)))
    lo, hi = np.percentile(r[pick].mean(1), [2.5, 97.5], axis=0)
    for j, k in enumerate(("드럼", "보컬", "베이스", "나머지")):
        print(f"한 곡 빼고 고르기, {k}: 차이 {r[:, j].mean():+.2f} [95% {lo[j]:+.2f} ~ {hi[j]:+.2f}] 나빠진 곡 {(r[:, j] < -.1).sum()} 가장 나쁜 곡 {r[:, j].min():+.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
