"""라인 나누기가 '두 음이 같은 악기가 친 것인가'를 배우게 한다. 배우는 곡은 make_lines.py가 계산으로 만든 것뿐이다(고르기·확인 곡과 씨앗이 다르다).
python tests/train_lines.py make <자료 폴더> <첫 씨앗> <곡 수>      곡을 만들어 음마다의 재료만 남긴다(소리는 버린다)
python tests/train_lines.py fit <자료 폴더> <나갈 npz> [몇 바퀴]
python tests/train_lines.py test <고르기 폴더> <npz>"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import make_lines  # noqa: E402
from tracktool import lines  # noqa: E402


def spoil(N, rng):
    """음표 찾기가 틀리는 모양을 흉내 낸다: 빠진 음, 밀린 시작과 끝, 없는 음(라인 -1, 대개 배음 자리)"""
    N = N[rng.random(len(N)) > rng.uniform(0, .35)].copy()
    N[:, 0] += rng.normal(0, .012, len(N))
    N[:, 1] = np.maximum(N[:, 1] + rng.normal(0, .15, len(N)) * (N[:, 1] - N[:, 0]), N[:, 0] + .06)
    fake = N[rng.random(len(N)) < rng.uniform(0, .15)].copy()
    fake[:, 2] += rng.choice([12, 19, -12, 24, 7], len(fake))
    fake[:, 3] = -1
    N = np.concatenate([N, fake])
    N[:, 0] = np.maximum(N[:, 0], 0)
    return N[np.argsort(N[:, 0])]


def make(folder, seed):
    f = Path(folder) / f"{seed}.pkl"
    if f.exists():
        return
    rng = np.random.default_rng(seed + 10 ** 6)
    y, N, _ = make_lines.song(seed)
    x = y.sum(0)
    x = x + np.random.default_rng(seed).normal(0, 10 ** (rng.uniform(-80, -50) / 20), x.shape)
    if rng.random() < .7:
        N = spoil(N, rng)
    f.write_bytes(pickle.dumps((N, lines.features(x, 44100, N[:, :3]))))


def fit(folder, out, rounds):
    import time

    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = [pickle.loads(f.read_bytes()) for f in sorted(Path(folder).glob("*.pkl"))]
    data = [(torch.tensor(lines.tokens(N[:, :3], F)), *(torch.tensor(a, dtype=torch.float32) for a in (N[:, 0], N[:, 1], N[:, 2])), torch.tensor(N[:, 3])) for N, F in data if len(N) > 20]
    hold, data = data[:40], data[40:]
    net = lines.net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.01)
    steps = rounds * len(data)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps, pct_start=.1)

    def loss(z, t):
        ok = (t[:, None] >= 0) & (t[None] >= 0) & ~torch.eye(len(t), dtype=torch.bool)
        y = (t[:, None] == t[None]).float()
        L = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
        return L[ok].mean(), ((z > 0) == (y > 0))[ok].float().mean()
    print(len(data), "곡, 값", sum(p.numel() for p in net.parameters()), flush=True)
    t0 = time.time()
    for r in range(rounds):
        net.train()
        seen = []
        for i in rng.permutation(len(data)):
            x, s, e, p, t = data[i]
            n = int(rng.integers(60, 260))
            a = int(rng.integers(0, max(len(t) - n, 0) + 1))
            q = slice(a, a + n)
            shift = int(rng.integers(-5, 6))
            w = float(rng.uniform(.85, 1.18))
            x = x[q].clone()
            if rng.random() < .5:
                x = lines.flip(x)
            v, _ = loss(net(x, s[q] * w, e[q] * w, p[q] + shift), t[q])
            opt.zero_grad()
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            plan.step()
            seen.append(v.item())
        net.eval()
        with torch.no_grad():
            h = np.array([[q.item() for q in loss(net(x, s, e, p), t)] for x, s, e, p, t in hold])
        np.savez(out, **{k: v.numpy().astype(np.float16) for k, v in net.state_dict().items()})
        print(r, f"{np.mean(seen):.3f} 남긴 곡 {h[:, 0].mean():.3f}, 짝 맞힘 {100 * h[:, 1].mean():.1f}%, {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        from multiprocessing import Pool
        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        a = int(sys.argv[3])
        with Pool() as P:
            P.starmap(make, [(sys.argv[2], s) for s in range(a, a + int(sys.argv[4]))], chunksize=4)
    elif sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 30)
