"""여섯 악기 모델(BS-RoFormer SW: 드럼·베이스·보컬·기타·피아노·나머지)의 출력을 짝수 25곡으로 저장하고 잰다.
python measure_sw.py run   <bs-roformer-infer 폴더> <ckpt> <yaml> <정답 폴더(곡마다 mix가 든 npz)> <저장 폴더>
python measure_sw.py score <정답 폴더> <저장 폴더> [<견줄 결과 폴더>]
가중치의 허락 조건과 무엇으로 배웠는지는 밝혀져 있지 않다. 재는 곡을 배웠을 수 있으므로 점수가 좋아도 그대로 믿지 않는다.
견줄 결과가 있으면 '나머지'를 두 모델에서 어떻게 섞을지 재는 곡을 뺀 나머지로 고른다(섞으면 셋의 비율도 같은 만큼 옮겨 합을 지킨다)."""
import sys
import time
from pathlib import Path

import numpy as np

KEYS = "dvbo"


def sdr(a, b):
    return float(10 * np.log10((a ** 2).sum() / (((a - b) ** 2).sum() + 1e-9) + 1e-9))


def ear(pkg, ckpt, conf):
    """모델을 불러, 소리(좌우 x 길이) 하나를 {악기: 소리}로 바꾸는 함수를 준다."""
    sys.path.insert(0, pkg)
    import inspect

    import torch
    import yaml
    from bs_roformer.bs_roformer import BSRoformer
    from bs_roformer.inference import SafeLoaderWithTuple
    c = yaml.load(open(conf, encoding="utf-8"), Loader=SafeLoaderWithTuple)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    know = inspect.signature(BSRoformer.__init__).parameters
    print("이 코드가 모르는 설정", {k: v for k, v in c["model"].items() if k not in know})
    m = BSRoformer(**{k: tuple(v) if isinstance(v, list) else v for k, v in c["model"].items() if k in know})
    w = torch.load(ckpt, map_location="cpu", weights_only=True)
    print(m.load_state_dict(w.get("state_dict", w)), sum(p.numel() for p in m.parameters()) // 10 ** 6, "백만", flush=True)
    m, size, names = m.eval().to(dev), c["audio"]["chunk_size"], c["training"]["instruments"]

    def hear(x):
        n = x.shape[1]
        if 3 * n > size and n > size * 2 // 3:  # 긴 소리: 절반씩 겹치는 창으로 듣고 부드럽게 잇는다
            hop, pad = size // 2, size // 2
            y = np.pad(x, ((0, 0), (pad, pad + size)), mode="reflect" if n > pad + size else "constant")
            total, weight = np.zeros((len(names), *y.shape), np.float32), np.zeros(y.shape[1], np.float32)
            win = np.hanning(size + 2)[1:-1].astype(np.float32)
            for s in range(0, n + pad, hop):
                with torch.inference_mode():
                    z = m(torch.from_numpy(y[:, s:s + size].copy())[None].to(dev))[0].float().cpu().numpy()
                total[..., s:s + size] += win * z
                weight[s:s + size] += win
            return dict(zip(names, (total / np.maximum(weight, 1e-6))[..., pad:pad + n]))
        s = n + n // 2 - size // 2  # 앞뒤를 되비춰 늘리고 가운데 한 조각만 듣는다
        y = np.concatenate([x[:, ::-1], x, x[:, ::-1]], 1)[:, s:s + size]
        with torch.inference_mode():
            z = m(torch.from_numpy(y.copy())[None].to(dev))[0].float().cpu().numpy()
        return dict(zip(names, z[..., n - s:2 * n - s]))
    return hear


def run(pkg, ckpt, conf, true_dir, out):
    hear = ear(pkg, ckpt, conf)
    Path(out).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(true_dir).glob("*.npz")):
        to, t = Path(out) / p.name, time.time()
        if p.stem.startswith("train") or int(p.stem.split("_")[-1]) % 2 or to.exists():
            continue
        x = np.load(p)
        x = (x["mix"] if "mix" in x else sum(x[k] for k in KEYS)).astype(np.float32)
        z = hear(x)
        np.savez(to, d=z["drums"], v=z["vocals"], b=z["bass"], g=z["guitar"], p=z["piano"], r=z["other"], o=x - z["drums"] - z["vocals"] - z["bass"])
        print(p.stem, round(time.time() - t, 1), "초", flush=True)


def table(name, base, a):
    d = a - base
    lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5], axis=0)
    print(f"{name:26s}", a.mean(0).round(2), "  ".join(f"{d[:, j].mean():+.2f}[{lo[j]:+.2f}~{hi[j]:+.2f}] {(d[:, j] < -.1).sum()}곡" for j in range(4)))


def score(true_dir, out, other=None):
    kept, A, B, direct, mixed = [], [], [], [], {}
    W = np.round(np.arange(0, 1.01, .1), 1)
    for p in sorted(Path(out).glob("*.npz")):
        T, S = np.load(Path(true_dir) / p.name), np.load(p)
        if min(np.sqrt((T[k] ** 2).mean()) for k in "db") <= 3e-3:
            continue
        kept.append(p.stem)
        T, R = {k: T[k] for k in KEYS}, S["g"] + S["p"] + S["r"]
        S = {k: S[k] for k in KEYS}
        A.append([sdr(T[k], S[k]) for k in KEYS])
        direct.append([*A[-1][:3], sdr(T["o"], R)])
        if other:
            Y = np.load(Path(other) / p.name)
            Y = {k: Y[k] for k in KEYS}
            B.append([sdr(T[k], Y[k]) for k in KEYS])
            mixed[p.stem] = np.array([[sdr(T[k], (1 - w) * Y[k] + w * S[k]) for k in KEYS] for w in W])
    A, base = np.array(A), np.array(B if other else A)
    print(len(kept), "곡. 드럼 / 보컬 / 베이스 / 나머지 평균 SDR, 견줄 결과와의 차이 [95%], 나빠진 곡")
    if other:
        table("견줄 결과", base, base)
    table("여섯 악기 모델(나머지=원곡-셋)", base, A)
    table("나머지=기타+피아노+기타 등등", base, np.array(direct))
    if other:
        loo = [mixed[n][np.argmax(sum(mixed[k].mean(1) for k in kept if k != n))] for n in kept]
        table("같은 비율로 섞기", base, np.array(loo))
        print("비율마다 평균", {float(w): np.mean([mixed[n][i] for n in kept], 0).round(2).tolist() for i, w in enumerate(W)})
    for n, a, b in zip(kept, base, A):
        print(n, a.round(1), b.round(1))


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
