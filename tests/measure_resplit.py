"""나눈 트랙을 같은 모델로 다시 나누고, 나온 조각을 악기끼리 합치면 나아지는지 잰다(사용자의 방법).
python measure_resplit.py split <stem-fission 소스> <가중치 폴더> <처음 결과 폴더> <저장 폴더> <v1-Small|v1-Large> <겹침 1|2|4> <float16|bfloat16|float32>
python measure_resplit.py other <처음 결과 폴더> <저장 폴더> <bs-roformer-infer 폴더> <ckpt> <yaml>   (처음과 다른 모델로 다시 나눔: measure_sw.py의 여섯 악기 모델)
python measure_resplit.py mega  <처음 결과 폴더> <저장 폴더>   (앱이 이미 쓰는 Mega 53 모델로 다시 나눔. 앱의 파이썬으로 실행)
python measure_resplit.py score <정답 폴더> <처음 결과 폴더> <저장 폴더>
python measure_resplit.py two   <정답 폴더> <처음 결과 폴더> <저장 폴더 가> <저장 폴더 나>   (두 모델이 함께 옮기라고 한 것만 옮김)
확인(방법을 정한 뒤 한 번만):
python measure_resplit.py cut   <MUSDB18-HQ test 폴더> <정답 폴더>   (홀수 곡의 한가운데부터 20초. 23번은 다른 일에 남겨 둔 곡이라 뺀다)
python measure_resplit.py first <stem-fission 소스> <가중치 폴더> <정답 폴더> <처음 결과 폴더> <겹침> <dtype>   (큰 모델)
   그다음 split(v1-Small, 겹침 2), mega, two. 보는 줄은 하나뿐이다: '드럼은 가, 그 밖은 둘 다'(가=작은 모델, 나=Mega 53).
   합격: 네 트랙을 평균한 차이의 95% 아래끝이 0보다 크고, 어느 트랙도 평균이 0.1dB 넘게 떨어지지 않는다. 결과를 보고 규칙을 바꾸지 않는다.
처음 결과와 정답은 곡마다 d·v·b·o가 든 npz다. 짝수 25곡(고르기용)만 쓴다. 어느 방법이든 네 트랙의 합은 원곡 그대로다.
  모두 옮김  : 트랙 = 네 트랙에서 나온 그 악기 조각을 모두 더한 것
  더하기만   : 드럼·보컬·베이스 = 처음 트랙 전체 + 다른 트랙에서 나온 그 악기 조각, 나머지 = 원곡 - 셋
  또렷한 것만: 0.5초마다 조각이 그 트랙보다 GATE dB 넘게 작으면 옮기지 않는다
  짝마다 비율: '어디서 어디로'마다 옮길 비율(0~1)을 최소제곱으로 정한다
GATE와 비율은 재는 곡을 뺀 나머지 곡으로만 고른다. '정답을 보고'는 그 곡의 정답으로 비율을 정한 값이라 쓸 수 없고, 이 방법의 천장을 보려고 적는다."""
import sys
import time
from pathlib import Path

import numpy as np

KEYS, SR, STEP, GATES = "dvbo", 44100, 22050, (0, -3, -6, -10, -15, -20, -30)
PAIRS = [(s, t) for s in KEYS for t in KEYS if s != t]


def mine(p: Path) -> bool:
    """고르기에는 짝수 곡만 쓴다. 확인용으로 따로 만든 파일(이름이 확인_으로 시작)은 그대로 쓴다."""
    return p.stem.startswith("확인_") or not p.stem.startswith("train") and int(p.stem.split("_")[-1]) % 2 == 0


def cut(data, out):
    import soundfile as sf
    Path(out).mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(sorted(p for p in Path(data).iterdir() if p.is_dir())):
        if i % 2 == 0 or i == 23:
            continue
        n = sf.info(d / "drums.wav").frames
        at = min(n // 2, max(n - 20 * SR, 0))
        T = {k: sf.read(d / f"{f}.wav", start=at, frames=20 * SR, dtype="float32", always_2d=True)[0].T
             for k, f in (("d", "drums"), ("v", "vocals"), ("b", "bass"), ("o", "other"))}
        np.savez(Path(out) / f"확인_{i:02d}.npz", mix=sum(T.values()), **T)
        print(i, d.name, round(at / SR, 1), "초부터", flush=True)


def sdr(a, b):
    return float(10 * np.log10((a ** 2).sum() / (((a - b) ** 2).sum() + 1e-9) + 1e-9))


def large(src, wdir, true_dir, out, overlap, dtype):
    S, torch = load_model(src, wdir, "v1-Large", overlap, dtype)
    Path(out).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(true_dir).glob("*.npz")):
        to, t = Path(out) / p.name, time.time()
        if not mine(p) or to.exists():
            continue
        x = np.load(p)["mix"].astype(np.float32)
        n, e = x.shape[1], 5 * SR
        y = S.separate(torch.from_numpy(np.concatenate([x[:, :e][:, ::-1], x, x[:, -e:][:, ::-1]], 1).copy()), SR)
        y = {k[0]: v.numpy()[:, e:e + n] for k, v in y.items()}
        np.savez(to, d=y["d"], v=y["v"], b=y["b"], o=x - y["d"] - y["v"] - y["b"])
        print(p.stem, round(time.time() - t, 1), "초", flush=True)


def load_model(src, wdir, model, overlap, dtype):
    sys.path.insert(0, src)
    import stem_fission.separator as SP
    import torch
    import torch.nn.functional as F
    from stem_fission.pipeline import StemSeparator

    def fwd(self, x, _c=128):  # 메모리를 아끼려고 프레임을 나눠 계산(결과는 같음)
        outs = []
        for z in x.split(_c, 1):
            b, f, _, _ = z.shape
            k, v = self.key_value(self.norm(z)).flatten(0, 1).unflatten(-1, (self.heads, 2, -1)).permute(3, 0, 2, 1, 4)
            q = self.queries.expand(b * f, -1, -1, -1)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias)
            a = self.out(a.transpose(1, 2).flatten(-2)).unflatten(0, (b, f))
            val, g = self.feed_forward_in(self.feed_forward_norm(a)).chunk(2, dim=-1)
            outs.append(a + self.feed_forward_out(val * F.silu(g)))
        return torch.cat(outs, 1)
    SP.SpectralAttention.forward = fwd
    old = SP.TransformerBlock.forward
    SP.TransformerBlock.forward = lambda self, x, rot: torch.cat([old(self, z, rot) for z in x.split(64, 0)], 0)
    S = StemSeparator.from_pretrained(model, quality="highest", weights_dir=wdir, dtype=getattr(torch, dtype))
    S.overlap = int(overlap)
    if model == "v1-Small":
        S.passes = 1
    return S, torch


def split(src, wdir, first, out, model, overlap, dtype):
    S, torch = load_model(src, wdir, model, overlap, dtype)
    Path(out).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(first).glob("*.npz")):
        to = Path(out) / p.name
        if not mine(p) or to.exists():
            continue
        one, got, t = np.load(p), {}, time.time()
        for s in KEYS:
            x = one[s].astype(np.float32)
            n = x.shape[1]
            e = SR // 2 if S.overlap == 1 else min(n, 8 * SR)  # 겹치지 않을 때는 8초 한 조각에 맞춘다
            y = S.separate(torch.from_numpy(np.concatenate([x[:, :e][:, ::-1], x, x[:, -e:][:, ::-1]], 1).copy()), SR)
            y = {k[0]: v.numpy()[:, e:e + n] for k, v in y.items()}
            y["o"] = x - y["d"] - y["v"] - y["b"]
            got |= {f"{s}{k}": y[k].astype(np.float32) for k in KEYS}
        np.savez(to, **got)
        print(p.stem, round(time.time() - t, 1), "초", flush=True)


def other(first, out, *model):
    from measure_sw import ear
    hear = ear(*model)
    Path(out).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(first).glob("*.npz")):
        to, t, got = Path(out) / p.name, time.time(), {}
        if not mine(p) or to.exists():
            continue
        one = np.load(p)
        for s in KEYS:
            x = one[s].astype(np.float32)
            z = hear(x)
            y = {"d": z["drums"], "v": z["vocals"], "b": z["bass"]}
            y["o"] = x - sum(y.values())
            got |= {f"{s}{k}": y[k] for k in KEYS}
        np.savez(to, **got)
        print(p.stem, round(time.time() - t, 1), "초", flush=True)


def mega(first, out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tracktool import mega as M
    from tracktool.separate import RENAME, _blocks, pick_device
    model = M.load_mega(M.cached_model(), pick_device("auto"))
    names = [RENAME.get(k, k) for k in model.names]
    Path(out).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(first).glob("*.npz")):
        to, t, got = Path(out) / p.name, time.time(), {}
        if not mine(p) or to.exists():
            continue
        one = np.load(p)
        for s in KEYS:
            x = one[s].astype(np.float32)
            n = x.shape[1]
            e = n if n < 30 * SR else SR * 5
            long = np.concatenate([x[:, :e][:, ::-1], x, x[:, -e:][:, ::-1]], 1)
            y = {k: np.zeros_like(long) for k in "dvb"}
            for at, b in _blocks(model, long):
                for k, who in (("d", ("drums", "percussion")), ("v", ("vocals",)), ("b", ("bass", "double-bass"))):
                    y[k][:, at:at + b.shape[-1]] = sum(b[names.index(w)] for w in who)
            y = {k: v[:, e:e + n] for k, v in y.items()}
            y["o"] = x - sum(y.values())
            got |= {f"{s}{k}": y[k] for k in KEYS}
        np.savez(to, **got)
        print(p.stem, round(time.time() - t, 1), "초", flush=True)


def gated(piece, whole, gate):
    n = piece.shape[1]
    k = -(-n // STEP)
    e = lambda x: np.array([(x[:, i * STEP:(i + 1) * STEP] ** 2).mean() for i in range(k)]) + 1e-12  # noqa: E731
    w = np.repeat((10 * np.log10(e(piece) / e(whole)) > gate).astype(np.float32), STEP)[:n]
    from scipy.signal import fftconvolve
    return piece * fftconvolve(np.pad(w, 2205, mode="edge"), np.hanning(4411) / np.hanning(4411).sum(), "valid")[:n].astype(np.float32)


def move(one, pieces, w):
    """pieces[s, t]를 w[s, t]만큼 s에서 빼 t에 더한다."""
    out = {k: one[k].copy() for k in KEYS}
    for (s, t), x in pieces.items():
        if w[s, t]:
            out[s] -= w[s, t] * x
            out[t] += w[s, t] * x
    return out


def solve(A, b):
    """0~1 사이로 묶은 최소제곱(좌표마다 되풀이)"""
    w = np.zeros(len(b))
    for _ in range(300):
        for j in range(len(b)):
            if A[j, j] > 0:
                w[j] = np.clip(w[j] + (b[j] - A[j] @ w) / A[j, j], 0, 1)
    return w


def score(true_dir, first, out):
    rows, normal, kept = {}, {}, []
    for p in sorted(Path(out).glob("*.npz")):
        T, one, R = np.load(Path(true_dir) / p.name), np.load(Path(first) / p.name), np.load(p)
        T, one = {k: T[k] for k in KEYS}, {k: one[k] for k in KEYS}
        if min(np.sqrt((T[k] ** 2).mean()) for k in "db") <= 3e-3:
            continue
        n = p.stem
        kept.append(n)
        mix = sum(T.values())
        P = {(s, t): R[s + t] for s, t in PAIRS}
        put = lambda name, y: rows.__setitem__((n, name), [sdr(T[k], y[k]) for k in KEYS])  # noqa: E731, B023
        put("처음", one)
        put("모두 옮김", move(one, P, dict.fromkeys(PAIRS, 1)))
        add = {t: one[t] + sum(P[s, t] for s in KEYS if s != t) for t in "dvb"}
        put("더하기만", add | {"o": mix - sum(add.values())})
        for g in GATES:
            put(f"문턱 {g}", move(one, {q: gated(P[q], one[q[0]], g) for q in PAIRS}, dict.fromkeys(PAIRS, 1)))
        # 오차^2의 합을 줄이는 비율. 곡과 트랙마다 처음 오차로 나누어 dB에 가깝게 본다
        err = {k: T[k] - one[k] for k in KEYS}
        scale = {k: 1 / ((err[k] ** 2).sum() + 1e-9) for k in KEYS}
        A, b = np.zeros((12, 12)), np.zeros(12)
        for i, (s, t) in enumerate(PAIRS):
            b[i] = scale[t] * (P[s, t] * err[t]).sum() - scale[s] * (P[s, t] * err[s]).sum()
            for j, (s2, t2) in enumerate(PAIRS):
                d = (P[s, t] * P[s2, t2]).sum()
                A[i, j] = d * sum(scale[k] * ((k == t) - (k == s)) * ((k == t2) - (k == s2)) for k in KEYS)
        normal[n] = A, b
        put("정답을 보고(천장)", move(one, P, dict(zip(PAIRS, solve(A, b)))))
    for p in kept:
        g = max((None, *GATES), key=lambda g: np.mean([rows[n, "처음" if g is None else f"문턱 {g}"] for n in kept if n != p]))
        rows[p, "또렷한 것만"] = rows[p, "처음" if g is None else f"문턱 {g}"]
        w = solve(sum(normal[n][0] for n in kept if n != p), sum(normal[n][1] for n in kept if n != p))
        T, one, R = (np.load(Path(d) / f"{p}.npz") for d in (true_dir, first, out))
        y = move({k: one[k] for k in KEYS}, {(s, t): R[s + t] for s, t in PAIRS}, dict(zip(PAIRS, w)))
        rows[p, "짝마다 비율"] = [sdr(T[k], y[k]) for k in KEYS]
    print(len(kept), "곡. 드럼 / 보컬 / 베이스 / 나머지 평균 SDR, 처음과의 차이 [95%], 나빠진 곡")
    base = np.array([rows[n, "처음"] for n in kept])
    pick = np.random.default_rng(0).integers(0, len(kept), (4000, len(kept)))
    for m in ("처음", "모두 옮김", "더하기만", *[f"문턱 {g}" for g in GATES], "또렷한 것만", "짝마다 비율", "정답을 보고(천장)"):
        a = np.array([rows[n, m] for n in kept])
        d = a - base
        lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5], axis=0)
        print(f"{m:12s}", a.mean(0).round(2), "  ".join(f"{d[:, j].mean():+.2f}[{lo[j]:+.2f}~{hi[j]:+.2f}] {(d[:, j] < -.1).sum()}곡" for j in range(4)))
    w = solve(sum(x[0] for x in normal.values()), sum(x[1] for x in normal.values()))
    print("모든 곡으로 정한 비율", {s + "→" + t: round(float(x), 2) for (s, t), x in zip(PAIRS, w)})
    for n in kept:
        print(n, *[f"{m} {np.round(rows[n, m], 1)}" for m in ("처음", "모두 옮김", "짝마다 비율")])


def common(a, b):
    """두 조각에 다 들어 있는 만큼만: 시간과 높이의 칸마다 작은 쪽 크기를 쓰고, 두 모델의 위상이 어긋난 만큼 줄인다."""
    from scipy.signal import istft, stft
    n = a.shape[1]
    A, B = (stft(x, SR, nperseg=2048, noverlap=1536)[2] for x in (a, b))
    size = np.minimum(np.abs(A), np.abs(B)) * np.clip(np.cos(np.angle(A) - np.angle(B)), 0, 1)
    y = istft(A / (np.abs(A) + 1e-12) * size, SR, nperseg=2048, noverlap=1536)[1][:, :n].astype(np.float32)
    return np.pad(y, ((0, 0), (0, n - y.shape[1])))


def two(true_dir, first, one_dir, two_dir):
    names = sorted({p.name for p in Path(one_dir).glob("*.npz")} & {p.name for p in Path(two_dir).glob("*.npz")})
    rows, kept = {}, []
    every = dict.fromkeys(PAIRS, 1)
    into = {(s, t): float(t != "o") for s, t in PAIRS}  # 드럼·보컬·베이스로 들어오는 것만. '나머지'로 버리는 것은 하지 않는다
    for f in names:
        T, one, A, B = (np.load(Path(d) / f) for d in (true_dir, first, one_dir, two_dir))
        T, one = {k: T[k] for k in KEYS}, {k: one[k] for k in KEYS}
        if min(np.sqrt((T[k] ** 2).mean()) for k in "db") <= 3e-3:
            continue
        n = Path(f).stem
        kept.append(n)
        a, b = ({q: X["".join(q)] for q in PAIRS} for X in (A, B))
        both = {q: common(a[q], b[q]) for q in PAIRS}
        mean = {q: (a[q] + b[q]) / 2 for q in PAIRS}
        for name, P, w in (("처음", a, dict.fromkeys(PAIRS, 0)), ("가", a, every), ("나", b, every), ("가, 들어오는 것만", a, into), ("나, 들어오는 것만", b, into),
                           ("드럼은 가, 그 밖은 둘 다", {q: a[q] if "d" in q else both[q] for q in PAIRS}, every), ("보컬이 낀 것만 둘 다", {q: both[q] if "v" in q else a[q] for q in PAIRS}, every),
                           ("보컬은 둘 다, 보컬에서 빼지 않음", {q: both[q] if "v" in q else a[q] for q in PAIRS}, {q: float(q[0] != "v") for q in PAIRS}), ("둘의 평균", mean, every), ("둘 다 들은 만큼", both, every), ("둘 다 들은 만큼, 들어오는 것만", both, into)):
            y = move(one, P, w)
            rows[n, name] = [sdr(T[k], y[k]) for k in KEYS]
    base = np.array([rows[n, "처음"] for n in kept])
    pick = np.random.default_rng(0).integers(0, len(kept), (4000, len(kept)))
    print(len(kept), "곡. 드럼 / 보컬 / 베이스 / 나머지 평균 SDR, 처음과의 차이 [95%], 0.1dB 넘게 나빠진 곡, 가장 나쁜 곡")
    methods = list(dict.fromkeys(m for _, m in rows))
    for m in methods:
        x = np.array([rows[n, m] for n in kept])
        d = x - base
        lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5], axis=0)
        print(f"{m:18s}", x.mean(0).round(2), "  ".join(f"{d[:, j].mean():+.2f}[{lo[j]:+.2f}~{hi[j]:+.2f}] {(d[:, j] < -.1).sum()}곡 {d[:, j].min():+.1f}" for j in range(4)))
    for m in methods[1:]:
        d = np.array([np.mean(rows[n, m]) - np.mean(rows[n, "처음"]) for n in kept])
        lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5])
        print(f"네 트랙 평균의 차이 {m:18s} {d.mean():+.2f} [95% {lo:+.2f} ~ {hi:+.2f}] 나빠진 곡 {(d < -.1).sum()}")
    for n in kept:
        print(n, *[f"{m} {np.round(rows[n, m], 1)}" for m in methods if m != "둘의 평균"])


if __name__ == "__main__":
    {"cut": cut, "first": large, "split": split, "other": other, "mega": mega, "two": two, "score": score}[sys.argv[1]](*sys.argv[2:])
