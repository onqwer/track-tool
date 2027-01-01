"""한 트랙에 겹쳐 있는 여러 선율을 연주한 악기(라인)마다 나눈다.

layers.py는 소리만, voices.py는 정해진 네 역할만 본다. 여기서는 음표마다 '어떤 소리로 쳤는가'와 '앞뒤와 함께 울리는 음과 어떤 사이인가'를
함께 보고, 두 음이 같은 악기가 친 것인지를 배운 신경망이 짝마다 답한다. 그 답으로 음표를 묶으므로 라인의 수를 미리 몰라도 된다.
 1. 음마다 배음 크기, 좌우 위치와 넓이, 커지고 꺼지는 모양을 잰다. 다른 음의 배음과 겹치는 때는 버린다.
 2. 신경망이 모든 짝에 '같은 악기' 점수를 준다(tests/train_lines.py, 계산으로 만든 곡으로만 배웠다).
 3. 점수가 가장 잘 맞도록 묶는다.
 4. 정한 음표대로 소리를 나눈다(voices.py의 _fit). 모두 더하면 원래 트랙이다."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np

NFFT, HOP = 4096, 512
HARM = 12
GAP, HIT, TAIL = 1.8, 16, 4  # 배음이 겹쳤다고 볼 거리(칸), 겹침을 따질 배음 수, 음이 끝난 뒤의 여운(칸)
WEIGHTS = Path(__file__).parent / "assets" / "lines.npz"
MIN_NOTES = 12
SMALL = 5, .03  # 라인으로 볼 가장 적은 음표 수와 몫
WIDTH, DEPTH, HEADS = 96, 4, 6


def _hz(p):
    return 440 * 2 ** ((p - 69) / 12)


def features(audio: np.ndarray, sr: int, notes: np.ndarray) -> dict[str, np.ndarray]:
    """notes: (시작, 끝, 음). 재지 못한 값은 nan. 배음마다 다른 음의 배음이 그 자리에서 울리지 않는 때만 골라 잰다."""
    from scipy.signal import stft
    Y = np.array([stft(a, sr, nperseg=NFFT, noverlap=NFFT - HOP, padded=False)[2] for a in audio])
    P = np.abs(Y) ** 2
    fr, T, n, size = sr / HOP, P.shape[2], len(notes), P.shape[1]
    s, e, p = notes[:, 0], notes[:, 1], notes[:, 2]
    level = np.full((n, HARM), np.nan)
    pan, wide, grow, fall = (np.full(n, np.nan) for _ in range(4))
    floor = np.percentile(P.sum(0), 50) * 1e-3 + 1e-12
    A, B = (s * fr).astype(int), (e * fr).astype(int)
    for i in range(n):
        a, b = A[i], min(max(B[i], A[i] + 4), T)
        if a + 3 >= T:
            continue
        near = np.where((A < b + 2) & (B + TAIL > a) & (np.arange(n) != i))[0]
        side, curve = [], []
        for k in range(1, HARM + 1):
            f = _hz(p[i]) * k
            c = int(round(f * NFFT / sr))
            if c + 3 >= size:
                break
            free = np.zeros(b - a, bool)
            free[1:] = True
            for j in near:
                g = _hz(p[j])
                h = max(round(f / g), 1)
                if h <= HIT and abs(h * g - f) < GAP * sr / NFFT:
                    free[max(A[j] - a - 2, 0):max(B[j] + TAIL - a, 0)] = False
            t = np.where(free)[0][:int(.35 * fr) + 2]
            if len(t) < 3:
                continue
            box = Y[:, c - 1:c + 2][:, :, a + t]
            x = (np.abs(box) ** 2).sum(1).mean(1) + floor
            level[i, k - 1] = 10 * np.log10(x.sum())
            side.append((x[-1] / x.sum(), np.abs((box[0] * box[-1].conj()).sum()) / len(t) / np.sqrt(x[0] * x[-1]), x.sum()))
            if len(t) >= min(b - a - 1, int(.35 * fr)) and t[0] < 3:
                curve.append(P[:, c - 1:c + 2, a:b].sum((0, 1)))
        if side:
            r, w2, w = np.array(side).T
            w = np.sqrt(w)
            pan[i], wide[i] = (r * w).sum() / w.sum(), (w2 * w).sum() / w.sum()
        if curve:
            z = 10 * np.log10(sum(curve) + floor)
            m = int(.35 * fr)
            top = z[:m].max()
            grow[i] = np.log2(1 + np.argmax(z[:m] > top - 6))
            fall[i] = (top - z[-3:].mean()) / max(e[i] - s[i], .1) / 30
    return dict(level=level, pan=pan, wide=wide, grow=grow, fall=np.clip(fall, 0, 4))


def tokens(notes: np.ndarray, F: dict) -> np.ndarray:
    """음마다 신경망에 넣을 값. 못 잰 자리는 0과 표시로 알린다."""
    L = F["level"]
    own = np.nanmax(np.where(np.isnan(L), -np.inf, L), 1)
    own = np.where(np.isfinite(own), own, np.nan)
    shape = (L - own[:, None]) / 20
    loud = (own - np.nanmedian(own)) / 10
    cols = np.column_stack([shape, loud, (F["pan"] - .5) * 4, F["wide"] * 2 - 1, F["grow"] / 2 - 1, F["fall"] - .5,
                            np.log2(notes[:, 1] - notes[:, 0] + .03) / 2, (notes[:, 2] - 62) / 12])
    return np.concatenate([np.nan_to_num(cols), np.isnan(cols)[:, :HARM + 5]], 1).astype(np.float32)


def flip(x):
    """왼쪽과 오른쪽을 바꾼 것"""
    x = x.clone()
    x[:, HARM + 1] *= -1
    return x


def net():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
            self.qkv, self.out = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
            self.bias = nn.Linear(32, HEADS)
            self.ff = nn.Sequential(nn.Linear(WIDTH, 3 * WIDTH), nn.GELU(), nn.Linear(3 * WIDTH, WIDTH))

        def forward(self, h, r):
            n = len(h)
            q, k, v = self.qkv(self.n1(h)).reshape(n, 3, HEADS, -1).permute(1, 2, 0, 3)
            w = (q @ k.transpose(1, 2) / (WIDTH // HEADS) ** .5 + self.bias(r).permute(2, 0, 1)).softmax(-1)
            h = h + self.out((w @ v).transpose(0, 1).reshape(n, WIDTH))
            return h + self.ff(self.n2(h))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(2 * HARM + 12, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
            self.rel = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
            self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
            self.norm = nn.LayerNorm(WIDTH)
            self.a = nn.Linear(WIDTH, WIDTH)
            self.b = nn.Linear(WIDTH, 32)
            self.end = nn.Sequential(nn.Linear(32 + 32 + 1, 64), nn.GELU(), nn.Linear(64, 1))

        def forward(self, x, s, e, p):
            """두 음이 같은 라인이면 0보다 큰 값 (음 × 음)"""
            dt, dp = s[:, None] - s[None], p[:, None] - p[None]
            L = torch.log2(e - s + .03)
            over = (torch.minimum(e[:, None], e[None]) - torch.maximum(s[:, None], s[None])) / torch.minimum((e - s)[:, None], (e - s)[None])
            loose = torch.sign(dt) * torch.log1p(dt.abs() * 4)
            r = torch.stack([loose, loose.abs(), (-(dt / .03) ** 2).exp(), (-dt.abs() / .5).exp(), (-dt.abs() / 4).exp(), dp / 12, dp.abs() / 12,
                             (dp == 0).float(), (dp % 12 == 0).float(), over.clamp(-1, 1), (L[:, None] - L[None]).abs(), L[:, None] - L[None]], -1)
            r = self.rel(r)
            h = self.inp(x)
            for b in self.blocks:
                h = b(h, r)
            h = self.norm(h)
            a, b = self.a(h), self.b(h)
            z = self.end(torch.cat([r, (b[:, None] - b[None]).abs(), (a @ a.T)[..., None] / WIDTH ** .5], -1))[..., 0]
            return (z + z.T) / 2

    return Net()


def affinity(notes: np.ndarray, F: dict, weights: str | os.PathLike | None = None) -> np.ndarray:
    import torch
    w = np.load(weights or WEIGHTS)
    m = net().eval()
    m.load_state_dict({k: torch.tensor(w[k], dtype=torch.float32) for k in w.files})
    s, e, p = (torch.tensor(notes[:, i], dtype=torch.float32) for i in range(3))
    x = torch.tensor(tokens(notes, F))
    with torch.inference_mode():
        Z = ((m(x, s, e, p) + m(flip(x), s, e, p)) / 2).numpy().astype(float)
    np.fill_diagonal(Z, 0)
    return Z


def group(Z: np.ndarray, count: int | None = None, top: int = 8) -> np.ndarray:
    """짝 점수의 합이 가장 커지게 묶는다. count를 주면 그 수에 맞춘다. 큰 라인부터 번호를 준다."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n = len(Z)
    far = Z.max() - Z
    np.fill_diagonal(far, 0)
    tree = linkage(squareform((far + far.T) / 2, checks=False), "average")
    best = None
    for k in [count] if count else range(1, top + 1):
        g = fcluster(tree, k, "maxclust") - 1
        for _ in range(30):  # 음 하나씩 더 잘 맞는 묶음으로 옮긴다
            S = np.array([Z[:, g == j].sum(1) for j in range(k)]).T
            moved = 0
            for i in np.argsort(-(S.max(1) - S[np.arange(n), g])):
                j = int(S[i].argmax())
                if j != g[i] and S[i, j] > S[i, g[i]] + 1e-9:
                    S[:, g[i]] -= Z[:, i]
                    S[:, j] += Z[:, i]
                    g[i] = j
                    moved += 1
            if not moved:
                break
        v = Z[g[:, None] == g[None]].sum()
        if best is None or v > best[0]:
            best = (v, g)
    g = best[1]
    while not count:  # 음 몇 개뿐인 묶음은 라인이 아니라 잘못 찾은 음일 때가 많아 가장 잘 맞는 라인에 넣는다
        size = np.bincount(g)
        few = np.where((size > 0) & (size < max(SMALL[0], SMALL[1] * n)))[0]
        if not len(few) or (size > 0).sum() < 2:
            break
        j = few[size[few].argmin()]
        i = np.where(g == j)[0]
        S = np.array([Z[np.ix_(i, g == q)].mean(1) if size[q] and q != j else np.full(len(i), -np.inf) for q in range(len(size))])
        g[i] = S.argmax(0)
    g = np.unique(g, return_inverse=True)[1]
    order = np.argsort(-np.bincount(g, minlength=int(g.max()) + 1))
    return np.argsort(order)[g]


def separate(audio: np.ndarray, sr: int, notes: np.ndarray, role: np.ndarray, device: str = "cpu", steps: int = 150, tick=lambda f: None) -> np.ndarray:
    """라인마다의 소리 (라인 × 2 × 샘플). 모두 더하면 원래 소리다. 음표로 설명되지 않은 소리는 그 순간 그 높이에서 큰 라인들이 나눠 갖는다."""
    import torch

    from .voices import HOP as H, NFFT as N, _fit
    k = int(role.max()) + 1
    win = torch.hann_window(N, device=device)
    with torch.inference_mode():
        X = torch.stft(torch.as_tensor(audio, device=device), N, H, window=win, return_complex=True)
        Y = _fit(X, [(float(a), float(b), int(p), int(r)) for (a, b, p), r in zip(notes[:, :3], role)], k, sr, steps, tick)[0]
        size = torch.stack([y.abs() ** 2 for y in Y[:k]])
        share = torch.nn.functional.avg_pool2d(size.reshape(-1, 1, *size.shape[2:]), (9, 5), 1, (4, 2)).reshape(size.shape) + 1e-12
        share = share / share.sum(0)
        out = [torch.istft(y + Y[k] * share[j], N, H, window=win, length=audio.shape[1]).cpu().numpy() for j, y in enumerate(Y[:k])]
    out = np.array(out)
    out[0] += audio - out.sum(0)
    return out


def _once(notes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """두 번 적힌 음(같은 높이로 겹쳐 울리는 음)을 하나로 합친다 → (음표, 원래 음마다 합친 음의 번호)"""
    out, at, last = [], np.zeros(len(notes), int), {}
    for i in np.argsort(notes[:, 0], kind="stable"):
        s, e, p = notes[i]
        j = last.get(p)
        if j is not None and (s - out[j][0] < .05 or min(e, out[j][1]) - s > .5 * (e - s)):
            out[j][1] = max(out[j][1], e)
        else:
            j = last[p] = len(out)
            out.append([s, e, p])
        at[i] = j
    return np.array(out), at


def listen(path: str | os.PathLike) -> list[tuple]:
    """노트를 아직 만들지 않은 트랙의 음표 (시작, 끝, 음)"""
    from basic_pitch.inference import predict

    from .notes import _model
    ev = predict(str(path), _model(), onset_threshold=.5, frame_threshold=.3, minimum_note_length=80)[2]
    return sorted((float(a), float(b), int(p)) for a, b, p, *_ in ev)


def split_lines(path: str | os.PathLike, out_dir: str | os.PathLike, notes=None, top: int = 8, device: str = "cpu",
                progress: Callable[[float, str], None] | None = None) -> tuple[dict[str, Path], list[int]]:
    """트랙 하나를 라인마다 '이름-1'처럼 저장한다 → (파일들, notes마다 몇 번째 라인인지). notes: 그 트랙의 [(시작, 끝, 음)], 없으면 직접 듣는다."""
    from .audio_io import load_audio, save_audio, to_stereo
    report = progress or (lambda f, m: None)
    if notes is None:
        report(.02, "음표를 읽는 중")
        notes = listen(path)
    if len(notes) < MIN_NOTES:
        raise ValueError("음표가 너무 적어 선율을 나눌 수 없어요. '비슷한 소리끼리'로 나눠 보세요.")
    audio, sr = load_audio(path)
    audio = to_stereo(audio)
    N, at = _once(np.array([n[:3] for n in notes], float))
    report(.1, "음마다 소리의 모양을 재는 중")
    Z = affinity(N, features(audio, sr, N))
    report(.3, "같은 악기가 친 음끼리 묶는 중")
    role = group(Z, top=max(top, 1))
    if role.max() < 1:
        raise ValueError("이 트랙에서는 서로 다른 선율을 찾지 못했어요.")
    parts = separate(audio, sr, N, role, device, tick=lambda f: report(.35 + .55 * f, "선율에 맞춰 소리를 나누는 중"))
    report(.95, "저장하는 중")
    stem = Path(path).stem
    return {f"{stem}-{j + 1}": save_audio(x, sr, Path(out_dir) / f"{stem}-{j + 1}.wav", "float") for j, x in enumerate(parts)}, role[at].tolist()
