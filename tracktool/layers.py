"""한 트랙에 겹쳐 있는 여러 소리(신디 여러 개)를 겹으로 나눈다. (시험 기능)

분리 모델은 악기 종류로만 나눠서 신디가 몇 개든 '신스' 하나가 된다. 그래서 트랙을 음 단위 조각으로 쪼갠 뒤
(비음수 텐서 분해), 좌우 위치·음색 밝기·음이 이어지는 모양이 비슷한 조각끼리 묶는다.
정답을 아는 신디 4겹 합성곡 3개에서 리드·베이스는 뚜렷이 나아졌지만 조용한 플럭과 빠른 아르페지오는 많이 섞였다."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_io import load_audio, save_audio, to_stereo

NFFT, HOP = 4096, 1024
PIECES = 60     # 음 단위 조각 수
STEPS = 250
MAX_LAYERS = 8


def _factor(V, tick):
    """V[채널, 주파수, 시간] ≈ Σ 좌우[채널,k]·음색[주파수,k]·시간[k,시간] (KL 발산을 줄이는 곱셈 갱신)."""
    import torch
    gen = torch.Generator(device=V.device).manual_seed(0)
    c, f, t = V.shape
    rand = lambda *s: torch.rand(*s, device=V.device, generator=gen)  # noqa: E731
    Q, W, H = rand(c, PIECES) + .5, rand(f, PIECES) + .1, rand(PIECES, t) + .1
    # 큰 중간 배열을 만들지 않게 채널마다 행렬곱으로 계산한다
    ratio = lambda: [V[i] / ((W * Q[i]) @ H + 1e-9) for i in range(c)]  # noqa: E731
    for n in range(STEPS):
        R = ratio()
        Q = Q * torch.stack([((r.T @ W) * H.T).sum(0) for r in R]) / (W.sum(0) * H.sum(1) + 1e-9)
        s = Q.sum(0) + 1e-12
        Q, H = Q / s, H * s[:, None]
        R = ratio()
        W = W * sum((r @ H.T) * Q[i] for i, r in enumerate(R)) / (Q.sum(0) * H.sum(1) + 1e-9)
        s = W.sum(0) + 1e-12
        W, H = W / s, H * s[:, None]
        R = ratio()
        H = H * sum((W * Q[i]).T @ r for i, r in enumerate(R)) / ((Q.sum(0) * W.sum(0))[:, None] + 1e-9)
        if n % 10 == 0:
            tick(n / STEPS)
    return Q, W, H


def _features(Q, W, H, sr: int) -> np.ndarray:
    q, w, h = (x.cpu().numpy().astype(np.float64) for x in (Q, W, H))
    hz = np.arange(w.shape[0]) * sr / NFFT
    pan = q[-1] / (q.sum(0) + 1e-9)
    bright = np.log2((w * hz[:, None]).sum(0) / (w.sum(0) + 1e-12) + 50)
    h = h / (h.max(1, keepdims=True) + 1e-9)
    hold = [(h[:, :-n] * h[:, n:]).sum(1) / ((h * h).sum(1) + 1e-9) for n in (2, 5, 10, 20)]
    return np.column_stack([pan * 12, *(x * 2.5 for x in hold), bright * .6, (h > .2).mean(1) * 1.5])


def split_layers(path: str | os.PathLike, count: int, out_dir: str | os.PathLike, device: str = "cpu",
                 progress: Callable[[float, str], None] | None = None) -> dict[str, Path]:
    """트랙 하나를 count겹으로 나눠 '이름-1', '이름-2'…로 저장한다(소리가 큰 순서). 모두 더하면 원래 트랙."""
    import torch
    from scipy.cluster.hierarchy import fcluster, linkage

    if not 2 <= count <= MAX_LAYERS:
        raise ValueError(f"2~{MAX_LAYERS}겹으로 나눌 수 있어요.")
    report = progress or (lambda f, m: None)
    audio, sr = load_audio(path)
    audio = to_stereo(audio)
    n = audio.shape[1]
    if n < NFFT * 8 or np.abs(audio).max() < 1e-4:
        raise ValueError("너무 짧거나 소리가 거의 없는 트랙이라 나눌 수 없어요.")
    win = torch.hann_window(NFFT, device=device)
    with torch.inference_mode():
        X = torch.stft(torch.as_tensor(audio, device=device), NFFT, HOP, window=win, return_complex=True)
        V = X.abs()
        V = V / V.max() + 1e-7
        Q, W, H = _factor(V, lambda f: report(0.05 + 0.8 * f, "겹친 소리를 음 단위로 쪼개는 중"))
        group = fcluster(linkage(_features(Q, W, H, sr), "ward"), count, "maxclust")
        report(0.88, "비슷한 소리끼리 묶는 중")
        total = torch.stack([(W * Q[i]) @ H for i in range(2)]) + 1e-9
        layers = []
        for g in range(1, group.max() + 1):
            k = torch.as_tensor(group == g, device=device)
            part = torch.stack([(W[:, k] * Q[i, k]) @ H[k] for i in range(2)])
            layers.append(torch.istft(X * (part + 1e-9 / group.max()) / total, NFFT, HOP, window=win, length=n).cpu().numpy())
    layers.sort(key=lambda a: -float(np.sum(a ** 2, dtype=np.float64)))
    layers[0] += audio - sum(layers)  # 변환 오차까지 맞춰 합을 원래 트랙과 같게
    stem = Path(path).stem
    return {f"{stem}-{i}": save_audio(a, sr, Path(out_dir) / f"{stem}-{i}.wav", "float") for i, a in enumerate(layers, 1)}
