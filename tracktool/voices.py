"""곡의 흐름으로 한 트랙을 성부(저음·멜로디·분산화음·화음)로 나눈다. (시험 기능)

말을 글로 옮긴 뒤 맥락으로 화자를 정하듯, 먼저 트랙의 음표를 모두 뽑고 곡 전체를 보며 성부를 정한 다음
그 악보에 맞춰 소리를 나눈다.
 1. 음표를 뽑고, 배음으로 설명되는 가짜 음표를 버린다.
 2. 가장 낮은 줄 = 저음, 처음부터 끝까지 가장 자연스럽게 이어지는 높은 한 줄 = 멜로디, 짧게 흩어진 음 = 분산화음, 나머지 = 화음.
 3. 성부마다 음색·좌우 위치·음 길이·음높이를 배워 음표를 다시 배정한다(이웃한 음의 성부도 본다).
 4. 음표가 있는 때와 높이에서만 소리를 내는 조각(음색×시간)으로 트랙을 설명해 성부별로 나눈다.
가중치는 악보를 아는 합성곡 4개로 정한 근사값이다."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_io import load_audio, save_audio, to_stereo
from .layers import HOP, NFFT

ROLES = ("low", "melody", "arp", "chords")
ROLE_KO = {"low": "저음", "melody": "멜로디", "arp": "분산화음", "chords": "화음"}
MIN_NOTES = 6
RELEASE = 0.25   # 음표가 끝난 뒤의 여운(초)
OVERTONE_END, OVERTONE_LOUD = 0.1, 1.0  # 배음으로 볼 끝나는 때의 차이(초)와 크기 비
SPARE = 8        # 음표로 설명되지 않는 소리를 맡는 조각 수


def _hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def _comb(pitch: int, size: int, sr: int) -> np.ndarray:
    w = np.zeros(size, np.float32)
    for k in range(1, 40):
        c = _hz(pitch) * k * NFFT / sr
        if c > size - 4:
            break
        for b in range(max(int(c) - 2, 0), int(c) + 4):
            w[b] = max(w[b], max(0.0, 1 - abs(b - c) / 3) / k)
    return w


def _fit(X, notes, voices: int, sr: int, steps: int, tick=lambda f: None):
    """음표(시작, 끝, 음, 성부)에 맞춘 조각들로 |X|를 설명한다 → (성부별 스펙트럼 + 나머지, 음표별 크기)."""
    import torch
    dev, fr = X.device, sr / HOP
    V = X.abs() + 1e-6
    C, F, T = V.shape
    keys = sorted({(v, p) for *_, p, v in notes})
    at = {k: i for i, k in enumerate(keys)}
    K = len(keys) + SPARE
    W, A = np.zeros((F, K), np.float32), np.zeros((K, T), np.float32)
    for (_, p), i in at.items():
        W[:, i] = _comb(p, F, sr)
    for a, b, p, v in notes:
        A[at[v, p], max(int(a * fr) - 1, 0):int((b + RELEASE) * fr) + 2] = 1
    W[:, len(keys):] = np.random.default_rng(0).random((F, SPARE)) * 0.05 + 0.01
    A[len(keys):] = 0.1
    W, A = torch.as_tensor(W, device=dev), torch.as_tensor(A, device=dev) * V.mean()
    W = W / (W.sum(0) + 1e-9)
    owner = torch.as_tensor([v for v, _ in keys] + [voices] * SPARE, device=dev)
    G = torch.nn.functional.one_hot(owner, voices + 1).float()  # 좌우 위치는 성부마다 하나
    Q = torch.full((C, voices + 1), 0.5, device=dev)
    ratio = lambda q: [V[c] / ((W * q[c]) @ A + 1e-9) for c in range(C)]  # noqa: E731
    for n in range(steps):
        q = Q @ G.T
        R = ratio(q)
        A = A * sum((W * q[c]).T @ R[c] for c in range(C)) / (q.sum(0) * W.sum(0) + 1e-9)[:, None]
        R = ratio(q)
        W = W * sum((R[c] @ A.T) * q[c] for c in range(C)) / (q.sum(0) * A.sum(1) + 1e-9)
        s = W.sum(0) + 1e-9
        W, A = W / s, A * s[:, None]
        R = ratio(q)
        num = torch.stack([((W.T @ R[c]) * A).sum(1) for c in range(C)])
        Q = Q * (num @ G) / ((W.sum(0) * A.sum(1)) @ G + 1e-9)
        s = Q.sum(0) + 1e-9
        Q, A = Q / s, A * (G @ s)[:, None]
        if n % 10 == 0:
            tick(n / steps)
    q = Q @ G.T
    total = torch.stack([(W * q[c]) @ A for c in range(C)]) + 1e-9
    out = [X * torch.stack([(W[:, owner == v] * q[c, owner == v]) @ A[owner == v] for c in range(C)]) / total for v in range(voices + 1)]
    loud = [float(A[at[v, p], int(a * fr):max(int(b * fr), int(a * fr) + 1) + 1].mean()) if int(a * fr) < T else 0.0
            for a, b, p, v in notes]
    return out, np.array(loud)


def drop_overtones(notes: list[tuple], loud: np.ndarray) -> np.ndarray:
    """남길 음표. 아래 음의 2~4배음 자리에서 함께 시작하고 함께 끝나는 더 작은 음은 새 음이 아니라 그 음의 배음이다."""
    s, e, p = (np.array([n[i] for n in notes], float) for i in range(3))
    return np.array([not (np.isin(p[i] - p, (12, 19, 24)) & (np.abs(s - s[i]) < .05) & (np.abs(e - e[i]) < OVERTONE_END)
                          & (loud > loud[i] * OVERTONE_LOUD)).any() for i in range(len(notes))])


def assign_roles(notes: list[tuple], loud: np.ndarray, beat: float) -> np.ndarray:
    """곡 전체를 보고 음표마다 성부 번호(ROLES 순서). notes: [(시작, 끝, 음)] 시작 순."""
    s, e, p = (np.array([n[i] for n in notes], float) for i in range(3))
    n = len(notes)
    over = [np.where((s < e[i] - .03) & (e > s[i] + .03))[0] for i in range(n)]
    together = np.array([(np.abs(s - x) < .04).sum() for x in s])
    length = (e - s) / beat
    role = np.full(n, 3)
    lowest = np.array([p[i] <= p[over[i]].min() if len(over[i]) else True for i in range(n)])
    if lowest.any():
        role[lowest & (p <= min(np.percentile(p[lowest], 50) + 7, 52))] = 0
    # 멜로디: 크고 높고 덜 뛰는 한 줄을 곡 전체에서 고른다 (동적 계획법)
    c = [i for i in np.argsort(s, kind="stable") if role[i] != 0 and length[i] > .3]
    if c:
        z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
        top = np.array([p[i] >= p[over[i]].max() if len(over[i]) else True for i in c])
        gain = .6 * z(np.log(loud[c] + 1e-9)) + .6 * z(p[c]) + 1.2 * top - 1
        best, back = gain.copy(), [-1] * len(c)
        for a, j in enumerate(c):
            for b in range(max(0, a - 40), a):
                i = c[b]
                if s[j] < e[i] - .12 * min(1, e[i] - s[i]) - .05:
                    continue
                t = best[b] + gain[a] - .06 * max(0, abs(p[j] - p[i]) - 4)
                if t > best[a]:
                    best[a], back[a] = t, b
        a = int(best.argmax())
        while a >= 0:
            role[c[a]] = 1
            a = back[a]
    role[(role == 3) & (length < .6) & (together <= 3)] = 2
    return role


def recheck(notes: list[tuple], role: np.ndarray, look: np.ndarray, beat: float) -> np.ndarray:
    """성부마다 소리의 특징을 배워 다시 배정한다. look: 음표별 [좌우, 음색 4개]."""
    s, e, p = (np.array([n[i] for n in notes], float) for i in range(3))
    together = np.array([(np.abs(s - x) < .04).sum() for x in s])
    F = np.column_stack([look[:, 0] * 8, p / 9, np.log2((e - s) / beat + .05) * .9, np.minimum(together, 5) * .4, look[:, 1:]])
    for _ in range(4):
        cost = np.full((len(notes), 4), 1e9)
        for k in range(4):
            m = role == k
            if m.sum() < MIN_NOTES:
                continue
            mid, wide = np.median(F[m], 0), F[m].std(0) + .35
            cost[:, k] = (((F - mid) / wide) ** 2).mean(1) + 2 * np.log(wide).mean()
        if (cost >= 1e9).all():
            return role
        near = np.zeros((len(notes), 4))
        for i in range(len(notes)):
            w = np.exp(-((s - s[i]) / (2 * beat)) ** 2 - ((p - p[i]) / 5) ** 2)
            w[i] = 0
            near[i] = [w[role == k].sum() for k in range(4)]
        role = (cost - near / (near.sum(1, keepdims=True) + 1e-9)).argmin(1)
    return role


def _look(X, notes, sr: int) -> np.ndarray:
    P, fr, out = (X.abs() ** 2).cpu().numpy(), sr / HOP, []
    for a, b, q in notes:
        t0 = min(int(a * fr), P.shape[2] - 1)
        t1 = min(max(int(b * fr), t0 + 2), t0 + 14, P.shape[2])
        bins = [min(round(_hz(q) * k * NFFT / sr), P.shape[1] - 1) for k in range(1, 9)]
        x = P[:, bins][:, :, t0:t1].mean(2) + 1e-9
        w, l = np.sqrt(x.sum(0)), np.log(x.sum(0))  # noqa: E741
        out.append([(x[-1] / x.sum(0) * w).sum() / w.sum(), (l[1] - l[0]) * .15, (l[2] - l[0]) * .15, (l[4] - l[0]) * .12,
                    (l[2] - l[1]) * .12])
    return np.array(out)


def split_voices(path: str | os.PathLike, out_dir: str | os.PathLike, beat: float = 0.5, device: str = "cpu",
                 progress: Callable[[float, str], None] | None = None) -> dict[str, Path]:
    """트랙 하나를 성부로 나눠 '이름-melody'처럼 저장한다. 곡에 없는 성부는 빠지고, 모두 더하면 원래 트랙이다."""
    import torch

    from .notes import _model
    model = _model()
    from basic_pitch.inference import predict
    report = progress or (lambda f, m: None)
    audio, sr = load_audio(path)
    audio = to_stereo(audio)
    if audio.shape[1] < NFFT * 8 or np.abs(audio).max() < 1e-3:
        raise ValueError("너무 짧거나 소리가 거의 없는 트랙이라 나눌 수 없어요.")
    report(0.05, "음표를 읽는 중")
    ev = predict(str(path), model, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=80)[2]
    end = audio.shape[1] / sr
    notes = sorted((float(a), min(float(b), end), int(p)) for a, b, p, *_ in ev if a < end - 0.05)
    if len(notes) < MIN_NOTES * 2:
        raise ValueError("음표가 너무 적어 성부를 정할 수 없어요. '비슷한 소리끼리'로 나눠 보세요.")
    win = torch.hann_window(NFFT, device=device)
    with torch.inference_mode():
        X = torch.stft(torch.as_tensor(audio, device=device), NFFT, HOP, window=win, return_complex=True)
        report(0.3, "배음을 가려내는 중")
        loud = _fit(X, [(*n, 0) for n in notes], 1, sr, 60)[1]
        real = loud > np.percentile(loud, 95) * 0.07
        notes, loud = [n for n, r in zip(notes, real) if r], loud[real]
        real = drop_overtones(notes, loud)
        notes, loud = [n for n, r in zip(notes, real) if r], loud[real]
        report(0.45, "곡 전체에서 멜로디와 반주의 흐름을 찾는 중")
        role = recheck(notes, assign_roles(notes, loud, beat), _look(X, notes, sr), beat)
        for k in range(3):
            if (role == k).sum() < MIN_NOTES:
                role[role == k] = 3
        Y = _fit(X, [(*n, int(r)) for n, r in zip(notes, role)], 4, sr, 150,
                 lambda f: report(0.5 + 0.4 * f, "성부에 맞춰 소리를 나누는 중"))[0]
        back = lambda y: torch.istft(y, NFFT, HOP, window=win, length=audio.shape[1]).cpu().numpy()  # noqa: E731
        parts = {ROLES[k]: back(Y[k]) for k in range(3) if (role == k).any()}
    parts["chords"] = audio - sum(parts.values())  # 음표로 설명되지 않은 소리까지 화음 쪽에 둔다
    if len(parts) < 2:
        raise ValueError("이 트랙에서는 나눌 성부를 찾지 못했어요.")
    report(0.95, "저장하는 중")
    stem = Path(path).stem
    return {f"{stem}-{k}": save_audio(parts[k], sr, Path(out_dir) / f"{stem}-{k}.wav", "float") for k in ROLES if k in parts}
