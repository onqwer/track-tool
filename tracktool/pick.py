"""한 트랙에 겹친 소리 가운데 사용자가 예시로 고른 소리만 뽑는다. (시험 기능)

겹친 신디를 알아서 가려 주는 공개 모델은 아직 쓸 만하지 않다(MuS3D 공개 점수: 신스 리드·패드 중앙값 0dB 안팎).
그래서 그 소리가 혼자(또는 거의 혼자) 나오는 몇 초를 사용자가 알려 주고, 그 음색을 곡 전체에서 찾는다.
음 높이가 달라져도 알아보도록 음색을 로그 주파수축에 두고 위아래로 옮겨 가며 맞춘다."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_io import load_audio, save_audio, to_stereo

NFFT, HOP = 4096, 1024
PER_OCT, OCTAVES, FMIN = 36, 8, 65.0
SHAPES, SHAPES_WITH = 6, 12   # 예시마다 배우는 음색 수 (뽑을 소리만 골랐을 때, 다른 소리도 골랐을 때)
REACH = 12          # 예시보다 위아래로 몇 반음까지 찾을지
FREE, FREE_WITH = 40, 8   # 예시에 없는 소리를 맡는 자리 수 (다른 소리 예시가 없을 때, 있을 때)
STEPS = 150
MIN_EXAMPLE = 1.0   # 초
PART_KO = {"pick": "뽑은 소리", "rest": "남은 소리"}
Spans = list[tuple[float, float]]


def parse_spans(text: str | None, seconds: float) -> Spans:
    """'0:05-0:12, 30-34.5' → [(5, 12), (30, 34.5)]. 곡 길이를 넘는 부분은 자른다."""
    def sec(s):
        m = re.fullmatch(r"\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*", s)
        if not m:
            raise ValueError(f"구간을 읽을 수 없어요: '{s.strip()}'. 0:05-0:12 처럼 적어 주세요.")
        return int(m[1] or 0) * 60 + float(m[2])
    out = []
    for part in re.split(r"[,\n]", text or ""):
        if not part.strip():
            continue
        ends = re.split(r"[-~]", part)
        if len(ends) != 2:
            raise ValueError(f"구간을 읽을 수 없어요: '{part.strip()}'. 0:05-0:12 처럼 적어 주세요.")
        a, b = sorted(map(sec, ends))
        a, b = min(a, seconds), min(b, seconds)
        if b > a:
            out.append((a, b))
    return out


class _Picker:
    def __init__(self, sr: int, device: str, stereo: bool = True):
        import torch
        self.torch, self.dev, self.stereo = torch, device, stereo
        self.win = torch.hann_window(NFFT, device=device)
        self.bins = PER_OCT * OCTAVES
        f, W = np.arange(NFFT // 2 + 1) * sr / NFFT, []
        for x in FMIN * 2 ** (np.arange(self.bins) / PER_OCT):
            W.append(np.clip(1 - np.abs(f - x) / max(x * (2 ** (1 / PER_OCT) - 1), sr / NFFT), 0, 1))
        self.W = torch.as_tensor(np.array(W), device=device).float()
        self.back = self.W.T / (self.W.sum(0)[:, None] + 1e-6)

    def spec(self, x):
        return self.torch.stft(self.torch.as_tensor(np.ascontiguousarray(x), device=self.dev).float(), NFFT, HOP, window=self.win,
                               return_complex=True)

    def view(self, Z):
        """좌우를 위아래로 쌓은 로그 주파수 크기: 음색과 좌우 위치를 함께 배운다."""
        P = Z.abs() ** 2
        P = [P[0], P[1]] if self.stereo else [P.mean(0)]
        return self.torch.cat([(self.W @ p).sqrt() for p in P]) + 1e-6

    def fit(self, X, D, free: int, steps: int, learn_all: bool = False, tick=lambda f: None):
        t = self.torch
        g = t.Generator(self.dev).manual_seed(0)
        new = t.rand(X.shape[0], free, device=self.dev, generator=g) + 0.01
        new = new / new.sum(0)
        known = 0 if D is None else D.shape[1]
        D = new if D is None else t.cat([D, new], 1)
        A = t.rand(D.shape[1], X.shape[1], device=self.dev, generator=g) * X.mean()
        learn = (t.arange(D.shape[1], device=self.dev) >= known)[None]
        for n in range(steps):
            A = A * (D.T @ (X / (D @ A + 1e-8))) / (D.sum(0)[:, None] + 1e-8)
            D = t.where(learn, D * ((X / (D @ A + 1e-8)) @ A.T) / (A.sum(1) + 1e-8), D)
            s = D.sum(0) + 1e-8
            D, A = D / s, A * s[:, None]
            if n % 10 == 0:
                tick(n / steps)
        return D, A

    def learn(self, x, spans: Spans, sr: int, shapes: int):
        """예시 구간의 음색을 배우고, 다른 높이에서도 알아보게 반음씩 옮긴 것까지 만든다."""
        t = self.torch
        X = t.cat([self.view(self.spec(x[:, int(a * sr):int(b * sr)])) for a, b in spans], 1)
        X = X[:, X.sum(0) > X.sum(0).max() * 0.05]
        D = self.fit(X, None, shapes, 120)[0].reshape(-1, self.bins, shapes)
        out = []
        for s in range(-REACH, REACH + 1):
            k = s * PER_OCT // 12
            d = t.roll(D, k, 1)
            if k > 0:
                d[:, :k] = 1e-8
            elif k < 0:
                d[:, k:] = 1e-8
            out.append(d.reshape(-1, shapes))
        return t.cat(out, 1)


def pick(audio: np.ndarray, sr: int, want: Spans, others: Spans = (), device: str = "cpu",
         tick: Callable[[float], None] = lambda f: None, stereo: bool = True) -> np.ndarray:
    """audio(2×샘플)에서 want 구간의 소리와 닮은 소리를 돌려준다."""
    import torch
    with torch.inference_mode():
        p = _Picker(sr, device, stereo)
        Z = p.spec(audio)
        k = SHAPES_WITH if others else SHAPES
        D = p.learn(audio, want, sr, k)
        n = D.shape[1]
        if others:
            D = torch.cat([D, p.learn(audio, others, sr, k)], 1)
        D, A = p.fit(p.view(Z), D, FREE_WITH if others else FREE, STEPS, tick=tick)
        mine, rest = (D[:, :n] @ A[:n]) ** 2, (D[:, n:] @ A[n:]) ** 2
        M = (mine / (mine + rest + 1e-12)).reshape(-1, p.bins, Z.shape[2])
        M = torch.stack([p.back @ m for m in M]) if stereo else (p.back @ M[0])[None]
        return torch.istft(Z * M, NFFT, HOP, window=p.win, length=audio.shape[1]).cpu().numpy()


def pick_sound(path: str | os.PathLike, out_dir: str | os.PathLike, want: str, others: str = "", device: str = "cpu",
               progress: Callable[[float, str], None] | None = None) -> dict[str, Path]:
    """트랙에서 예시와 닮은 소리를 '이름-pick'으로, 나머지를 '이름-rest'로 저장한다. 둘을 더하면 원래 트랙이다."""
    import torch
    report = progress or (lambda f, m: None)
    audio, sr = load_audio(path)
    audio = to_stereo(audio)
    seconds = audio.shape[1] / sr
    a, b = parse_spans(want, seconds), parse_spans(others, seconds)
    for spans, name in ((a, "뽑을 소리"), (b, "다른 소리")):
        if (spans or name == "뽑을 소리") and sum(y - x for x, y in spans) < MIN_EXAMPLE:
            raise ValueError(f"{name}의 예시를 {MIN_EXAMPLE:.0f}초 넘게 골라 주세요. 3~10초가 좋아요.")
        if spans and max(np.abs(audio[:, int(x * sr):int(y * sr)]).max() for x, y in spans) < 1e-3:
            raise ValueError(f"{name}의 예시 구간에서 이 트랙은 소리가 거의 없어요. 다른 곳을 골라 주세요.")
    report(0.1, "예시의 음색을 배우는 중")
    say = lambda f: report(0.2 + 0.7 * f, "곡 전체에서 같은 소리를 찾는 중")  # noqa: E731
    try:
        got = pick(audio, sr, a, b, device, say)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        got = pick(audio, sr, a, b, "cpu", say)
    report(0.95, "저장하는 중")
    stem = Path(path).stem
    return {f"{stem}-{k}": save_audio(x, sr, Path(out_dir) / f"{stem}-{k}.wav", "float")
            for k, x in (("pick", got), ("rest", audio - got))}
