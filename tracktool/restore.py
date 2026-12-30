"""'나머지'에 흩어진 조각을 주인 트랙으로 돌려준다.

분리 모델은 노래 중간에 보컬을 놓치거나 드럼의 일부만 내놓기도 한다. 원곡에서 트랙을 빼기만 하면 그 조각이
모두 '나머지'에 모여, 보컬이 갑자기 끊기고 나머지에서 이어진다. 모델에 다시 들려줘도 못 알아듣는 소리라서 이렇게 찾는다.
 1. 트랙마다 곡 전체에서 음색(주파수 모양)을 배운다.
 2. 나머지를 그 음색들로 설명해 본다.
 3. 앞뒤 몇 초 안에 같은 음역에서 울린 트랙일수록 주인일 가능성을 높게 본다.
 4. 어느 트랙과도 닮지 않은 소리는 나머지에 남긴다.
 5. 트랙이 쉬는 동안에는 그 트랙다운 크기의 소리(끊긴 연주)만 돌려준다. 작은 조각까지 주면 쉬는 곳에 잡음이 깔린다.
 6. 보컬에는 부르는 동안에도 끊긴 소리만 돌려준다. 묻히는 작은 조각은 대개 다른 악기라, 실제 녹음 50곡에서 보컬을 0.7dB 나쁘게 했다.
실제 곡 3개에서 보컬·드럼을 일부러 끊어 넣었을 때 약 70%를 되찾았다. 범위와 반복 횟수는 그 시험으로 정한 값이다."""
from __future__ import annotations

import numpy as np

NFFT, HOP, MELS = 4096, 1024, 160
SHAPES = 32        # 트랙마다 배우는 음색 수
NEAR = 3.0         # 앞뒤로 살피는 범위(초)
ROUNDS = 3
EVENT = 10.0       # 쉬는 트랙에는 평소 큰 소리보다 이만큼(dB) 작은 소리까지만 돌려준다
UNDER = 6.0        # 연주 중인 트랙에는 지금 소리보다 이만큼(dB) 작은 조각을 돌려준다(연주에 묻힌다)
# 기준 둘은 실제 곡 3개에서 되찾는 비율(74→72%)과 쉬는 곳의 잡음(-33→-54dB)을 함께 재서 정했다
CLEAR = {"vocals", "lead-vocal", "back-vocal"}  # 묻히는 작은 조각은 받지 않는 트랙
HOLD = {"bass"}    # 이미 정확해서 돌려받으면 오히려 나빠지는 트랙
BLOCK, EDGE = 60, 5  # 초. 긴 곡도 메모리를 일정하게 쓰도록 나눠 처리한다


def _nmf(V, W, H, steps: int, learn: bool):
    for _ in range(steps):
        R = V / (W @ H + 1e-9)
        H = H * (W.T @ R) / (W.sum(0)[:, None] + 1e-9)
        if learn:
            R = V / (W @ H + 1e-9)
            W = W * (R @ H.T) / (H.sum(1) + 1e-9)
            s = W.sum(0) + 1e-9
            W, H = W / s, H * s[:, None]
    return W, H


class _Restorer:
    def __init__(self, sr: int, device: str):
        import librosa
        import torch
        self.torch, self.sr, self.dev = torch, sr, device
        self.win = torch.hann_window(NFFT, device=device)
        self.mel = torch.as_tensor(librosa.filters.mel(sr=sr, n_fft=NFFT, n_mels=MELS, norm=None), device=device).float()
        self.back = self.mel.T / (self.mel.sum(0)[:, None] + 1e-9)

    def spec(self, x):
        x = self.torch.as_tensor(np.ascontiguousarray(x), device=self.dev).float()
        return self.torch.stft(x, NFFT, HOP, window=self.win, return_complex=True)

    def power(self, Z):
        return self.mel @ (Z.abs() ** 2).mean(0).clamp_min(1e-12)

    def shapes(self, x):
        t, n = self.torch, BLOCK * self.sr
        V = t.cat([self.power(self.spec(x[:, i:i + n])) for i in range(0, x.shape[1], n) if x.shape[1] - i > NFFT], 1).sqrt()
        loud = V.sum(0)
        V = V[:, loud > loud.max() * 0.03]
        g = t.Generator(self.dev).manual_seed(0)
        if V.shape[1] > 2500:
            V = V[:, t.randperm(V.shape[1], device=self.dev, generator=g)[:2500]]
        W = t.rand(MELS, SHAPES, device=self.dev, generator=g) + 0.01
        return _nmf(V, W / W.sum(0), t.rand(SHAPES, V.shape[1], device=self.dev, generator=g) * V.mean(), 80, True)[0]

    def near(self, Z):
        r = int(NEAR * self.sr / HOP)
        return self.torch.nn.functional.max_pool1d(self.power(Z)[None], 2 * r + 1, 1, r)[0]

    def gate(self, got, own, usual: float, hide: bool = True):
        """시간마다 돌려줘도 되는지(0~1). got·own: 돌려줄 소리와 지금 트랙의 스펙트럼. hide: 연주에 묻히는 작은 조각도 줄지."""
        t = self.torch
        roll = lambda x, r, f: f(x[None, None], 2 * r + 1, 1, r)[0, 0]  # noqa: E731
        high, mean = t.nn.functional.max_pool1d, t.nn.functional.avg_pool1d
        g, o = ((z.abs() ** 2).mean(0).sum(0) for z in (got, own))
        event = (roll(g, 3, mean) > usual * 10 ** (-EVENT / 10)).float()
        event = roll(event, 3, high)  # 소리의 시작과 끝이 잘리지 않게 앞뒤 0.07초를 더한다
        if not hide:
            return roll(event, 1, mean)
        hidden = (g < roll(o, 2, mean) * 10 ** (-UNDER / 10)).float()
        return roll(t.maximum(event, hidden), 1, mean)

    def usual(self, x) -> float:
        """그 트랙의 평소 큰 소리(위에서 10%) 크기."""
        t, n = self.torch, BLOCK * self.sr
        p = t.cat([(self.spec(x[:, i:i + n]).abs() ** 2).mean(0).sum(0) for i in range(0, x.shape[1], n) if x.shape[1] - i > NFFT])
        return float(t.quantile(p[:: max(len(p) // 100000, 1)], 0.9))

    def share(self, tracks: dict, rest, shapes: dict, usual: dict, give: list[str]) -> dict[str, np.ndarray]:
        """한 구간에서 트랙마다 돌려받을 소리."""
        t = self.torch
        Z, R = {k: self.spec(v) for k, v in tracks.items()}, self.spec(rest)
        got = {k: t.zeros_like(R) for k in give}
        W = t.cat([shapes[k] for k in Z], 1)
        for _ in range(ROUNDS):
            V = self.power(R)
            H = _nmf(V.sqrt(), W, t.ones(W.shape[1], V.shape[1], device=self.dev) * V.sqrt().mean(), 60, False)[1]
            near = {k: self.near(z) for k, z in Z.items()}
            like = {k: ((shapes[k] @ H[i * SHAPES:(i + 1) * SHAPES]) ** 2 + 1e-14) * (near[k] + 1e-10).sqrt() for i, k in enumerate(Z)}
            total, around = sum(like.values()), sum(near.values())
            sure = around / (around + V)
            left = R
            for k in give:
                d = R * (self.back @ (like[k] / total * sure))[None]
                d = d * self.gate(d, Z[k], usual[k], k not in CLEAR)
                got[k], Z[k], left = got[k] + d, Z[k] + d, left - d
            R = left
        return {k: t.istft(z, NFFT, HOP, window=self.win, length=rest.shape[1]).cpu().numpy() for k, z in got.items()}


def give_back(tracks: dict[str, np.ndarray], rest: np.ndarray, sr: int, rivals: dict[str, np.ndarray] | None = None,
              device: str | None = None) -> np.ndarray:
    """tracks를 제자리에서 채우고 새 '나머지'를 돌려준다(합은 그대로). rivals: 따로 두지 않아 나머지에 남아야 할 악기."""
    import torch
    everyone = {**tracks, **(rivals or {})}
    give = [k for k in tracks if k not in HOLD]
    n = rest.shape[1]
    if not give or n < NFFT * 4 or np.abs(rest).max() < 1e-5:
        return rest
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        with torch.inference_mode():
            r = _Restorer(sr, device)
            shapes = {k: r.shapes(v) for k, v in everyone.items()}
            usual = {k: r.usual(tracks[k]) for k in give}
            got, step, edge = {k: np.zeros_like(rest) for k in give}, BLOCK * sr, EDGE * sr
            for a in range(0, n, step):
                if a and n - a < edge:  # 앞 구간이 이미 끝까지 맡았다
                    break
                lo, hi = max(a - edge, 0), min(a + step + edge, n)
                w = np.ones(hi - lo, np.float32)  # 이웃 구간과 2*edge 동안 서서히 바뀐다
                if lo:
                    w[:2 * edge] = np.linspace(0, 1, 2 * edge, endpoint=False)[:len(w)]
                if n - (a + step) >= edge:
                    w[-2 * edge:] = 1 - np.linspace(0, 1, 2 * edge, endpoint=False)
                part = r.share({k: v[:, lo:hi] for k, v in everyone.items()}, rest[:, lo:hi], shapes, usual, give)
                for k, x in part.items():
                    got[k][:, lo:hi] += x * w
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return give_back(tracks, rest, sr, rivals, "cpu")
    for k in give:
        tracks[k] = tracks[k] + got[k]
        rest = rest - got[k]
    return rest
