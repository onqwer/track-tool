"""분리한 트랙으로 하는 리마스터링.

근거가 있는 처리만 기본으로 켠다.
 - 25Hz 아래 들리지 않는 울림 제거, 120Hz 아래 저음을 가운데로 (작은 스피커에서 저음이 서로 지워지는 것 방지)
 - 음량을 목표 LUFS(ITU-R BS.1770)로, 최고점은 -1dBTP 아래로
참고 곡을 주면 그 곡의 평균 음색을 재서 차이만큼만 옮긴다. '보컬 또렷하게'는 보컬이 나올 때만 반주의 같은 음역을
조금 내리는 처리로, 세기는 귀로 정하는 값이라 기본은 0이다."""
from __future__ import annotations

import numpy as np

from .separate import kind

CEILING = -1.0       # dBTP
MAX_EQ = 4.0         # 참고 곡 음색으로 옮길 때 한 음역에서 바꾸는 한도(dB) — 안전값
RELEASE = 0.15       # 리미터가 제 크기로 돌아오는 시간(초)
LOUDNESS = {"스트리밍 (-14)": -14.0, "크게 (-10)": -10.0}
NFFT = 4096
RHYTHM = {"drums", "kick", "snare", "hh", "toms", "percussion", "bass"}  # 보컬에 자리를 내주지 않는 트랙


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """BS.1770 K 가중. 어떤 샘플레이트에서도 맞도록 아날로그 값에서 계수를 만든다."""
    from scipy.signal import lfilter
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10 ** (G / 20)
    Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    y = lfilter([(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0],
                [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0], x)
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / sr)
    a0 = 1 + K / Q + K * K
    return lfilter([1, -2, 1], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0], y)


def lufs(x: np.ndarray, sr: int) -> float:
    """통합 음량(LUFS). 소리가 없으면 -70."""
    n, h = int(0.4 * sr), int(0.1 * sr)
    if x.shape[1] < n:
        x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
    c = np.cumsum(np.pad((_k_weight(x.astype(np.float64), sr) ** 2).sum(0), (1, 0)))
    s = np.arange(0, x.shape[1] - n + 1, h)
    p = (c[s + n] - c[s]) / n
    p = p[p > 10 ** ((-70 + 0.691) / 10)]
    if not len(p):
        return -70.0
    p = p[p > p.mean() / 10]
    return float(-0.691 + 10 * np.log10(p.mean()))


def _over(x: np.ndarray) -> np.ndarray:
    """4배로 촘촘히 본 샘플별 최고점(두 채널 중 큰 쪽)."""
    from scipy.signal import resample_poly
    y = np.abs(resample_poly(x, 4, 1, axis=1)).max(0)
    return y[:x.shape[1] * 4].reshape(-1, 4).max(1)


def true_peak(x: np.ndarray) -> float:
    return float(20 * np.log10(_over(x).max() + 1e-9))


def limit(x: np.ndarray, sr: int, ceiling: float = CEILING) -> tuple[np.ndarray, float]:
    """미리 보고 부드럽게 누르는 리미터 → (소리, 가장 많이 누른 dB)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    top, step = 10 ** (ceiling / 20) * 0.995, max(sr // 1000, 1)  # 1ms 단위
    need = np.minimum(1, top / (_over(x) + 1e-12))
    if need.min() >= 1:
        return x, 0.0
    n = -(-x.shape[1] // step)
    g = np.pad(need, (0, n * step - len(need)), constant_values=1).reshape(n, step).min(1)
    g = minimum_filter1d(g, 11)  # 앞뒤 5ms
    back = 1 - np.exp(-1 / (RELEASE * 1000))
    for i in range(1, n):
        g[i] = min(g[i], g[i - 1] + (1 - g[i - 1]) * back)
    g = uniform_filter1d(minimum_filter1d(g, 5), 5)
    fine = np.interp(np.arange(x.shape[1]), np.arange(n) * step + step / 2, g)
    y = x * fine.astype(np.float32)
    return y * min(1, top / (_over(y).max() + 1e-12)), float(-20 * np.log10(g.min()))


def _spec(x, sr):
    from scipy.signal import stft
    return stft(x, sr, nperseg=NFFT, noverlap=NFFT * 3 // 4)


def _back(Z, sr, n):
    from scipy.signal import istft
    return istft(Z, sr, nperseg=NFFT, noverlap=NFFT * 3 // 4)[1][:, :n].astype(np.float32)


def tone(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """1/3 옥타브마다 잰 평균 음색(dB, 전체 크기는 뺌) → (중심 주파수, 크기)."""
    f, _, Z = _spec(x, sr)
    P = (np.abs(Z) ** 2).mean((0, 2))
    mid = 40 * 2 ** (np.arange(25) / 3)  # 40Hz~10kHz
    v = np.array([10 * np.log10(P[(f >= m / 2 ** (1 / 6)) & (f < m * 2 ** (1 / 6))].mean() + 1e-15)
                  if ((f >= m / 2 ** (1 / 6)) & (f < m * 2 ** (1 / 6))).any() else np.nan for m in mid])
    v = np.where(np.isnan(v), np.interp(mid, mid[~np.isnan(v)], v[~np.isnan(v)]), v)
    return mid, v - v.mean()


def match_gain(x: np.ndarray, sr: int, ref: np.ndarray, ref_sr: int) -> tuple[np.ndarray, np.ndarray]:
    """참고 곡 음색으로 옮기는 음역별 dB (한도 안에서, 이웃과 부드럽게)."""
    mid, mine = tone(x, sr)
    d = np.convolve(np.pad(tone(ref, ref_sr)[1] - mine, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    return mid, np.clip(d - d.mean(), -MAX_EQ, MAX_EQ)


def remaster(tracks: dict[str, np.ndarray], sr: int, target: float = -14.0, ref: tuple[np.ndarray, int] | None = None,
             clear: float = 0.0, tick=lambda f, m: None) -> tuple[np.ndarray, dict]:
    """트랙을 다시 섞어 마스터를 만든다 → (소리, 전후 수치)."""
    if not tracks:
        raise ValueError("들리는 트랙이 없어요. 뮤트를 풀어 주세요.")
    n = max(a.shape[1] for a in tracks.values())
    tracks = {k: np.pad(a, ((0, 0), (0, n - a.shape[1]))) for k, a in tracks.items()}
    if n < sr:
        raise ValueError("1초보다 짧은 소리는 리마스터링할 수 없어요.")
    before = sum(tracks.values())
    if lufs(before, sr) <= -69:
        raise ValueError("소리가 거의 없어서 리마스터링할 수 없어요.")
    info = {"before": {"lufs": lufs(before, sr), "peak": true_peak(before)}}
    voice = [k for k in tracks if "vocal" in kind(k)]
    front = [k for k in tracks if k in voice or kind(k) in RHYTHM]
    tick(0.2, "저음을 정리하는 중")
    f, _, Z = _spec(sum((tracks[k] for k in front), np.zeros_like(before)), sr)
    B = _spec(sum((a for k, a in tracks.items() if k not in front), np.zeros_like(before)), sr)[2]
    if clear > 0 and voice:
        tick(0.35, "보컬 자리를 만드는 중")
        from scipy.ndimage import uniform_filter1d
        area = np.exp(-0.5 * (np.log2(np.maximum(f, 1) / 2200) / 0.7) ** 2)  # 말소리가 또렷해지는 1~4.5kHz
        V = np.abs(_spec(sum(tracks[k] for k in voice), sr)[2]) ** 2
        e = uniform_filter1d((V.mean(0) * area[:, None]).sum(0), 9)
        on = np.clip(10 * np.log10(e / (np.percentile(e, 90) + 1e-15) + 1e-9) / 20 + 1, 0, 1)  # 보컬이 클수록 1
        B = B * 10 ** (-clear * area[:, None] * on[None] / 20)
    Z = Z + B
    keep = np.clip((f - 15) / 10, 0, 1)[None, :, None]
    side = np.clip((f - 90) / 60, 0, 1)[None, :, None]  # 90Hz 아래는 가운데로, 150Hz부터는 그대로
    m = Z.mean(0, keepdims=True)
    Z = (m + (Z - m) * side) * keep
    if ref is not None:
        tick(0.5, "참고 곡의 음색에 맞추는 중")
        mid, gain = match_gain(_back(Z, sr, n), sr, *ref)
        info["eq"] = [(round(float(a)), round(float(g), 1)) for a, g in zip(mid, gain)]
        Z = Z * (10 ** (np.interp(np.log2(np.maximum(f, 1)), np.log2(mid), gain) / 20))[None, :, None]
    y = _back(Z, sr, n)
    tick(0.7, "음량을 맞추는 중")
    press = 0.0
    for _ in range(4):  # 리미터가 누른 만큼 다시 채워 목표에 맞춘다
        gap = target - lufs(y, sr)
        if abs(gap) < 0.1:
            break
        y, p = limit(y * 10 ** (gap / 20), sr)
        press = max(press, p)
    info["after"] = {"lufs": lufs(y, sr), "peak": true_peak(y), "press": press}
    return y, info
