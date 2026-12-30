"""박 찾기와 고치기.

librosa의 박은 실제 치는 순간보다 약 28ms 늦고 23ms 칸에 묶인다(빠르기를 아는 합성곡 12개로 잼). 소리가 커지는 순간을
3ms 칸으로 다시 보고, 앞뒤 박과 고르게 이어지도록 다듬어 제자리에 놓는다.
고치기는 처음 찾은 박에 규칙(첫 박, 두 배·절반, 박자, 한 박 끌기)을 차례로 적용한 결과를 저장한다."""
from __future__ import annotations

import numpy as np

SR = 22050
HOP, WIN = 64, 512
LATE = 0.028     # librosa 박의 늦은 정도(초). 여기부터 찾기 시작한다
REACH = 0.045    # 그 앞뒤로 살펴볼 시간(초)
AROUND = 4       # 앞뒤로 함께 보는 박 수
METERS = (2, 3, 4, 5, 6, 7)


def _attack(y: np.ndarray) -> np.ndarray:
    """칸마다 소리가 새로 커진 양. i번째 값은 i * HOP / SR초."""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=WIN, hop_length=HOP, window="hann"))
    L = np.log1p(S / (np.percentile(S, 99) + 1e-9) * 30)
    lag = WIN // HOP // 2
    up = np.maximum(L[:, lag:] - L[:, :-lag], 0).mean(0)
    return np.pad(up, (lag // 2, lag - lag // 2))  # 견준 두 칸의 한가운데 시각


def settle(beats, y: np.ndarray) -> np.ndarray:
    b = np.asarray(beats, float)
    if len(b) < 4:
        return b
    up, n = _attack(y), int(REACH * SR / HOP)
    b = b - LATE
    at, w = b.copy(), np.zeros(len(b))
    tilt = 1 - 0.3 * np.abs(np.arange(-n, n + 1)) / n  # 비슷하면 가까운 쪽
    for i, t in enumerate(b):
        c = int(round(t * SR / HOP))
        if c - n < 0 or c + n + 1 > len(up):
            continue
        part = up[c - n:c + n + 1] * tilt
        j = int(part.argmax())
        at[i], w[i] = (c - n + j) * HOP / SR, part[j]
    w = w / (np.percentile(w, 90) + 1e-9)
    out = b.copy()
    for i in range(len(b)):
        lo, hi = max(i - AROUND, 0), min(i + AROUND + 1, len(b))
        x, v, k = np.arange(lo, hi) - i, at[lo:hi], np.clip(w[lo:hi], 0, 1) + 1e-3
        for _ in range(3):  # 박에서 벗어난 소리(당김음)에 끌리지 않게 되풀이하며 덜 믿는다
            if (k > 0).sum() < 3:
                break
            p = np.polyfit(x, v, 1, w=np.sqrt(k))
            k = k / (1 + (np.abs(v - np.polyval(p, x)) / 0.008) ** 2)
        out[i] = np.polyval(p, 0)
    return np.maximum(out, 0)


def find(y: np.ndarray) -> list[float]:
    import librosa
    f = librosa.beat.beat_track(y=y, sr=SR, trim=False)[1]
    return settle(librosa.frames_to_time(f, sr=SR), y).tolist()


def tempo(beats) -> float | None:
    """박 전체에 맞춘 빠르기(BPM)."""
    b = np.asarray(beats, float)
    if len(b) < 8:
        return None
    step = float(np.median(np.diff(b)))
    n = np.concatenate([[0], np.cumsum(np.maximum(np.round(np.diff(b) / step), 1))])  # 빠진 박이 있어도 센다
    return round(60 / float(np.polyfit(n, b, 1)[0]), 3)


def change(beats: list[float], bar: int, meter: int, how: str, at: float = 0.0, value: float = 0.0, seconds: float = 1e9) -> tuple[list[float], int, int]:
    """(박, 마디 첫 박 번호, 한 마디의 박 수)에 규칙 하나를 적용한다."""
    b = [float(x) for x in beats]
    if len(b) < 4:
        raise ValueError("박자를 찾지 못한 곡이라 고칠 수 없어요.")
    near = int(np.abs(np.array(b) - at).argmin())
    if how == "first":
        return b, near % meter, meter
    if how == "meter":
        if int(value) not in METERS:
            raise ValueError("한 마디는 2박에서 7박까지예요.")
        first = next((i for i in range(len(b)) if i >= near and (i - bar) % meter == 0), bar)  # 지금 보는 곳의 마디 줄을 지킨다
        return b, first % int(value), int(value)
    if how == "double":
        if np.median(np.diff(b)) < 0.15:
            raise ValueError("더 빠르게 할 수 없어요.")
        out = [x for p, q in zip(b, b[1:]) for x in (p, (p + q) / 2)] + [b[-1]]
        last = b[-1] + (b[-1] - b[-2]) / 2
        return out + ([last] if last < seconds else []), bar * 2 % meter, meter
    if how == "half":
        if len(b) < 8 or np.median(np.diff(b)) > 2:
            raise ValueError("더 느리게 할 수 없어요.")
        keep = near % 2 if at else bar % 2
        return b[keep::2], (bar - keep + (meter if (bar - keep) % 2 else 0)) // 2 % meter, meter
    if how == "pull":
        lo, hi = b[near - 1] + 0.05 if near else 0.0, b[near + 1] - 0.05 if near + 1 < len(b) else seconds
        if not lo <= at <= hi:
            raise ValueError("옆 박을 넘어갈 수 없어요.")
        b[near] = at
        return b, bar, meter
    if how == "shift":
        b = [x + float(np.clip(value, -1, 1)) for x in b]
        cut = sum(x < 0 for x in b)
        return [x for x in b if 0 <= x < seconds], (bar - cut) % meter, meter
    if how == "steady":
        step = float(np.median(np.diff(b)))
        n = np.concatenate([[0], np.cumsum(np.maximum(np.round(np.diff(b) / step), 1))])
        p = np.polyfit(n, b, 1)
        if np.abs(np.polyval(p, n) - b).max() > 0.35 * step:
            raise ValueError("빠르기가 바뀌는 곡이라 한 빠르기로 맞출 수 없어요.")
        i = np.arange(int(np.ceil(-p[1] / p[0] - 1e-6)), int((seconds - p[1]) / p[0]) + 1)
        out = np.polyval(p, i)
        return [float(x) for x in out if 0 <= x < seconds], int((np.round(n[bar % len(n)]) - i[0]) % meter), meter
    raise ValueError("알 수 없는 박자 편집이에요.")
