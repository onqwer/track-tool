"""트랙마다 거는 기본 효과(EQ → 컴프레서 → 딜레이 → 리버브)와 볼륨·좌우 자동화.

듣는 소리와 내보낸 소리가 같도록 PC에서 한 번만 계산한다. 원본 트랙 파일은 바꾸지 않고 설정만 저장한다.
모두 끄면 받은 배열을 그대로 돌려주므로 원본과 비트까지 같다.
 - EQ: Robert Bristow-Johnson의 Audio EQ Cookbook에 공개된 바이쿼드 공식
 - 컴프레서: 두 채널 중 큰 쪽의 최고점을 1ms마다 보고 기준값 위를 비율대로 누름(앞먹임)
 - 딜레이: 되먹임 메아리. 리버브: 잦아드는 잡음과의 컨볼루션(원음은 그대로 두고 울림을 더함)"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

# 이름: (가장 작은 값, 가장 큰 값, 처음 값)
RANGE = {
    "cut": (0, 400, 0),            # 이 주파수(Hz) 아래를 깎음. 0이면 끔
    "low": (-15, 15, 0), "mid": (-15, 15, 0), "midf": (200, 6000, 1000), "high": (-15, 15, 0),   # dB, Hz
    "thr": (-60, 0, 0), "ratio": (1, 20, 4), "attack": (1, 100, 10), "release": (20, 1000, 120), "make": (0, 24, 0),  # dB, :1, ms, ms, dB
    "echo": (0, 1, 0), "time": (0.03, 2, 0.35), "back": (0, 0.9, 0.35),      # 크기, 초, 되먹임
    "verb": (0, 1, 0), "tail": (0.2, 6, 1.6),                                # 크기, 60dB 줄어드는 시간(초)
}
LOW, HIGH, SHELF = 120.0, 8000.0, 0.7071   # 저음·고음 선반의 중심
PRE = 0.012       # 리버브가 시작하기까지(초)
Q = 1.0           # 가운데 EQ의 폭


def warm() -> None:
    """처음 효과를 켤 때 기다리지 않게 앱을 켤 때 미리 불러 둔다(1~2초)."""
    import scipy.ndimage  # noqa: F401
    import scipy.signal  # noqa: F401


def clean(fx) -> dict:
    """저장하거나 화면에서 온 값을 쓸 수 있는 값으로. 처음 값과 같은 것은 빼서, 끈 것은 빈 dict다."""
    out = {}
    for k, (lo, hi, plain) in RANGE.items():
        try:
            v = float((fx or {}).get(k, plain))
        except (TypeError, ValueError, AttributeError):
            continue
        v = round(min(max(v, lo), hi), 3) if np.isfinite(v) else plain
        if v != plain:
            out[k] = v
    return out


def active(fx: dict) -> bool:
    """소리가 달라지는 설정인가. 켜지 않은 효과의 세부 값만 있으면 아니다."""
    return any(fx.get(k) for k in ("cut", "low", "mid", "high", "thr", "make", "echo", "verb"))


def biquad(kind: str, f: float, gain: float, q: float, sr: int) -> list[float]:
    """[b0, b1, b2, 1, a1, a2]"""
    w = 2 * np.pi * min(f, sr * 0.45) / sr
    A, c, al = 10 ** (gain / 40), np.cos(w), np.sin(w) / (2 * q)
    r = 2 * np.sqrt(A) * al
    if kind == "peak":
        b, a = [1 + al * A, -2 * c, 1 - al * A], [1 + al / A, -2 * c, 1 - al / A]
    elif kind == "low":
        b = [A * (A + 1 - (A - 1) * c + r), 2 * A * (A - 1 - (A + 1) * c), A * (A + 1 - (A - 1) * c - r)]
        a = [A + 1 + (A - 1) * c + r, -2 * (A - 1 + (A + 1) * c), A + 1 + (A - 1) * c - r]
    elif kind == "high":
        b = [A * (A + 1 + (A - 1) * c + r), -2 * A * (A - 1 + (A + 1) * c), A * (A + 1 + (A - 1) * c - r)]
        a = [A + 1 - (A - 1) * c + r, 2 * (A - 1 - (A + 1) * c), A + 1 - (A - 1) * c - r]
    else:  # 아래를 깎음
        b, a = [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al]
    return [x / a[0] for x in b] + [x / a[0] for x in a]


def sections(fx: dict, sr: int) -> np.ndarray:
    s = []
    if fx.get("cut"):
        s.append(biquad("cut", fx["cut"], 0, SHELF, sr))
    if fx.get("low"):
        s.append(biquad("low", LOW, fx["low"], SHELF, sr))
    if fx.get("mid"):
        s.append(biquad("peak", fx.get("midf", RANGE["midf"][2]), fx["mid"], Q, sr))
    if fx.get("high"):
        s.append(biquad("high", HIGH, fx["high"], SHELF, sr))
    return np.array(s).reshape(-1, 6)


def press(x: np.ndarray, sr: int, thr: float, ratio: float, attack: float, release: float) -> np.ndarray:
    """1ms마다의 줄임(dB, 0 이하)을 샘플마다의 곱으로."""
    from scipy.ndimage import maximum_filter1d
    step = max(sr // 1000, 1)
    n = -(-x.shape[1] // step)
    top = np.abs(x).max(0)
    top = np.pad(top, (0, n * step - len(top))).reshape(n, step).max(1)
    level = 20 * np.log10(maximum_filter1d(top, 11) + 1e-9)  # 낮은 소리의 물결 사이에서 풀리지 않게 앞뒤 5ms의 최고점
    want = -np.maximum(level - thr, 0) * (1 - 1 / ratio)
    down, up = 1 - np.exp(-1 / attack), 1 - np.exp(-1 / release)
    g, now = want.tolist(), 0.0
    for i, w in enumerate(g):
        now += (w - now) * (down if w < now else up)
        g[i] = now
    fine = np.interp(np.arange(x.shape[1], dtype=np.float32), np.arange(n) * step + step / 2, g)
    return (10 ** (fine / 20)).astype(np.float32)


def room(sr: int, tail: float) -> np.ndarray:
    """잦아드는 잡음 두 줄(왼쪽·오른쪽). 에너지 합은 1."""
    from scipy.signal import butter, sosfilt
    n = int(min(tail * 1.2, 7) * sr)
    y = np.random.default_rng(7).normal(size=(2, n)).astype(np.float32)
    y = sosfilt(np.concatenate([butter(1, 7000, "low", fs=sr, output="sos"), butter(2, 180, "high", fs=sr, output="sos")]), y, axis=1)  # 실제 방처럼 아주 높고 낮은 울림은 적게
    y *= 10 ** (-3 * np.arange(n) / sr / tail)
    return (np.pad(y, ((0, 0), (int(PRE * sr), 0))) / np.sqrt((y ** 2).sum(1, keepdims=True))).astype(np.float32)


def _both(f, *channels) -> np.ndarray:
    """왼쪽과 오른쪽을 동시에."""
    with ThreadPoolExecutor(2) as ex:
        return np.stack(list(ex.map(f, *channels)))


def apply(x: np.ndarray, sr: int, fx: dict | None) -> np.ndarray:
    """(2, 샘플) 소리에 효과를 건다. 길이는 그대로다(곡이 끝난 뒤의 울림은 잘린다)."""
    fx = clean(fx)
    if not active(fx):
        return x
    get = lambda k: fx.get(k, RANGE[k][2])  # noqa: E731
    from scipy.signal import oaconvolve, sosfilt
    sos, n = sections(fx, sr), x.shape[1]
    y = x
    if len(sos):  # 0.5초가 지나면 가장 낮은 필터(10Hz)의 울림도 -190dB 아래라, 그만큼의 컨볼루션이 같은 결과를 3배 빨리 낸다
        ring = sosfilt(sos, np.eye(1, int(0.5 * sr))[0])
        y = _both(lambda c: oaconvolve(c, ring)[:n].astype(np.float32), x)
    if fx.get("thr"):
        y = y * press(y, sr, fx["thr"], get("ratio"), get("attack"), get("release"))
    if fx.get("make"):
        y = y * np.float32(10 ** (fx["make"] / 20))
    if fx.get("echo"):
        d, wet = max(int(round(get("time") * sr)), 1), y.copy() if y is x else y
        out, g, k = wet.copy(), fx["echo"], 1
        while k * d < n and g > 1e-4:
            out[:, k * d:] += np.float32(g) * wet[:, :n - k * d]
            g, k = g * get("back"), k + 1
        y = out
    if fx.get("verb"):
        h = room(sr, get("tail"))
        y = y + np.float32(fx["verb"]) * _both(lambda c, i: oaconvolve(c, i)[:n].astype(np.float32), y, h)
    return y


def tidy_points(points, lo: float, hi: float, end: float = 1e9) -> list[list[float]]:
    """[[초, 값]] — 시간 순서로, 같은 때는 나중 것만."""
    got = {}
    for t, v in points or []:
        if np.isfinite(t) and np.isfinite(v):
            got[round(min(max(float(t), 0), end), 3)] = round(min(max(float(v), lo), hi), 3)
    return [[t, got[t]] for t in sorted(got)][:2000]


LIMITS = {"gain": (-60, 12), "pan": (-1, 1)}


def ride(x: np.ndarray, sr: int, auto: dict | None) -> np.ndarray:
    """자동화: 점 사이를 직선(볼륨은 dB, 좌우는 -1~1)으로 이어 곱한다. 첫 점 앞과 끝 점 뒤는 그 값 그대로."""
    auto = {k: v for k, v in (auto or {}).items() if v}
    if not auto:
        return x
    y, size = x.copy(), 1 << 20
    for a in range(0, x.shape[1], size):
        part = y[:, a:a + size]
        t = (a + np.arange(part.shape[1])) / sr
        if auto.get("gain"):
            p = np.array(auto["gain"])
            part *= (10 ** (np.interp(t, p[:, 0], p[:, 1]) / 20)).astype(np.float32)
        if auto.get("pan"):
            p = np.array(auto["pan"])
            v = np.interp(t, p[:, 0], p[:, 1])
            part[0] *= np.minimum(1, 1 - v).astype(np.float32)
            part[1] *= np.minimum(1, 1 + v).astype(np.float32)
    return y


def move_points(points: list, runs, sr: int) -> list:
    """구간 편집을 따라 자동화 점을 옮긴다. 조각마다 양끝의 값을 점으로 남겨 곡선이 그대로 따라오게 한다."""
    if not points:
        return []
    p, out, at = np.array(points, float), [], 0
    for s, m in runs:
        if s is not None:
            a, b = s / sr, (s + m) / sr
            inside = [(a, float(np.interp(a, p[:, 0], p[:, 1])))] + [(t, v) for t, v in p.tolist() if a < t < b - 0.001] + [(b - 0.001, float(np.interp(b - 0.001, p[:, 0], p[:, 1])))]
            out += [[at / sr + t - a, v] for t, v in inside]
        at += m
    keep = [q for i, q in enumerate(out) if i in (0, len(out) - 1) or not (abs(out[i - 1][1] - q[1]) < 1e-6 and abs(out[i + 1][1] - q[1]) < 1e-6)]
    return [[round(t, 3), round(v, 3)] for t, v in keep]
