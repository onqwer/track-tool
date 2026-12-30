"""악기 소리의 특성으로 새어 든 소리의 주인 찾기 (docs/CLOUD_TASKS.md E3, 드럼부터).

모델은 드럼을 `drums` 하나와 `kick`·`snare`·`hh`·`toms`로 따로 내놓는데, 두 쪽이 담은 소리가 곡마다 다르다
(킥 음역의 12~58%만 `drums`에 든 곡이 있다). 큰 쪽을 고르거나 더하면 곡마다 좋고 나쁨이 갈렸으므로,
순간·음역(STFT 칸)마다 '두 쪽의 차이'가 드럼다운 소리인지 소리의 특성으로 판정해서 그 칸만 고친다.

 특성 세 가지 (칸마다, 0~1)
  - 어택: 23ms 안에 커진 양(dB). 드럼은 크고, 활·숨·긴 음은 작다.
  - 줄어드는 모양: 뒤 90ms 동안 줄어드는 빠르기(dB/초). 드럼은 빠르고(40dB/초 넘게), 지속음은 느리다(15 아래).
  - 배음 간격: 1.5kHz 아래 스펙트럼이 같은 간격으로 되풀이되는 정도(빗살). 베이스·기타는 높고 킥·스네어는 낮다.
 본보기(EXEMPLARS): 킥·스네어·하이햇·탐이 차지하는 음역과 여운 길이. 세부 트랙의 소리 가운데 제 음역 밖은
  다른 악기가 샌 것으로 보고 판정에 쓰지 않는다.

판정이 애매하면(점수가 문턱 근처) 아무것도 바꾸지 않는다. 그래서 특성이 뚜렷하지 않은 곡은 지금과 같다.
트랙의 합은 바꾸지 않는다: 이 모듈은 `drums` 원자료만 고치고, 최종 '나머지' = 원곡 - 고른 트랙이라 합은 원곡이다.
split()을 직접 쓸 때도 drums + rest == mix 가 되도록 돌려준다.

값(문턱 0.45/0.30, 40·15dB/초, 음역)은 합성 소리로 정한 것이 아니라 흔히 쓰는 드럼 음역과 여운 길이에서 잡은
출발값이다. 실제 곡(MUSDB18-7 짝수 곡)으로 tests/method_traits.py 를 재서 정한다. 합성 시험은 동작 확인일 뿐이다."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import istft, stft

N_FFT, HOP = 2048, 512
DRUM_PARTS = ("kick", "snare", "hh", "toms")
# 본보기: (가장 낮은 Hz, 가장 높은 Hz, 여운 초) — 이 음역 밖 소리는 그 세부 트랙의 것으로 보지 않는다.
# 여운 초는 아직 판정에 쓰지 않는다(줄어드는 모양은 FAST/SLOW 공통). 실제 곡에서 하이햇·탐을 가를 때 쓸 자리
EXEMPLARS = {
    "kick": (25.0, 250.0, 0.30),
    "snare": (120.0, 12000.0, 0.25),
    "hh": (2500.0, 20000.0, 0.20),
    "toms": (50.0, 1500.0, 0.50),
}
ATTACK_DB = 12.0          # 23ms 안에 이만큼 커지면 어택 1
FAST, SLOW = 40.0, 15.0   # 줄어드는 빠르기(dB/초): FAST 넘으면 드럼다움 1, SLOW 아래면 0
LOOK = 8                  # 줄어드는 모양을 보는 칸 수(8×512 샘플 ≈ 93ms)
HARM_TOP = 1500.0         # 배음 간격을 보는 가장 높은 주파수
ON, WIDTH = 0.45, 0.30    # 점수가 ON 아래면 바꾸지 않고, ON+WIDTH 에서 다 바꾼다
FLOOR_DB = -80.0
GAP_DB = 3.0              # 두 쪽 차이가 이만큼(dB) 넘어야 판정. 2배면 다 판정


def _spec(x: np.ndarray, sr: int) -> np.ndarray:
    """(채널, 주파수, 시각) 복소 STFT."""
    return stft(np.atleast_2d(x), fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="even", padded=True)[2]


def _wave(X: np.ndarray, sr: int, n: int) -> np.ndarray:
    y = istft(X, fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=True)[1]
    out = np.zeros((X.shape[0], n), np.float32)
    m = min(n, y.shape[-1])
    out[:, :m] = y[:, :m]
    return out


def _freqs(sr: int) -> np.ndarray:
    return np.fft.rfftfreq(N_FFT, 1 / sr)


def _bands(f: np.ndarray) -> np.ndarray:
    """주파수 칸 → 1/3 옥타브 띠 번호 (특성은 띠마다 계산해서 칸에 펼친다. 칸 하나는 너무 흔들린다)."""
    return np.round(3 * np.log2(np.maximum(f, 20.0) / 20.0)).astype(int)


def _band_db(P: np.ndarray, band: np.ndarray) -> np.ndarray:
    """P: (주파수, 시각) 세기 → (띠, 시각) dB."""
    B = np.zeros((band.max() + 1, len(band)))
    B[band, np.arange(len(band))] = 1
    E = B @ P
    return 10 * np.log10(E + 10 ** (FLOOR_DB / 10))


def attack(Edb: np.ndarray) -> np.ndarray:
    """(띠, 시각) dB → 어택 0~1. 앞 두 칸의 큰 쪽보다 얼마나 커졌나."""
    before = np.maximum(np.roll(Edb, 1, 1), np.roll(Edb, 2, 1))
    before[:, :2] = Edb[:, :1]
    return np.clip((Edb - before) / ATTACK_DB, 0, 1)


def decay(Edb: np.ndarray, sr: int) -> np.ndarray:
    """(띠, 시각) dB → 줄어드는 모양 0~1. 지금부터 LOOK칸 뒤까지 가장 큰 소리에서 끝 소리로 줄어든 빠르기."""
    n = Edb.shape[1]
    pad = np.concatenate([Edb, np.repeat(Edb[:, -1:], LOOK, 1)], 1)
    ahead = np.stack([pad[:, k:k + n] for k in range(LOOK + 1)])
    top, end = ahead.max(0), ahead[-1]
    rate = (top - end) / (LOOK * HOP / sr)  # dB/초
    return np.clip((rate - SLOW) / (FAST - SLOW), 0, 1)


def harmonicity(P: np.ndarray, sr: int) -> np.ndarray:
    """(주파수, 시각) 세기 → 시각마다 배음 간격(빗살) 0~1. 기본음 40~650Hz의 같은 간격 되풀이를 본다."""
    f = _freqs(sr)
    top = int(np.searchsorted(f, HARM_TOP))
    A = np.sqrt(P[:top])
    A = A - A.mean(0, keepdims=True)
    F = np.fft.rfft(A, n=2 * top, axis=0)
    ac = np.fft.irfft(np.abs(F) ** 2, axis=0)[:top]
    df = f[1]
    lo, hi = max(4, int(40 / df)), min(top - 1, int(650 / df))  # 4칸 아래는 봉우리 하나의 폭이라 빗살로 치지 않는다(낮은 기본음은 그 배수 간격에서 잡힌다)
    if hi <= lo:
        return np.zeros(P.shape[1])
    h = ac[lo:hi].max(0) / np.maximum(ac[0], 1e-20)
    loud = A.std(0) > 1e-9
    return np.where(loud, np.clip(h, 0, 1), 0.0)


def drumness(P: np.ndarray, sr: int) -> np.ndarray:
    """(주파수, 시각) 세기 → 칸마다 '드럼 소리다움' 0~1 = max(어택, 줄어드는 모양) × (1 - 배음 간격, 1.5kHz 아래만)."""
    f = _freqs(sr)
    band = _bands(f)
    Edb = _band_db(P, band)
    perc = np.maximum(attack(Edb), decay(Edb, sr))[band]
    h = harmonicity(P, sr)
    low = (f < HARM_TOP)[:, None]
    return perc * np.where(low, 1 - h[None, :], 1.0)


def _prior(name: str, sr: int) -> np.ndarray:
    lo, hi, _ = EXEMPLARS[name]
    f = _freqs(sr)
    # 경계는 반 옥타브에 걸쳐 부드럽게
    up = np.clip(np.log2(np.maximum(f, 1) / lo) * 2 + 1, 0, 1)
    down = np.clip(np.log2(hi / np.maximum(f, 1)) * 2 + 1, 0, 1)
    return (up * down)[:, None]


def _gate(score: np.ndarray) -> np.ndarray:
    g = np.clip((score - ON) / WIDTH, 0, 1)
    return uniform_filter1d(uniform_filter1d(g, 3, axis=1), 3, axis=0)  # 칸 하나만 튀는 것을 막는다


# 본보기의 음역 모양: (150Hz 아래, 150Hz~5kHz, 5kHz 위) 에너지 비율. 흔히 쓰는 드럼 음역에서 잡은 출발값
PROFILE = {"kick": (0.85, 0.13, 0.02), "snare": (0.15, 0.45, 0.40), "hh": (0.0, 0.05, 0.95), "toms": (0.40, 0.55, 0.05)}


def classify(x: np.ndarray, sr: int) -> dict[str, float]:
    """소리 한 조각(타격 하나, 음 하나)의 주인 점수 0~1. 드럼다움 × 본보기 음역 모양과 닮은 정도, 그리고
    'tonal' = 드럼답지 않은 정도(지속음·배음 간격)."""
    X = _spec(x, sr)
    P = (np.abs(X) ** 2).mean(0)
    total = P.sum() + 1e-20
    perc = float((P * drumness(P, sr)).sum() / total)
    f = _freqs(sr)
    e = P.sum(1)
    shape = np.array([e[f < 150].sum(), e[(f >= 150) & (f < 5000)].sum(), e[f >= 5000].sum()]) / total
    out = {k: perc * (1 - np.abs(shape - np.array(v)).sum() / 2) for k, v in PROFILE.items()}
    out["tonal"] = 1 - perc
    return out


def onsets(P: np.ndarray, sr: int) -> np.ndarray:
    """(주파수, 시각) 세기 → 시각마다 어택 세기(띠마다 어택의 에너지 가중 합)."""
    Edb = _band_db(P, _bands(_freqs(sr)))
    w = 10 ** (Edb / 10)
    return (attack(Edb) * w).sum(0) / (w.sum(0) + 1e-20)


def agreement(drums: np.ndarray, parts: dict[str, np.ndarray], sr: int) -> float:
    """곡 하나에서 `drums`와 세부 드럼(본보기 음역 안)이 '언제 치는지'에 동의하는 정도: 두 어택 곡선의 상관(-1~1).
    세부 드럼이 다른 악기를 많이 담았거나 비어 있으면 낮다. 낮은 곡은 세부를 믿지 않는다(TRUST_AGREE)."""
    D = _spec(drums, sr)
    C = sum(_spec(x, sr) * _prior(k, sr) for k, x in parts.items() if k in EXEMPLARS)
    return _agree((np.abs(D) ** 2).mean(0), (np.abs(C) ** 2).mean(0), sr)


def _agree(pd: np.ndarray, pc: np.ndarray, sr: int) -> float:
    a, b = onsets(pd, sr), onsets(pc, sr)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


TRUST_AGREE = None        # 이 값보다 agreement가 낮은 곡은 고치지 않는다. None이면 보지 않는다(PC에서 정할 값)


def merge_drums(drums: np.ndarray, parts: dict[str, np.ndarray], mix: np.ndarray, sr: int, mode: str = "fill",
                feat: str = "diff", agree: float | None = TRUST_AGREE):
    """`drums`를 세부 드럼 트랙과 칸마다 견줘 고친 것과, 칸마다 바꾼 비율을 돌려준다.

    mode
      fill : 세부 트랙 쪽이 더 크고 그 차이가 드럼다우면 그 칸은 세부 트랙을 믿는다(빠진 킥 채우기).
      clean: `drums` 쪽이 더 크고 그 차이가 드럼답지 않으면(지속음·배음) 그 칸은 세부 트랙을 믿는다(샌 베이스 빼기).
      both : 둘 다.
    feat: fill의 드럼다움을 무엇으로 재나. diff = 두 쪽 차이 소리(처음 방식), parts = 세부 드럼 합 자체
      (킥 음역에서 차이 소리는 drums에 일부 든 킥과 베이스가 섞여 어택이 흐려진다는 가설. probe의 '놓친 까닭'으로 확인)
    agree: 주면 agreement가 이보다 낮은 곡은 그대로 돌려준다.
    세부 트랙은 본보기 음역 안의 소리만 쓴다. 고친 칸의 크기는 원곡보다 커지지 않게 한다."""
    n = drums.shape[-1]
    D = _spec(drums, sr)
    M = _spec(mix, sr)
    C = np.zeros_like(D)
    for k, x in parts.items():
        if k in EXEMPLARS:
            C = C + _spec(x, sr) * _prior(k, sr)
    pd, pc = (np.abs(D) ** 2).mean(0), (np.abs(C) ** 2).mean(0)
    pm = (np.abs(M) ** 2).mean(0)
    g = np.zeros_like(pd)
    if agree is not None and _agree(pd, pc, sr) < agree:
        return drums.copy(), g
    # 차이가 뚜렷할 때만(두 쪽이 GAP_DB 넘게 다르고, 그 칸이 원곡의 -40dB 아래 잡음이 아닐 때) 판정한다
    heard = pm > pm.max(0, keepdims=True) * 1e-4
    ratio = 10 * np.log10((pc + 1e-20) / (pd + 1e-20))
    if mode in ("fill", "both"):
        sure = np.clip((ratio - GAP_DB) / GAP_DB, 0, 1) * heard
        g = np.maximum(g, _gate(drumness(np.maximum(pc - pd, 0) if feat == "diff" else pc, sr)) * sure)
    if mode in ("clean", "both"):
        sure = np.clip((-ratio - GAP_DB) / GAP_DB, 0, 1) * heard * (_freqs(sr) < HARM_TOP)[:, None]
        g = np.maximum(g, _gate(1 - drumness(np.maximum(pd - pc, 0), sr)) * sure)
    Y = D + g[None] * (C - D)
    big = np.abs(Y) > np.abs(M)
    Y = np.where(big & (g[None] > 0), Y / np.maximum(np.abs(Y), 1e-12) * np.abs(M), Y)
    if not g.any():
        return drums.copy(), g
    return _wave(Y, sr, n), g


def split(mix: np.ndarray, drums: np.ndarray, parts: dict[str, np.ndarray], sr: int, mode: str = "fill"):
    """원곡을 (고친 드럼, 나머지)로 나눈다. drums + rest == mix."""
    d, _ = merge_drums(drums, parts, mix, sr, mode)
    return d, (mix - d).astype(mix.dtype)


def report(g: np.ndarray, drums: np.ndarray, sr: int) -> dict:
    """왜 좋아지거나 나빠졌는지 볼 기록: 바꾼 칸 비율을 음역(킥·스네어·하이햇)마다."""
    f = _freqs(sr)
    out = {}
    for k, (lo, hi) in {"low<250": (0, 250), "mid250-2.5k": (250, 2500), "high>2.5k": (2500, sr / 2)}.items():
        m = (f >= lo) & (f < hi)
        out[k] = round(float(g[m].mean()), 4)
    return out
