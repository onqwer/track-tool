"""400Hz 아래에서 베이스와 나머지 악기 가르기 (클라우드 E9).

E8(PC, 짝수 25곡): 나머지 악기 오차 28.2% 가운데 150~400Hz 9.3, 150Hz 아래 6.8. 베이스 → 나머지 3.3, 나머지 → 베이스 2.4.
모델이 낮은 음역에서 두 트랙에 나눠 준 몫(r)을 베이스의 음높이로 고친다:
  1) 베이스 트랙에서 음높이(f0)를 프레임마다 찾고, 음이 이어지는 쪽으로 비터비로 고른다(갑자기 뛰면 벌점).
  2) 칸마다 그 f0의 배음에 얼마나 가까운지(h)를 본다. 배음 자리면 베이스 쪽, 배음 사이면 나머지 쪽이라는 근거.
  3) 몫을 베이즈로 고친다: 새 몫의 승산 = r의 승산 × (h/(1-h))^strength.  h는 LO~HI로 묶어 한 가지 근거만으로 뒤집지 않는다.
  4) 몫이 바뀐 만큼(새 몫 - r) × (베이스+나머지)를 베이스가 받고, 그만큼 나머지 트랙들에서 칸마다 세기 비율로 뺀다(그 반대도). 모든 트랙의 합은 그대로다.
어택(음이 시작하는 칸)은 배음이 흐트러지므로 h를 0.5로 둔다(근거 없음).

쓰는 법: split(tracks, sr) → 같은 키의 새 트랙(제자리 고침 아님).  재기: tests/measure_lowend.py
"""
from __future__ import annotations

import numpy as np

BASS = ("bass", "double-bass")
NOT_OTHER = {"drums", "kick", "snare", "hh", "toms", "cymbals", "percussion", "vocals", "lead-vocal", "back-vocal", *BASS}
N_FFT, HOP = 8192, 1024       # 44.1kHz에서 칸 5.4Hz: 41Hz(E1) 배음끼리를 가를 만큼
TOP, FADE = 400.0, 100.0      # TOP 아래만 고치고, TOP-FADE ~ TOP 사이는 서서히 놓는다
F0 = (30.0, 260.0)            # 찾을 베이스 음높이
STEPS = 48                    # 한 옥타브에 후보 수
HARM = 6                      # 음높이 찾기에 쓰는 배음 수
JUMP = 0.35                   # 비터비: 반음 하나 뛸 때의 벌점(로그 세기 단위)
CENTS = 35.0                  # 배음 자리로 볼 너비(센트, 가우스 표준편차)
LO, HI = 0.25, 0.75           # h를 이 안으로 묶는다
ONSET = 3.0                   # 앞 프레임보다 이 배(세기) 넘게 커진 칸은 어택
TRUST = 1.0                   # 모델 몫을 믿는 정도. 1보다 작으면 r을 0.5 쪽으로 당긴 값을 출발점으로 삼는다(r이 0·1에 붙으면 근거로 못 움직이므로)
VOICED = -45.0                # 베이스 낮은 음역 세기가 곡 최대 대비 이보다 작으면 음 없음(dB)


def _stft(x):
    from scipy.signal import stft
    return stft(x.astype(np.float32), nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="zeros", padded=True)[2]


def _istft(X, n):
    from scipy.signal import istft
    y = istft(X, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=True)[1][:, :n]
    return np.pad(y, ((0, 0), (0, n - y.shape[1]))) if y.shape[1] < n else y


def pitch(mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """mag (주파수, 프레임) → 프레임마다 f0(Hz), 음이 없으면 0. 배음 합(1/h 무게)에 비터비."""
    cand = F0[0] * 2 ** (np.arange(int(np.log2(F0[1] / F0[0]) * STEPS) + 1) / STEPS)
    df = freqs[1] - freqs[0]
    sal = np.zeros((len(cand), mag.shape[1]))
    for h in range(1, HARM + 1):
        idx = cand * h / df
        ok = idx < len(freqs) - 1
        i0 = np.floor(idx[ok]).astype(int)
        w = idx[ok] - i0
        sal[ok] += ((1 - w)[:, None] * mag[i0] + w[:, None] * mag[i0 + 1]) / h
    lg = np.log(sal + 1e-9)
    semis = 12 * np.log2(cand)
    cost = JUMP * np.abs(semis[:, None] - semis[None, :])          # 후보 사이 뛰기 벌점
    acc, back = lg[:, 0].copy(), np.zeros(lg.shape, int)
    for t in range(1, lg.shape[1]):
        s = acc[None, :] - cost                                    # (지금, 앞)
        back[:, t] = s.argmax(1)
        acc = s.max(1) + lg[:, t]
    path = np.zeros(lg.shape[1], int)
    path[-1] = int(acc.argmax())
    for t in range(lg.shape[1] - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    f0 = cand[path]
    low = (mag[freqs < TOP] ** 2).sum(0)
    f0[10 * np.log10(low + 1e-12) < 10 * np.log10(low.max() + 1e-12) + VOICED] = 0
    return f0


def harmonic(f0: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """칸마다 f0 배음 자리에 가까운 정도 0~1 (음 없는 프레임은 0.5). 너비는 CENTS와 칸 하나(창의 번짐) 가운데 넓은 쪽."""
    h = np.full((len(freqs), len(f0)), 0.5)
    on = f0 > 0
    if not on.any():
        return h
    df = freqs[1] - freqs[0]
    k = np.maximum(np.round(freqs[:, None] / f0[None, on]), 1)
    at = k * f0[None, on]
    width = np.maximum(at * (2 ** (CENTS / 1200) - 1), df)
    h[:, on] = np.exp(-0.5 * ((freqs[:, None] - at) / width) ** 2)
    return h


def split(tracks: dict[str, np.ndarray], sr: int, strength: float = 1.0, top: float = TOP, trust: float = TRUST) -> dict[str, np.ndarray]:
    """tracks {이름: (2, 샘플)}. 베이스와 '나머지 쪽' 트랙(드럼·보컬·베이스가 아닌 것) 사이에서 top Hz 아래 몫을 고친다."""
    bass = [k for k in tracks if k in BASS]
    other = [k for k in tracks if k not in NOT_OTHER]
    if not bass or not other or strength <= 0:
        return dict(tracks)
    n = next(iter(tracks.values())).shape[1]
    B = sum(_stft(tracks[k]) for k in bass)
    O = {k: _stft(tracks[k]) for k in other}
    Os = sum(O.values())
    Bk = {k: _stft(tracks[k]) for k in bass} if len(bass) > 1 else {}
    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
    lo = freqs < top
    b, o = B[:, lo], Os[:, lo]
    pb, po = np.abs(b) ** 2, np.abs(o) ** 2
    r = pb / (pb + po + 1e-12)
    f0 = pitch(np.abs(B).mean(0)[lo], freqs[lo])
    h = np.clip(harmonic(f0, freqs[lo]), LO, HI)
    mb = np.abs(b).mean(0)
    rise = mb > ONSET * np.concatenate([mb[:, :1], mb[:, :-1]], 1)  # 어택 칸: 근거 없음
    h = np.where(rise, 0.5, h)[None]
    p0 = trust * r + (1 - trust) * 0.5
    odds = (p0 / (1 - p0 + 1e-12)) * (h / (1 - h)) ** strength
    w = odds / (1 + odds)
    fade = np.clip((top - freqs[lo]) / FADE, 0, 1)[None, :, None]
    d = fade * (w - r) * (b + o)                                   # 베이스가 받을 몫(음수면 내준다). 몫이 그대로면 0
    D = np.zeros_like(B)
    D[:, lo] = d
    out = dict(tracks)
    db = _istft(D, n).astype(next(iter(tracks.values())).dtype)
    def deal(group: dict, sign: float, only: str | None):
        """d를 group의 트랙들에 칸마다 세기 비율로 나눈다. 비율의 합이 1이라 모든 트랙의 합은 그대로다."""
        if only:
            out[only] = tracks[only] + (sign * db).astype(tracks[only].dtype)
            return
        p = {k: np.abs(X[:, lo]) ** 2 for k, X in group.items()}
        tot = sum(p.values()) + 1e-12
        for k in group:
            Dk = np.zeros_like(B)
            Dk[:, lo] = sign * d * (p[k] / tot)
            out[k] = tracks[k] + _istft(Dk, n).astype(tracks[k].dtype)
    deal(Bk, 1.0, bass[0] if len(bass) == 1 else None)
    deal(O, -1.0, other[0] if len(other) == 1 else None)
    return out
