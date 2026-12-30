"""트랙의 소리에서 '정말 다시 친 순간'만 음표의 시작으로 삼고, 소리가 이어지는 동안 한 음으로 둔다.

음표 찾기 모델(Basic Pitch)은 이어진 소리가 출렁이기만 해도 새 음이 시작됐다고 본다. 그래서 시작 후보마다 소리를 다시 본다:
배음이 한꺼번에 커졌는지, 직전에 꺼졌는지, 그 소리가 평소에도 그만큼 출렁이는지, 아래 음의 배음인지, 다른 트랙에서 새어 든 것인지.
이 재료로 '새 음 / 이미 울리는 음 / 음이 아님'의 확률을 매기는 나무 모델(assets/attack.npz)은 정답 음표를 아는 곡(녹음 악기로 연주하고
실제 드럼·노래를 섞어 이 앱으로 분리한 것)으로 배웠다. 노래는 배운 적이 없어 보컬 트랙에는 쓰지 않는다."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR, NFFT, HOP = 44100, 4096, 512
PER = SR / HOP
MODEL = Path(__file__).parent / "assets" / "attack.npz"
START, RING = 0.18, 0.22      # 이보다 작은 모델 값은 후보로도 보지 않는다
SURE = 0.5                    # 새 음일 확률
THERE = 0.8                   # 음이 있을 확률(새 음 + 울리는 음)
ALONE = 0.25                  # 베이스 트랙: 소리가 나는데 음표가 하나도 없는 자리에서는 이만큼만 되어도 받는다
LINE = ("bass", "double-bass")  # 다른 트랙에 쓰면 새어 든 소리까지 채워 나빠졌다(시작 69.2→64.0점)
LOUD = 20                     # 그런 자리로 볼 크기: 트랙의 큰 순간보다 이만큼(dB)까지 작은 때
FLOOR = 60                    # 트랙의 큰 순간보다 이만큼(dB) 작은 소리는 모두 같은 바닥으로 본다(완전한 무음은 배운 적이 없다)
NEAR = 0.07                   # 같은 음의 시작은 이만큼(초) 떨어져야 한다
FALL, FADE, HOLD = 18, 0.2, 0.12  # 끝: 가장 컸던 때보다 FALL dB 작거나 모델 값이 FADE보다 작은 채로 HOLD초


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-9))


def frame_times(n: int) -> np.ndarray:
    """모델 칸의 시각(초). 2초마다 조금씩 어긋나는 것을 모델 쪽 식으로 바로잡는다."""
    from basic_pitch.note_creation import model_frames_to_time
    return np.asarray(model_frames_to_time(n))


class Track:
    """트랙 하나: 음마다 배음 1~6의 크기(dB)와 모델 값(울림·시작)."""

    def __init__(self, mono: np.ndarray, note: np.ndarray, onset: np.ndarray):
        import librosa
        self.P = np.abs(librosa.stft(mono, n_fft=NFFT, hop_length=HOP)) ** 2
        self.note, self.onset, self.T, self.times = note, onset, self.P.shape[1], frame_times(len(note))
        self.top = np.percentile(_db(self.P.sum(0)), 95)
        self.floor = 10 ** ((self.top - FLOOR) / 10)
        body = self.P[2:900]
        self.flux = np.maximum(np.diff(_db(body + 1e-3 * np.percentile(body, 95)), axis=1, prepend=0), 0).mean(0)
        self.made: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.sums: dict[int, np.ndarray] = {}

    def partials(self, p: int) -> tuple[np.ndarray, np.ndarray]:
        """(배음 크기, 둘레보다 솟은 정도)"""
        if p not in self.made:
            f, level, edge = 440 * 2 ** ((p - 69) / 12), [], []
            for h in range(1, 7):
                b = int(round(f * h * NFFT / SR))
                if b + 8 >= len(self.P):
                    level.append(np.full(self.T, max(self.top - FLOOR, -90.0)))
                    edge.append(np.zeros(self.T))
                    continue
                w = max(int(b * 0.03), 3)
                peak = self.P[max(b - 1, 0):b + 2].max(0)
                side = (self.P[max(b - w - 1, 0)] + self.P[b + w + 1]) / 2
                level.append(_db(np.maximum(peak - side, peak * 0.02) + self.floor))
                edge.append(_db(peak + self.floor) - _db(side + self.floor))
            self.made[p] = np.array(level), np.array(edge)
        return self.made[p]

    def loud(self, p: int) -> np.ndarray:
        """그 음의 크기(배음 1~3을 더한 dB)"""
        if p not in self.sums:
            self.sums[p] = _db((10 ** (self.partials(p)[0][:3] / 10)).sum(0))
        return self.sums[p]

    def candidates(self) -> list[tuple[float, int]]:
        """시작 후보 (초, 음): 시작 값의 봉우리와 울림 값이 켜지는 곳"""
        out = []
        for k in range(88):
            o, n = self.onset[:, k], self.note[:, k]
            peak = (o > START) & (o >= np.r_[0, o[:-1]]) & (o > np.r_[o[1:], 0])
            on = n > RING
            last = -9
            for x in np.where(peak | (on & ~np.r_[False, on[:-1]]))[0]:
                if x - last < 4:
                    if o[x] > o[last]:
                        out[-1], last = (float(self.times[x]), k + 21), x
                    continue
                if n[x:x + 6].max() > RING * 0.7:
                    out.append((float(self.times[x]), k + 21))
                    last = x
        return out


def clues(t: Track, p: int, at: float, others: list[Track]) -> list[float]:
    """시작 후보 하나의 재료 30가지. 차례를 바꾸면 모델을 다시 배워야 한다."""
    level, edge = t.partials(p)
    i, T = int(at * PER), t.T

    def cut(a, lo, hi):
        x = min(max(i + int(lo * PER), 0), T - 1)
        return a[..., x:max(min(i + int(hi * PER), T), x + 1)]
    was, now = np.median(cut(level, -.2, -.03), 1), cut(level, .02, .12).mean(1)
    up = np.sort((now - was)[:5])
    full = t.loud(p)
    f0, f1, f2 = np.median(cut(full, -.2, -.03)), cut(full, .02, .12).mean(), np.median(cut(full, .12, .35))
    dip, calm = cut(full, -.08, .04).min(), cut(full, -1.2, 1.2)
    wave = np.abs(np.diff(calm[::4])).mean() if len(calm) > 8 else 0
    q = np.concatenate([cut(full, -1.2, -.15), cut(full, .25, 1.2)])
    q = q[q > f1 - 25]
    swing = np.percentile(q[8:] - q[:-8], 90) if len(q) > 20 else 0  # 다시 치지 않을 때도 이만큼은 커지곤 한다
    j, k = int(np.searchsorted(t.times, at + 1e-6) - 1), p - 21

    def top(a, lo, hi, d=0):
        return a[max(j + lo, 0):max(j + hi, 1), min(max(k + d, 0), 87)].max() if j + lo < len(a) else 0
    low = t.partials(p - 12)[0] if p > 33 else level * 0 - 90
    under, mine = (_db((10 ** (cut(x, .02, .2) / 10)).mean()) for x in (t.loud(p - 12) if p > 33 else full * 0 - 85.2288, full))
    odd = cut(low, .02, .2)[[0, 2, 4]].mean() - cut(level, .02, .2)[:3].mean() if p > 33 else -90
    rival, rise = [-90.0], [0.0]
    if others:
        rival, rise = [], []
        for o in others:
            x = o.partials(p)[0][:3]
            rival.append(_db((10 ** (o.loud(p)[min(i + 1, o.T - 1):min(i + 12, o.T)] / 10)).mean()))
            rise.append(x[:, min(i + 2, o.T - 1):min(i + 10, o.T)].mean() - x[:, max(i - 16, 0):max(i - 2, 1)].mean())
    x = min(i + 4, T - 1)
    return [top(t.onset, -2, 3), top(t.onset, -8, -3), top(t.note, 1, 8), top(t.note, -10, -2), top(t.note, 8, 30), top(t.onset, -2, 3, -12),
            top(t.note, 1, 8, -12), top(t.onset, -2, 3, 12), up[0], np.median(up), up[-1], f1 - f0, f2 - f0, f2 - f1, dip - min(f0, f1), wave, swing,
            f1 - f0 - swing, mine - t.top, mine - under, odd, mine - max(rival), max(rise), np.median(cut(edge, .02, .2)[:3]),
            cut(edge[0], .02, .2).mean(), cut(t.flux, -.02, .05).max(), cut(t.flux, -.5, .5).mean(), level[1:4, x].mean() - level[0, x], p, f0 - t.top]


def chances(x: np.ndarray, m) -> np.ndarray:
    """(후보, 3): 음이 아님 / 이미 울리는 음 / 새 음의 확률. 저장한 나무들로 계산한다."""
    raw = np.zeros((len(x), 3))
    rows = np.arange(len(x))
    for n, s in enumerate(m["start"]):
        at = np.full(len(x), s)
        while (inner := m["left"][at] >= 0).any():
            go = x[rows, m["feat"][at]] <= m["cut"][at]
            at = np.where(inner, s + np.where(go, m["left"][at], m["right"][at]), at)
        raw[:, n % 3] += m["value"][at]
    raw += m["base"]
    raw = np.exp(raw - raw.max(1, keepdims=True))
    return raw / raw.sum(1, keepdims=True)


def find_notes(tracks: dict[str, Track], model=None, sure: float = SURE, report=None) -> dict[str, list[tuple[float, float, int, float]]]:
    """{트랙: [(시작, 끝, 음, 세기)]}"""
    m = model if model is not None else np.load(MODEL)
    m = {k: m[k] for k in m.files} if hasattr(m, "files") else m
    out = {}
    for i, (name, t) in enumerate(tracks.items()):
        if report:
            report(i, len(tracks))
        cand = t.candidates()
        others = [o for k, o in tracks.items() if k != name]
        if not cand:
            out[name] = []
            continue
        out[name] = pick(t, cand, chances(np.array([clues(t, p, s, others) for s, p in cand], np.float32), m), sure,
                         alone=ALONE if name in LINE else 9)
    return out


def pick(t: Track, cand: list[tuple[float, int]], chance: np.ndarray, sure: float = SURE, there: float = THERE,
         alone: float = 9) -> list[tuple[float, float, int, float]]:
    """확률에서 음표를 고른다. 새 음일 확률이 sure를 넘으면 시작이다. 울리고 있을 확률이 there를 넘는데 덮는 음표가 없으면
    시작을 놓친 것이므로 거기서 시작한다. 소리가 나는데 음표가 하나도 없는 자리는 alone까지 낮춰 가장 그럴듯한 음을 받는다."""
    q = chance[:, 2]
    starts: dict[int, list[float]] = {}
    for i in np.argsort(-q, kind="stable"):
        if q[i] < sure:
            break
        s, p = cand[i]
        if all(abs(s - x) >= NEAR for x in starts.get(p, ())):
            starts.setdefault(p, []).append(s)
    for i in np.argsort([s for s, _ in cand], kind="stable"):
        s, p = cand[i]
        if chance[i, 1:].sum() < there:
            continue
        had = [x for x in starts.get(p, ()) if x <= s]
        if any(abs(s - x) < NEAR for x in starts.get(p, ())) or had and _end(t, p, max(had), s + 1) > s - 0.05:
            continue
        starts.setdefault(p, []).append(s)
    made = {(s, p): _end(t, p, s, nxt) for p, xs in starts.items() for s, nxt in zip(sorted(xs), [*sorted(xs)[1:], t.T / PER])}
    busy = np.zeros(t.T + 1, bool)
    for (s, p), e in made.items():
        busy[int(s * PER):int(e * PER)] = True
    sound = chance[:, 1:].sum(1)
    for i in np.argsort(-sound, kind="stable"):
        if sound[i] < alone:
            break
        s, p = cand[i]
        x = int((s + 0.03) * PER)
        if x >= t.T or busy[x:x + 5].any() or t.loud(p)[x:x + 9].max() < t.top - LOUD:
            continue
        e = _end(t, p, s, min([b for b, q in made if q == p and b > s], default=t.T / PER))
        made[s, p] = e
        busy[int(s * PER):int(e * PER)] = True
    return sorted((s, e, p, _force(t, p, s)) for (s, p), e in made.items())


def _end(t: Track, p: int, s: float, stop: float) -> float:
    """소리가 사라지는 때. 같은 음을 다시 치면 거기까지."""
    full = t.loud(p)
    i, m = int((s + 0.03) * PER), min(int(stop * PER), t.T)
    y = full[i:m]
    if len(y) < 2:
        return min(s + 0.06, stop)
    on = np.interp(np.arange(i, m) / PER, t.times, t.note[:, p - 21])
    low = (y < np.maximum.accumulate(y) - FALL) | (on < FADE)
    g = max(int(HOLD * PER), 1)
    gone = np.where(np.convolve(low, np.ones(g), "valid") >= g)[0] if len(low) >= g else []
    return float(min(max((i + (gone[0] if len(gone) else len(y))) / PER, s + 0.06), stop))


def _force(t: Track, p: int, s: float) -> float:
    """세기 0.2~1: 트랙의 큰 순간과 견준 크기"""
    i = int(s * PER)
    x = t.loud(p)[min(i + 1, t.T - 1):i + 12].max(initial=-90)
    return float(np.clip(1 + (x - t.top) / 40, 0.2, 1))
