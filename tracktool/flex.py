"""음정과 박자 세밀 교정.

음정(PSOLA): 노래처럼 한 번에 한 음만 나는 소리를 주기마다 조각내 간격만 바꿔 다시 겹친다. 조각의 모양이 그대로라 목소리의
음색(포먼트)이 거의 변하지 않는다. 다만 조각의 창이 배음 사이를 뭉개 높은 음에서는 음색이 달라진다. 그래서 GRAIN센트까지는
조각째 재생 속도를 바꾸고(음색이 3%까지만 움직이고 뭉개지지 않는다) 넘는 만큼만 간격으로 바꾼다.
박자: 타점 둘레는 원래 샘플을 그대로 두고 타점 사이만 늘이거나 줄인다(닮은 자리를 찾아 겹치는 WSOLA)."""
from __future__ import annotations

import numpy as np

STEP = 0.005      # 음높이를 재는 간격(초)
REACH = 4.5       # 음표의 높이에서 이만큼(반음) 안에서만 찾는다: 옥타브를 틀리지 않게
VOICED = 0.6      # 한 주기 뒤의 자기와 이만큼 닮아야 음높이가 있는 소리로 본다
HIGH = 311.0      # hybrid에서 Rubber Band로 넘기는 높은 음의 아래 끝(Hz, MIDI 63). 합성 모음 59와 67 사이에서 고른 값
GRAIN = 50        # 조각의 속도로 바꾸는 높이의 한도(센트). 가장 가까운 반음으로 맞추는 교정은 모두 이 안이다
UP = 4            # 원본을 이만큼 촘촘하게 늘린 뒤 그 사이는 곧은 선으로 읽는다
EDGE = 0.012      # 고친 곳과 원본을 잇는 시간(초)
HEAD = 0.035      # 타점에서 그대로 두는 시간(초)
LEAD = 0.008      # 타점 앞에서 그대로 두는 시간(초)


def pitch_curve(x: np.ndarray, sr: int, near) -> tuple[np.ndarray, np.ndarray]:
    """STEP마다의 (주파수, 닮은 정도). near(초) → 그 자리 음표의 MIDI 높이. 닮은 정도가 VOICED보다 낮으면 숨소리·자음이다."""
    n = int(len(x) / sr / STEP) + 1
    f, like = np.zeros(n), np.zeros(n)
    for i in range(n):
        p = near(i * STEP)
        if p is None:
            continue
        lo, hi = sr / (440 * 2 ** ((p + REACH - 69) / 12)), sr / (440 * 2 ** ((p - REACH - 69) / 12))
        a, b = max(int(lo) - 1, 8), int(hi) + 2
        size = int(2.2 * hi)
        s = int(i * STEP * sr) - (size + b) // 2
        if s < 0 or s + size + b + 1 > len(x):
            continue
        w = x[s:s + size + b + 1].astype(np.float64)
        head = w[:size]
        m = 1 << int(np.ceil(np.log2(len(w) + size)))
        c = np.fft.irfft(np.conj(np.fft.rfft(head, m)) * np.fft.rfft(w, m), m)[:b + 2]
        e = np.concatenate([[0], np.cumsum(w * w)])
        norm = np.sqrt((e[size] - e[0]) * (e[size:size + b + 2] - e[:b + 2])) + 1e-9
        r = c / norm if len(norm) == len(c) else c[:len(norm)] / norm
        k = a + int(r[a:b].argmax())
        if r[k] < 0.2 or not a < k < b - 1:
            continue
        y0, y1, y2 = r[k - 1:k + 2]
        f[i], like[i] = sr / (k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12)), y1
    return f, like


def _marks(x: np.ndarray, sr: int, f: np.ndarray, like: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """주기마다의 표시(샘플)와 그 자리가 음높이 있는 소리인지. 없는 곳은 5ms마다."""
    from scipy.ndimage import gaussian_filter1d
    smooth = gaussian_filter1d(x.astype(np.float64), sr / 6000)
    sign = 1 if smooth.max() >= -smooth.min() else -1
    y, out, ok, at = smooth * sign, [], [], 0.0
    fresh = True
    while at < len(x):
        i = min(int(at / sr / STEP + 0.5), len(f) - 1)
        if like[i] < VOICED:
            out.append(at)
            ok.append(False)
            at += STEP * sr
            fresh = True
            continue
        T = sr / f[i]
        r = T * (0.5 if fresh else 0.12)  # 처음에는 한 주기 안의 봉우리, 그다음부터는 예상 자리 둘레
        a, b = max(int(at - (0 if fresh else r)), int(out[-1]) + 1 if out else 0), min(int(at + (2 * r if fresh else r)) + 1, len(x))
        if b > a:
            j = a + int(y[a:b].argmax())
            at = float(j)
            if 0 < j < len(y) - 1 and (bend := y[j - 1] - 2 * y[j] + y[j + 1]) < 0:  # 샘플 사이의 봉우리
                at += float(np.clip(0.5 * (y[j - 1] - y[j + 1]) / bend, -0.5, 0.5))
        out.append(at)
        ok.append(True)
        at += T
        fresh = False
    return np.array(out), np.array(ok)


def shift_pitch(x: np.ndarray, sr: int, ratio, f: np.ndarray, like: np.ndarray) -> np.ndarray:
    """(채널, 샘플)의 높이를 ratio(STEP마다의 배율)만큼 바꾼다. 길이는 그대로. ratio가 1인 곳과 숨소리는 그대로다.
    선택 경로(환경 변수 TRACKTOOL_PITCH, pedalboard가 있을 때만): rubberband = 늘 Rubber Band R3(음색 지킴, pb.shift_pitch).
    hybrid = 높은 음(가운데 높이 HIGH Hz 위)을 GRAIN센트 넘게 고르게 옮길 때(떨림 펴기가 아닐 때)만 Rubber Band, 나머지는 아래 PSOLA.
      합성 모음 견주기(tests/test_pb.py): 그 경우 배음 세기 차가 PSOLA보다 작고, 낮은 음·50센트 안·떨림 펴기는 PSOLA가 낫다."""
    import os
    mode = os.environ.get("TRACKTOOL_PITCH")
    if mode in ("rubberband", "hybrid"):
        from . import pb
        c = 1200 * np.log2(np.maximum(np.asarray(ratio, float), 1e-3))
        moved = c[np.abs(c) > 1]
        voiced = np.asarray(f, float)[np.asarray(f, float) > 0]
        high = len(voiced) and np.median(voiced) > HIGH
        even = len(moved) and np.abs(moved).max() > GRAIN + 1 and np.ptp(moved) < 20 and high
        if pb.available() and (mode == "rubberband" or even):
            return pb.shift_pitch(x, sr, ratio)
    from scipy.signal import resample_poly
    mono, n = x.mean(0), x.shape[1]
    marks, ok = _marks(mono, sr, f, like)
    if len(marks) < 3:
        return x.copy()
    ratio = np.asarray(ratio, float)
    fine = resample_poly(x, UP, 1, axis=1)
    gap = np.diff(marks, prepend=marks[0] - (marks[1] - marks[0]), append=marks[-1] + (marks[-1] - marks[-2]))
    out, weight = np.zeros((x.shape[0], n + 2)), np.zeros(n + 2)
    at, i = marks[0], 0
    while at < marks[-1] + gap[-1]:
        while i + 1 < len(marks) and abs(marks[i + 1] - at) <= abs(marks[i] - at):
            i += 1
        k = min(int(at / sr / STEP + 0.5), len(ratio) - 1)
        r = max(ratio[k], 0.25) if ok[i] else 1.0
        speed = min(max(r, 2 ** (-GRAIN / 1200)), 2 ** (GRAIN / 1200))
        left, right = gap[i] / speed, gap[i + 1] / speed
        a, b = int(np.ceil(at - left)), int(np.floor(at + right))
        a, b = max(a, 0), min(b, n)
        if b > a:
            t = np.arange(a, b) - at
            w = np.where(t < 0, 0.5 + 0.5 * np.cos(np.pi * t / left), 0.5 + 0.5 * np.cos(np.pi * t / right))
            pos = (marks[i] + t * speed) * UP
            src = np.floor(pos).astype(int)
            good = (src >= 0) & (src < fine.shape[1] - 1)
            part, near = (pos - src)[good], src[good]  # 반올림하면 오차가 톱니처럼 되풀이돼 배음 옆에 잡음이 생긴다
            out[:, a:b][:, good] += (fine[:, near] * (1 - part) + fine[:, near + 1] * part) * w[good]
            weight[a:b][good] += w[good]
        at += gap[i + 1] / r
    y = out[:, :n] / np.maximum(weight[:n], 0.3)
    hole = weight[:n] < 0.05
    y[:, hole] = x[:, hole]
    return y.astype(np.float32)


def stretch(x: np.ndarray, sr: int, size: int, hits=()) -> np.ndarray:
    """(채널, 샘플)를 size 샘플로 늘이거나 줄인다. hits(초)는 그대로 둘 타점들이고, 새 자리는 비율대로다."""
    n = x.shape[1]
    if n == size or n < 64 or size < 64:
        return x[:, :size] if n >= size else np.pad(x, ((0, 0), (0, size - n)))
    return warp(x, sr, [(t, t * size / n) for t in hits], size)


def warp(x: np.ndarray, sr: int, hits, size: int | None = None) -> np.ndarray:
    """타점들 [(지금 초, 새 초)]을 옮긴다. 타점 둘레 [-LEAD, +HEAD]는 샘플 그대로 옮기고, 그 사이만 늘이거나 줄인다."""
    n = x.shape[1]
    size = n if size is None else size
    lead, head = int(LEAD * sr), int(HEAD * sr)
    keep = []
    for t, u in sorted(hits):
        h, g = int(round(t * sr)), int(round(u * sr))
        a, b = max(h - lead, keep[-1][1] if keep else 0), min(h + head, n)
        to = g - (h - a)
        if keep and (b - a < lead or to < keep[-1][2] + keep[-1][1] - keep[-1][0]) or b <= a or to < 0 or to + b - a > size:
            continue
        keep.append((a, b, to))
    out, src, dst, f = np.zeros((x.shape[0], size), np.float32), 0, 0, int(0.004 * sr)
    for a, b, to in keep + [(n, n, size)]:
        if to - dst == a - src:
            out[:, dst:to] = x[:, src:a]  # 길이가 같으면 손대지 않는다
        elif to > dst:
            out[:, dst:to] = _wsola(x, src, a, to - dst, sr)
            if b > a and a >= f and to - dst > f:  # 그대로 둔 소리로 부드럽게 잇기
                w = np.linspace(0, 1, f, dtype=np.float32)
                out[:, to - f:to] = out[:, to - f:to] * (1 - w) + x[:, a - f:a] * w
        out[:, to:to + b - a] = x[:, a:b]
        src, dst = b, to + b - a
    return out


def _wsola(x: np.ndarray, a: int, b: int, size: int, sr: int) -> np.ndarray:
    """x[a:b]를 size로. 창마다 앞 조각과 가장 자연스럽게 이어지는 자리를 둘레에서 찾는다."""
    n = b - a
    if n <= 0:
        return np.zeros((x.shape[0], size), np.float32)
    N = min(int(0.046 * sr) // 2 * 2, max(size // 2 * 2, 32))
    H, tol = N // 2, int(0.012 * sr)
    w = np.hanning(N + 1)[:N].astype(np.float32)
    y = np.pad(x, ((0, 0), (N + tol, 2 * N + tol)))  # 구간 밖의 실제 소리를 써야 이음매가 자연스럽다
    base, mono = a + N + tol, y.mean(0)
    out, total = np.zeros((x.shape[0], size + 2 * N), np.float32), np.zeros(size + 2 * N, np.float32)
    want = base
    for k in range(0, size, H):  # size 뒤에서 시작하는 조각은 결과에 닿지 않는다. 넣으면 크게 줄일 때 소리 밖을 읽는다
        at = base + int(round(k * n / size))
        if k and at != want:
            ref = mono[want:want + N]
            zone = mono[at - tol:at + tol + N]
            m = 1 << int(np.ceil(np.log2(len(zone) + N)))
            c = np.fft.irfft(np.fft.rfft(zone, m) * np.conj(np.fft.rfft(ref, m)), m)[:2 * tol + 1]
            e = np.concatenate([[0], np.cumsum(zone.astype(np.float64) ** 2)])
            c = c / np.sqrt(e[N:N + 2 * tol + 1] - e[:2 * tol + 1] + 1e-6)
            at += int(c.argmax()) - tol
        at = min(max(at, 0), y.shape[1] - N)
        ww = w if k else np.where(np.arange(N) < H, 1, w).astype(np.float32)
        out[:, k:k + N] += y[:, at:at + N] * ww
        total[k:k + N] += ww
        want = min(at + H, y.shape[1] - N)
    return out[:, :size] / np.maximum(total[:size], 1e-3)


def tune_curve(f: np.ndarray, like: np.ndarray, spans: list[dict], flat: float) -> np.ndarray:
    """STEP마다 바꿀 센트. spans: [{"s", "e"(칸), "p", "to"(목표 센트. None이면 가장 가까운 반음), "by"(더할 센트)}] — 잰 가운데 음높이를 "at"에 적는다."""
    from scipy.ndimage import uniform_filter1d
    out = np.zeros(len(f))
    for q in spans:
        i = np.arange(q["s"], min(q["e"], len(f)))
        good = i[like[i] >= VOICED]
        if len(good) < 5 or len(good) < 0.4 * len(i):
            q["at"] = None
            continue
        cents = 1200 * np.log2(f[good] / 440) + 6900
        q["at"] = float(np.median(cents))
        want = q.get("by", 0.0) + ((round(q["at"] / 100) * 100 if q.get("to") is None else q["to"]) - q["at"] if q.get("fit", True) else 0.0)
        wobble = np.interp(i, good, uniform_filter1d(cents, 5) - q["at"])
        ease = np.clip(np.minimum(i - i[0] + 1, i[-1] - i + 1) / 4, 0, 1)  # 20ms에 걸쳐 들어가고 나온다
        out[i] = (want - flat * np.clip(wobble, -150, 150)) * ease
    return out
