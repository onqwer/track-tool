"""곡의 조성과 조바꿈을 음표로 찾는다(docs/CLOUD_TASKS_6.md M1).

음이름 분포만 보던 방법(notation.estimate_key, analyze.estimate_key)에 더해 다음을 함께 본다.
- 베이스(박마다 가장 낮은 음)의 음이름 분포
- 끝: 마지막 베이스와 마지막 울림이 으뜸화음인가, 처음 베이스가 으뜸음인가
- 종지: 베이스가 딸림음에서 으뜸음으로 가며 센박에 닿는 곳
- 조 밖의 음이 얼마나 되는가(단조는 자연·화성 단음계를 함께 조 안으로 본다)
구간별 조는 마디마다 앞뒤 마디를 함께 본 분포를 24개 조와 견주고, 조를 바꾸는 데 값을 치르는 비터비로 잇는다.
가중치는 사람이 단 정답(When in Rome의 분석, 짝수 곡)으로 정했다. tests/test_key.py 참고.
"""
from __future__ import annotations

import numpy as np

from .notation import _beat_pos, _seconds, kind_of

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
# Krumhansl-Kessler 조성 윤곽(공개된 실험값)
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
SCALE = {"major": {0, 2, 4, 5, 7, 9, 11}, "minor": {0, 2, 3, 5, 7, 8, 10, 11}}
KEYS = [(t, m) for m in ("major", "minor") for t in range(12)]  # 0~11 장조, 12~23 단조

# 곡 전체 조의 무게: 음 분포, 베이스 분포, 끝 베이스, 끝 울림, 처음 베이스, 종지, 조 밖의 음(빼기), 처음 울림, 이끈음
WEIGHTS = np.array([0.75, 0.35, 0.0, 0.35, 0.0, 0.3, 3.0, 0.6, 0.0])
SWITCH = 0.6      # 구간 조를 바꾸는 값(마디 하나의 상관 단위)
STAY = 0.15       # 곡 전체 조에 머무르는 덤
WINDOW = 3        # 구간 조: 앞뒤로 볼 마디 수


def _corr(h, prof):
    if h.std() <= 0:
        return 0.0
    return float(np.corrcoef(h, prof)[0, 1])


def _profiles():
    return np.array([np.roll(MAJOR if m == "major" else MINOR, t) for t, m in KEYS])


PROF = _profiles()


def _corr_all(h):
    """h(12) 또는 h(n, 12)와 24개 조 윤곽의 상관 → (24,) 또는 (n, 24)."""
    h = np.atleast_2d(np.asarray(h, float))
    hz = h - h.mean(1, keepdims=True)
    pz = PROF - PROF.mean(1, keepdims=True)
    den = np.linalg.norm(hz, axis=1, keepdims=True) * np.linalg.norm(pz, axis=1)[None]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, hz @ pz.T / np.where(den > 0, den, 1), 0.0)
    return r[0] if r.shape[0] == 1 else r


def _prep(notes, beats):
    ns = [n for n in notes if kind_of(n.get("t", "")) != "drums" and n.get("e", 0) > n.get("s", 0)]
    if not ns:
        return None
    s = _beat_pos([n["s"] for n in ns], beats)
    e = _beat_pos([n["e"] for n in ns], beats)
    p = np.array([int(n["p"]) for n in ns])
    v = np.array([float(n.get("v", 0.8)) for n in ns])
    e = np.maximum(e, s + 1e-3)
    return s, e, p, v


def _bass(s, e, p, n_beats):
    """박마다 그 박에 울리는 가장 낮은 음(없으면 -1)."""
    out = np.full(n_beats, -1)
    order = np.argsort(-p)  # 높은 음부터 써서 낮은 음이 덮게
    for i in order:
        a, b = max(int(np.floor(s[i] + 0.02)), 0), min(int(np.ceil(e[i] - 0.02)), n_beats)
        if b > a:
            out[a:b] = p[i]
    return out


def features(notes, beats, bar=0, meter=4, chords=None):
    """24개 조마다 특징(24, 9). 맨 끝 열은 조 밖 음의 몫(빼야 할 것)."""
    got = _prep(notes, beats)
    if got is None:
        return None
    s, e, p, v = got
    dur = np.minimum(e - s, 4.0)
    hist = np.bincount(p % 12, weights=dur, minlength=12)
    n_beats = int(np.ceil(e.max())) + 1
    bass = _bass(s, e, p, n_beats)
    bb = bass[bass >= 0]
    bh = np.bincount(bb % 12, minlength=12).astype(float) if len(bb) else np.zeros(12)
    last_b = int(bb[-1] % 12) if len(bb) else -1
    first_b = int(bb[0] % 12) if len(bb) else -1
    end = e.max()
    tail = (e > end - 1.0)
    fin = np.bincount(p[tail] % 12, weights=np.minimum(e[tail], end) - np.maximum(s[tail], end - 1.0), minlength=12)
    fin = fin / fin.sum() if fin.sum() > 0 else fin
    # 베이스가 바뀌는 자리
    moves = []
    prev = -1
    for b in range(n_beats):
        x = bass[b]
        if x >= 0 and (prev < 0 or x % 12 != prev % 12):
            moves.append((b, prev % 12 if prev >= 0 else -1, x % 12))
        if x >= 0:
            prev = x
    strong = lambda b: (b - bar) % max(int(meter), 1) == 0  # noqa: E731
    beg = s < s.min() + 1.0
    opn = np.bincount(p[beg] % 12, weights=np.minimum(e[beg], s.min() + 1.0) - s[beg], minlength=12)
    opn = opn / opn.sum() if opn.sum() > 0 else opn
    F = np.zeros((24, 9))
    F[:, 0] = _corr_all(hist)
    F[:, 1] = _corr_all(bh) if bh.sum() else 0
    for k, (t, m) in enumerate(KEYS):
        third = (t + (4 if m == "major" else 3)) % 12
        F[k, 2] = 1.0 if last_b == t else 0.0
        F[k, 3] = fin[t] + fin[third] + fin[(t + 7) % 12] * 0.5 - fin[(t + (3 if m == "major" else 4)) % 12]
        F[k, 4] = 1.0 if first_b == t else 0.0
        cad = sum(1 for b, a, c in moves if a == (t + 7) % 12 and c == t and strong(b))
        F[k, 5] = cad / np.sqrt(len(moves) + 1)
        tot = hist.sum()
        F[k, 6] = -sum(hist[(t + i) % 12] for i in range(12) if i not in SCALE[m]) / tot if tot else 0
        F[k, 7] = opn[t] + opn[third] + opn[(t + 7) % 12] * 0.5 - opn[(t + (3 if m == "major" else 4)) % 12]
        lt, sub = hist[(t + 11) % 12], hist[(t + 10) % 12]
        F[k, 8] = (lt - sub) / (lt + sub) if lt + sub > 0 else 0.0
    if chords:
        roots = [c for c in chords if c.get("root") is not None]
        if roots:
            last = roots[-1]
            for k, (t, m) in enumerate(KEYS):
                minorish = str(last.get("shape", "")).startswith("m") and not str(last.get("shape", "")).startswith("maj")
                F[k, 2] += 0.5 * (int(last["root"]) % 12 == t and minorish == (m == "minor"))
    return F


def global_key(notes, beats, bar=0, meter=4, chords=None, weights=None):
    F = features(notes, beats, bar, meter, chords)
    if F is None:
        return None
    sc = F @ (WEIGHTS if weights is None else weights)
    order = np.argsort(-sc)
    k = int(order[0])
    margin = float(sc[order[0]] - sc[order[1]])
    sure = float(1 - np.exp(-margin / 0.15))
    return KEYS[k][0], KEYS[k][1], round(sure, 3), sc


def local_keys(notes, beats, bar=0, meter=4, home=None, switch=SWITCH, stay=STAY, window=WINDOW):
    """마디마다 조 → 구간 목록 [(시작 박, 끝 박, tonic, mode, sure)]."""
    got = _prep(notes, beats)
    if got is None:
        return []
    s, e, p, v = got
    meter = max(int(meter), 1)
    first = bar - meter * int(np.ceil((bar - min(0.0, s.min())) / meter - 1e-9))
    nb = int(np.ceil((e.max() - first) / meter)) + 1
    H = np.zeros((nb, 12))
    for i in range(len(p)):
        a, b = s[i] - first, e[i] - first
        m0, m1 = int(np.floor(a / meter)), int(np.floor((b - 1e-6) / meter))
        for m in range(max(m0, 0), min(m1, nb - 1) + 1):
            H[m, p[i] % 12] += min(b, (m + 1) * meter) - max(a, m * meter)
    W = np.zeros_like(H)
    for d in range(-window, window + 1):
        w = 1.0 / (1 + abs(d))
        if d < 0:
            W[-d:] += w * H[:d]
        elif d > 0:
            W[:-d] += w * H[d:]
        else:
            W += H
    E = _corr_all(W)
    if E.ndim == 1:
        E = E[None]
    E = np.nan_to_num(E)
    if home is not None:
        E[:, KEYS.index(home)] += stay
    n = len(E)
    score = E[0].copy()
    back = np.zeros((n, 24), int)
    for m in range(1, n):
        best = int(np.argmax(score))
        stay_ = score
        move = score[best] - switch
        back[m] = np.where(stay_ >= move, np.arange(24), best)
        score = np.maximum(stay_, move) + E[m]
    path = [int(np.argmax(score))]
    for m in range(n - 1, 0, -1):
        path.append(int(back[m][path[-1]]))
    path = path[::-1]
    out = []
    for m, k in enumerate(path):
        srt = np.sort(E[m])
        sure = float(np.clip((E[m, k] - srt[-2]) / 0.2 + 0.5, 0, 1)) if E[m, k] >= srt[-1] else 0.3
        if out and tuple(out[-1][2:4]) == KEYS[k]:
            out[-1][1] = first + (m + 1) * meter
            out[-1][4].append(sure)
        else:
            out.append([first + m * meter, first + (m + 1) * meter, KEYS[k][0], KEYS[k][1], [sure]])
    return [(a, b, t, mo, float(np.mean(su))) for a, b, t, mo, su in out]


def name(tonic: int, mode: str) -> str:
    return f"{NAMES[tonic % 12]} {mode}"


def fifths(tonic: int, mode: str) -> int:
    major = tonic if mode == "major" else (tonic + 3) % 12
    f = (major * 7) % 12
    return f - 12 if f > 6 else f


def find_key(notes, beats, bar: int = 0, meter: int = 4, chords=None) -> dict:
    """음표 → {"tonic": 0~11, "mode": "major"|"minor", "name": "A minor", "fifths": 조표, "sure": 0~1,
    "sections": [{"start": 초, "end": 초, "tonic", "mode", "name", "sure"}]}. 음이 없으면 None."""
    g = global_key(notes, beats, bar, meter, chords)
    if g is None:
        return None
    tonic, mode, sure, _ = g
    sec = []
    for a, b, t, m, su in local_keys(notes, beats, bar, meter, home=(tonic, mode)):
        sa, sb = (float(x) for x in _seconds([a, b], beats))
        sec.append({"start": round(sa, 3), "end": round(sb, 3), "tonic": t, "mode": m, "name": name(t, m), "sure": round(su, 3)})
    return {"tonic": tonic, "mode": mode, "name": name(tonic, mode), "fifths": fifths(tonic, mode), "sure": sure, "sections": sec}
