"""박자표, 마디 첫 박, 두 배·절반 빠르기(docs/CLOUD_TASKS_6.md M3).

지금은 화음이 자주 바뀌는 자리로만 첫 박을 정하고(chords.bar_offset) 박자는 늘 4다. 여기서는 음표로 다음을 함께 본다.
- 강세: 음이 시작하는 자리. 긴 음, 베이스, 킥은 무겁고 스네어는 2·4박 쪽(마디 첫 박이 아닌 센박)의 근거가 된다
- 화음 바뀜: 박마다 음이름 분포가 앞 박과 얼마나 다른가. 마디 첫 박에서 잘 바뀐다
- 반복 주기: 박마다 특징(음이름·강세)이 몇 박 뒤에 되풀이되는가
박 단위는 먼저 바로잡는다: 박이 두 배로 잡혔는지(둘씩 세기, scale 0.5), 절반으로 잡혔는지(반 박을 끼우기, scale 2),
반 박 밀렸는지(shift 0.5)를 박 사이의 강세와 빠르기의 흔한 범위로 정한다.
"""
from __future__ import annotations

import numpy as np

from .notation import _beat_pos, kind_of

METERS = (2, 3, 4, 5, 6, 7)
TEMPO = (115.0, 0.6)    # 흔한 빠르기(bpm)와 그 퍼짐(log2 단위)
ALT, SUB, SHIFT = 1.2, 2.4, 0.25   # 두 배·절반·반 박 밀림을 고르는 문턱(정하는 곡에서 고름)
KICK, SNARE = {35, 36}, {37, 38, 39, 40}
SUB_N = 4  # 박 하나를 4칸으로 봐서 강세를 모은다


def _accent(notes, beats, n):
    """칸(박의 1/4)마다 강세, 킥, 스네어, 그리고 박마다 음이름 분포(12, n)."""
    acc = np.zeros(n * SUB_N)
    kick = np.zeros(n * SUB_N)
    snare = np.zeros(n * SUB_N)
    C = np.zeros((12, n))
    if not notes:
        return acc, kick, snare, C
    s = _beat_pos([x["s"] for x in notes], beats)
    e = _beat_pos([x["e"] for x in notes], beats)
    for x, a, b in zip(notes, s, e):
        i = int(round(a * SUB_N))
        if not 0 <= i < len(acc):
            continue
        p = int(x["p"])
        if kind_of(x.get("t", "")) == "drums":
            if p in KICK:
                kick[i] += 1
                acc[i] += 1.5
            elif p in SNARE:
                snare[i] += 1
                acc[i] += 0.8
            else:
                acc[i] += 0.3
            continue
        acc[i] += 1.0 + min(max(b - a, 0), 4.0) / 2 + (0.8 if p < 52 else 0)
        for k in range(max(int(np.floor(a)), 0), min(int(np.ceil(b)), n)):
            C[p % 12, k] += min(b, k + 1) - max(a, k)
    return acc, kick, snare, C


def _norm(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0


def beat_scale(notes, beats):
    """(scale, shift, sure): 박을 몇 배로 볼지(0.5 둘씩 묶기, 1, 2 반 박 끼우기), 반 박 밀렸는지."""
    beats = np.asarray(beats, float)
    if len(beats) < 8 or not notes:
        return 1.0, 0.0, 0.0
    n = len(beats)
    acc = _accent(notes, beats, n)[0]
    a = acc.reshape(n, SUB_N)
    on, half = a[:, 0].sum(), a[:, 2].sum()
    tot = a.sum() + 1e-9
    shift = 0.5 if half > on * (1 + SHIFT) and half / tot > 0.25 else 0.0
    if shift:
        beats = fix_beats(beats, 1.0, 0.5)
        n = len(beats)
        a = _accent(notes, beats, n)[0].reshape(n, SUB_N)
    bpm = 60.0 / float(np.median(np.diff(beats)))
    on_b = a[:, 0]
    even, odd = on_b[0::2].sum(), on_b[1::2].sum()
    alt = abs(even - odd) / (even + odd + 1e-9)          # 박이 강·약으로 번갈아 오면 두 배로 잡힌 것
    sub = a[:, 2].sum() / (on_b.sum() + 1e-9)             # 반 박 자리가 박만큼 세면 절반으로 잡힌 것
    mu, sd = TEMPO
    score = {}
    for sc in (0.5, 1.0, 2.0):
        z = (np.log2(bpm * sc) - np.log2(mu)) / sd
        score[sc] = -0.5 * z * z
    score[0.5] += ALT * (alt - 0.25)
    score[2.0] += SUB * (sub - 0.6)
    best = max(score, key=score.get)
    vals = sorted(score.values())
    return best, shift, float(np.clip((vals[-1] - vals[-2]) / 1.0, 0, 1))


FEATS = ("acc", "chg", "kick", "snare", "bass", "long", "rep", "first", "half") + tuple(f"m{m}" for m in METERS)
# 무게: 정하는 곡(짝수)에서 박자·첫 박이 가장 많이 맞게 골랐다(tests/measure_meter.py)
WEIGHTS = {"acc": 0.0, "chg": 0.6, "kick": 1.55, "snare": 0.3, "bass": 0.25, "long": 2.5, "rep": 4.2, "first": 1.5, "half": -0.5,
           "m2": -1.35, "m3": 0.85, "m4": 2.5, "m5": -0.6, "m6": -0.3, "m7": -1.6}


def _signals(notes, beats):
    beats = np.asarray(beats, float)
    n = len(beats)
    acc, kick, snare, C = _accent(notes, beats, n)
    on = acc.reshape(n, SUB_N)[:, 0]
    k = kick.reshape(n, SUB_N)[:, 0]
    sn = snare.reshape(n, SUB_N)[:, 0]
    bass = np.zeros(n)
    long_ = np.zeros(n)
    first = None
    if notes:
        s = _beat_pos([x["s"] for x in notes], beats)
        e = _beat_pos([x["e"] for x in notes], beats)
        for x, a, b in zip(notes, s, e):
            i = int(round(a))
            if abs(a - i) > 0.15 or not 0 <= i < n:
                continue
            first = i if first is None else min(first, i)
            if kind_of(x.get("t", "")) == "drums":
                continue
            if int(x["p"]) < 52:
                bass[i] += 1
            if b - a >= 1.5:
                long_[i] += 1
    nc = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    chg = np.zeros(n)
    chg[1:] = 1 - (nc[:, 1:] * nc[:, :-1]).sum(0)
    chg[C.sum(0) <= 0] = 0
    feat = np.vstack([nc, _norm(on)[None] * 0.5])
    return {"acc": on, "chg": chg, "kick": k, "snare": sn, "bass": bass, "long": long_, "feat": feat, "first": first}


def meter_features(notes, beats, lo=0, hi=None, sig=None):
    """[lo, hi) 박에서 박자·첫 박 후보마다 특징 {(meter, bar): np.array(FEATS)}."""
    sig = sig or _signals(notes, beats)
    n = len(sig["acc"])
    hi = n if hi is None else hi
    idx = np.arange(lo, hi)
    z = {k: _norm(sig[k][idx]) for k in ("acc", "chg", "kick", "snare", "bass", "long")}
    feat = sig["feat"]
    rep = {}
    for m in METERS:
        if hi - lo > 2 * m:
            rep[m] = float(((feat[:, lo:hi - m] * feat[:, lo + m:hi]).sum(0)).mean())
    out = {}
    if not rep:
        return out
    rmean = np.mean(list(rep.values()))
    for m in rep:
        for o in range(m):
            down = (idx - o) % m == 0
            if not down.any() or down.all():
                continue
            f = dict.fromkeys(FEATS, 0.0)
            for k in ("acc", "chg", "kick", "bass", "long"):
                f[k] = z[k][down].mean() - z[k][~down].mean()
            if m % 2 == 0 and sig["snare"][idx].any():
                back = (idx - o) % 2 == 1
                f["snare"] = z["snare"][back].mean() - z["snare"][~back].mean()
            if m in (4, 6):
                mid = (idx - o) % m == m // 2
                f["half"] = (z["chg"][down].mean() - z["chg"][mid].mean()) + (z["acc"][down].mean() - z["acc"][mid].mean())
            f["rep"] = rep[m] - rmean
            f["first"] = 1.0 if sig["first"] is not None and lo == 0 and (sig["first"] - o) % m == 0 else 0.0
            f[f"m{m}"] = 1.0
            out[(m, o)] = np.array([f[k] for k in FEATS])
    return out


def _meter_scores(notes, beats, lo=0, hi=None, sig=None, weights=None):
    w = np.array([(weights or WEIGHTS)[k] for k in FEATS])
    return {c: float(v @ w) for c, v in meter_features(notes, beats, lo, hi, sig).items()}


def find_meter(notes, beats, drums=None) -> dict:
    """음표 → {"meter": 마디의 박 수, "bar": 첫 마디 첫 박의 박 번호(0~meter-1), "scale": 0.5|1|2, "shift": 0|0.5, "sure": 0~1,
    "changes": [{"beat": 박 번호, "meter", "bar"}]}. drums를 주면 notes와 함께 본다. 박 번호와 meter는 scale·shift로 고친 박 기준.
    박이 너무 적거나 음이 없으면 4박, 첫 박 0, 확신 0."""
    notes = list(notes or []) + list(drums or [])
    beats = np.asarray(beats, float)
    base = {"meter": 4, "bar": 0, "scale": 1.0, "shift": 0.0, "sure": 0.0, "changes": []}
    if len(beats) < 8 or not notes:
        return base
    scale, shift, s_sure = beat_scale(notes, beats)
    nb = fix_beats(beats, scale, shift)
    sc = _meter_scores(notes, nb)
    if not sc:
        return dict(base, scale=scale, shift=shift)
    order = sorted(sc, key=sc.get, reverse=True)
    (m, o) = order[0]
    gap = sc[order[0]] - sc[order[1]] if len(order) > 1 else 1.0
    sure = float(np.clip(gap / 0.5, 0, 1))
    changes = _changes(notes, nb, m, o)
    return {"meter": m, "bar": o, "scale": scale, "shift": shift, "sure": round(min(sure, 1.0) * (0.5 + 0.5 * s_sure), 3),
            "changes": changes}


def fix_beats(beats, scale=1.0, shift=0.0):
    """scale·shift를 박 목록에 적용한다(0.5: 하나 걸러, 2: 사이에 반 박을 끼움, shift 0.5: 반 박 늦춤)."""
    b = np.asarray(beats, float)
    if shift:
        b = (b[:-1] + b[1:]) / 2
    if scale == 0.5:
        b = b[::2]
    elif scale == 2.0:
        mid = (b[:-1] + b[1:]) / 2
        b = np.sort(np.concatenate([b, mid]))
    return b


def _changes(notes, beats, m, o, win=32, step=8, cost=1.5):
    """박자가 바뀌는 자리: 창마다 가장 좋은 박자를 비터비로 잇는다(바꾸는 값 cost). 곡 전체 박자와 다른 구간만."""
    n = len(beats)
    if n < 2 * win:
        return []
    starts = list(range(0, n - win + 1, step))
    cands = [(mm, oo) for mm in METERS for oo in range(mm)]
    E = np.full((len(starts), len(cands)), -9.0)
    sig = _signals(notes, beats)
    for i, a in enumerate(starts):
        sc = _meter_scores(notes, beats, a, a + win, sig)
        for j, c in enumerate(cands):
            if c in sc:
                E[i, j] = sc[c]
    home = cands.index((m, o))
    E[:, home] += 0.3
    best = E[0].copy()
    back = np.zeros(E.shape, int)
    for i in range(1, len(starts)):
        j = int(np.argmax(best))
        back[i] = np.where(best >= best[j] - cost, np.arange(len(cands)), j)
        best = np.maximum(best, best[j] - cost) + E[i]
    path = [int(np.argmax(best))]
    for i in range(len(starts) - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    path = path[::-1]
    out = []
    for i in range(1, len(path)):
        if path[i] != path[i - 1] and cands[path[i]][0] != cands[path[i - 1]][0]:
            mm, oo = cands[path[i]]
            out.append({"beat": starts[i] + win // 2, "meter": mm, "bar": oo})
    return out
