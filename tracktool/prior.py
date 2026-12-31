"""음악 규칙으로 음의 그럴듯함 매기기(docs/CLOUD_TASKS_6.md M5).

score_notes(notes, track, key=None, chords=None) → 그 트랙 음마다 로그 승산(진짜 음일 가능성. 0이면 모름, 음수면 가짜 쪽).
PC가 attack.py의 확률(의 로그 승산)에 더해 쓴다. 근거마다 따로 켜고 끈다(use=).

근거(FEATS):
- range  악기의 흔한 음역 밖으로 얼마나 나갔나
- poly   한 트랙이 동시에 낼 수 있는 음 수를 넘었나(목소리 1, 베이스 2, 기타 6, 건반 10)
- span   같은 때 울리는 같은 트랙의 다른 음과 한 손 폭(기타 12, 건반 15반음)보다 멀리 떨어졌나
- key    조 안의 음인가(단조는 자연·화성 단음계)
- chord  그때의 화음 음인가(chords를 줄 때)
- leap   한 음씩 내는 트랙에서 앞뒤 음 모두와 크게 떨어졌나(튀는 음)
- ghost  더 낮은 음의 배음 자리(+12, +19, +24)에 같이 울리고 더 여린가
- leak   다른 트랙에 같은 때 같은 높이의 음이 있나(옆 트랙에서 샌 음)
- octave 같은 트랙에 거의 같은 때(50ms 안) 시작한 한 옥타브 위나 아래 음이 있나(옥타브를 잘못 잡은 음이 원래 음과 함께 남은 꼴)
무게(WEIGHTS)는 POP909(MIT)의 짝수 곡에 가짜 음(옥타브, 5도, 옆 트랙, 배음)을 섞어 로지스틱 회귀로 맞췄다(tests/measure_prior.py).
"""
from __future__ import annotations

import numpy as np

from .notation import COPY, kind_of

FEATS = ("range", "poly", "span", "key", "chord", "leap", "ghost", "leak", "octave")
RANGES = {"bass": (28, 67), "guitar": (40, 88), "keys": (21, 108), "vocals": (45, 84), "treble": (48, 96), "drums": (0, 127)}
POLY = {"bass": 2, "guitar": 6, "keys": 10, "vocals": 1, "treble": 2}
SPAN = {"guitar": 12, "keys": 15}
MONO = {"bass", "vocals", "treble"}
MAJOR = {0, 2, 4, 5, 7, 9, 11}
MINOR = {0, 2, 3, 5, 7, 8, 10, 11}
CHORD_TONES = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
               "dim": (0, 3, 6), "aug": (0, 4, 8), "sus4": (0, 5, 7), "sus2": (0, 2, 7), "hdim7": (0, 3, 6, 10), "dim7": (0, 3, 6, 9)}
WEIGHTS = {"bias": 1.202, "range": -4.293, "poly": -0.166, "span": -1.653, "key": 0.519, "chord": 1.181, "leap": -2.312, "ghost": -0.843,
           "leak": -1.097, "octave": -1.038}
VOCAL = {"vocals", "vocal", "voice", "melody", "lead"}


def _kind(track: str) -> str:
    base = COPY.sub("", str(track)).lower()
    if base in VOCAL:
        return "vocals"
    k = kind_of(track)
    return k if k in RANGES else "treble"


def _key_set(key, notes):
    """key: (으뜸음 0~11, "major"|"minor"), key.find_key의 결과, 또는 None(음표로 어림)."""
    if isinstance(key, dict):
        key = (key["tonic"], key["mode"])
    if key is None:
        from .notation import estimate_key
        f, mode = estimate_key([(n["p"], n["e"] - n["s"]) for n in notes if kind_of(n.get("t", "")) != "drums"])
        major = (f * 7) % 12
        key = ((major + 9) % 12 if mode == "minor" else major, mode)
    t, mode = key
    return {(t + i) % 12 for i in (MINOR if mode == "minor" else MAJOR)}


def _chord_at(chords, t):
    """chords: [{start, end, root, shape|quality}] → 그때의 화음 음이름 모음(없으면 None)."""
    if not chords:
        return None
    for c in chords:
        if c["start"] <= t < c["end"] and c.get("root") is not None:
            shape = str(c.get("shape", c.get("quality", "maj")))
            steps = CHORD_TONES.get(shape) or CHORD_TONES.get({"": "maj", "m": "min", "m7": "min7", "m7b5": "hdim7"}.get(shape, "maj"))
            return {(int(c["root"]) + s) % 12 for s in steps}
    return None


def features(notes, track, key=None, chords=None) -> tuple[list[int], np.ndarray]:
    """track의 음 번호들과 근거 값(음 수, len(FEATS)). notes는 모든 트랙(옆 트랙·배음을 보려고)."""
    idx = [i for i, n in enumerate(notes) if n["t"] == track and n.get("e", 0) > n.get("s", 0)]
    F = np.zeros((len(idx), len(FEATS)))
    if not idx:
        return idx, F
    kind = _kind(track)
    lo, hi = RANGES[kind]
    scale = _key_set(key, notes)
    others = [n for n in notes if n["t"] != track and kind_of(n.get("t", "")) != "drums" and n.get("e", 0) > n.get("s", 0)]
    o_s = np.array([n["s"] for n in others]) if others else np.zeros(0)
    o_e = np.array([n["e"] for n in others]) if others else np.zeros(0)
    o_p = np.array([n["p"] for n in others]) if others else np.zeros(0)
    o_v = np.array([n.get("v", .8) for n in others]) if others else np.zeros(0)
    mine = [notes[i] for i in idx]
    m_s = np.array([n["s"] for n in mine])
    m_e = np.array([n["e"] for n in mine])
    m_p = np.array([n["p"] for n in mine])
    m_v = np.array([n.get("v", .8) for n in mine])
    order = np.argsort(m_s)
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    for k, n in enumerate(mine):
        p, s, e, v = int(n["p"]), n["s"], n["e"], float(n.get("v", .8))
        F[k, 0] = (max(0, lo - p) + max(0, p - hi)) / 12
        together = (m_s < s + 0.03) & (m_e > s + 0.03)  # 이 음이 시작할 때 울리는 같은 트랙 음(자기 포함)
        cnt = int(together.sum())
        F[k, 1] = max(0, cnt - POLY.get(kind, 10)) / max(POLY.get(kind, 10), 1)
        if kind in SPAN:
            near = np.abs(m_p[together] - p)
            near = near[near > 0]
            F[k, 2] = max(0, (near.min() if len(near) else 0) - SPAN[kind]) / 12
        F[k, 3] = 1.0 if p % 12 in scale else 0.0
        tones = _chord_at(chords, s + 0.02)
        F[k, 4] = (1.0 if p % 12 in tones else 0.0) if tones is not None else 0.0
        if kind in MONO:
            r = rank[k]
            prev = m_p[order[r - 1]] if r > 0 else p
            nxt = m_p[order[r + 1]] if r + 1 < len(order) else p
            F[k, 5] = min(abs(p - prev), abs(p - nxt)) / 12
        if len(o_s):
            ov = (o_s < e) & (o_e > s)
            for q, qv in zip(o_p[ov], o_v[ov]):
                if p - q in (12, 19, 24) and qv >= v:
                    F[k, 6] = 1.0
                if q == p:
                    F[k, 7] = 1.0
        # 같은 트랙의 더 낮은 음도 배음의 뿌리가 된다
        ov = (m_s < e) & (m_e > s)
        if any((p - q) in (12, 19, 24) and qv >= v for q, qv in zip(m_p[ov], m_v[ov])):
            F[k, 6] = 1.0
        same = np.abs(m_s - s) < 0.05
        if np.any(np.abs(m_p[same] - p) == 12):
            F[k, 8] = 1.0
    return idx, F


def score_notes(notes, track, key=None, chords=None, use=FEATS, weights=None) -> list[float]:
    """track의 음마다 로그 승산(notes에서 그 트랙 음의 순서대로). use에 없는 근거는 0으로 친다."""
    w = weights or WEIGHTS
    idx, F = features(notes, track, key, chords)
    on = np.array([1.0 if f in use else 0.0 for f in FEATS])
    vec = np.array([w[f] for f in FEATS]) * on
    return [round(float(x), 4) for x in (F @ vec + w["bias"])]
