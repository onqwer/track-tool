"""음표로 화음을 찾는다(docs/CLOUD_TASKS_6.md M2).

chords.py는 소리의 음이름 분포를 박마다 화음 틀 7가지와 견준다. 여기서는 음표를 쓰므로 다음을 더 본다.
- 화음 밖의 음: 박 위에서 시작하지 않는 짧은 음(지나가는 음, 꾸밈음)은 가볍게, 박에 걸려 이어지는 음(걸린 음)은 조금 가볍게
- 베이스: 박마다 가장 낮은 음. 근음이면 덤, 화음 안의 다른 음이면 자리바꿈으로 적는다
- 조: 조 안의 화음(장조 I ii iii IV V vi vii°, 단조는 화성 단음계의 V와 vii°까지)에 덤
- 바뀌는 자리: 마디 첫 박에서 바뀌는 값은 싸고, 여린박에서는 비싸다
화음 틀은 chords.py의 7가지에 m7b5, dim7, sus2, 6, add9를 더한 12가지다.
값들은 사람이 단 정답(When in Rome, 짝수 곡의 절반)에서 근음과 장·단 일치가 가장 높게 골랐다. tests/measure_harmony.py 참고.
"""
from __future__ import annotations

import numpy as np

from .notation import _beat_pos, _seconds, kind_of

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
# 이름: (음 간격, 조금 불리하게 줄 점수 — 음이 많은 화음이 우연히 이기지 않게)
SHAPES = {"": ((0, 4, 7), 0.0), "m": ((0, 3, 7), 0.0), "7": ((0, 4, 7, 10), 0.03), "maj7": ((0, 4, 7, 11), 0.04),
          "m7": ((0, 3, 7, 10), 0.03), "dim": ((0, 3, 6), 0.04), "sus4": ((0, 5, 7), 0.06),
          "m7b5": ((0, 3, 6, 10), 0.05), "dim7": ((0, 3, 6, 9), 0.05), "sus2": ((0, 2, 7), 0.07),
          "6": ((0, 4, 7, 9), 0.06), "add9": ((0, 2, 4, 7), 0.07)}
BASS = 0.094     # 베이스가 근음일 때
INVERT = 0.06    # 베이스가 근음이 아닌 화음 음일 때
KEYED = 0.084    # 조 안의 화음
CHANGE = (0.031, 0.12, 0.18)   # 바뀌는 값: 마디 첫 박, 마디 가운데(센박), 그 밖의 박
PASSING = 0.75   # 박 위에서 시작하지 않는 짧은 음의 무게
HELD = 0.525     # 앞 박에서 이어져 오는 음의 무게

# 조 안의 화음: (근음 간격, 틀)
DIATONIC = {"major": {(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"), (11, "dim"), (7, "7"), (2, "m7"), (0, "maj7"),
                      (5, "maj7"), (9, "m7"), (4, "m7"), (11, "m7b5")},
            "minor": {(0, "m"), (2, "dim"), (3, ""), (5, "m"), (7, ""), (7, "m"), (8, ""), (10, ""), (11, "dim"), (7, "7"),
                      (11, "dim7"), (2, "m7b5"), (5, "m7"), (8, "maj7"), (3, "maj7")}}


def _templates():
    names, mat, pen, tones = [], [], [], []
    for r in range(12):
        for shape, (steps, p) in SHAPES.items():
            v = np.zeros(12)
            v[[(r + s) % 12 for s in steps]] = 1
            names.append((r, shape))
            mat.append(v / np.linalg.norm(v))
            pen.append(p)
            tones.append({(r + s) % 12 for s in steps})
    return names, np.array(mat), np.array(pen), tones


NAMES_T, TEMPL, PEN, TONES = _templates()


def chord_name(root: int, shape: str, bass: int | None = None) -> str:
    s = NAMES[root % 12] + shape
    return s if bass is None or bass % 12 == root % 12 else s + "/" + NAMES[bass % 12]


def beat_chroma(notes, beats):
    """박마다 음이름 분포(12, 박 수)와 베이스(박 수, 없으면 -1). 드럼은 뺀다."""
    ns = [n for n in notes if kind_of(n.get("t", "")) != "drums" and n.get("e", 0) > n.get("s", 0)]
    if not ns:
        return None, None
    s = _beat_pos([n["s"] for n in ns], beats)
    e = np.maximum(_beat_pos([n["e"] for n in ns], beats), s + 1e-3)
    p = np.array([int(n["p"]) for n in ns])
    nb = max(int(np.ceil(e.max())) + 1, 1)
    C = np.zeros((12, nb))
    low = np.full(nb, 999)
    for i in range(len(p)):
        on_beat = abs(s[i] - round(s[i])) < 0.08
        short = e[i] - s[i] < 0.75
        a0 = max(int(np.floor(s[i] + 1e-6)), 0)
        for b in range(a0, min(int(np.ceil(e[i] - 1e-6)), nb)):
            part = min(e[i], b + 1) - max(s[i], b)
            if part <= 0:
                continue
            w = part
            if b == a0 and not on_beat and short:
                w *= PASSING  # 지나가는 음, 꾸밈음
            elif b > a0:
                w *= HELD     # 앞 박에서 걸려 이어지는 음
            C[p[i] % 12, b] += w
            if part > 0.2 and p[i] < low[b]:
                low[b] = p[i]
    bass = np.where(low < 999, low, -1)
    return C, bass


def find_harmony(notes, beats, bar: int = 0, meter: int = 4, key=None, chroma=None) -> list[dict]:
    """음표 → 화음 구간 [{start, end(초), root 0~11, shape, bass 0~11, name("F/A"), sure 0~1, beats(시작 박, 끝 박)}].
    소리 없는 박은 빠진다.
    key: (으뜸음 0~11, "major"|"minor") 또는 key.find_key의 결과. chroma: 소리의 박마다 음이름 분포(12, 박 수)가 있으면 반쯤 섞는다."""
    beats = np.asarray(beats, float)
    C, bass = beat_chroma(notes, beats)
    if C is None:
        return []
    if chroma is not None:
        X = np.asarray(chroma, float)[:, :C.shape[1]]
        X = np.pad(X, ((0, 0), (0, C.shape[1] - X.shape[1])))
        C = C / (C.sum(0, keepdims=True) + 1e-9) + 0.5 * X / (X.sum(0, keepdims=True) + 1e-9)
    if isinstance(key, dict):
        key = (key["tonic"], key["mode"])
    nb = C.shape[1]
    live = C.sum(0) > 1e-6
    N = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    score = TEMPL @ N - PEN[:, None]
    roots = np.array([r for r, _ in NAMES_T])
    for b in range(nb):
        if bass[b] < 0:
            continue
        pc = bass[b] % 12
        score[roots == pc, b] += BASS
        score[[pc in t and r != pc for (r, _), t in zip(NAMES_T, TONES)], b] += INVERT
    if key is not None:
        t, m = key
        dia = DIATONIC["minor" if m == "minor" else "major"]
        score[[((r - t) % 12, sh) in dia for r, sh in NAMES_T]] += KEYED
    # 비터비: 소리 없는 박은 앞 화음을 이어 간다
    meter = max(int(meter), 1)
    cost = np.array([CHANGE[0] if (b - bar) % meter == 0 else CHANGE[1] if meter % 2 == 0 and (b - bar) % meter == meter // 2
                     else CHANGE[2] for b in range(nb)])
    K = len(NAMES_T)
    best = np.where(live[0], score[:, 0], 0.0)
    back = np.zeros((nb, K), int)
    for b in range(1, nb):
        e = score[:, b] if live[b] else np.zeros(K)
        j = int(np.argmax(best))
        move = best[j] - cost[b]
        back[b] = np.where(best >= move, np.arange(K), j)
        best = np.maximum(best, move) + e
    path = [int(np.argmax(best))]
    for b in range(nb - 1, 0, -1):
        path.append(int(back[b][path[-1]]))
    path = path[::-1]
    out = []
    for b, k in enumerate(path):
        if not live[b]:
            continue
        r, sh = NAMES_T[k]
        bs = int(bass[b] % 12) if bass[b] >= 0 and bass[b] % 12 in TONES[k] else r
        col = np.sort(score[:, b])
        sure = float(np.clip(0.5 + (score[k, b] - col[-2]) / 0.2, 0, 1)) if score[k, b] >= col[-1] - 1e-9 else 0.3
        if out and out[-1]["_k"] == k and out[-1]["_end"] == b and out[-1]["bass"] == bs:
            out[-1]["_end"] = b + 1
            out[-1]["_sure"].append(sure)
        else:
            out.append({"_k": k, "_start": b, "_end": b + 1, "root": r, "shape": sh, "bass": bs, "_sure": [sure]})
    res = []
    for c in out:
        a, z = (float(x) for x in _seconds([c["_start"], c["_end"]], beats))
        res.append({"start": round(a, 3), "end": round(z, 3), "root": c["root"], "shape": c["shape"], "bass": c["bass"],
                    "name": chord_name(c["root"], c["shape"], c["bass"]), "sure": round(float(np.mean(c["_sure"])), 3),
                    "beats": (c["_start"], c["_end"])})
    return res
