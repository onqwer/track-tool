"""정리된 음표를 오선 악보(MusicXML 4.0 partwise)로 바꾼다 (docs/CLOUD_TASKS.md F2).

쓰는 법:
    from tracktool import notation
    xml = notation.score_to_musicxml(score.load_score(stems, folder))   # 문자열
    notation.write_musicxml(score_dict, "곡.musicxml")
    problems = notation.check(xml)        # 형식 점검. 빈 목록이면 통과
    parts = notation.read_musicxml(xml)   # 다시 읽기(시험용)

표준 라이브러리(xml.etree)와 numpy만 쓴다. 음표는 F1(tidy.py)이 이미 정리했을 수도 있고 아닐 수도 있어서,
여기서도 박 격자에 최소한으로만 맞춘다(16분음표, 셋잇단이 보이면 셋잇단까지).
"""
from __future__ import annotations

import datetime as _dt
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

DIV = 24  # 4분음표 하나의 칸 수. 16분(6), 8분 셋잇단(8), 16분 셋잇단(4), 32분(3)이 모두 정수
VERSION = "4.0"
DOCTYPE = ('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
           '"http://www.musicxml.org/dtds/partwise.dtd">')
COPY = re.compile(r"-copy\d+$")

# 트랙 이름 → 악보 종류
KEYS = {"keys", "piano", "digital-piano", "organ", "harpsichord", "harp"}
GUITARS = {"guitar", "acoustic-guitar", "electric-guitar", "dobro"}
BASSES = {"bass", "double-bass"}
DRUMS = {"drums", "kick", "snare", "hh", "toms", "percussion", "congas", "tambourine", "triangle"}
WIDE = 0.1  # 음의 이만큼이 낮은음자리, 이만큼이 높은음자리면 두 단
LOW = {"cello", "trombone", "bassoon", "tuba", "timpani"}

# GM 드럼 번호 → (적는 음, 옥타브, 머리 모양, 손/발: 1=손 위로, 2=발 아래로, 이름)
GM_DRUMS = {
    35: ("E", 4, "normal", 2, "Acoustic Bass Drum"), 36: ("F", 4, "normal", 2, "Bass Drum 1"),
    37: ("C", 5, "x", 1, "Side Stick"), 38: ("C", 5, "normal", 1, "Acoustic Snare"), 39: ("C", 5, "x", 1, "Hand Clap"),
    40: ("C", 5, "normal", 1, "Electric Snare"), 41: ("G", 4, "normal", 1, "Low Floor Tom"),
    42: ("G", 5, "x", 1, "Closed Hi-Hat"), 43: ("A", 4, "normal", 1, "High Floor Tom"),
    44: ("D", 4, "x", 2, "Pedal Hi-Hat"), 45: ("D", 5, "normal", 1, "Low Tom"),
    46: ("G", 5, "circle-x", 1, "Open Hi-Hat"), 47: ("D", 5, "normal", 1, "Low-Mid Tom"),
    48: ("E", 5, "normal", 1, "Hi-Mid Tom"), 49: ("A", 5, "x", 1, "Crash Cymbal 1"),
    50: ("E", 5, "normal", 1, "High Tom"), 51: ("F", 5, "x", 1, "Ride Cymbal 1"),
    52: ("B", 5, "x", 1, "Chinese Cymbal"), 53: ("F", 5, "diamond", 1, "Ride Bell"),
    54: ("E", 5, "x", 1, "Tambourine"), 55: ("B", 5, "x", 1, "Splash Cymbal"),
    56: ("E", 5, "triangle", 1, "Cowbell"), 57: ("B", 5, "x", 1, "Crash Cymbal 2"),
    59: ("F", 5, "x", 1, "Ride Cymbal 2"),
}
OTHER_DRUM = ("C", 5, "normal", 1, "Percussion")

SHARP = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
SHARP_ALT = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
FLAT = ["C", "D", "D", "E", "E", "F", "G", "G", "A", "A", "B", "B"]
FLAT_ALT = [0, -1, 0, -1, 0, 0, -1, 0, -1, 0, -1, 0]
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Kessler 조성 윤곽(공개된 실험값)
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# 음표 값: (칸 수, type, 점 수, 셋잇단 여부)
VALUES = [(96, "whole", 0, 0), (72, "half", 1, 0), (48, "half", 0, 0), (36, "quarter", 1, 0), (24, "quarter", 0, 0),
          (18, "eighth", 1, 0), (16, "quarter", 0, 1), (12, "eighth", 0, 0), (9, "16th", 1, 0), (8, "eighth", 0, 1),
          (6, "16th", 0, 0), (4, "16th", 0, 1), (3, "32nd", 0, 0), (2, "32nd", 0, 1)]


@lru_cache(maxsize=None)
def split_value(n: int) -> tuple:
    """길이 n칸을 붙임줄로 이을 음표 값들로. 가장 적은 개수, 같으면 셋잇단이 적은 쪽. 못 나누면 ()"""
    if n == 0:
        return ()
    best = None
    for v in VALUES:
        if v[0] <= n:
            rest = split_value(n - v[0])
            if n - v[0] and not rest:
                continue
            cand = (v,) + rest
            score = (len(cand), sum(x[3] for x in cand))
            if best is None or score < best[0]:
                best = (score, cand)
    return best[1] if best else ()


def split_at(t: int, n: int) -> tuple:
    """자리 t(칸)에서 시작하는 길이 n칸을 음표 값들로. 셋잇단 자리에서 시작하거나 끝나면 그 박과 반 박에서 끊어
    셋잇단끼리 짝이 맞게 한다(1/3에서 5/6까지는 그냥 8분음표가 아니라 셋잇단 4+8칸)."""
    e, half, third = t + n, DIV // 2, DIV // 3
    off = lambda x: x % 3 != 0  # noqa: E731
    if n <= 0 or not (off(t) or off(e)):
        return split_value(n)
    cut = (t // DIV + 1) * DIV if off(t) else e // DIV * DIV
    if t < cut < e:
        return split_at(t, cut - t) + split_at(cut, e - cut)
    if t % third or e % third:   # 1/6·5/6 자리: 반 박마다 셋으로 나눈 것으로 적는다
        cut = (t // half + 1) * half
        if cut < e:
            return split_at(t, cut - t) + split_at(cut, e - cut)
    return split_value(n)


def kind_of(track: str, pitches=()) -> str:
    base = COPY.sub("", str(track))
    known = DRUMS | KEYS | GUITARS | BASSES | LOW
    if base not in known:  # other-ai-piano → piano, piano-pick → piano
        m = re.fullmatch(r".+-ai-(?!rest)(.+)", base)
        base = m[1] if m else base
        while base not in known and "-" in base:
            base = base.rsplit("-", 1)[0]
    if base in DRUMS:
        return "drums"
    if base in KEYS:
        return "keys"
    if base in GUITARS:
        return "guitar"
    if base in BASSES:
        return "bass"
    if base in LOW:
        return "low"
    p = np.asarray(pitches, float)
    if "vocal" not in base and len(p) and (p < 53).mean() >= WIDE and (p >= 64).mean() >= WIDE:
        return "keys"   # 낮은음과 높은음을 두루 쓰는 신스 따위는 두 단에 적어야 덧줄이 쌓이지 않는다
    if len(p) and float(np.median(p)) < 55:
        return "low"
    return "treble"


def part_name(track: str) -> str:
    base = COPY.sub("", str(track))
    try:
        from .separate import STEM_KO
        name = STEM_KO.get(base, base)
    except Exception:  # 무거운 모듈을 못 읽어도 이름만 영어로
        name = base
    m = COPY.search(str(track))
    return f"{name} {m.group(0)[5:]}" if m else name


def estimate_key(notes) -> tuple[int, str]:
    """음 길이로 무게를 준 음이름 분포를 조성 윤곽과 견준다 → (조표 샵 수(음수는 플랫), 'major'|'minor')."""
    hist = np.zeros(12)
    for p, d in notes:
        hist[int(p) % 12] += max(float(d), 1e-3)
    if hist.sum() <= 0:
        return 0, "major"
    best = (-9.0, 0, "major")
    for i in range(12):
        for prof, mode in ((MAJOR, "major"), (MINOR, "minor")):
            r = float(np.corrcoef(np.roll(prof, i), hist)[0, 1]) if hist.std() > 0 else 0.0
            if r > best[0]:
                best = (r, i, mode)
    _, tonic, mode = best
    major_tonic = tonic if mode == "major" else (tonic + 3) % 12
    fifths = (major_tonic * 7) % 12
    return (fifths - 12 if fifths > 6 else fifths), mode


def parse_key(key) -> tuple[int, str] | None:
    """'C 장조', 'A minor', 'Bb major', (-2, 'major'), -2 같은 것을 (fifths, mode)로."""
    if key is None:
        return None
    if isinstance(key, (tuple, list)):
        return int(key[0]), str(key[1]) if len(key) > 1 else "major"
    if isinstance(key, (int, np.integer)):
        return int(key), "major"
    m = re.match(r"\s*([A-Ga-g])([#b♯♭]?)\s*(.*)", str(key))
    if not m:
        return None
    pc = (STEP[m.group(1).upper()] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m.group(2), 0)) % 12
    rest = m.group(3).strip().lower()
    minor = rest == "m" or any(w in rest for w in ("minor", "단조", "min"))
    major_pc = (pc + 3) % 12 if minor else pc
    fifths = (major_pc * 7) % 12
    return (fifths - 12 if fifths > 6 else fifths), "minor" if minor else "major"


# ---------------------------------------------------------------- 박 격자에 맞추기
def _beat_pos(t, beats):
    """초 → 박 번호(소수). 박 밖은 처음·끝 박 간격으로 늘인다. 박이 없으면 120bpm."""
    t = np.asarray(t, dtype=float)
    b = np.asarray(beats, dtype=float)
    if len(b) < 2:
        return t / 0.5
    idx = np.arange(len(b), dtype=float)
    out = np.interp(t, b, idx)
    lo, hi = t < b[0], t > b[-1]
    out[lo] = (t[lo] - b[0]) / (b[1] - b[0])
    out[hi] = len(b) - 1 + (t[hi] - b[-1]) / (b[-1] - b[-2])
    return out


def _seconds(pos, beats):
    """박 번호 → 초(_beat_pos의 역)."""
    pos = np.asarray(pos, dtype=float)
    b = np.asarray(beats, dtype=float)
    if len(b) < 2:
        return pos * 0.5
    idx = np.arange(len(b), dtype=float)
    out = np.interp(pos, idx, b)
    lo, hi = pos < 0, pos > len(b) - 1
    out[lo] = b[0] + pos[lo] * (b[1] - b[0])
    out[hi] = b[-1] + (pos[hi] - len(b) + 1) * (b[-1] - b[-2])
    return out


def pick_grid(pos) -> int:
    """한 박을 몇 칸으로 나눌지: 4(16분) 또는 12(16분+셋잇단). 셋잇단 자리에 또렷이 모여 있을 때만 12."""
    pos = np.asarray(pos, dtype=float)
    if len(pos) == 0:
        return 4
    e4 = np.abs(pos * 4 - np.round(pos * 4)) / 4
    e3 = np.abs(pos * 3 - np.round(pos * 3)) / 3
    triplet = (e4 > 0.04) & (e3 < 0.02)
    return 12 if triplet.mean() > 0.05 and np.minimum(e4, e3).mean() < 0.03 else 4


def _on(x, n) -> bool:
    return abs(x * n - round(x * n)) < 1e-3


def _sixth(pos) -> bool:
    """드럼이 박을 여섯으로 나눈 자리(1/6, 5/6)를 쓰는가: 16분도 셋잇단도 아닌 타점의 절반 이상이 그 자리에 또렷하다."""
    x = np.asarray(pos, float)
    e = {n: np.abs(x * n - np.round(x * n)) / n for n in (3, 4, 6)}
    off = (e[4] > 0.04) & (e[3] > 0.04)
    return off.sum() >= 8 and (e[6][off] < 0.02).mean() > 0.5


def beat_grids(pos, sixth: bool = False) -> dict:
    """박마다 몇 칸으로 나눌지: {박 번호: 3 또는 4}. 없는 박은 4.
    pos: [(자리(박 번호, 소수), 확정 여부)]. 확정된 자리(tidy가 준 q)는 그 자리가 셋잇단(1/3)인지 16분(1/4)인지가 표가 되고,
    확정되지 않은 자리는 셋잇단 자리에 또렷이 가까울 때만(pick_grid와 같은 기준) 표가 된다. 셋잇단 표가 있는 박만 3,
    16분 표도 함께 있으면 둘 다(12: 셋잇단 자리와 16분 자리). sixth면 1/6·5/6 자리가 있는 박은 6(16분과 함께면 24)."""
    votes, six = {}, set()
    for x, sure in pos:
        k = int(np.floor(x + 1 / 24))
        if sure:
            t3, t4 = _on(x, 3) and not _on(x, 4), _on(x, 4) and not _on(x, 3)
        else:
            e4 = abs(x * 4 - round(x * 4)) / 4
            e3 = abs(x * 3 - round(x * 3)) / 3
            t3, t4 = e4 > 0.04 and e3 < 0.02, e3 > 0.04 and e4 < 0.02
        if sixth and abs(x * 6 - round(x * 6)) / 6 < 0.02 and min(abs(x * n - round(x * n)) / n for n in (3, 4)) > 0.04:
            six.add(k)
        if t3 or t4:
            v = votes.setdefault(k, [0, 0])
            v[0 if t3 else 1] += 2 if sure else 1
    got = {k: (12 if b else 3) for k, (a, b) in votes.items() if a}
    return got | {k: (24 if votes.get(k, [0, 0])[1] else 6) for k in six}


def _snap(x, grids, rest=4):
    """자리 x(박 번호) → 그 박의 격자에서 가장 가까운 칸(박 번호). 12는 셋잇단과 16분 자리를 함께 쓰는 박(1/12 칸은 아님).
    표가 없는 박은 rest."""
    k = int(np.floor(x + 1 / 24))
    g = grids.get(k, rest)
    if g in (12, 24):
        return min((k + round((x - k) * n) / n for n in ((3, 4) if g == 12 else (6, 4))), key=lambda y: abs(y - x))
    return k + round((x - k) * g) / g


def late(pos, step: float) -> float:
    """트랙의 음이 뜻한 16분 자리보다 고르게 늦게 잡힌 만큼(초). 늦지 않았거나 알 수 없으면 0. pos: 박 번호(소수), step: 한 박(초).

    음들이 16분 자리 뒤 같은 곳에 모여 있고(위상), 그만큼 당기면 박과 반 박에 더 잘 놓일 때만 늦은 것으로 본다.
    20ms 아래는 가장 가까운 자리가 바뀌지 않으므로 두고, 16분의 3/4나 0.1초를 넘으면 앞선 것과 구별되지 않아 두고 간다."""
    x, cell = np.asarray(pos, float), step / 4
    if len(x) < 24 or cell <= 0:
        return 0.0
    z = np.exp(2j * np.pi * x * 4).mean()
    d = float(np.angle(z) / (2 * np.pi) % 1) * cell
    if abs(z) < 0.3 or not 0.02 <= d <= min(0.1, cell * 0.75):
        return 0.0

    def fit(d):
        y = (x - d / step) * 4
        k = np.round(y)
        w = np.array([.4, .125, .3, .125])[k.astype(int) % 4]
        return np.log(w * np.exp(-.5 * ((y - k) * cell / .02) ** 2) / (.02 * np.sqrt(2 * np.pi)) * step + .05).mean()
    return d if fit(d) > fit(0) + 0.05 else 0.0


def on_time(score: dict) -> dict:
    """악보로 옮기기 전에: 음표 찾기가 늘 늦게 잡는 트랙(베이스, 노래)을 그만큼 당긴 자료. 저장된 음표는 그대로 둔다.
    "at"은 당긴 뒤의 시작(초)으로, 나중에 같은 자리로 모인 잇단 음을 가를 때 쓴다."""
    beats = score.get("beats") or []
    if len(beats) < 3:
        return score
    step, back = float(np.median(np.diff(beats))), {}
    for t in {n["t"] for n in score["notes"]} - set(score.get("made") or []):
        if kind_of(t) != "drums":
            back[t] = late(_beat_pos([n["s"] for n in score["notes"] if n["t"] == t], beats), step)
    return score | {"notes": [n | {"s": n["s"] - back.get(n["t"], 0), "e": n["e"] - back.get(n["t"], 0), "at": n["s"] - back.get(n["t"], 0)}
                              for n in score["notes"]]}


def _apart(idx, at, start, end, grids, rest, origin) -> None:
    """한 번에 한 음만 내는 악기에서 잇달아 낸 두 음이 같은 칸에 놓였으면, 빈 옆 칸으로 하나를 옮긴다(화음으로 적히지 않게).
    at: 소리의 자리(칸). 옆 칸이 다 차 있으면 그대로 둔다."""
    for j in range(1, len(idx)):
        a, b = idx[j - 1], idx[j]
        if start[b] != start[a] or at[b] - at[a] < 2.4:   # 한 박의 1/10 안이면 함께 낸 음
            continue
        cell = 8 if grids.get(int(start[a] // DIV + origin), rest) == 3 else DIV // 4
        before = max([start[i] for i in idx[:j - 1]], default=-1)
        after = min([start[i] for i in idx[j + 1:]], default=1 << 30)
        moves = [(abs(s - at[i]), i, s) for i, s, ok in ((a, start[a] - cell, start[a] - cell > before), (b, start[b] + cell, start[b] + cell < after))
                 if ok and s >= 0]
        if moves:
            _, i, s = min(moves)
            start[i], end[i] = s, max(end[i], s + cell)
            end[a] = min(end[a], start[b])


def build(notes, beats, bar: int = 0, meter: int = 4, tracks=None, key=None, grid: int | str = "auto",
          title: str = "Track Tool", easy: bool = False) -> dict:
    """음표 → 악보 자료. 길이·자리는 모두 DIV(4분음표=24) 칸, 첫 마디 첫 박이 0.
    easy면 사람이 적는 악보처럼 다듬는다(_plain): 뽑힌 길이를 그대로 옮기면 짧은 쉼표와 갈라진 성부가 쌓여 읽을 수 없다."""
    meter = int(meter or 4)
    notes = [n for n in notes if n.get("e", 0) > n.get("s", 0) - 1e-9]
    order = list(tracks or [])
    for n in notes:
        if n["t"] not in order:
            order.append(n["t"])
    s_pos = _beat_pos([n["s"] for n in notes], beats) if notes else np.zeros(0)
    e_pos = _beat_pos([n["e"] for n in notes], beats) if notes else np.zeros(0)
    # tidy가 박 자리에 놓은 음(q: 정리한 박 기준의 박 번호, ql: 길이)은 그 자리를 그대로 쓴다
    low = min(0.0, float(s_pos.min()) if len(s_pos) else 0.0)  # 첫 마디는 소리 시각으로 정한다(지금까지와 같게)
    rest = 12 if grid == "auto" and pick_grid(s_pos) == 12 else 4  # 곡 전체에 셋잇단이 또렷하면 표 없는 박도 둘 다 쓴다
    sure = np.array([isinstance(n.get("q"), (int, float)) for n in notes], bool)
    sure_end = np.array([sure[i] and isinstance(n.get("ql"), (int, float)) for i, n in enumerate(notes)], bool)
    for i, n in enumerate(notes):
        if sure[i]:
            s_pos[i] = float(n["q"])
            if sure_end[i]:
                e_pos[i] = float(n["q"]) + float(n["ql"])
    low = min(low, float(s_pos.min()) if len(s_pos) else 0.0)
    origin = bar - meter * int(np.ceil((bar - low) / meter - 1e-9))  # 첫 음보다 앞에 오는 마디 첫 박
    if grid == "auto":
        # 박마다(트랙마다) 격자를 고른다: 16분 곡 사이의 셋잇단 박도 셋잇단으로 남는다
        g = rest
        start, end = np.zeros(len(notes), int), np.zeros(len(notes), int)
        for t in order:
            idx = [i for i, n in enumerate(notes) if n["t"] == t]
            grids = beat_grids([(s_pos[i], sure[i]) for i in idx] + [(e_pos[i], True) for i in idx if sure_end[i]],
                               kind_of(t) == "drums" and _sixth([s_pos[i] for i in idx]))
            if grids:
                g = 12
            for i in idx:
                a = _snap(s_pos[i], grids, rest)
                b = _snap(e_pos[i], grids, rest)
                if b <= a:  # 가장 짧아도 그 박의 한 칸
                    b = a + 1 / min(grids.get(int(np.floor(a + 1 / 24)), rest), 4)
                start[i], end[i] = round((a - origin) * DIV), round((b - origin) * DIV)
            if easy and ("vocal" in str(t) or kind_of(t) == "bass"):
                at = {i: float(x - origin) * DIV for i, x in zip(idx, _beat_pos([notes[i].get("at", notes[i]["s"]) for i in idx], beats))}
                _apart(sorted(idx, key=lambda i: (at[i], notes[i]["p"])), at, start, end, grids, rest, origin)
        unit = DIV // 4 if g == 4 else 4
    else:
        g = int(grid)
        unit = DIV // g
        start = (np.round((s_pos - origin) * g) * unit).astype(int)
        end = (np.round((e_pos - origin) * g) * unit).astype(int)
        end = np.maximum(end, start + unit)
    bpm = 60.0 / float(np.median(np.diff(beats))) if len(beats) > 1 else 120.0
    pitched = [(n["p"], end[i] - start[i]) for i, n in enumerate(notes) if kind_of(n["t"]) != "drums"]
    k = parse_key(key) or estimate_key(pitched)
    parts = []
    for ti, t in enumerate(order):
        idx = [i for i, n in enumerate(notes) if n["t"] == t]
        kind = kind_of(t, [notes[i]["p"] for i in idx])
        items = [(int(notes[i]["p"]), int(start[i]), int(end[i] - start[i]), float(notes[i].get("v", 0.8))) for i in idx]
        if easy:
            items = _plain(items, kind, one="vocal" in str(t))
        elif kind == "drums":
            items = _drum_lengths(items, unit, meter * DIV)
        parts.append({"id": f"P{ti + 1}", "track": t, "name": part_name(t), "kind": kind,
                      "notes": _voices(items, kind, easy)})
    m_len = meter * DIV
    last = max([n["start"] + n["dur"] for p in parts for n in p["notes"]] or [m_len])
    return {"title": title, "divisions": DIV, "meter": meter, "measure": m_len, "measures": max(1, -(-last // m_len)),
            "origin": origin, "grid": g, "key": k, "tempo": round(bpm, 1), "beats": list(map(float, beats)), "parts": parts}


def _drum_lengths(items, unit, m_len):
    """드럼 타점은 길이가 의미 없다: 같은 손/발의 다음 타점까지(최대 한 박, 마디 끝까지) 늘여 읽기 쉽게."""
    out = []
    for limb in (1, 2):
        mine = sorted((x for x in items if GM_DRUMS.get(x[0], OTHER_DRUM)[3] == limb), key=lambda x: x[1])
        starts = sorted({x[1] for x in mine})
        for p, s, d, v in mine:
            nxt = next((u for u in starts if u > s), s + DIV)
            out.append((p, s, max(unit, min(nxt - s, DIV, (s // m_len + 1) * m_len - s)), v))
    return out


def _plain(items, kind, one=False):
    """읽기 쉬운 음 길이로. 시작 자리와 높이는 바꾸지 않는다(같은 자리의 같은 음은 하나로).

    드럼: 손과 발을 한 성부에, 길이는 다음 타점이나 박 끝까지.
    다른 악기: 한 단에 성부는 둘까지. 함께 시작한 음은 길이를 맞춰 화음으로, 다음 음까지 살짝 겹치면 거기서 끊고, 한 박 넘게 이어지는
    음만 둘째 성부로 보낸다. 음 사이의 짧은 틈은 쉼표로 적지 않고 잇는다. one(보컬)과 베이스는 늘 한 성부."""
    hit = {}
    for p, s, d, v in items:
        staff = 2 if kind == "keys" and p < 60 else 1
        old = hit.setdefault(staff, {}).setdefault(s, {}).get(p)
        hit[staff][s][p] = (max(d, old[0]), max(v, old[1])) if old else (d, v)
    out = []
    for at in hit.values():
        starts = sorted(at)
        if kind == "drums":
            for s, n in zip(starts, starts[1:] + [1 << 30]):
                d = min(n, (s // DIV + 1) * DIV) - s
                d = split_at(s, d)[0][0]   # 타악기는 붙임줄로 잇지 않는다
                out += [(p, s, d, v) for p, (_, v) in at[s].items()]
            continue
        first, busy = [], 0    # 첫 성부의 [시작, {음: (길이, 세기)}], 둘째 성부가 비는 칸
        for s, n in zip(starts, starts[1:] + [1 << 30]):
            held = {p: x for p, x in at[s].items() if s + x[0] - n >= DIV}
            if held and busy <= s and not one and kind != "bass":
                d = max(x[0] for x in held.values())
                busy = s + d
                out += [(p, s, d, v) for p, (_, v) in held.items()]
                rest = {p: x for p, x in at[s].items() if p not in held}
            else:
                rest = at[s]
            if rest:
                first.append((s, rest))
        for (s, ps), n in zip(first, [x[0] for x in first[1:]] + [1 << 30]):
            d = min(max(x[0] for x in ps.values()), n - s)
            gap = n - s - d
            if gap <= DIV // 4 or gap <= DIV // 2 and d >= gap:
                d = n - s
            else:
                for cell in (DIV, DIV // 2):   # 쉼표가 박이나 반 박에서 시작하게
                    more = -(s + d) % cell
                    if more <= DIV // 4 and more <= gap:
                        d += more
                        break
            out += [(p, s, d, v) for p, (_, v) in ps.items()]
    return sorted(out, key=lambda x: (x[1], x[0]))


def _voices(items, kind, easy=False):
    """같은 자리·같은 길이 음은 화음, 겹치는 음은 다른 성부. 성부 번호는 단 1: 1~4…, 단 2: 5~."""
    groups = {}
    for p, s, d, v in items:
        if kind == "keys":
            staff = 1 if p >= 60 else 2
        else:
            staff = 1
        limb = 1 if kind == "drums" and easy else GM_DRUMS.get(p, OTHER_DRUM)[3] if kind == "drums" else 0
        groups.setdefault((staff, limb, s, d), {}).setdefault(p, v)
    placed = []
    free = {}  # (staff, limb) → [성부마다 비는 칸]
    for (staff, limb, s, d) in sorted(groups, key=lambda g: (g[0], g[1], g[2], -g[3])):
        lanes = free.setdefault((staff, limb), [])
        lane = next((i for i, f in enumerate(lanes) if f <= s), None)
        if lane is None:
            lanes.append(0)
            lane = len(lanes) - 1
        lanes[lane] = s + d
        placed.append((staff, limb, lane, s, d))
    # 성부 번호: 첫 묶음(단 1 / 손)은 1부터, 둘째 묶음(단 2 / 발)은 5부터(성부가 4개를 넘으면 그 뒤부터)
    first = (1, 1) if kind == "drums" else (1, 0)
    base = {first: 1}
    for key in sorted(free):
        if key != first:
            base[key] = max(5, 1 + len(free.get(first, [])))
    out = []
    for staff, limb, lane, s, d in placed:
        for p, v in sorted(groups[(staff, limb, s, d)].items()):
            out.append({"p": p, "start": s, "dur": d, "staff": staff, "voice": base[(staff, limb)] + lane, "v": v})
    return out


def to_seconds(model: dict, start: int, dur: int) -> tuple[float, float]:
    """악보 칸 → (시작 초, 끝 초). 다시 연주할 때 쓴다."""
    a = model["origin"] + start / DIV
    b = model["origin"] + (start + dur) / DIV
    s, e = _seconds([a, b], model["beats"])
    return float(s), float(e)


# ---------------------------------------------------------------- MusicXML 쓰기
def _sub(parent, tag, text=None, **attr):
    el = ET.SubElement(parent, tag, {k.rstrip("_").replace("_", "-"): str(v) for k, v in attr.items()})
    if text is not None:
        el.text = str(text)
    return el


def _spell(p: int, fifths: int):
    pc, octave = p % 12, p // 12 - 1
    step, alt = (FLAT[pc], FLAT_ALT[pc]) if fifths < 0 else (SHARP[pc], SHARP_ALT[pc])
    return step, alt, octave


def _shift(kind):
    """적는 음 = 소리 음 + 이만큼(반음). 기타·베이스는 한 옥타브 올려 적는다."""
    return 12 if kind in ("guitar", "bass") else 0


def to_musicxml(model: dict) -> str:
    root = ET.Element("score-partwise", version=VERSION)
    _sub(_sub(root, "work"), "work-title", model.get("title", "Track Tool"))
    ident = _sub(root, "identification")
    enc = _sub(ident, "encoding")
    _sub(enc, "software", "Track Tool notation.py")
    _sub(enc, "encoding-date", _dt.date.today().isoformat())
    plist = _sub(root, "part-list")
    for part in model["parts"]:
        sp = _sub(plist, "score-part", id=part["id"])
        _sub(sp, "part-name", part["name"])
        if part["kind"] == "drums":
            used = sorted({n["p"] for n in part["notes"]})
            for p in used:
                _sub(_sub(sp, "score-instrument", id=f"{part['id']}-I{p}"), "instrument-name", GM_DRUMS.get(p, OTHER_DRUM)[4])
            for p in used:
                mi = _sub(sp, "midi-instrument", id=f"{part['id']}-I{p}")
                _sub(mi, "midi-channel", 10)
                _sub(mi, "midi-unpitched", p + 1)
    fifths, mode = model["key"]
    m_len, total = model["measure"], model["measures"]
    for pi, part in enumerate(model["parts"]):
        pe = _sub(root, "part", id=part["id"])
        kind, shift = part["kind"], _shift(part["kind"])
        staves = 2 if kind == "keys" else 1
        by_voice = {}
        for n in part["notes"]:
            by_voice.setdefault((n["staff"], n["voice"]), []).append(n)
        lanes = sorted(by_voice)
        chunks = {lane: _cut(by_voice.get(lane, []), m_len, total) for lane in lanes}
        for m in range(total):
            me = _sub(pe, "measure", number=m + 1)
            if m == 0:
                at = _sub(me, "attributes")
                _sub(at, "divisions", DIV)
                ke = _sub(at, "key")
                _sub(ke, "fifths", 0 if kind == "drums" else fifths)
                _sub(ke, "mode", mode)
                ti = _sub(at, "time")
                _sub(ti, "beats", model["meter"])
                _sub(ti, "beat-type", 4)
                if staves == 2:
                    _sub(at, "staves", 2)
                    _sub(at, "part-symbol", "brace")
                for st, (sign, line, oc) in enumerate(_clefs(kind), 1):
                    c = _sub(at, "clef", number=st) if staves == 2 else _sub(at, "clef")
                    _sub(c, "sign", sign)
                    if line:
                        _sub(c, "line", line)
                    if oc:
                        _sub(c, "clef-octave-change", oc)
                if shift:
                    tr = _sub(at, "transpose")
                    _sub(tr, "diatonic", 0)
                    _sub(tr, "chromatic", 0)
                    _sub(tr, "octave-change", -shift // 12)
                if pi == 0:
                    d = _sub(me, "direction", placement="above")
                    mt = _sub(_sub(d, "direction-type"), "metronome")
                    _sub(mt, "beat-unit", "quarter")
                    _sub(mt, "per-minute", f"{model['tempo']:g}")
                    _sub(d, "sound", tempo=f"{model['tempo']:g}")
            for li, lane in enumerate(_shown(lanes, chunks, m, staves)):
                if li:
                    _sub(_sub(me, "backup"), "duration", m_len)
                staff, voice = lane
                events = chunks.get(lane, [[]] * total)[m]
                if not events:  # 빈 마디: 그 단의 첫 성부에 온마디 쉼표
                    ne = _sub(me, "note")
                    _sub(ne, "rest", measure="yes")
                    _sub(ne, "duration", m_len)
                    _sub(ne, "voice", voice)
                    if staves == 2:
                        _sub(ne, "staff", staff)
                    continue
                for ev in events:
                    _write_events(me, ev, part, kind, shift, fifths, staves, staff, voice)
        bl = _sub(pe[-1], "barline", location="right")
        _sub(bl, "bar-style", "light-heavy")
    body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n{DOCTYPE}\n{body}\n'


def _shown(lanes, chunks, m, staves):
    """이 마디에 적을 (단, 성부): 음이 있는 성부. 단에 음이 하나도 없으면 그 단의 첫 성부(쉼표)."""
    out = []
    for st in range(1, staves + 1):
        mine = [ln for ln in lanes if ln[0] == st]
        busy = [ln for ln in mine if chunks[ln][m]]
        out += busy or [mine[0] if mine else (st, 1 if st == 1 else 5)]
    return out


def _clefs(kind):
    return {"keys": [("G", 2, 0), ("F", 4, 0)], "guitar": [("G", 2, -1)], "bass": [("F", 4, -1)],
            "low": [("F", 4, 0)], "drums": [("percussion", 0, 0)]}.get(kind, [("G", 2, 0)])


def _cut(groups, m_len, total):
    """한 성부의 음 → 마디마다 [(시작, 길이, [음], 붙임 시작, 붙임 끝)]과 그 사이 쉼표(None)."""
    by_m = [[] for _ in range(total)]
    chords = {}
    for n in groups:
        chords.setdefault((n["start"], n["dur"]), []).append(n["p"])
    for (s, d), ps in sorted(chords.items()):
        a, e = s, s + d
        while a < e:
            m = a // m_len
            b = min(e, (m + 1) * m_len)
            by_m[m].append([a - m * m_len, b - a, sorted(ps), b < e, a > s])
            a = b
    out = []
    for m in range(total):
        evs, cur = [], 0
        for ev in sorted(by_m[m]):
            if ev[0] > cur:
                evs.append([cur, ev[0] - cur, None, False, False])
            evs.append(ev)
            cur = ev[0] + ev[1]
        if evs and cur < m_len:
            evs.append([cur, m_len - cur, None, False, False])
        out.append(evs)
    return out


def _write_events(me, ev, part, kind, shift, fifths, staves, staff, voice):
    start, dur, pitches, tie_out, tie_in = ev
    pieces = split_at(start, dur)
    for k, (d, typ, dots, trip) in enumerate(pieces):
        first, last = k == 0, k == len(pieces) - 1
        for ci, p in enumerate(pitches or [None]):
            ne = _sub(me, "note")
            if ci:
                _sub(ne, "chord")
            if p is None:
                _sub(ne, "rest")
            elif kind == "drums":
                step, octv, head, limb, _ = GM_DRUMS.get(p, OTHER_DRUM)
                u = _sub(ne, "unpitched")
                _sub(u, "display-step", step)
                _sub(u, "display-octave", octv)
            else:
                step, alt, octv = _spell(p + shift, fifths)
                pe = _sub(ne, "pitch")
                _sub(pe, "step", step)
                if alt:
                    _sub(pe, "alter", alt)
                _sub(pe, "octave", octv)
            _sub(ne, "duration", d)
            stop = p is not None and (tie_in or not first)
            begin = p is not None and (tie_out or not last)
            if stop:
                _sub(ne, "tie", type="stop")
            if begin:
                _sub(ne, "tie", type="start")
            if p is not None and kind == "drums":
                _sub(ne, "instrument", id=f"{part['id']}-I{p}")
            _sub(ne, "voice", voice)
            _sub(ne, "type", typ)
            for _ in range(dots):
                _sub(ne, "dot")
            if trip:
                tm = _sub(ne, "time-modification")
                _sub(tm, "actual-notes", 3)
                _sub(tm, "normal-notes", 2)
            if kind == "drums" and p is not None:
                _sub(ne, "stem", "up" if GM_DRUMS.get(p, OTHER_DRUM)[3] == 1 else "down")
                if GM_DRUMS.get(p, OTHER_DRUM)[2] != "normal":
                    _sub(ne, "notehead", GM_DRUMS.get(p, OTHER_DRUM)[2])
            if staves == 2:
                _sub(ne, "staff", staff)
            if stop or begin:
                no = _sub(ne, "notations")
                if stop:
                    _sub(no, "tied", type="stop")
                if begin:
                    _sub(no, "tied", type="start")


def score_to_musicxml(score: dict, key=None, grid="auto", title="Track Tool", easy=False) -> str:
    """score.load_score()의 자료를 그대로 받아 MusicXML 문자열로."""
    model = build(score.get("notes", []), score.get("beats", []), score.get("bar", 0) or 0, score.get("meter") or 4,
                  score.get("tracks"), key=key if key is not None else score.get("key"), grid=grid, title=title, easy=easy)
    return to_musicxml(model)


def write_musicxml(score: dict, path, **kw) -> Path:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(score_to_musicxml(score, **kw), encoding="utf-8")
    tmp.replace(path)
    return path


# ---------------------------------------------------------------- 다시 읽기와 점검
def read_musicxml(text: str) -> dict:
    """{part id: [(소리 음 MIDI, 시작 칸, 길이 칸, 단, 성부)]} — 붙임줄로 이어진 음은 하나로 합친다."""
    root = ET.fromstring(_strip_doctype(text))
    unpitched = {}
    for sp in root.iter("score-part"):
        for mi in sp.findall("midi-instrument"):
            unpitched[mi.get("id")] = int(mi.findtext("midi-unpitched")) - 1
    out = {}
    for part in root.findall("part"):
        divisions, shift, at, notes, open_ties = DIV, 0, 0, [], {}
        last_start = 0
        for me in part.findall("measure"):
            cur = at
            m_len = 0
            for el in me:
                if el.tag == "attributes":
                    divisions = int(el.findtext("divisions") or divisions)
                    tr = el.find("transpose")
                    if tr is not None:
                        shift = int(tr.findtext("chromatic") or 0) + 12 * int(tr.findtext("octave-change") or 0)
                    t = el.find("time")
                    if t is not None:
                        meter_len = int(t.findtext("beats")) * divisions * 4 // int(t.findtext("beat-type"))
                elif el.tag == "backup":
                    cur -= int(el.findtext("duration"))
                elif el.tag == "forward":
                    cur += int(el.findtext("duration"))
                elif el.tag == "note":
                    d = int(el.findtext("duration"))
                    chord = el.find("chord") is not None
                    s = last_start if chord else cur
                    if not chord:
                        cur += d
                    last_start = s
                    m_len = max(m_len, cur - at)
                    if el.find("rest") is not None:
                        continue
                    if el.find("unpitched") is not None:
                        p = unpitched[el.find("instrument").get("id")]
                    else:
                        pe = el.find("pitch")
                        p = (int(pe.findtext("octave")) + 1) * 12 + STEP[pe.findtext("step")] + int(float(pe.findtext("alter") or 0)) + shift
                    staff, voice = int(el.findtext("staff") or 1), int(el.findtext("voice") or 1)
                    ties = {t.get("type") for t in el.findall("tie")}
                    k = (p, staff, voice)
                    if "stop" in ties and k in open_ties and open_ties[k][1] + open_ties[k][2] == s:
                        n = open_ties.pop(k)
                        n[2] += d
                    else:
                        n = [p, s, d, staff, voice]
                        notes.append(n)
                    if "start" in ties:
                        open_ties[k] = n
            at += max(m_len, meter_len)
        out[part.get("id")] = sorted(tuple(n) for n in notes)
    return out


def _strip_doctype(text: str) -> str:
    return re.sub(r"<!DOCTYPE[^>]*>", "", text, count=1)


# MusicXML 4.0 스키마(xs:sequence)의 순서 가운데 이 파일이 쓰는 원소들
ORDER = {
    "score-partwise": ["work", "movement-number", "movement-title", "identification", "defaults", "credit", "part-list", "part"],
    "work": ["work-number", "work-title", "opus"],
    "identification": ["creator", "rights", "encoding", "source", "relation", "miscellaneous"],
    "score-part": ["identification", "part-link", "part-name", "part-name-display", "part-abbreviation",
                   "part-abbreviation-display", "group", "score-instrument", "player", "midi-device", "midi-instrument"],
    "score-instrument": ["instrument-name", "instrument-abbreviation", "instrument-sound", "solo", "ensemble", "virtual-instrument"],
    "midi-instrument": ["midi-channel", "midi-name", "midi-bank", "midi-program", "midi-unpitched", "volume", "pan", "elevation"],
    "attributes": ["footnote", "level", "divisions", "key", "time", "staves", "part-symbol", "instruments", "clef",
                   "staff-details", "transpose", "for-part", "directive", "measure-style"],
    "key": ["cancel", "fifths", "mode", "key-octave"],
    "time": ["beats", "beat-type", "interchangeable"],
    "clef": ["sign", "line", "clef-octave-change"],
    "transpose": ["diatonic", "chromatic", "octave-change", "double"],
    "note": ["grace", "cue", "chord", "pitch", "unpitched", "rest", "duration", "tie", "instrument", "footnote", "level",
             "voice", "type", "dot", "accidental", "time-modification", "stem", "notehead", "notehead-text", "staff",
             "beam", "notations", "lyric", "play", "listen"],
    "pitch": ["step", "alter", "octave"],
    "unpitched": ["display-step", "display-octave"],
    "time-modification": ["actual-notes", "normal-notes", "normal-type", "normal-dot"],
    "direction": ["direction-type", "offset", "footnote", "level", "voice", "staff", "sound", "listening"],
    "metronome": ["beat-unit", "beat-unit-dot", "per-minute"],
    "barline": ["bar-style", "footnote", "level", "wavy-line", "segno", "coda", "fermata", "ending", "repeat"],
    "backup": ["duration", "footnote", "level"],
    "forward": ["duration", "footnote", "level", "voice", "staff"],
}
REQUIRED = {"score-partwise": ["part-list", "part"], "score-part": ["part-name"], "note": ["duration"],
            "pitch": ["step", "octave"], "unpitched": [], "key": ["fifths"], "time": ["beats", "beat-type"],
            "clef": ["sign"], "transpose": ["chromatic"], "backup": ["duration"], "metronome": ["beat-unit", "per-minute"],
            "time-modification": ["actual-notes", "normal-notes"], "midi-instrument": [], "score-instrument": ["instrument-name"]}
TYPES = {"1024th", "512th", "256th", "128th", "64th", "32nd", "16th", "eighth", "quarter", "half", "whole", "breve", "long", "maxima"}
MEASURE_CHILDREN = {"note", "backup", "forward", "direction", "attributes", "harmony", "figured-bass", "print", "sound",
                    "listening", "barline", "grouping", "link", "bookmark"}


def check(text: str) -> list[str]:
    """스키마 파일 없이 할 수 있는 점검: 잘 짜인 XML, 4.0 선언, 원소 순서·필수 원소, id 짝, 마디마다 성부별 길이 합 = 박자, 붙임줄 짝."""
    bad = []
    if DOCTYPE not in text:
        bad.append("MusicXML 4.0 partwise DOCTYPE 없음")
    try:
        root = ET.fromstring(_strip_doctype(text))
    except ET.ParseError as e:
        return bad + [f"XML 아님: {e}"]
    if root.tag != "score-partwise" or root.get("version") != VERSION:
        bad.append("뿌리 원소가 score-partwise version=4.0 이 아님")
    for el in root.iter():
        seq = ORDER.get(el.tag)
        kids = [c.tag for c in el]
        if seq:
            pos = [seq.index(k) if k in seq else -1 for k in kids]
            if -1 in pos:
                bad.append(f"<{el.tag}> 안에 모르는 원소 {kids[pos.index(-1)]}")
            elif pos != sorted(pos):
                bad.append(f"<{el.tag}> 원소 순서 틀림: {kids}")
        for r in REQUIRED.get(el.tag, []):
            if r not in kids:
                bad.append(f"<{el.tag}> 에 <{r}> 없음")
        if el.tag == "note":
            if sum(k in kids for k in ("pitch", "unpitched", "rest")) != 1:
                bad.append("음표에 pitch/unpitched/rest 가 하나가 아님")
            t = el.findtext("type")
            if t is not None and t not in TYPES:
                bad.append(f"모르는 음표 값 {t}")
        if el.tag == "measure" and any(k not in MEASURE_CHILDREN for k in kids):
            bad.append(f"마디 안에 모르는 원소 {set(kids) - MEASURE_CHILDREN}")
    ids = [sp.get("id") for sp in root.iter("score-part")]
    parts = root.findall("part")
    if len(set(ids)) != len(ids) or ids != [p.get("id") for p in parts]:
        bad.append("part-list 의 id 와 part id 가 맞지 않음")
    counts = {len(p.findall("measure")) for p in parts}
    if len(counts) > 1:
        bad.append(f"파트마다 마디 수가 다름 {counts}")
    for part in parts:
        insts = {si.get("id") for sp in root.iter("score-part") if sp.get("id") == part.get("id") for si in sp.findall("score-instrument")}
        divisions = meter_len = staves = None
        open_ties = {}
        for me in part.findall("measure"):
            cur, sums, last_dur = 0, {}, 0
            for el in me:
                if el.tag == "attributes":
                    divisions = int(el.findtext("divisions") or divisions or 0)
                    staves = int(el.findtext("staves") or staves or 1)
                    t = el.find("time")
                    if t is not None:
                        meter_len = int(t.findtext("beats")) * divisions * 4 // int(t.findtext("beat-type"))
                elif el.tag == "backup":
                    cur -= int(el.findtext("duration"))
                    if cur < 0:
                        bad.append(f"{part.get('id')} 마디 {me.get('number')}: backup 이 마디 앞으로 나감")
                elif el.tag == "forward":
                    cur += int(el.findtext("duration"))
                elif el.tag == "note":
                    d = int(el.findtext("duration") or 0)
                    if d <= 0:
                        bad.append(f"{part.get('id')} 마디 {me.get('number')}: 길이 0 이하")
                    v = el.findtext("voice") or "1"
                    if el.find("chord") is None:
                        sums[v] = sums.get(v, 0) + d
                        cur += d
                        last_dur = d
                    elif d != last_dur:
                        bad.append(f"{part.get('id')} 마디 {me.get('number')}: 화음 음의 길이가 다름")
                    if int(el.findtext("staff") or 1) > (staves or 1):
                        bad.append(f"{part.get('id')}: staff 번호가 staves 보다 큼")
                    ins = el.find("instrument")
                    if ins is not None and ins.get("id") not in insts:
                        bad.append(f"{part.get('id')}: 없는 instrument id {ins.get('id')}")
                    if el.find("unpitched") is not None and ins is None:
                        bad.append(f"{part.get('id')}: 드럼 음에 instrument 없음")
                    pe = el.find("pitch")
                    pe = el.find("unpitched") if pe is None else pe
                    key = (v, ET.tostring(pe) if pe is not None else b"", ins.get("id") if ins is not None else "")
                    types = [t.get("type") for t in el.findall("tie")]
                    if "stop" in types and not open_ties.pop(key, None):
                        bad.append(f"{part.get('id')} 마디 {me.get('number')}: 짝 없는 붙임줄 끝")
                    if "start" in types:
                        open_ties[key] = True
                    tied = [t.get("type") for t in el.iter("tied")]
                    if sorted(tied) != sorted(types):
                        bad.append(f"{part.get('id')}: tie 와 tied 가 맞지 않음")
            if meter_len is None:
                bad.append(f"{part.get('id')}: 첫 마디에 divisions/time 없음")
                break
            wrong = {v: s for v, s in sums.items() if s != meter_len}
            if wrong:
                bad.append(f"{part.get('id')} 마디 {me.get('number')}: 성부 길이 합 {wrong} ≠ {meter_len}")
        if open_ties:
            bad.append(f"{part.get('id')}: 끝나지 않은 붙임줄 {len(open_ties)}개")
    return bad
