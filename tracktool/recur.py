"""반복되는 마디로 음표 고칠 곳 찾기(docs/CLOUD_TASKS_6.md M4). 음표를 직접 고치지 않고 후보만 낸다(PC가 소리로 다시 확인).

같은 악구가 여러 번 나오면 한 번에서 놓친 음이 다른 번에는 잡혀 있다. 트랙마다:
1) 마디를 (마디 안 자리, 음높이) 모음으로 보고, 마디끼리 닮음을 잰다. 옮긴 조(반음 ±1~11)도 본다.
   앞뒤 마디도 함께 닮아야 반복으로 본다(우연히 닮은 한 마디를 거른다).
2) 반복된 마디들 가운데 SUPPORT 이상이 가진 음이 이 마디에 없으면 빠진 음 후보(add).
   이 마디에만 있고 반복된 마디 어디에도 없는 음은 가짜 음 후보(doubt).
3) 일부러 다르게 친 곳(변주)을 지우지 않으려고, 반복이 MIN_REPEATS번 이상이고 거의 모두가 같은 곳만 낸다.
   E2(소리로 되풀이 찾기)와 달리 곡 전체의 음표로 한다.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .notation import _beat_pos, _seconds, kind_of

SLOTS = 4           # 박 하나를 몇 칸으로 보는가(16분)
SIM = 0.3           # 반복으로 볼 닮음(겹치는 음 / 합친 음)
CONTEXT = 0.3       # 앞이나 뒤 마디도 이만큼 닮아야 한다
MIN_REPEATS = 4     # 이 마디 말고 반복이 이만큼은 있어야 낸다
SUPPORT = 1.0       # 빠진 음: 반복된 마디가 모두 가진 음
DOUBT = 0.0         # 가짜 음: 반복된 마디 가운데 가진 몫이 이 이하인 음
DOUBT_REPEATS = 4   # 가짜 음은 반복이 이만큼은 있어야 낸다
DOUBT_PITCH = True  # 가짜 음은 그 음높이가 반복된 마디 어디에도(자리와 상관없이) 없어야 낸다(한 번만 치는 꾸밈음을 지키려고)
NEAR = 1            # 자리를 견줄 때 ±칸(흔들린 시작)


def _bars(notes, beats, bar, meter):
    """트랙마다 {마디 번호: {(칸, 음높이): 음표 번호}}."""
    s = _beat_pos([n["s"] for n in notes], beats)
    e = _beat_pos([n["e"] for n in notes], beats)
    out = defaultdict(lambda: defaultdict(dict))
    span = meter * SLOTS
    for i, (n, a, b) in enumerate(zip(notes, s, e)):
        k = int(round((a - bar) * SLOTS))
        m, slot = divmod(k, span)
        out[n["t"]][m].setdefault((slot, int(n["p"])), i)
    return out, s, e


def _sim(A, B, shift=0):
    """두 마디의 닮음: 겹치는 음 / 합친 음. 자리는 ±NEAR칸까지 같게 본다."""
    if not A or not B:
        return 0.0
    hit = 0
    for slot, p in A:
        q = p + shift
        if any((slot + d, q) in B for d in range(-NEAR, NEAR + 1)):
            hit += 1
    return hit / (len(A) + len(B) - hit)


def _best_shift(A, B):
    """A를 몇 반음 옮기면 B와 가장 닮는가: (닮음, 옮김). 옮기지 않은 쪽을 조금 앞세운다."""
    best = (_sim(A, B, 0), 0)
    if best[0] >= 0.9:
        return best
    pa = np.bincount([p % 12 for _, p in A], minlength=12)
    pb = np.bincount([p % 12 for _, p in B], minlength=12)
    for k in range(1, 12):
        if np.dot(pa, np.roll(pb, -k)) <= np.dot(pa, pb) * 0.8:
            continue
        for sh in (k, k - 12):  # A의 음높이 + sh = B의 음높이
            v = _sim(A, B, sh) - 0.05
            if v > best[0]:
                best = (v, sh)
    return best


def suggest(notes, beats, bar: int = 0, meter: int = 4) -> dict:
    """→ {"add": [{"t", "s", "e", "p", "v", "sure", "from": [근거 마디 번호]}], "doubt": [{"i": 음표 번호, "sure", "bar"}]}.
    드럼과 박이 너무 적은 곡은 빈 목록. 음표를 고치지 않는다."""
    beats = np.asarray(beats, float)
    out = {"add": [], "doubt": []}
    meter = max(int(meter), 1)
    ns = [n for n in notes if n.get("e", 0) > n.get("s", 0)]
    if len(beats) < 4 * meter or not ns:
        return out
    idx = [i for i, n in enumerate(notes) if n.get("e", 0) > n.get("s", 0) and kind_of(n.get("t", "")) != "drums"]
    use = [notes[i] for i in idx]
    if not use:
        return out
    by, s_pos, e_pos = _bars(use, beats, bar, meter)
    span = meter * SLOTS
    for t, bars in by.items():
        keys = sorted(bars)
        sets = {m: set(bars[m]) for m in keys}
        lens = {}
        for m in keys:
            for k, i in bars[m].items():
                lens[(m, k)] = e_pos[i] - s_pos[i]
        for m in keys:
            A = sets[m]
            if len(A) < 2:
                continue
            mates = []
            for j in keys:
                if j == m or len(sets[j]) < 2:
                    continue
                sim, sh = _best_shift(A, sets[j])
                if sim < SIM:
                    continue
                ctx = max(_sim(sets.get(m - 1, set()), sets.get(j - 1, set()), sh), _sim(sets.get(m + 1, set()), sets.get(j + 1, set()), sh))
                if ctx < CONTEXT:
                    continue
                mates.append((j, sh))
            if len(mates) < MIN_REPEATS:
                continue
            # 빠진 음: 반복된 마디에서 (자리, 옮긴 음높이)를 센다
            count = defaultdict(list)
            for j, sh in mates:
                for (slot, p) in sets[j]:
                    count[(slot, p - sh)].append((j, (slot, p)))  # B의 음을 A의 조로
            for (slot, p), who in count.items():
                share = len({j for j, _ in who}) / len(mates)
                if share < SUPPORT or any((slot + d, p) in A for d in range(-NEAR, NEAR + 1)):
                    continue
                L = float(np.median([lens[(j, k)] for j, k in who]))
                a = bar + (m * span + slot) / SLOTS
                sa, sb = (float(x) for x in _seconds([a, a + max(L, 1 / SLOTS)], beats))
                vs = [float(use[by[t][j][k]].get("v", 0.8)) for j, k in who]
                out["add"].append({"t": t, "s": round(sa, 4), "e": round(sb, 4), "p": int(p), "v": round(float(np.median(vs)), 3),
                                   "sure": round(float(share * min(1.0, len(mates) / (MIN_REPEATS + 2))), 3),
                                   "from": sorted({j for j, _ in who})})
            # 가짜 음: 이 마디에만 있는 음
            if len(mates) < DOUBT_REPEATS:
                continue
            seen = {q - sh for j, sh in mates for (_, q) in sets[j]}  # 반복된 마디의 음높이(이 마디의 조로)
            for (slot, p), i in bars[m].items():
                if DOUBT_PITCH and p in seen:
                    continue
                have = sum(1 for j, sh in mates if any((slot + d, p + sh) in sets[j] for d in range(-NEAR, NEAR + 1)))
                share = have / len(mates)
                if share <= DOUBT:
                    out["doubt"].append({"i": idx[i], "sure": round(float(min(1.0, len(mates) / (MIN_REPEATS + 2))), 3), "bar": int(m)})
    out["add"].sort(key=lambda n: (n["s"], n["t"], n["p"]))
    out["doubt"].sort(key=lambda d: d["i"])
    return out
