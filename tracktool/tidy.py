"""박자·길이 정리: 뽑은 음표의 시작을 연주자가 뜻한 자리로, 길이를 음표 값으로 옮긴다(docs/CLOUD_TASKS.md F1).

소리는 보지 않고 음표와 박 시각만 쓴다. 차례:
1. 마디마다 어떤 자리에 맞춰 쳤는지 가린다: 16분(한 박을 넷), 셋잇단(셋), 스윙(박과 박 뒤 r 자리, r은 구간마다 잰다).
   한 음 한 음으로는 16분과 셋잇단이 구별되지 않으므로 마디 안의 모든 트랙 음을 함께 보고, 마디마다 바뀌는 값을 줄이려
   바꿀 때 벌점을 준다(비터비).
2. 박 시각의 오차를 음표로 고친다. 사람이 친 음은 뜻한 자리 둘레에 고르게 흩어지므로, 박마다 가까운 음들의 어긋남의
   평균만큼 박을 옮긴다(음이 적으면 덜 옮긴다). 1·2를 두 번 되풀이한다.
3. 끊긴 같은 음을 잇는다: 같은 트랙 같은 높이에서 틈이 짧고 뒤 조각의 시작이 박자 자리에서 먼 것만(자리에 있으면 되친 음).
4. 거의 동시에 시작한 음(화음)을 한 무리로 모아 같은 자리에 놓는다.
5. 자리에서 너무 먼 음은 확신이 없으므로 그대로 둔다.
6. 길이를 음표 값(박자 자리의 배수)으로 옮긴다. 다음 음까지의 틈이 뽑힌 길이와 맞으면 다음 음까지 이어 친 것으로 본다.
7. 칠 수 없는 겹침을 뺀다: 같은 높이는 어느 트랙이나, 베이스·리드 보컬은 모든 음이 한 번에 하나.

strength(0~1)는 시작과 길이를 옮기는 정도다. 0이면 아무것도 바꾸지 않는다. 0보다 크면 잇기와 겹침 빼기는 다 한다
(틀린 것을 바로잡는 일이라 반만 할 수 없다). 값은 tests/test_tidy.py의 '정하는 곡'에서 정했다."""
from __future__ import annotations

import re

import numpy as np

from .separate import kind as instrument

COPY = re.compile(r"-copy\d+$")
UNPITCHED = {"drums", "kick", "snare", "hh", "toms", "percussion", "congas", "tambourine", "triangle", "timpani", "wind-chimes"}
MONO = {"bass", "lead-vocal"}   # 한 번에 한 음만 나는 트랙
FEELS = ("16", "3", "swing")
SWING = (0.56, 0.76)    # 스윙 뒤 자리(박의 몇 분의 몇)로 볼 범위
SIGMA = 0.022           # 사람이 뜻한 자리에서 흩어지는 정도(초)
OUT = 0.25              # 어느 자리에도 안 맞는 음(가짜 음)의 몫
SWITCH = 4.0            # 마디 사이에서 자리 종류를 바꾸는 벌점
FAR = 0.8               # 자리 사이 간격의 절반 가운데 이 몫보다 멀면 확신이 없다
FARTHEST = 0.055        # 그래도 이보다 멀면(초) 확신이 없다
GATHER = 0.035          # 시작이 이 안이면 한 화음(초)
JOIN = 0.05             # 같은 음 사이 틈이 이 안이면 끊긴 음일 수 있다(초)
JOIN_OFF = 0.5          # ... 뒤 조각이 자리 간격 절반의 이 몫보다 자리에서 멀어야 잇는다
SHRINK = 2.0            # 박을 옮길 때 음 몇 개만큼 0 쪽으로 당길지
LEGATO = (0.45, 1.25)   # 뽑힌 길이/다음 음까지의 틈이 이 안이면 이어 친 음
FILL = 0.85             # 뽑힌 길이는 보통 실제 길이의 이만큼(음 끝은 일찍 끊겨 잡힌다)
MINLEN = 0.03           # 한 음씩 트랙에서 이보다 가까이 붙은 두 음은 자르지 않고 셈만 한다(초)
BEAT_PEN = 3.0          # 16분 마디 안 한 박을 셋잇단으로 바꾸는 벌점(박 하나의 음이 셋잇단 자리에 이만큼 더 잘 맞아야 한다)
CHORD = 0.10            # 시작이 이 안이고 함께 울리면 한 화음(초). 0.21.0의 음표는 화음의 시작이 0.1초쯤 흩어진다
DOUBT = 0.5             # 16분 마디 안에서 셋잇단 자리까지가 16분 자리까지의 이 몫보다 가까우면 옮기지 않는다
TOGETHER = 0.6          # ... 함께 울린다 = 겹친 길이가 짧은 음 길이의 이 몫 이상


class _Beats:
    """박 번호(실수) ↔ 시각. 첫 박 앞과 끝 박 뒤는 맨 끝 간격으로 늘인다."""

    def __init__(self, beats):
        b = np.asarray(beats, float)
        pre, post = b[1] - b[0], b[-1] - b[-2]
        k = 64
        self.t = np.concatenate([b[0] - pre * np.arange(k, 0, -1), b, b[-1] + post * np.arange(1, k + 1)])
        self.k = k

    def pos(self, t):
        return np.interp(t, self.t, np.arange(len(self.t))) - self.k

    def time(self, u):
        return np.interp(np.asarray(u) + self.k, np.arange(len(self.t)), self.t)


def _places(feel: str, r: float) -> np.ndarray:
    if feel == "16":
        return np.array([0, .25, .5, .75, 1])
    if feel == "3":
        return np.array([0, 1 / 3, 2 / 3, 1])
    return np.array([0, r, 1])


def _weights(feel: str) -> np.ndarray:
    """박 위에 반, 나머지 자리에 나머지 반: 박에만 있는 마디는 어느 종류로도 같은 값이라 이웃 마디를 따른다."""
    n = len(_places(feel, .66)) - 2
    return np.array([.5] + [.5 / n] * n + [.5])


def _cost(frac: np.ndarray, blen: np.ndarray, feel: str, r: float) -> float:
    if not len(frac):
        return 0.0
    pl, w = _places(feel, r), _weights(feel)
    sd = SIGMA / blen[:, None]
    d = frac[:, None] - pl[None, :]
    lik = (w * np.exp(-.5 * (d / sd) ** 2) / (sd * np.sqrt(2 * np.pi))).sum(1)
    return float(-np.log(lik + OUT).sum())


def _feels(onsets: np.ndarray, B, bar: int, meter: int, nbars: int, first: int = 0) -> list[tuple[str, float]]:
    """마디마다 (자리 종류, 스윙 r)."""
    u = B.pos(onsets)
    blen = np.interp(np.floor(u), np.arange(-B.k, len(B.t) - B.k - 1), np.diff(B.t))
    frac = u - np.floor(u)
    idx = np.floor((u - bar) / meter).astype(int) - first
    off = frac[(frac > SWING[0] - .06) & (frac < SWING[1] + .06)]
    whole = float(np.clip(np.median(off), *SWING)) if len(off) else 2 / 3
    cost, rs = np.zeros((nbars, len(FEELS))), np.full(nbars, whole)
    for i in range(nbars):
        m = idx == i
        f, bl = frac[m], blen[m]
        near = f[(f > SWING[0]) & (f < SWING[1])]
        if len(near) >= 3:  # 마디 안에서 잰 r을 둘레 전체 값 쪽으로 당긴다
            rs[i] = float(np.clip((np.median(near) * len(near) + whole * 3) / (len(near) + 3), *SWING))
        for j, fe in enumerate(FEELS):
            cost[i, j] = _cost(f, bl, fe, rs[i])
    # 비터비
    acc, back = cost[0].copy(), np.zeros((nbars, len(FEELS)), int)
    for i in range(1, nbars):
        step = acc[None, :] + SWITCH * (1 - np.eye(len(FEELS)))
        back[i] = step.argmin(1)
        acc = step.min(1) + cost[i]
    path = [int(acc.argmin())]
    for i in range(nbars - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    path.reverse()
    return [(FEELS[j], float(rs[i])) for i, j in enumerate(path)]


class _Grid:
    def __init__(self, beats, bar, meter, onsets):
        self.bar, self.meter = bar, max(int(meter or 4), 1)
        self.B = _Beats(beats)
        u = self.B.pos(onsets) if len(onsets) else np.zeros(0)
        self.first = int(np.floor((min(u.min(), 0) - bar) / self.meter)) - 1 if len(u) else -1
        last = int(np.floor((max(u.max(), len(beats)) - bar) / self.meter)) + 2 if len(u) else len(beats) // self.meter + 2
        self.nbars = last - self.first
        self.feel = _feels(onsets, self.B, bar, self.meter, self.nbars, self.first) if len(u) else [("16", 2 / 3)] * self.nbars
        self.beat3: set[int] = set()

    def for_track(self, onsets) -> "_Grid":
        """같은 박·마디 종류에, 이 트랙이 16분 마디 안에서 셋잇단으로 친 박만 더한 격자."""
        import copy
        g = copy.copy(self)
        g.beat3 = _beat_triplets(np.asarray(onsets, float), self.B, self) if len(onsets) else set()
        return g

    def feel_at(self, u: float) -> tuple[str, float]:
        i = int(np.floor((u - self.bar) / self.meter)) - self.first
        fe = self.feel[min(max(i, 0), self.nbars - 1)]
        return ("3", fe[1]) if fe[0] == "16" and int(np.floor(u)) in self.beat3 else fe

    def snap(self, t: float) -> tuple[float, float, float, float]:
        """→ (자리 시각, 자리 박 번호, 어긋남 초, 이웃 자리까지 간격의 절반 초)"""
        u = float(self.B.pos(t))
        fe, r = self.feel_at(u)
        pl = _places(fe, r)
        b = np.floor(u)
        cand = b + pl
        j = int(np.abs(cand - u).argmin())
        q = float(cand[j])
        tq = float(self.B.time(q))
        nb = []
        if j > 0:
            nb.append(cand[j - 1])
        else:  # 앞 박의 마지막 자리
            fe2, r2 = self.feel_at(b - 1)
            nb.append(b - 1 + _places(fe2, r2)[-2])
        if j < len(cand) - 1:
            nb.append(cand[j + 1])
        else:
            fe2, r2 = self.feel_at(b + 1)
            nb.append(b + 1 + _places(fe2, r2)[1])
        half = min(abs(float(self.B.time(x)) - tq) for x in nb) / 2
        return tq, q, abs(t - tq), half

    def doubt(self, t: float) -> bool:
        """16분 마디 안에서 셋잇단 자리에 훨씬 가까운 음: 한 음만으로는 어느 쪽인지 모르니 옮기지 않는다."""
        u = float(self.B.pos(t))
        fe, _ = self.feel_at(u)
        if fe != "16":
            return False
        f = u - np.floor(u)
        d16 = np.abs(f - _places("16", 0)).min()
        d3 = np.abs(f - _places("3", 0)).min()
        blen = float(self.B.time(np.floor(u) + 1) - self.B.time(np.floor(u)))
        return d3 < DOUBT * d16 and d16 * blen > SIGMA

    def slots_after(self, q: float, upto: float) -> np.ndarray:
        """박 번호 q 뒤의 자리들(박 번호), upto 박까지."""
        out = []
        b = int(np.floor(q))
        while b <= upto + 1:
            fe, r = self.feel_at(b + .01)
            out.extend(b + _places(fe, r)[:-1])
            b += 1
        out = np.array(out)
        return out[(out > q + 1e-6) & (out <= upto + 1e-6)]


def _beat_triplets(onsets: np.ndarray, B: _Beats, G) -> set[int]:
    """16분으로 가린 마디 안에서 셋잇단으로 친 박(박 번호). 박 하나의 음들이 셋잇단 자리에 BEAT_PEN 넘게 더 잘 맞고,
    박 위가 아닌 음이 둘 이상일 때만."""
    u = B.pos(onsets)
    blen = np.interp(np.floor(u), np.arange(-B.k, len(B.t) - B.k - 1), np.diff(B.t))
    out = set()
    for b in np.unique(np.floor(u)).astype(int):
        i = int(np.floor((b + .01 - G.bar) / G.meter)) - G.first
        if G.feel[min(max(i, 0), G.nbars - 1)][0] != "16":
            continue
        m = np.floor(u) == b
        f, bl = u[m] - b, blen[m]
        if (np.minimum(f, 1 - f) * bl > SIGMA * 1.5).sum() < 2:
            continue
        if _cost(f, bl, "3", 2 / 3) + BEAT_PEN < _cost(f, bl, "16", 2 / 3):
            out.add(int(b))
    return out


def _sure(d: float, half: float) -> bool:
    return d <= FAR * half and d <= FARTHEST


def _refine(beats: np.ndarray, G: _Grid, onsets: np.ndarray) -> np.ndarray:
    """확신 있는 음들의 어긋남으로 박 시각을 고친다."""
    num, den = np.zeros(len(beats)), np.zeros(len(beats))
    for t in onsets:
        tq, q, d, half = G.snap(float(t))
        if not _sure(d, half):
            continue
        res = float(t) - tq
        i = int(np.floor(q))
        w1 = q - i
        for k, w in ((i, 1 - w1), (i + 1, w1)):
            if 0 <= k < len(beats) and w > 0:
                num[k] += w * res
                den[k] += w
    return beats + num / (den + SHRINK)


def _chord(out, raw_s, raw_len, g, i) -> bool:
    """i가 화음 g에 들어가는가: g의 첫 음에서 CHORD 안에 시작하고, 음높이가 다르며, g의 모든 음과 함께 울린다."""
    if raw_s[i] - raw_s[g[0]] > CHORD or out[i]["p"] in {out[j]["p"] for j in g}:
        return False
    a, e = raw_s[i], raw_s[i] + raw_len[i]
    return all(min(e, raw_s[j] + raw_len[j]) - max(a, raw_s[j]) >= TOGETHER * min(raw_len[i], raw_len[j]) for j in g)


def tidy_notes(notes: list[dict], beats, bar: int = 0, meter: int = 4, strength: float = 1.0, mono=MONO, join: bool = True) -> dict:
    """음표 목록을 정리한다. 넘겨받은 목록은 바꾸지 않는다. join이 거짓이면 끊긴 음을 잇지 않는다(이미 소리를 보고 이은 음표, attack.py).

    → {"notes": 정리한 음표(잇느라 빠진 음은 없음; 옮긴 음에는 "q" 자리(박 번호), "ql" 길이(박)),
       "beats": 음표로 고친 박 시각, "feel": 마디마다 {"bar", "start", "grid": "16"|"3"|"swing", "swing"},
       "stats": {"moved", "left"(확신이 없어 둔 음), "joined", "trimmed", "gathered", "clash"(한 음씩 트랙에서 MINLEN 안에 붙은 두 음, 그대로 둠)}}"""
    strength = min(max(float(strength), 0.0), 1.0)
    out = [dict(n) for n in notes if np.isfinite([n["s"], n["e"]]).all()]  # 시각이 숫자가 아닌 음은 놓을 자리가 없다
    beats = [b for b in beats if np.isfinite(b)]
    stats = dict(moved=0, left=0, joined=0, trimmed=0, gathered=0, clash=0)
    if strength == 0 or len(beats) < 2 or not out:
        return {"notes": out, "beats": list(beats), "feel": [], "stats": stats}

    def kind(tr):
        name = COPY.sub("", tr)
        return "drum" if instrument(name) in UNPITCHED else "mono" if name in mono else "poly"

    b = np.asarray(beats, float)
    on = np.array([n["s"] for n in out])
    G = _Grid(b, bar, meter, on)
    for _ in range(2):
        b = _refine(b, G, on)
        G = _Grid(b, bar, meter, on)

    # 3. 끊긴 같은 음 잇기
    gone = set()
    by = {}
    for i, n in enumerate(out):
        if join and kind(n["t"]) != "drum":
            by.setdefault((n["t"], n["p"]), []).append(i)
    for ids in by.values():
        ids.sort(key=lambda i: out[i]["s"])
        cur = ids[0]
        for i in ids[1:]:
            a, n = out[cur], out[i]
            gap = n["s"] - a["e"]
            if -0.02 <= gap <= JOIN:
                _, _, d, half = G.snap(n["s"])
                if d > JOIN_OFF * half:
                    a["e"] = max(a["e"], n["e"])
                    a["v"] = max(a.get("v", 0), n.get("v", 0))
                    gone.add(i)
                    stats["joined"] += 1
                    continue
            cur = i
    keep = [i for i in range(len(out)) if i not in gone]

    # 4·5. 화음 모으기와 시작 옮기기
    raw_s = {i: out[i]["s"] for i in keep}
    raw_len = {i: out[i]["e"] - out[i]["s"] for i in keep}
    tracks = {}
    for i in keep:
        tracks.setdefault(out[i]["t"], []).append(i)
    placed = {}
    grids = {tr: (G if kind(tr) == "drum" else G.for_track([raw_s[i] for i in ids])) for tr, ids in tracks.items()}
    for tr, ids in tracks.items():
        ids.sort(key=lambda i: raw_s[i])
        Gt = grids[tr]
        groups, g = [], [ids[0]]
        for i in ids[1:]:
            if raw_s[i] - raw_s[g[0]] <= GATHER or kind(tr) == "poly" and _chord(out, raw_s, raw_len, g, i):
                g.append(i)
            else:
                groups.append(g)
                g = [i]
        groups.append(g)
        for g in groups:
            at = float(np.median([raw_s[i] for i in g]))   # 흩어진 화음도 가운데. 첫 음 쪽이 낫다면 늦게 잡히는 쪽으로 치우친 것(PC에서 볼 일)
            tq, q, d, half = Gt.snap(at)
            if not _sure(d, half) or kind(tr) != "drum" and Gt.doubt(at):
                stats["left"] += len(g)
                continue
            if len(g) > 1:
                stats["gathered"] += len(g)
            for i in g:
                out[i]["s"] = round(raw_s[i] + (tq - raw_s[i]) * strength, 4)
                out[i]["q"] = round(q, 4)
                placed[i] = q
                stats["moved"] += 1

    # 6. 길이를 음표 값으로
    for tr, ids in tracks.items():
        if kind(tr) == "drum":
            for i in ids:
                out[i]["e"] = round(out[i]["s"] + raw_len[i], 4)
            continue
        starts = sorted(set(round(raw_s[i], 4) for i in ids))
        for i in ids:
            L = raw_len[i]
            if i not in placed:
                out[i]["e"] = round(out[i]["s"] + L, 4)
                continue
            q = placed[i]
            s_raw = raw_s[i]
            later = [s for s in starts if s > s_raw + GATHER]
            want = L / FILL
            if later:
                gap = later[0] - s_raw
                if LEGATO[0] <= L / gap <= LEGATO[1]:
                    want = gap
            tq = float(G.B.time(q))
            uq_end = float(G.B.pos(tq + want))
            sl = grids[tr].slots_after(q, max(uq_end + 1, q + 1))
            if not len(sl):
                out[i]["e"] = round(out[i]["s"] + L, 4)
                continue
            endq = float(sl[np.abs(sl - uq_end).argmin()])
            target = float(G.B.time(endq)) - tq
            out[i]["e"] = round(out[i]["s"] + L + (target - L) * strength, 4)
            out[i]["ql"] = round(endq - q, 4)

    # 7. 칠 수 없는 겹침 빼기
    for tr, ids in tracks.items():
        k = kind(tr)
        if k == "drum":
            continue
        ids = sorted(ids, key=lambda i: out[i]["s"])
        groups = [ids] if k == "mono" else list({out[i]["p"]: [j for j in ids if out[j]["p"] == out[i]["p"]] for i in ids}.values())
        for g in groups:
            for x, a in enumerate(g):
                A = out[a]
                c = next((c for c in g[x + 1:] if out[c]["s"] - A["s"] >= 1e-4), None)   # 같은 자리(화음)는 겹침이 아니다
                if c is None:
                    continue
                C = out[c]
                if C["s"] - A["s"] < MINLEN:   # 거의 같은 때 두 음: 어느 쪽이 가짜인지는 소리를 봐야 안다(음높이 쪽 일)
                    stats["clash"] += 1
                    continue
                if A["e"] > C["s"]:
                    A["e"] = C["s"]
                    if "ql" in A and "q" in C:
                        A["ql"] = round(C["q"] - A["q"], 4)
                    stats["trimmed"] += 1

    feel = []
    for j, (fe, r) in enumerate(G.feel):
        bi = (G.first + j) * G.meter + G.bar
        if 0 <= bi < len(b):
            feel.append({"bar": G.first + j, "start": round(float(b[bi]), 4), "grid": fe, "swing": round(r, 3) if fe == "swing" else None})
    return {"notes": [out[i] for i in keep], "beats": [round(float(x), 4) for x in b], "feel": feel, "stats": stats}


def tidy_score(score: dict, strength: float = 1.0, tracks=None, join: bool = True) -> dict:
    """score.load_score()의 자료를 정리한 새 자료(저장은 하지 않는다). tracks를 주면 그 트랙의 음만 고친다.
    박 시각은 바꾸지 않고 고친 박은 "tidy_beats"에 따로 둔다."""
    notes = score.get("notes") or []
    pick = [i for i, n in enumerate(notes) if tracks is None or n["t"] in tracks]
    got = tidy_notes([notes[i] for i in pick], score.get("beats") or [], score.get("bar") or 0, score.get("meter") or 4, strength, join=join)
    rest = [n for i, n in enumerate(notes) if i not in set(pick)]
    new = dict(score)
    new["notes"] = sorted(rest + got["notes"], key=lambda n: (n["s"], n["t"], n["p"]))
    new["tidy_beats"], new["feel"] = got["beats"], got["feel"]
    return new
