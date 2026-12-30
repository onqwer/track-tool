"""음표 후보마다 '진짜 음인지, 어느 트랙이 연주한 음인지'를 음악의 맥락으로 판단한다.

분리한 트랙과 전체 믹스에서 음표를 넉넉히 뽑으면 진짜 음은 거의 다 들어 있지만 가짜도 3배쯤 섞이고, 분리가 틀린 곳에서는
음이 엉뚱한 트랙에 있다. 그래서 (음표, 트랙) 쌍마다 확률을 매긴다.
 1단계: 그 음의 소리만 본다 — 트랙별 크기와 비율, 새로 친 순간의 커짐, 배음 모양, 아래 음의 배음인지.
 2단계: 1단계 확률로 곡 전체의 흐름을 만든 뒤 다시 본다 — 트랙의 음색·좌우 위치·음역, 앞뒤 음과의 이어짐, 함께 치는 음의 수,
        박자 자리, 몇 마디 앞뒤의 반복, 그 순간 화음과의 어울림.
확률을 매기는 나무 모델(assets/owner.npz)은 악보를 아는 합성곡으로 학습했다. 실제 곡에서는 정확도가 다를 수 있고,
연습 곡에 노래가 없었으므로 보컬 트랙에는 쓰지 않는다.

바로잡는 것은 음표의 소속뿐이고 소리는 옮기지 않는다: 정답 악보를 써서 옮겨도 트랙 품질이 오르지 않았다(겹친 배음이 딸려 간다)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

NFFT, HOP = 4096, 512
SAME = 0.06          # 시작이 이 안에 있는 같은 높이의 후보는 한 음(초)
PARTIALS = 8
MODEL = Path(__file__).parent / "assets" / "owner.npz"


def _hz(p):
    return 440 * 2 ** ((np.asarray(p, float) - 69) / 12)


def gather(found: dict[str, list[tuple]]) -> list[dict]:
    """{트랙 또는 'mix': [(시작, 끝, 음, 세기)]} → 같은 음끼리 묶은 후보 [{s, e, p, v: {트랙: 세기}}] (시작 순)."""
    every = sorted((p, s, e, v, k) for k, ns in found.items() for s, e, p, v in ns)
    out: list[dict] = []
    for p, s, e, v, k in every:
        last = out[-1] if out else None
        if last and last["p"] == p and s - last["s0"] < SAME:
            last["at"].append((v, s))
            last["e"] = max(last["e"], e)
            last["v"][k] = max(last["v"].get(k, 0), v)
        else:
            out.append({"p": int(p), "s0": s, "at": [(v, s)], "e": e, "v": {k: v}})
    for n in out:
        n["s"] = max(n.pop("at"))[1]
        del n["s0"]
    return sorted(out, key=lambda n: (n["s"], n["p"]))


class Song:
    """후보와 트랙 스펙트럼에서 뽑은 숫자들. 배열 모양은 (후보, 트랙, …)."""

    def __init__(self, notes: list[dict], tracks: list[str], audio: Callable[[str], np.ndarray], sr: int, beat: float):
        import librosa
        self.notes, self.tracks, self.beat = notes, tracks, max(beat, 0.2)
        self.s, self.e, self.p = (np.array([n[k] for n in notes], float) for k in ("s", "e", "p"))
        n, t = len(notes), len(tracks)
        self.level = np.zeros((n, t, PARTIALS))   # 배음별 크기
        self.right = np.zeros((n, t))             # 오른쪽 비율
        self.rise = np.zeros((n, t))
        self.edge = np.zeros((n, t))              # 기본음이 주변보다 솟은 정도
        self.top = np.zeros(t)
        per = sr / HOP
        a = (self.s * per).astype(int)
        bins = np.rint(_hz(self.p)[:, None] * np.arange(1, PARTIALS + 1) * NFFT / sr).astype(int)
        for j, k in enumerate(tracks):
            a2 = audio(k)
            L, R = (np.abs(librosa.stft(a2[c], n_fft=NFFT, hop_length=HOP)) ** 2 for c in (0, 1))
            P = L + R
            self.top[j] = np.percentile(P.sum(0), 95) + 1e-9
            F, T = P.shape
            for i in range(n):
                f0 = min(a[i], T - 1)
                f1 = min(max(int(min(self.e[i], self.s[i] + 0.25) * per), f0 + 4), T)
                b = np.clip(bins[i], 2, F - 8)
                on = slice(min(f0 + 1, T - 1), max(f1, min(f0 + 1, T - 1) + 1))
                block = np.maximum(np.maximum(P[b, on], P[b - 1, on]), P[b + 1, on]) * (bins[i] < F - 8)[:, None]
                self.level[i, j] = block.mean(1)
                l, r = L[b, on].mean(1), R[b, on].mean(1)
                self.right[i, j] = r.sum() / (l.sum() + r.sum() + 1e-12)
                was, now = P[b[:3], max(f0 - 7, 0):max(f0 - 1, 1)].mean(), P[b[:3], min(f0 + 2, T - 1):min(f0 + 8, T)].mean()
                self.rise[i, j] = 10 * np.log10((now + 1e-9) / (was + 1e-9))
                w = max(int(b[0] * 0.03), 3)
                side = P[[max(b[0] - w - 1, 0), min(b[0] + w + 1, F - 1)], on].mean()
                self.edge[i, j] = 10 * np.log10((block[0].mean() + 1e-9) / (side + 1e-9))
        self.v = np.array([[m["v"].get(k, 0.0) for k in tracks] for m in notes])
        self.vm = np.array([m["v"].get("mix", 0.0) for m in notes])

    def sound(self) -> np.ndarray:
        """1단계 재료 (후보, 트랙, 항목)."""
        n, t = self.v.shape
        amp = self.level.sum(2) + 1e-9
        whole = amp.sum(1, keepdims=True)
        dB = lambda x: 10 * np.log10(x)  # noqa: E731
        lv = dB(self.level + 1e-9)
        long = np.minimum((self.e - self.s) / self.beat, 8)
        root, again = np.full((n, t), -40.0), np.full((n, t), -40.0)
        age, octave = np.full(n, 9.0), np.zeros((n, t))
        order = np.argsort(self.s)
        for i in range(n):
            near = order[np.searchsorted(self.s[order], self.s[i] - 6):np.searchsorted(self.s[order], self.s[i] + 0.05)]
            near = near[self.e[near] > self.s[i] + 0.03]
            gap = self.p[i] - self.p[near]
            low = near[np.isin(gap, (12, 19, 24, 28, 31, 34, 36))]
            if len(low):  # 이 음을 배음으로 만들 수 있는 아래 음의 크기
                root[i] = dB(amp[low]).max(0) - dB(amp[i])
                octave[i] = self.v[low].max(0)
            same = near[(gap == 0) & (self.s[near] < self.s[i] - 0.03)]
            if len(same):
                again[i] = self.v[same].max(0) * 10
                age[i] = (self.s[i] - self.s[same].max()) / self.beat
        wide = lambda x: np.repeat(np.asarray(x, float)[:, None], t, 1)  # noqa: E731
        rank = (-amp).argsort(1).argsort(1)
        return np.stack([
            dB(amp / whole), dB(amp / self.top), rank, self.v, self.v - self.v.max(1, keepdims=True), wide(self.vm), wide(self.v.max(1)),
            wide((self.v > 0).sum(1)), np.clip(self.rise, -20, 40), wide(np.clip(self.rise, -20, 40).max(1)), np.clip(self.edge, -10, 40),
            wide(long), wide(self.p), lv[:, :, 0] - lv[:, :, 1], lv[:, :, 0] - lv[:, :, 2], lv[:, :, 1] - lv[:, :, 2],
            lv[:, :, 0] - dB(amp), root, octave, again, wide(age), wide(np.full(n, t))], 2)

    def flow(self, q: np.ndarray) -> np.ndarray:
        """2단계 재료: 확률 q(후보, 트랙)로 본 곡 전체의 흐름."""
        n, t = q.shape
        w = np.where(q > 0.35, q, 0) + 1e-6
        tot = w.sum(0)
        lv = np.log(self.level + 1e-9)
        shape = lv[:, :, 1:6] - lv[:, :, :1]
        whole = np.log(self.level.sum(1) + 1e-9)          # 트랙을 다 더한 원래 소리의 음색
        whole = whole[:, 1:6] - whole[:, :1]
        amp = self.level.sum(2)
        pan = (self.right * amp).sum(1) / (amp.sum(1) + 1e-9)
        out = np.zeros((n, t, 16))
        order = np.argsort(self.s)
        st = self.s[order]
        bar = 4 * self.beat
        long = np.log2((self.e - self.s) / self.beat + 0.05)
        for j in range(t):
            W = w[:, j]
            mean = lambda x: (W * x).sum() / tot[j]  # noqa: B023, E731
            pm, pmid = mean(self.p), mean(pan)
            ps, pans = np.sqrt(mean((self.p - pm) ** 2)) + 1.5, np.sqrt(mean((pan - pmid) ** 2)) + 0.02
            ls = mean(long)
            m1, m2 = (W[:, None] * shape[:, j]).sum(0) / tot[j], (W[:, None] * whole).sum(0) / tot[j]
            d1 = np.sqrt((W[:, None] * (shape[:, j] - m1) ** 2).sum(0) / tot[j]) + 0.5
            d2 = np.sqrt((W[:, None] * (whole - m2) ** 2).sum(0) / tot[j]) + 0.5
            out[:, j, 0] = (self.p - pm) / ps
            out[:, j, 1] = np.abs(pan - pmid) / pans
            out[:, j, 2] = np.abs(shape[:, j] - m1).__truediv__(d1).mean(1)
            out[:, j, 3] = (np.abs(whole - m2) / d2).mean(1)
            out[:, j, 4] = long - ls
        find = lambda x: np.searchsorted(st, x)  # noqa: E731
        for i in range(n):
            s, p = self.s[i], self.p[i]
            now = order[find(s - 0.05):find(s + 0.05)]
            now = now[now != i]
            out[i, :, 5] = q[now].sum(0) if len(now) else 0
            for c, (lo, hi) in ((6, (s - 1.5 * self.beat, s - 0.06)), (7, (s + 0.06, s + 1.5 * self.beat))):  # 앞뒤로 이어지는 가까운 음
                g = order[find(lo):find(hi)]
                if len(g):
                    d = np.abs(self.p[g] - p)[:, None] + 3 * np.abs(self.s[g] - s)[:, None] / self.beat
                    out[i, :, c] = (q[g] * np.exp(-d / 4)).max(0)
            hit, rhythm, count = np.zeros(t), np.zeros(t), 0
            for k in (-8, -4, -2, -1, 1, 2, 4, 8):  # 몇 마디 앞뒤의 같은 자리
                x = s + k * bar
                if not 0 <= x <= st[-1] + 0.1:
                    continue
                g = order[find(x - 0.09):find(x + 0.09)]
                count += 1
                if len(g):
                    rhythm += q[g].max(0)
                    same = g[self.p[g] == p]
                    if len(same):
                        hit += q[same].max(0)
            out[i, :, 8], out[i, :, 9] = hit / max(count, 1), rhythm / max(count, 1)
            g = order[find(s - 2 * self.beat):find(s + 2 * self.beat)]
            g = g[g != i]
            if len(g):  # 이 무렵 울리는 음이름 가운데 이 음의 비중 = 화음과의 어울림
                x = q[g].max(1)
                out[i, :, 10] = x[self.p[g] % 12 == p % 12].sum() / (x.sum() + 1e-6)
                out[i, :, 11] = (q[g] * (self.p[g] == p)[:, None]).max(0)
        best = np.sort(q, 1)
        out[:, :, 12] = q
        out[:, :, 13] = q - np.where(q == best[:, -1:], best[:, -2:-1] if t > 1 else 0, best[:, -1:])
        out[:, :, 14] = q.sum(1, keepdims=True)
        out[:, :, 15] = tot / max(tot.sum(), 1e-6)
        return out


def _trees(x: np.ndarray, m, name: str) -> np.ndarray:
    """저장한 나무들로 확률을 계산한다."""
    feat, cut, left, right, value, start = (m[f"{name}_{k}"] for k in ("feat", "cut", "left", "right", "value", "start"))
    total = np.full(len(x), float(m[f"{name}_base"]))
    rows = np.arange(len(x))
    for s in start:
        at = np.full(len(x), s)
        while True:
            inner = left[at] >= 0
            if not inner.any():
                break
            go = x[rows, feat[at]] <= cut[at]
            at = np.where(inner, np.where(go, s + left[at], s + right[at]), at)
        total += value[at]
    return 1 / (1 + np.exp(-total))


def judge(song: Song, model=None) -> np.ndarray:
    """(후보, 트랙)마다 그 트랙이 그 음을 연주했을 확률."""
    m = model if model is not None else np.load(MODEL)
    n, t = song.v.shape
    base = song.sound().reshape(n * t, -1)
    q = _trees(base, m, "sound").reshape(n, t)
    return _trees(np.concatenate([base, song.flow(q).reshape(n * t, -1)], 1), m, "flow1").reshape(n, t)


SURE, WRONG = 0.5, 0.1   # 옮기는 조건: 새 주인일 확률이 SURE 이상이고, 지금 트랙의 음일 확률은 WRONG 미만


def fix(notes: list[dict], song: Song, q: np.ndarray) -> tuple[list[dict], list[dict]]:
    """(음표, 놓친 음 후보). 음표 [{t, s, e, p, v}] 가운데 주인이 분명히 다른 것만 제 트랙으로 옮기고 f(원래 트랙)를 붙인다.
    판단기는 '누구의 음인가'는 잘 맞히지만 '진짜 음인가'는 실제 곡에서 믿을 만하지 않다. 그래서 음표를 지우거나 더하지 않고,
    빠졌을 수 있는 음은 후보로만 돌려준다."""
    at: dict[int, list[int]] = {}
    for i, n in enumerate(song.notes):
        at.setdefault(n["p"], []).append(i)
    out, maybe, used = [], [], set()
    for n in notes:
        n = dict(n)
        near = [i for i in at.get(n["p"], ()) if abs(song.notes[i]["s"] - n["s"]) < SAME]
        if near and n["t"] in song.tracks:
            i = min(near, key=lambda i: abs(song.notes[i]["s"] - n["s"]))
            used.add(i)
            j = int(q[i].argmax())
            if q[i, j] >= SURE and q[i, song.tracks.index(n["t"])] < WRONG:
                n["t"], n["f"] = song.tracks[j], n["t"]
        out.append(n)
    # 옮겨 간 트랙에 그 음이 이미 있으면 같은 소리가 새어 두 번 잡힌 것이다. 하나만 남긴다(남기면 그 음만 두 배로 크게 연주된다)
    own: dict[tuple, list[float]] = {}
    for n in out:
        if "f" not in n:
            own.setdefault((n["t"], n["p"]), []).append(n["s"])
    keep = []
    for n in out:
        if "f" in n:
            if any(abs(n["s"] - x) < SAME for x in own.get((n["t"], n["p"]), ())):
                continue
            own.setdefault((n["t"], n["p"]), []).append(n["s"])
        keep.append(n)
    out = keep
    for i in np.where(q.max(1) >= SURE)[0]:
        c = song.notes[i]
        if i not in used and not any(o["p"] == c["p"] and abs(o["s"] - c["s"]) < SAME for o in out):
            maybe.append({"t": song.tracks[int(q[i].argmax())], "s": round(c["s"], 3), "e": round(max(c["e"], c["s"] + 0.05), 3), "p": c["p"]})
    return out, maybe
