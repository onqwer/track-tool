"""곡을 말한 길이로 줄이기. 마디 단위로 빼고, 이어 붙인 자리가 원래 이어지던 것처럼 들리는 곳만 고른다.

- 마디끼리 닮은 정도(sections.similarity)에서, i마디 다음에 j마디로 건너뛰는 값은 "j가 원래 올 i+1과 얼마나 다른가"와
  "j 바로 앞 마디가 i와 얼마나 다른가"의 평균이다(되풀이되는 곳끼리 이으면 0에 가깝다).
- 처음과 끝 마디는 남긴다. 되풀이되는 구간 가운데 노래가 있고 가장 큰 것(대개 후렴)을 적어도 한 번은 남긴다.
- 길이마다 건너뛰는 값의 합이 가장 작은 길을 동적 계획법으로 모두 구하고, 말한 길이와의 차이까지 더해 고른다."""
from __future__ import annotations

import numpy as np

from . import sections

RUN = 4       # 이어서 들리는 토막의 가장 짧은 길이(마디)
JUMPS = 5     # 건너뛰는 횟수의 한도
EACH = 0.15   # 건너뛸 때마다 더하는 값: 비슷하면 적게 자른다
OFF = 4.0     # 길이가 10% 어긋나는 것을 건너뛰기 값 0.4로 친다
NEAR = 0.1    # 말한 길이에서 이만큼까지만 벗어난다
CUT = 0.5     # 노래하는 중간을 자르는 값(떠나는 쪽·들어가는 쪽마다). 위의 넷과 함께 근사값이다


def singing(vocals: np.ndarray | None, edges: np.ndarray, sr: int) -> np.ndarray:
    """마디 경계마다 노래가 걸쳐 있는가(앞뒤 0.15초가 모두 들리는 소리의 20dB 안)."""
    if vocals is None or not np.abs(vocals).max(initial=0) > 1e-4:
        return np.zeros(len(edges), bool)
    level = lambda a, b: 10 * np.log10(np.mean(vocals[max(int(a * sr), 0):max(int(b * sr), 1)] ** 2) + 1e-12) if b * sr > 1 and a * sr < len(vocals) else -120.0  # noqa: E731
    w = int(sr * 0.15)
    e = 10 * np.log10((vocals[:len(vocals) // w * w].reshape(-1, w) ** 2).mean(1) + 1e-12)
    floor = np.percentile(e[e > e.max() - 40], 90) - 20
    return np.array([level(t - 0.15, t) > floor and level(t, t + 0.15) > floor for t in edges])


def seam(full: np.ndarray, harmony: np.ndarray, starts: np.ndarray, beat: float, sr: int) -> np.ndarray:
    """E[i, j]: i마디 뒤에 j마디를 이으면 이음매의 한 박이 원래 나왔을 소리와 얼마나 다른가. 0은 똑같음, 1은 이 곡의 아무 두 마디."""
    import librosa
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=full, sr=sr, n_mels=64, hop_length=512) + 1e-7)
    chroma = librosa.feature.chroma_cqt(y=harmony, sr=sr, hop_length=512)
    def at(x, a, b):
        i = min(max(int(a * sr / 512), 0), x.shape[1] - 1)   # 박이 소리보다 길게 적힌 곡은 마지막 칸을 쓴다
        return x[:, i:max(int(b * sr / 512), i + 1)].mean(1)
    d = 0
    for x, unit in ((mel, False), (chroma, True)):
        for shift in (0.0, -beat):   # j의 첫 박 ↔ 원래 올 마디의 첫 박, j 앞의 한 박 ↔ i의 마지막 박
            v = np.stack([at(x, s + shift, s + shift + beat) for s in starts])
            v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9) if unit else v
            far = np.sqrt(((v[:, None] - v[None]) ** 2).mean(-1))
            d = d + far / (np.median(far[np.triu_indices(len(far), 1)]) + 1e-9) / 4
    return np.vstack([d[1:], np.full((1, len(d)), np.inf)])


def jump_cost(S: np.ndarray, E: np.ndarray) -> np.ndarray:
    """J[i, j]: i마디 뒤에 j마디를 잇는 값."""
    n = len(S)
    J = np.full((n, n), np.inf)
    for i in range(n - 1):
        j = np.arange(i + 2, n)
        J[i, j] = 1 - (S[i + 1, j] + S[i, j - 1]) / 2 + E[i, j] + EACH
    return J


def path(S: np.ndarray, E: np.ndarray, lengths: np.ndarray, seconds: float, must: list[tuple[int, int]] = ()) -> list[tuple[int, int]] | None:
    """남길 마디 토막 [(처음, 끝+1)]. must 가운데 하나는 통째로 들어간다. 길이를 맞출 수 없으면 None."""
    n, J, best, pick = len(S), jump_cost(S, E), np.inf, None
    grid = float(np.median(lengths)) / 4   # 길이는 마디의 4분의 1 단위로 센다
    d = np.maximum(np.round(lengths / grid).astype(int), 1)
    top = int(seconds * (1 + NEAR) / grid) + 1
    for a, b in must or [(0, 0)]:
        # cost[c][i][t]: c번 건너뛰고 i마디로 토막이 끝날 수 있을 때(토막 길이 ≥ RUN), 지금까지 t
        cum = np.concatenate([[0], np.cumsum(d)])
        cost = np.full((JUMPS + 1, n, top + 1), np.inf)
        back: dict = {}
        begin = np.full((n, top + 1), np.inf)   # 토막이 i에서 시작하며 그 앞까지 t를 씀
        begin[0, 0] = 0
        prev = {(0, 0): None}
        for c in range(JUMPS + 1):
            came: dict = {}
            for s in range(n):
                live = np.flatnonzero(np.isfinite(begin[s]))
                if not len(live) or a < s < b:
                    continue
                for e in range(s + RUN, n + 1):
                    if a < e < b:
                        continue
                    t = live + cum[e] - cum[s]
                    ok = t <= top
                    if not ok.any():
                        break
                    v = begin[s][live[ok]]
                    better = v < cost[c, e - 1, t[ok]]
                    cost[c, e - 1, t[ok][better]] = v[better]
                    for q in t[ok][better]:
                        came[e - 1, int(q)] = s
            back[c] = (came, prev)
            begin, prev = np.full((n, top + 1), np.inf), {}
            for i in range(n - 1):
                live = np.flatnonzero(np.isfinite(cost[c, i]))
                if not len(live) or c == JUMPS:
                    continue
                for j in range(i + 2, n - RUN + 1):
                    if b > a and i < a and j > a:   # must를 건너뛴다
                        continue
                    v = cost[c, i, live] + J[i, j]
                    better = v < begin[j, live]
                    begin[j, live[better]] = v[better]
                    for q in live[better]:
                        prev[j, int(q)] = i
        for c in range(1, JUMPS + 1):   # 한 번도 건너뛰지 않으면 곡 그대로다
            for t in np.flatnonzero(np.isfinite(cost[c, n - 1])):
                off = abs(t * grid - seconds) / seconds
                if off <= NEAR and cost[c, n - 1, t] + OFF * off < best:
                    runs, i, q, k = [], n - 1, int(t), c
                    while True:
                        s = back[k][0][i, q]
                        runs.append((s, i + 1))
                        q -= int(cum[i + 1] - cum[s])
                        if k == 0:
                            break
                        i, k = back[k][1][s, q], k - 1
                    best, pick = cost[c, n - 1, t] + OFF * off, runs[::-1]
    return pick


def chorus(cuts: list[int], names: list[str], loud: np.ndarray, sung: np.ndarray) -> list[tuple[int, int]]:
    """꼭 남길 구간의 후보: 두 번 넘게 나오는 구간 가운데 노래가 있고 가장 큰 것(대개 후렴). 되풀이가 없으면 노래가 있는 가장 큰 구간.
    loud: 마디마다 크기(dB), sung: 마디마다 노래가 들리는가."""
    spans = list(zip(cuts, [*cuts[1:], len(loud)]))
    groups = {n: [s for s, m in zip(spans, names) if m == n] for n in dict.fromkeys(names)}
    bars = {n: np.concatenate([np.arange(a, b) for a, b in g]) for n, g in groups.items()}
    for ok in (lambda n: len(groups[n]) > 1 and sung[bars[n]].mean() > 0.5, lambda n: sung[bars[n]].mean() > 0.5, lambda n: len(groups[n]) > 1):
        if left := [n for n in groups if ok(n)]:
            return groups[max(left, key=lambda n: float(loud[bars[n]].mean()))]
    return []


def choose(harmony, full, vocals, beats, bar: int, meter: int, seconds: float, sr: int = sections.SR) -> list[tuple[float, float]]:
    """남길 구간 [(초, 초)]."""
    if len(beats) < meter * 8:
        raise ValueError("박자를 찾지 못했거나 너무 짧은 곡이라 줄일 수 없어요.")
    starts, chord, tone = sections.features(harmony, full, beats, bar, meter, sr)
    S = sections.similarity(chord, tone)
    edges = np.append(starts, len(full) / sr)
    lengths = np.diff(edges)
    E = seam(full, harmony, starts, float(np.median(np.diff(beats))), sr)
    on = singing(vocals, edges, sr).astype(float)
    E[:-1] += CUT * (on[1:-1, None] + on[None, :-1])   # i마디 끝에서 떠나고 j마디 처음으로 들어간다
    cuts = sections.boundaries(S)
    level = lambda y: np.array([10 * np.log10(np.mean(y[int(p * sr):max(int(q * sr), int(p * sr) + 1)] ** 2) + 1e-12) for p, q in zip(edges, edges[1:])])  # noqa: E731
    loud, voice = level(full), level(vocals) if vocals is not None else np.full(len(starts), -120.0)
    must = []
    for a, b in chorus(cuts, sections.labels(S, cuts), loud, voice > max(voice.max() - 20, -60)):
        while b - a > RUN and edges[b] - edges[a] > seconds / 2:   # 길면 앞부분만이라도
            b -= 1
        must.append((a, b))
    got = path(S, E, lengths, seconds, must) or path(S, E, lengths, seconds)
    if got is None:
        raise ValueError("자연스럽게 이어지는 자리를 찾지 못했어요. 길이를 조금 다르게 말해 주세요.")
    return [(float(edges[a]), float(edges[b])) for a, b in got]


def from_stems(stems: dict, score: dict, seconds: float) -> list[tuple[float, float]]:
    """앱에서 부를 때: 트랙 파일과 노트 자료로 남길 구간을 고른다."""
    from .score import sings
    mono = sections.load_mono(stems, score)
    full = sum(mono.values())
    tones = [k for k in mono if sections.tonal(k)]
    sung = [mono[k] for k in mono if sings(k)]
    return choose(sum(mono[k] for k in tones) if tones else full, full, sum(sung) if sung else None, score["beats"], score.get("bar", 0), score.get("meter") or 4, seconds)
