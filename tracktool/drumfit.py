"""드럼 타격의 본래 소리 찾기 — `drums._fit`을 대신할 수 있는 방식(시험용, 아직 drums.py에 걸려 있지 않음).

`drums._fit`과 같은 입력을 받고 같은 모양의 값을 돌려주므로 `drums._fit = drumfit.fit`으로 바꿔 끼울 수 있다.
바꾼 점(하이햇만):
 1. 묶기 전에 울림이 얼마나 오래가는지로 열린·닫힌 하이햇을 먼저 가른다(arXiv 2509.24853의 규칙을 본뜸:
    다음 하이햇이나 0.15초 중 짧은 쪽까지 가장 작은 크기가 봉우리의 75% 넘음 → '열림'. 크기는 4kHz 위, dB를 바닥 -60dB로
    0~1로 바꾼 값이라 봉우리보다 15dB 넘게 줄지 않으면 열림 — 논문의 '크기'가 무엇인지 몰라 이렇게 해석함).
    그런 다음 종류 안에서만 파형으로 묶는다.
    `drums._groups`는 하이햇 전체에서 최대 3묶음만 만들고 6개 넘게 닮은 무리부터 뽑으므로, 드문 열린 하이햇은
    본을 얻지 못하고 원자료 비율로만 나뉘었다.
 2. 열린 하이햇은 2개만 닮아도 본을 만든다(드물게 치므로). 종류마다 묶음은 4개까지.
 3. 킥·스네어와 0.04초 안에 겹친 하이햇은 묶기에 쓰지 않는다. 하이햇 원자료의 높은 소리에 샌 스네어가 되풀이되어
    '스네어와 겹친 하이햇'끼리 한 묶음이 되고 그 본에 스네어가 섞였다(시험 곡에서 확인).
 4. 어느 묶음에도 못 든 타격(겹친 것 포함)도 같은 종류의 본 가운데 가장 닮은 것에 맞춰(시작 샘플을 맞대어) 본으로 설명한다.
 5. 열린 하이햇의 크기는 첫 0.18초가 아니라 끊길 때까지의 울림 전체로 맞춘다. 다음 하이햇이 울림을 끊는 것(초크)은
    본을 그 자리까지만 쓰는 것으로 나타낸다(`drums._fit`과 같음). 이 항목만은 시험 곡에서 차이가 거의 없었다.
킥·스네어·탐은 `drums._fit`과 똑같이 다룬다."""
from __future__ import annotations

import threading

import numpy as np

from . import drums as D

_lock = threading.Lock()  # _groups가 drums의 FEW·KINDS를 잠깐 바꾸므로 동시에 부르지 않게 한다

OPEN_WIN, OPEN_KEEP = 0.15, 0.75  # 열림 판정: 이 시간(또는 다음 하이햇까지) 안의 가장 작은 크기가 가장 큰 크기의 이 비율 넘음
FEW_OPEN, KINDS_HH = 2, 4         # 열린 하이햇 본을 만들 최소 타격 수, 하이햇 종류마다 나눌 최대 묶음 수
FULL = 1  # 열린 하이햇 크기를 울림 전체로 맞춤(0이면 drums._fit처럼 첫 0.18초)
JOIN = 0.3                        # 묶음 밖 타격을 본에 맞출 때 필요한 최소 닮은 정도
BUSY = 0.04                       # 다른 타악기와 이만큼(초) 가까운 하이햇은 묶기에 쓰지 않는다


def _bright(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, D.BRIGHT, "high", fs=sr, output="sos"), x).astype(np.float32)


def is_open(raw: np.ndarray, pos: list[int], sr: int) -> list[bool]:
    """하이햇 타격마다 열림 여부. 4kHz 위 크기(5ms 칸)로 본다: 봉우리 뒤 창 끝까지 가장 작은 크기가 봉우리의 OPEN_KEEP 넘음."""
    x = _bright(raw.mean(0), sr) if raw.ndim == 2 else _bright(raw, sr)
    hop = int(0.005 * sr)
    out = []
    for j, p in enumerate(pos):
        nxt = pos[j + 1] if j + 1 < len(pos) else len(x)
        p0 = max(p + int(D.LEAD * sr), 0)
        end = min(p0 + int(OPEN_WIN * sr), nxt + int(D.LEAD * sr) - hop, len(x))
        seg = x[p0:end]
        k = len(seg) // hop
        if k < 4:
            out.append(False)
            continue
        env = np.sqrt((seg[:k * hop].reshape(k, hop) ** 2).mean(1))
        top = int(np.argmax(env[:max(k // 3, 1)]))
        out.append(_keeps(env, top))
    return out


def _keeps(env: np.ndarray, top: int) -> bool:
    """'가장 작은 크기 > 가장 큰 크기의 OPEN_KEEP'를 소리 크기(dB, 바닥 -60dB)로 본다. 선형 크기로 보면 열린 하이햇도
    0.15초면 절반 아래로 줄어 모두 '닫힘'이 된다."""
    db = 20 * np.log10(env / (env[top] + 1e-12) + 1e-3)  # 0 ~ -60
    loud = (db + 60) / 60  # 1 = 봉우리, 0 = 60dB 아래
    return float(loud[top:].min()) > OPEN_KEEP


def _groups(raw: np.ndarray, pos: list[int], sr: int, first: int, few: int, kinds: int) -> list[tuple]:
    """`drums._groups`와 같지만 첫 묶음의 최소 크기·묶음 수를 바꿀 수 있다."""
    if first < 6:  # 6개보다 적으면 drums._groups는 아무것도 묶지 않는다
        return _small(raw, pos, sr, few)
    with _lock:
        old = D.FEW, D.KINDS
        try:
            D.FEW, D.KINDS = few, kinds
            return D._groups(raw, pos, sr, D.BRIGHT)
        finally:
            D.FEW, D.KINDS = old


def _small(raw: np.ndarray, pos: list[int], sr: int, few: int) -> list[tuple]:
    """타격이 6개보다 적은 종류(드문 열린 하이햇): 가장 많이 닮은 타격을 기준으로 한 묶음만 만든다."""
    slack, head = int(0.008 * sr), int((D.LEAD + 0.05) * sr)
    x = _bright(raw.mean(0), sr)
    wide = np.pad(x, (2 * slack, head + 4 * slack))
    look = [wide[min(q, raw.shape[1]) + slack:][:head + 2 * slack] for q in pos]
    left = [i for i, w in enumerate(look) if len(w) == head + 2 * slack and (w ** 2).sum() > 0]
    if len(left) < few:
        return []
    best, ref = -1.0, None
    for i in left:
        r = look[i][slack:slack + head]
        s = 0.0
        for j in left:
            if j != i:
                c = look[j]
                off = min(max(D._shift(c, r, 2 * slack), 0), 2 * slack)
                q = c[off:off + head]
                s += float(q @ r) / float(np.sqrt((q @ q) * (r @ r)) + 1e-12)
        if s > best:
            best, ref = s, r
    off = {i: min(max(D._shift(look[i], ref, 2 * slack), 0), 2 * slack) for i in left}
    cut = {i: look[i][off[i]:off[i] + head] for i in left}
    like = {i: float(c @ ref) / float(np.sqrt((c @ c) * (ref @ ref)) + 1e-12) for i, c in cut.items()}
    g = {i: max(float(c @ ref) / (float(ref @ ref) + 1e-12), 0.02) for i, c in cut.items()}
    good = [i for i in left if like[i] >= D.SAME]
    if len(good) < few:
        return []
    return [(good, [pos[i] - slack + off[i] for i in good], [g[i] for i in good], [like[i] for i in good])]


def _hat_groups(raw: np.ndarray, pos: list[int], sr: int, busy: list[bool] | None = None) -> list[tuple]:
    """열림·닫힘으로 먼저 가른 뒤 종류 안에서 묶는다. 돌려주는 모양은 `drums._groups`와 같다(pos의 번호).

    킥·스네어와 겹친 하이햇은 묶기에 쓰지 않는다. 하이햇 원자료의 높은 소리에 샌 스네어가 되풀이되므로 '겹친 하이햇'끼리
    한 묶음이 되어 스네어가 섞인 본이 생긴다(시험 곡에서 확인). 이런 타격은 뒤에 _join이 깨끗한 본에 맞춘다."""
    op = is_open(raw, pos, sr)
    busy = busy or [False] * len(pos)
    out = []
    for want in (False, True):
        cls = [i for i in range(len(pos)) if op[i] == want]
        if not cls:
            continue
        free = [i for i in cls if not busy[i]]
        gs = _build(raw, pos, free, sr, want) or _build(raw, pos, cls, sr, want)  # 겹치지 않은 타격만으로 못 만들면 모두 쓴다
        gs = _join(raw, pos, gs, sr, cls)
        used = {i for g in gs for i in g[0]}
        # 어느 본에도 맞지 않은 타격끼리 한 번 더 묶는다(겹친 것 포함. 겹친 타격 대부분은 위에서 깨끗한 본에 맞춰졌다)
        rest = [i for i in cls if i not in used]
        out += gs + _build(raw, pos, rest, sr, want)
    return out


def _build(raw: np.ndarray, pos: list[int], idx: list[int], sr: int, opened: bool) -> list[tuple]:
    """pos 가운데 idx 번호의 타격만으로 묶는다. 돌려주는 번호는 pos의 번호."""
    if len(idx) < FEW_OPEN:
        return []
    sub = [pos[i] for i in idx]
    gs = _groups(raw, sub, sr, 6 if len(idx) >= 6 else FEW_OPEN, FEW_OPEN if opened else D.FEW, KINDS_HH)
    if not gs and (opened or len(idx) >= 6):
        gs = _small(raw, sub, sr, FEW_OPEN if opened else D.FEW)
    return [([idx[i] for i in who], at, g, like) for who, at, g, like in gs]


def _refs(raw: np.ndarray, groups: list[tuple], sr: int) -> list:
    """묶음마다 평균 파형(4kHz 위, 첫 0.06초)."""
    slack, head = int(0.008 * sr), int((D.LEAD + 0.05) * sr)
    x = _bright(raw.mean(0), sr)
    wide = np.pad(x, (2 * slack, head + 4 * slack))
    refs = []
    for who, at, g, like in groups:
        cuts = [(gg, wide[min(a, len(x)) + 2 * slack:][:head]) for gg, a in zip(g, at)]
        cuts = [(gg, c) for gg, c in cuts if len(c) == head]
        refs.append(sum(gg * c for gg, c in cuts) / (sum(gg * gg for gg, _ in cuts) + 1e-12) if cuts else None)
    return refs


def _join(raw: np.ndarray, pos: list[int], groups: list[tuple], sr: int, only: list[int] | None = None) -> list[tuple]:
    """묶음 밖 타격을 가장 닮은 묶음에 넣는다. 묶음의 평균 파형(4kHz 위, 첫 0.06초)에 시작 샘플을 맞대어 본다."""
    if not groups:
        return groups
    slack, head = int(0.008 * sr), int((D.LEAD + 0.05) * sr)
    x = _bright(raw.mean(0), sr)
    wide = np.pad(x, (2 * slack, head + 4 * slack))
    look = lambda q: wide[min(max(q, -slack), len(x)) + slack:][:head + 2 * slack]  # noqa: E731  q는 pos 기준(앞쪽 slack 포함)
    refs = _refs(raw, groups, sr)
    used = {i for who, *_ in groups for i in who}
    groups = [(list(w), list(a), list(g), list(l)) for w, a, g, l in groups]
    for i in (range(len(pos)) if only is None else only):
        q = pos[i]
        if i in used:
            continue
        w = look(q)
        if len(w) < head + 2 * slack or (w ** 2).sum() <= 0:
            continue
        best = None
        for c, ref in enumerate(refs):
            if ref is None:
                continue
            off = min(max(D._shift(w, ref, 2 * slack), 0), 2 * slack)
            cut = w[off:off + head]
            lk = float(cut @ ref) / float(np.sqrt((cut @ cut) * (ref @ ref)) + 1e-12)
            if best is None or lk > best[0]:
                best = (lk, c, off, max(float(cut @ ref) / (float(ref @ ref) + 1e-12), 0.02))
        if best and best[0] >= JOIN:
            lk, c, off, gg = best
            groups[c][0].append(i)
            groups[c][1].append(q - slack + off)
            groups[c][2].append(gg)
            groups[c][3].append(lk)
    return groups


def _near(when: list[float], other: list[float]) -> np.ndarray:
    """when마다 other 가운데 가장 가까운 것까지의 시간."""
    o = np.sort(np.asarray(other, float))
    w = np.asarray(when, float)
    if not len(o):
        return np.full(len(w), np.inf)
    j = np.clip(np.searchsorted(o, w), 1, len(o)) if len(o) > 1 else np.ones(len(w), int)
    a, b = o[np.clip(j - 1, 0, len(o) - 1)], o[np.clip(j, 0, len(o) - 1)]
    return np.minimum(np.abs(w - a), np.abs(w - b))


def fit(audio: np.ndarray, parts: dict[str, np.ndarray], notes: list[dict], track: str, sr: int) -> dict:
    """`drums._fit`과 같은 값. 하이햇 묶기만 다르다(위 설명)."""
    R, got, alike, opened = audio.astype(np.float32).copy(), {}, {}, set()
    head, n = int((D.LEAD + 0.05) * sr), audio.shape[1]
    for k, raw in parts.items():
        ids = [i for i, x in enumerate(notes) if x["t"] == track and x["p"] == D.PITCH[k] and not x.get("w")]
        if len(ids) < 6:
            continue
        size = int((D.RING.get(k, 1.0) + D.LEAD) * sr)
        pos = [D._place(notes[i], sr) for i in ids]
        if k == "hh":
            busy = list(_near([notes[i]["s"] for i in ids], [m["s"] for m in notes if m["t"] == track and m["p"] != D.PITCH[k]]) < BUSY)
            groups = _join(raw, pos, _hat_groups(raw, pos, sr, busy), sr)
            op = is_open(raw, pos, sr)
        else:
            groups = D._groups(raw, pos, sr, 0)
        for c, (who, at, g, like) in enumerate(groups):
            room = [min(size, n - x) for x in at]
            if k == "hh":  # 다음 하이햇이 울림을 끊는다
                room = [min(m, max(min((q for q in pos if q > x + head // 2), default=n) - x, head)) for m, x in zip(room, at)]
                if sum(op[i] for i in who) * 2 > len(who):
                    opened.add((k, c))
            got[k, c] = [[ids[i] for i in who], at, g, room, np.zeros((2, size), np.float32), raw]
            alike.update({ids[i]: v for i, v in zip(who, like)})
    for turn in range(D.TURNS):
        for key, h in got.items():
            ids, at, g, room, T, raw = h[:6]
            up, down = np.zeros_like(T), np.full(T.shape[1], 1e-9, np.float32)
            src = raw if turn == 0 else R
            for a, x, m in zip(at, g, room):
                s = max(-a, 0)
                c = src[:, a + s:a + m]
                up[:, s:s + c.shape[1]] += x * (c + (x * T[:, s:s + c.shape[1]] if turn else 0))
                down[s:s + c.shape[1]] += x * x
            if turn == 0:
                h.append(up / down)
            pull = D.HOLD * float(sum(x * x for x in g))
            new = (up + pull * h[6]) / (down + pull)
            f = int(0.03 * sr)
            new[:, -f:] *= np.linspace(1, 0, f)
            span = None if key in opened and FULL else head * 3  # 열린 하이햇은 울림 전체로 크기를 맞춘다
            for i, (a, x, m) in enumerate(zip(at, g, room)):
                s = max(-a, 0)
                e = R[:, a + s:a + m]
                m = s + e.shape[1]
                e += x * T[:, s:m]
                q = new[:, s:s + (m - s if span is None else min(span, m - s))]
                g[i] = max(float((e[:, :q.shape[1]] * q).sum()) / (float((q ** 2).sum()) + 1e-9), 0.0)
                e -= g[i] * new[:, s:m]
            h[4] = new
    return {"left": R, "alike": alike, "kinds": {k: (h[4], {i: (a, x, m) for i, a, x, m in zip(*h[:4])}) for k, h in got.items()}}
