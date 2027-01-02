"""되풀이되는 마디로 분리에서 샌 소리 되찾기(E2).

같은 반주가 돌아오는 마디들은 트랙마다 소리도 거의 같아야 한다. 그런데 분리 모델은 어떤 마디에서만 한 트랙의 소리를
다른 트랙으로 보내곤 한다(예: 보컬이 들어온 마디에서 기타 고음이 다른 트랙으로 감). 그래서
1. 박(beats.find)과 마디(sections.bar_starts)를 찾고, 마디를 박마다 CELLS칸으로 나눠 마디끼리 같은 자리를 맞춘다.
2. 어느 마디가 되풀이인지는 **원곡**의 드럼·베이스 음역이 아니라 드럼·베이스 트랙의 합으로 본다(없으면 원곡).
   원곡과 드럼·베이스는 보컬이 들어와도 덜 바뀐다.
3. 되풀이 무리(자기 + 닮은 마디, MIN_REP개 이상) 안에서 트랙마다 칸·주파수별 가운데값(median)을 "보통 크기"로 삼는다.
4. 한 마디에서 어떤 트랙이 보통 크기의 DROP배 아래로 떨어졌고, 같은 칸·주파수에서 다른 트랙이 보통보다 크면,
   그 넘친 만큼을 떨어진 트랙으로 옮긴다. 한 트랙의 한 칸에서 옮기는 양은 그 칸 소리의 LIMIT배를 넘지 않는다.
옮기기는 주는 트랙의 STFT에 비율을 곱한 것 하나를 만들어 받는 쪽에 더하고 주는 쪽에서 빼므로, 트랙의 합은 그대로다
(소리를 만들거나 지우지 않는다). 되풀이가 없는 곡은 아무것도 바꾸지 않는다.
생각은 REPET(Rafii·Pardo 2013)와 KAM(Liutkus 외 2014)의 "되풀이 자리끼리의 가운데값"에서 빌렸고 코드는 새로 썼다.

아래 값은 실제 자료로 정하지 않았다(클라우드에서 자료를 받을 수 없었음). 합성 시험은 동작 확인일 뿐 품질 근거가 아니다.
실제 곡으로 재기: python tests/measure_real.py score 저장폴더 --part 짝 --method tracktool/repeat.py --json 결과.jsonl
되풀이 있는 곡/없는 곡 나눠 보기: python tracktool/repeat.py split 저장폴더 결과.jsonl"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # measure_real.py가 파일로 불러올 때와 직접 돌릴 때
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import beats as BT  # noqa: E402
from tracktool import plan as PL  # noqa: E402
from tracktool.sections import bar_starts  # noqa: E402

SR = 44100
NFFT, HOP = 2048, 512
CELLS = 4        # 한 박을 몇 칸으로 나눠 맞출지(16분음표)
BANDS = 48       # 마디 닮음을 볼 때 주파수를 묶는 띠 수
SIM = 0.6        # 두 마디를 되풀이로 볼 닮음 하한(-1~1)
MIN_REP = 3      # 가운데값을 믿으려면 무리에 마디가 이만큼은 있어야 한다(자기 포함)
DROP = 0.5       # 보통 크기의 이 배 아래면 "빠졌다"
LIMIT = 0.5      # 주는 트랙의 한 칸·주파수에서 옮길 수 있는 비율의 상한
FLOOR = 0.05     # 받는 트랙의 보통 크기가 원곡 보통 크기의 이 배는 넘어야 옮긴다(조용한 잡음 트랙 제외)
GUIDE = {"drums", "percussion", "bass", "double-bass"}
LAST: dict = {}  # 마지막으로 처리한 곡의 요약(재는 쪽에서 본다)


def _family(name: str) -> str:
    return PL.PARENT.get(name, name)


def _stft(x: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.stft(np.ascontiguousarray(x, dtype=np.float32), n_fft=NFFT, hop_length=HOP)


def _istft(X: np.ndarray, n: int) -> np.ndarray:
    import librosa
    return librosa.istft(X, hop_length=HOP, n_fft=NFFT, length=n)


def _grid(beats, meter: int, seconds: float, frames: int):
    """(칸 경계 프레임 번호, 마디마다 첫 칸 번호). 완전한 마디만."""
    b = np.asarray(beats, float)
    firsts, edges = bar_starts(b, 0, meter, seconds)
    sub = np.concatenate([np.linspace(p, q, CELLS, endpoint=False) for p, q in zip(edges[:-1], edges[1:])] + [edges[-1:]])
    f = np.clip(np.round(sub * SR / HOP).astype(int), 0, frames)
    bars = [a * CELLS for a in firsts if a + meter <= len(b) and edges[a + meter] <= seconds + 1e-6]
    return f, bars


def _cells(M: np.ndarray, f: np.ndarray) -> np.ndarray:
    """프레임 크기 M(F, T)를 칸마다 평균 → (칸 수, F)."""
    T = M.shape[1]
    return np.stack([M[:, min(a, T - 1):max(b, min(a, T - 1) + 1)].mean(1) for a, b in zip(f[:-1], f[1:])])


def groups(guide_cells: np.ndarray, bars: list[int], width: int, sim: float = SIM) -> tuple[np.ndarray, list[list[int]]]:
    """마디끼리의 닮음 표와 마디마다 되풀이 무리(자기 포함 번호 목록)."""
    if len(bars) < 2:
        return np.zeros((len(bars), len(bars))), [[i] for i in range(len(bars))]
    F = guide_cells.shape[1]
    cut = np.unique(np.round(np.geomspace(1, F, BANDS + 1)).astype(int) - 1)  # 낮은 음역을 촘촘히
    L = np.log1p(np.stack([np.add.reduceat(guide_cells[c:c + width], cut[:-1], axis=1) for c in bars]) * 100)
    L = L - L.mean((0, 1))                  # 띠마다 곡 전체 평균을 뺀다(음색 기울기가 같다고 닮아 보이지 않게). 칸 모양(리듬)은 남긴다
    v = L.reshape(len(bars), -1)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    S = v @ v.T
    return S, [[i] + [j for j in range(len(bars)) if j != i and S[i, j] >= sim] for i in range(len(bars))]


def recover(tracks: dict[str, np.ndarray], mix: np.ndarray, beats=None, meter: int = 4, **opt) -> dict[str, np.ndarray]:
    """tracks {이름: (2, n) 또는 (n,)}에서 되풀이 마디 기준으로 샌 소리를 되돌린다. 합은 그대로. beats(초)가 없으면 찾는다."""
    global LAST
    drop, limit, floor = opt.get("drop", DROP), opt.get("limit", LIMIT), opt.get("floor", FLOOR)
    names = list(tracks)
    out = {k: np.array(v, dtype=np.float32, copy=True) for k, v in tracks.items()}
    LAST = {"bars": 0, "repeated": 0, "moved": 0.0}
    if len(names) < 2:
        return out
    n = out[names[0]].shape[-1]
    if beats is None:
        import librosa
        mono = np.asarray(mix, np.float32).reshape(-1, n).mean(0)
        beats = BT.find(librosa.resample(mono, orig_sr=SR, target_sr=BT.SR))
    if len(beats) < meter * 2:
        return out
    X = {k: _stft(out[k]) for k in names}
    mag = {k: np.abs(x).reshape(-1, *x.shape[-2:]).mean(0) for k, x in X.items()}
    frames = next(iter(mag.values())).shape[1]
    f, bars = _grid(beats, meter, n / SR, frames)
    width = meter * CELLS
    LAST["bars"] = len(bars)
    if len(bars) < MIN_REP:
        return out
    C = {k: _cells(m, f) for k, m in mag.items()}
    mixc = _cells(np.abs(_stft(mix)).reshape(-1, *mag[names[0]].shape).mean(0), f)
    guide = [k for k in names if _family(k) in GUIDE or k in GUIDE]
    gc = sum(C[k] for k in guide) if guide else mixc
    _, grp = groups(gc, bars, width, opt.get("sim", SIM))
    ratio = {k: np.zeros((len(f) - 1, mixc.shape[1]), np.float32) for k in names}  # 주는 트랙 → 칸마다 옮길 비율
    to = {}                                                                       # (주는 쪽, 받는 쪽) → 비율
    for i, g in enumerate(grp):
        if len(g) < MIN_REP:
            continue
        LAST["repeated"] += 1
        a = bars[i]
        sl = slice(a, a + width)
        typ = {k: np.median(np.stack([C[k][bars[j]:bars[j] + width] for j in g]), 0) for k in names}
        tmix = np.median(np.stack([mixc[bars[j]:bars[j] + width] for j in g]), 0)
        now = {k: C[k][sl] for k in names}
        excess = {k: np.maximum(now[k] - typ[k], 0) for k in names}
        every = sum(excess.values())
        for k in names:
            lack = np.where((now[k] < drop * typ[k]) & (typ[k] > floor * tmix), typ[k] - now[k], 0)
            if not lack.any():
                continue
            pool = every - excess[k] + 1e-12
            share = np.minimum(1, lack / pool)
            for j in names:
                if j == k:
                    continue
                r = np.minimum(excess[j] * share / (now[j] + 1e-12), limit)
                if r.any():
                    to.setdefault((j, k), np.zeros_like(ratio[j]))[sl] += r
                    ratio[j][sl] += r
    for (j, k), r in to.items():                      # 한 트랙이 여러 곳에 주더라도 합이 LIMIT를 넘지 않게
        tot = ratio[j]
        r *= np.where(tot > limit, limit / (tot + 1e-12), 1)
    moved, total = 0.0, sum(float((out[k] ** 2).sum()) for k in names) + 1e-12
    cell = np.full(frames, len(f) - 1)                # 프레임마다 칸 번호(칸 밖은 맨 끝의 0 줄)
    for c in range(len(f) - 1):
        cell[f[c]:f[c + 1]] = c
    give = {k: np.zeros_like(X[k]) for k in names}    # 주는 쪽에서 뺄 것
    take = {k: np.zeros_like(X[k]) for k in names}    # 받는 쪽에 더할 것
    for (j, k), r in to.items():
        if r.max() < 0.02:                            # 아주 작은 옮김은 계산만 늘린다(합은 어차피 그대로)
            continue
        R = np.vstack([r, np.zeros((1, r.shape[1]), r.dtype)])[cell].T
        d = X[j] * R
        give[j] += d
        take[k] += d
    for k in names:  # STFT가 선형이라 쌍마다가 아니라 트랙마다 한 번씩 되돌려도 합은 같다
        if np.any(take[k]):
            out[k] += _istft(take[k], n).astype(np.float32)
        if np.any(give[k]):
            d = _istft(give[k], n).astype(np.float32)
            out[k] -= d
            moved += float((d ** 2).sum())
    LAST["moved"] = moved / total
    return out


def raw(tracks: dict[str, np.ndarray], mix: np.ndarray) -> dict[str, np.ndarray]:
    """tests/measure_real.py --method 용: 모델 출력 {이름: (2, 샘플)} → 고친 것."""
    got = recover(tracks, mix)
    print(f"[repeat] 마디 {LAST['bars']} 되풀이 {LAST['repeated']} 옮긴 양 {LAST['moved'] * 100:.2f}%", file=sys.stderr, flush=True)
    return got


def split(folder: Path, jsonl: Path):
    """measure_real.py score --json 결과를 되풀이 있는 곡/없는 곡으로 나눠 차이를 본다."""
    import json
    rows = [json.loads(x) for x in Path(jsonl).read_text(encoding="utf-8").splitlines() if x.strip()]
    has = {}
    for r in rows:
        z = np.load(Path(folder) / f"{r['i']:02d}.npz")
        recover({k[2:]: z[k] for k in z.files if k[:2] == "R_"}, z["mix"])
        has[r["i"]] = LAST["repeated"] > 0 and LAST["moved"] > 0
    rng = np.random.default_rng(0)
    for label, want in (("되풀이 있음", True), ("되풀이 없음", False)):
        part = [r for r in rows if has[r["i"]] == want and "new" in r]
        print(f"{label}: {len(part)}곡")
        if not part:
            continue
        for p, ko in (("d", "드럼"), ("v", "보컬"), ("b", "베이스"), ("o", "나머지")):
            d = np.array([r["new"][p] - r["now"][p] for r in part])
            lo, hi = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
            print(f"  {ko:4s} 차이 {d.mean():+.2f} [95% {lo:+.2f} ~ {hi:+.2f}] 나빠진 곡 {(d < -.1).sum()}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "split":
        split(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        print(__doc__)
