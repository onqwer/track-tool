"""루프 맞춰 넣기(docs/LOGIC_PLAN.md 12단계 ④).

루프를 재서(빠르기·마디 수·조·드럼인지) 곡의 박 목록에 맞춰 늘이고, 조 차이만큼 이조한 소리를 만든다.

재기: 루프 파일은 한 바퀴가 딱 맞게 잘려 있다고 본다. 그러면 길이 L초 안의 박 수는 한 마디 박 수 × (1, 2, 4, 8)마디 가운데
하나라서 빠르기 후보가 몇 개뿐이다. 후보마다 박 자리와 박 사이(반 박) 자리의 소리 세기 차이를 보고, 낮은 소리에 무게를 둔다
(킥·스네어·베이스가 박을 짚고, 하이햇·아르페지오는 박을 잘게 나눈다). 두 배·절반 후보가 비슷하면 빠르기 선호(PRIOR)로 고른다.
파일 이름에 "120bpm"처럼 빠르기가 있으면 그것을 믿는다.
조: 크로마 평균을 Krumhansl 프로파일과 견준다(analyze.estimate_key와 같은 방법).
맞추기: 이조는 다시 샘플링(재생 속도)으로 하고, 그 때문에 바뀐 길이와 곡의 빠르기 차이를 함께 flex.warp 한 번으로 맞춘다.
루프의 박·8분 자리와 찾은 타점을 곡의 박 목록 위 같은 박 위치로 옮기므로(박 사이는 곧은 선), 곡의 빠르기가 조금씩 변해도
박마다 다시 맞는다. 드럼 루프는 이조하지 않는다. 늘이는 배율은 SPAN 안만 받는다."""
from __future__ import annotations

import re
from fractions import Fraction

import numpy as np

from . import flex
from .analyze import MAJOR, MINOR, NOTES

SR = 22050          # 재기에 쓰는 표본율
HOP = 64            # 재기 칸(샘플). 약 2.9ms
BARS = (1, 2, 4, 8)
LOW, HIGH = 60.0, 200.0   # 후보로 보는 빠르기(BPM)
PRIOR = (110.0, 0.5)      # 빠르기 선호: 가운데(BPM)와 넓이(옥타브). 고른 자료로 정했다(tests/test_loops.py)
TILT = 2.0                # 낮은 소리에 주는 무게: 멜 칸 k의 무게 = (1 + k)^-TILT. 고른 자료로 정했다
DRUMMY = 0.45             # 화음 성분의 몫이 이보다 작으면 드럼 루프로 본다
PRE = 0.002               # 다듬은 타점을 이만큼(초) 앞에 둔다
SPAN = (0.55, 2.0)        # 늘이거나 줄일 수 있는 배율(이조 포함). 0.51배에서 flex._wsola가 멈췄다(배열 길이가 안 맞음)
ONGRID = 0.012            # 16분·셋잇단 칸에서 이만큼(초) 안이면 칸 위의 타점
GAP = flex.LEAD + flex.HEAD + 0.004   # 고른 타점 사이의 가장 짧은 간격(초)
FLATS = {"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10}
SHORT = 0.3               # 이보다 짧으면(초) 빠르기를 잴 수 없다
DRUM_WORDS = ("drum", "beat", "perc", "kick", "snare", "hat", "break", "드럼", "비트", "타악")


def _mono(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    y = np.asarray(x, np.float32)
    y = y.mean(0) if y.ndim == 2 else y
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


def rises(y: np.ndarray) -> np.ndarray:
    """멜 칸마다 소리가 새로 커진 양 (칸, 한 바퀴의 칸 수 = 루프 길이 / HOP). 두 번 이어 붙여 0초의 타점도 잡는다."""
    import librosa
    n = int(np.ceil(len(y) / HOP))
    S = librosa.feature.melspectrogram(y=np.tile(y, 2), sr=SR, n_fft=1024, hop_length=HOP, n_mels=64, fmax=8000)
    L = np.log1p(S / (S.max() + 1e-12) * 1000)
    up = np.maximum(np.diff(L, axis=1, prepend=L[:, :1]), 0)
    return up[:, n:2 * n] if up.shape[1] >= 2 * n else np.resize(up, (up.shape[0], n))


def _envelope(up: np.ndarray, tilt: float) -> np.ndarray:
    w = (1 + np.arange(up.shape[0])) ** -float(tilt)
    return (up * w[:, None]).sum(0) / w.sum()


def _salience(e: np.ndarray, period: float, count: int) -> float:
    """박 자리의 세기 - 반 박 자리의 세기(한 바퀴를 돌아가며). period는 칸 단위."""
    n = len(e)
    big = np.maximum.reduce([np.roll(e, s) for s in (-1, 0, 1)])  # 한 칸 어긋남을 봐준다
    on = big[np.round(np.arange(count) * period).astype(int) % n].mean()
    off = big[np.round((np.arange(count) + 0.5) * period).astype(int) % n].mean()
    return float(on - off) / (float(big.mean()) + 1e-9)


def candidates(seconds: float, meter: int = 4) -> list[tuple[float, int]]:
    """루프 길이로 가능한 (빠르기, 마디 수)."""
    out = []
    for bars in BARS:
        bpm = 60 * bars * meter / seconds
        if LOW <= bpm <= HIGH:
            out.append((bpm, bars))
    return out


def name_tempo(name: str | None) -> float | None:
    if not name:
        return None
    m = re.search(r"(\d{2,3}(?:\.\d+)?)\s*(?:bpm|BPM|Bpm)", name)
    return float(m.group(1)) if m else None


def find_tempo(y: np.ndarray, meter: int = 4, prior=None, tilt=None, name: str | None = None, up=None,
               song_bpm: float | None = None) -> tuple[float, int, dict]:
    """(빠르기, 마디 수, 후보별 점수). y는 SR의 한 채널. up은 미리 구한 rises(y).
    song_bpm을 주면 선호의 가운데를 곡의 빠르기로 옮긴다(넣을 곡에 가까운 두 배·절반을 고른다)."""
    seconds = len(y) / SR
    cands = candidates(seconds, meter) or [(60 * meter / seconds, 1)]
    hint = name_tempo(name)
    if hint:
        bpm, bars = min(cands, key=lambda c: abs(np.log2(c[0] / hint)))
        if abs(np.log2(bpm / hint)) < 0.05:
            return bpm, bars, {"name": hint}
    center, width = prior or PRIOR
    if song_bpm:
        center = float(song_bpm)
    e = _envelope(rises(y) if up is None else up, TILT if tilt is None else tilt)
    scores = {}
    for bpm, bars in cands:
        count = bars * meter
        s = _salience(e, len(e) / count, count)
        scores[round(bpm, 3)] = s * np.exp(-0.5 * (np.log2(bpm / center) / width) ** 2)
    bpm, bars = max(cands, key=lambda c: scores[round(c[0], 3)])
    return bpm, bars, scores


def find_key(y: np.ndarray) -> tuple[int | None, str | None, float]:
    """(으뜸음 0~11, "major"/"minor", 상관)."""
    import librosa
    if np.abs(y).max() < 1e-4:
        return None, None, 0.0
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # 낮은 옥타브의 창이 짧은 루프보다 길다는 경고
        chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=512).mean(1)
    if chroma.sum() <= 0:
        return None, None, 0.0
    best = (None, None, -2.0)
    for i in range(12):
        for prof, mode in ((MAJOR, "major"), (MINOR, "minor")):
            r = float(np.corrcoef(np.roll(prof, i), chroma)[0, 1])
            if r > best[2]:
                best = (i, mode, r)
    return best


def harmonic_share(y: np.ndarray) -> float:
    """화음 성분(HPSS의 가로줄)이 차지하는 에너지 몫."""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    H, P = librosa.decompose.hpss(S)
    h, p = float((H ** 2).sum()), float((P ** 2).sum())
    return h / (h + p + 1e-12)


def parse_key(key) -> tuple[int, str] | None:
    """"D 장조", "C# 단조"(analyze 형식), "Dm", "Bb", (2, "major") → (으뜸음, 조)."""
    if key is None:
        return None
    if isinstance(key, (tuple, list)):
        return int(key[0]) % 12, str(key[1])
    s = str(key).strip()
    m = re.match(r"([A-Ga-g])([#b]?)\s*(.*)$", s)
    if not m:
        return None
    root = m.group(1).upper() + m.group(2)
    i = FLATS.get(root, NOTES.index(root) if root in NOTES else None)
    if i is None:
        return None
    rest = m.group(3).strip().lower()
    minor = rest.startswith("m") and not rest.startswith("maj") or "단조" in rest or "minor" in rest
    return i, "minor" if minor else "major"


def key_shift(loop_key, song_key) -> int:
    """반음 수(-6~+5). 장단이 다르면 나란한조끼리 맞춘다(예: A단조 루프 → D장조 곡이면 B단조로, +2)."""
    a, b = parse_key(loop_key), parse_key(song_key)
    if a is None or b is None:
        return 0
    target = b[0]
    if a[1] != b[1]:
        target = (b[0] + 9) % 12 if a[1] == "minor" else (b[0] + 3) % 12
    return int((target - a[0] + 6) % 12 - 6)


def measure(x: np.ndarray, sr: int, meter: int = 4, name: str | None = None, drum: bool | None = None,
            song_bpm: float | None = None) -> dict:
    """루프 재기. x는 (채널, 샘플) 또는 (샘플,). name은 파일 이름(빠르기·드럼 낱말을 읽는다), song_bpm은 넣을 곡의 빠르기.
    반환: bpm, bars, beats(한 바퀴의 박 수), seconds, key(예 "A minor"), root, mode, drum, harmonic, scores."""
    if np.asarray(x).shape[-1] < SHORT * sr:
        raise ValueError(f"루프가 너무 짧아요. {SHORT}초보다 길어야 해요.")
    y = _mono(x, sr)
    bpm, bars, scores = find_tempo(y, meter, name=name, song_bpm=song_bpm)
    share = harmonic_share(y)
    if drum is None:
        low = (name or "").lower()
        drum = any(w in low for w in DRUM_WORDS) or share < DRUMMY
    root, mode, r = (None, None, 0.0) if drum else find_key(y)
    n = np.asarray(x).shape[-1]
    return {"bpm": round(bpm, 3), "bars": bars, "beats": bars * meter, "meter": meter, "seconds": n / sr,
            "drum": bool(drum), "harmonic": round(share, 3), "root": root, "mode": mode,
            "key": f"{NOTES[root]} {mode}" if root is not None else None, "key_r": round(r, 3), "scores": scores}


def onsets(x: np.ndarray, sr: int, strength: bool = False):
    """루프 한 바퀴 안의 타점(초). 두 번 이어 붙여 0초의 타점도 잡는다. 짧은 창(23ms)의 세기 증가로 찾고,
    1ms로 고른 크기가 가장 가파르게 커지는 샘플로 다듬은 뒤 조금(PRE) 앞에 둔다: flex.warp는 타점 앞 8ms부터 그대로 옮긴다.
    strength가 참이면 (타점, 세기)."""
    import librosa
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks
    y = _mono(x, sr)
    n = len(y)
    y2 = np.tile(y, 2)
    S = np.abs(librosa.stft(y2, n_fft=512, hop_length=HOP, window="hann"))
    L = np.log1p(S / (np.percentile(S, 99) + 1e-9) * 30)
    up = np.maximum(np.diff(L, axis=1), 0).mean(0)
    peaks, _ = find_peaks(up, height=0.12 * up.max(), distance=max(int(0.03 * SR / HOP), 1), prominence=0.08 * up.max())
    e = uniform_filter1d(np.abs(y2), max(int(0.001 * SR), 1))
    d = np.diff(e, prepend=e[0])
    out, power = [], []
    for p in peaks:
        c = int((p + 1) * HOP)            # 두 칸의 차이가 커지는 자리 ≈ 뒤 칸의 가운데
        a, b = max(c - int(0.016 * SR), 0), min(c + int(0.008 * SR), len(d))
        if b > a:
            out.append((a + int(d[a:b].argmax())) / SR - PRE)
            power.append(float(up[p]))
    t, power = np.array(out), np.array(power)
    keep = (t >= n / SR - 0.01) & (t < 2 * n / SR - 0.01)
    t, power = np.clip(t[keep] - n / SR, 0, None), power[keep]
    order = np.argsort(t)
    return (t[order], power[order]) if strength else t[order]


def anchors(t: np.ndarray, power: np.ndarray, span: float, per: int, gap: float = GAP) -> np.ndarray:
    """warp에 줄 자리(초). 고른 자리끼리는 gap보다 가깝지 않게 한다: 그대로 옮기는 구간(타점 앞 8ms~뒤 35ms)이 겹치면 warp가
    뒤 자리를 버리고, 버려진 타점은 앞 자리에 붙어 (늘이는 배율 - 1) × 거리만큼 어긋난다. 줄일 때는 줄어든 뒤에도 겹치지 않도록
    gap을 넓혀 받는다. 고르는 차례: 박 → 8분 → 찾은 타점(센 것부터, 16분 칸에서 ONGRID 안이면 칸에 맞춘다) → 16분.
    박과 8분을 먼저 두는 까닭: 앞 음이 끊기는 딸깍 소리가 박 바로 앞에 있으면 타점 찾기가 그것을 잡아 실제 타점을 놓친다
    (합성 루프 165→90BPM에서 24ms)."""
    picked: list[float] = []
    far = lambda a, q: min(abs(a - q), span - abs(a - q)) >= gap  # noqa: E731  한 바퀴를 돌아 다음 바퀴의 첫 자리와도 잰다
    cell = span / per / 4
    snap = np.where(np.abs(t / cell - np.round(t / cell)) * cell < ONGRID, np.round(t / cell) * cell, t) % span
    order = [np.arange(per) * span / per, (np.arange(per) + 0.5) * span / per, snap[np.argsort(-power)],
             (np.arange(per * 4) + 0.5) * cell * 2 % span]
    for group in order:
        for a in group:
            if all(far(float(a), q) for q in picked):
                picked.append(float(a))
    return np.sort(picked)


def beat_time(beats, pos) -> np.ndarray:
    """박 번호(소수 가능) → 초. 박 목록 사이는 곧은 선, 밖은 끝 쪽 네 박의 간격으로 늘인다."""
    b = np.asarray(beats, float)
    pos = np.asarray(pos, float)
    head, tail = float(np.median(np.diff(b[:5]))), float(np.median(np.diff(b[-5:])))
    out = np.interp(pos, np.arange(len(b)), b)
    out = np.where(pos < 0, b[0] + pos * head, out)
    return np.where(pos > len(b) - 1, b[-1] + (pos - len(b) + 1) * tail, out)


def _resample(x: np.ndarray, ratio: float) -> np.ndarray:
    """길이를 ratio배로(음높이는 1/ratio배)."""
    from scipy.signal import resample_poly
    if abs(ratio - 1) < 1e-6:
        return x
    f = Fraction(ratio).limit_denominator(2000)
    return resample_poly(x, f.numerator, f.denominator, axis=1).astype(np.float32)


def fit(x: np.ndarray, sr: int, info: dict, beats, at: int, count: int | None = None, song_key=None,
        shift: int | None = None) -> tuple[np.ndarray, float]:
    """루프를 곡의 박 at번(마디 첫 박을 권함)부터 count박 동안(없으면 루프 한 바퀴) 되풀이해 박에 맞춘다.
    shift(반음)가 없으면 song_key와 루프의 조 차이로 정한다. 드럼 루프는 이조하지 않는다.
    반환: ((채널, 샘플) 소리, 시작 초 = beat_time(beats, at))."""
    x = np.atleast_2d(np.asarray(x, np.float32))
    per = int(info["beats"])
    count = per if count is None else int(count)
    if info.get("drum"):
        shift = 0
    elif shift is None:
        shift = key_shift((info["root"], info["mode"]), song_key) if info.get("root") is not None else 0
    ratio = 2 ** (-shift / 12)
    hits, power = onsets(x, sr, strength=True)
    y = _resample(x, ratio)
    span = y.shape[1] / sr                       # 이조 뒤 한 바퀴의 길이
    step = span / per
    reps = int(np.ceil(count / per))
    start = float(beat_time(beats, at))
    end = float(beat_time(beats, at + count))
    rate = np.diff(beat_time(beats, at + np.arange(count + 1))) / step     # 박마다 늘이는 배율
    if not (SPAN[0] <= np.median(rate) <= SPAN[1]):
        raise ValueError(f"루프와 곡의 빠르기 차이가 너무 커요({np.median(rate):.2f}배). "
                         f"{SPAN[0]:g}~{SPAN[1]:g}배까지 늘이거나 줄일 수 있어요: 루프 빠르기를 두 배·절반으로 고쳐 보세요.")
    marks = anchors(hits * ratio, power, span, per, GAP / min(1.0, float(rate.min())))
    pairs = []
    for r in range(reps):
        for t in marks:
            p = r * per + t / step
            if p >= count:
                break
            pairs.append((r * span + t, float(beat_time(beats, at + p)) - start))
    src = np.tile(y, (1, reps))
    size = int(round((end - start) * sr))
    out = flex.warp(src, sr, pairs, size)
    return out, start


def place(x: np.ndarray, sr: int, info: dict, beats, at: int, count: int | None = None, song_key=None,
          shift: int | None = None, length: int | None = None) -> np.ndarray:
    """fit의 결과를 곡의 0초부터 놓은 (채널, length) 소리. 루프 트랙 하나를 만들 때 쓴다."""
    y, start = fit(x, sr, info, beats, at, count, song_key, shift)
    a = int(round(start * sr))
    n = max(length or 0, a + y.shape[1])
    out = np.zeros((y.shape[0], n), np.float32)
    out[:, a:a + y.shape[1]] = y
    return out[:, :length] if length else out
