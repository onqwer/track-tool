"""비슷한 구간 찾기(화음·음색의 자기 닮음). 표시 후보를 만든다.

마디마다 화음(음이름 분포를 박마다 이어 붙인 것)과 음색(MFCC·음량)을 재고, 모든 마디끼리 얼마나 닮았는지 표(자기 닮음 행렬)를
만든다. 경계는 두 가지로 찾는다.
- 바둑판 새로움(Foote 2000): 한 자리 앞의 마디들끼리, 뒤의 마디들끼리는 닮았는데 앞뒤가 서로 다르면 경계.
- 되풀이 모양의 바뀜(Serrà 외 2014의 구조 특징): 각 마디가 "몇 마디 앞과 닮았는지"(지연 행렬)가 바뀌는 자리가 경계.
같은 글자는 처음부터 맞춰 견준 마디들이 닮은 구간이다(대각선 줄무늬). 생각만 빌렸고 코드는 새로 썼다.
반환: [{"s": 초, "n": "A"}, ...]."""
from __future__ import annotations

import numpy as np

SR = 22050
HOP = 512
# 아래 값은 tests/test_sections.py의 "정하기" 곡(TRAIN)에서만 정했다. "확인" 곡에서는 바꾸지 않았다.
WEIGHT = 0.3      # 닮음 = WEIGHT×화음 + (1−WEIGHT)×음색
KERNEL = 6        # 바둑판의 반쪽 크기(마디)
EMBED = 2         # 되풀이를 볼 때 이어 붙이는 마디 수
LAG = 0.0         # 경계 점수 = 바둑판 + LAG×되풀이 바뀜. 정하기 곡에서는 0(바둑판만)이 가장 나았다
PEAK = 0.25       # 경계 점수가 곡 안 가장 큰 값의 이만큼은 넘어야 경계
SHORT = 2         # 구간의 가장 짧은 길이(마디)
SAME = 0.55       # 두 구간을 같은 글자로 볼 닮음 하한


def _sync(x: np.ndarray, edges: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """프레임 특징 x(d, t)를 edges(초) 사이마다 평균. 반환 (len(edges)-1, d)."""
    f = np.clip(np.round(edges * sr / hop).astype(int), 0, x.shape[1])
    return np.stack([x[:, a:max(b, a + 1)].mean(1) if a < x.shape[1] else np.zeros(len(x)) for a, b in zip(f[:-1], f[1:])])


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def bar_starts(beats, bar: int, meter: int, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """(마디 첫 박 시각, 박 경계). 첫 마디 앞의 못갖춘 박은 첫 마디에 붙인다."""
    b = np.asarray(beats, float)
    step = float(np.median(np.diff(b)))
    edges = np.append(b, min(b[-1] + step, seconds))
    firsts = np.arange(bar % meter, len(b), meter)
    return firsts, edges


def features(harmony: np.ndarray, full: np.ndarray, beats, bar: int = 0, meter: int = 4, sr: int = SR):
    """마디마다 (시작 초, 화음 특징, 음색 특징). harmony는 드럼·보컬을 뺀 반주, full은 전체(모두 sr 모노)."""
    import librosa
    seconds = len(full) / sr
    firsts, edges = bar_starts(beats, bar, meter, seconds)
    chroma = librosa.feature.chroma_stft(y=harmony, sr=sr, n_fft=4096, hop_length=HOP, tuning=0.0)
    C = _norm(_sync(chroma, edges, sr, HOP))                      # 박마다
    mf = librosa.feature.mfcc(y=full, sr=sr, n_mfcc=20, hop_length=HOP)[1:]
    rms = np.log(librosa.feature.rms(y=full, hop_length=HOP) + 1e-5)
    T = _sync(np.vstack([mf, rms * 4]), edges, sr, HOP)
    ends = np.append(firsts[1:], len(beats))
    chord = np.stack([C[a:a + meter].ravel() if b - a == meter else np.resize(C[a:b], (meter, 12)).ravel() for a, b in zip(firsts, ends)])
    tone = np.stack([np.concatenate([T[a:b].mean(0), T[a:b].std(0)]) for a, b in zip(firsts, ends)])
    tone = (tone - tone.mean(0)) / (tone.std(0) + 1e-6)
    starts = edges[firsts].copy()
    starts[0] = 0.0
    return starts, _norm(chord), tone


def similarity(chord: np.ndarray, tone: np.ndarray, weight: float = WEIGHT) -> np.ndarray:
    """마디끼리의 닮음(0~1)."""
    sc = np.clip(chord @ chord.T, 0, 1)
    d = np.sqrt(((tone[:, None] - tone[None]) ** 2).sum(-1))
    sig = np.median(d[np.triu_indices(len(d), 1)]) + 1e-9 if len(d) > 1 else 1.0
    st = np.exp(-(d / sig) ** 2)
    return weight * sc + (1 - weight) * st


def checkerboard(S: np.ndarray, size: int = KERNEL) -> np.ndarray:
    """nov[i]: 마디 i-1과 i 사이가 경계인 정도. 끝에서는 바둑판을 줄인다."""
    n, nov = len(S), np.zeros(len(S))
    for i in range(1, n):
        k = min(size, i, n - i)
        a, b = S[i - k:i, i - k:i], S[i:i + k, i:i + k]
        c = S[i - k:i, i:i + k]
        w = np.exp(-0.5 * ((np.arange(k) + 0.5) / max(size / 2, 1)) ** 2)  # 경계에서 먼 마디일수록 덜 본다
        wa, wb = np.outer(w[::-1], w[::-1]), np.outer(w, w)
        wc = np.outer(w[::-1], w)
        nov[i] = (a * wa).sum() / wa.sum() + (b * wb).sum() / wb.sum() - 2 * (c * wc).sum() / wc.sum()
    return np.maximum(nov, 0)


def lag_change(S: np.ndarray, embed: int = EMBED) -> np.ndarray:
    """각 마디가 몇 마디 앞과 되풀이되는지(지연 행렬)가 바뀌는 정도."""
    n = len(S)
    if n < 4:
        return np.zeros(n)
    E = np.zeros_like(S)
    for k in range(embed):  # 대각선 방향으로 이어 붙여 한 마디만 닮은 우연을 줄인다
        E[:n - k, :n - k] += S[k:, k:]
    E /= embed
    near = np.sort(E, 1)[:, -max(3, n // 8)][:, None]  # 마디마다 가장 닮은 몇 곳만 되풀이로 본다
    R = np.clip((E - near) / (1 - near + 1e-9) + 1, 0, 1) * (E >= near)
    L2 = np.zeros((n, n))
    for i in range(n):            # 마디 i가 앞쪽 l 마디와 닮았는지: R[i, i-l]
        for l in range(1, i + 1):
            L2[i, l] = R[i, i - l]
    from scipy.ndimage import gaussian_filter1d
    L2 = gaussian_filter1d(L2, 1.0, axis=0)
    d = np.zeros(n)
    d[1:] = np.linalg.norm(np.diff(L2, axis=0), axis=1)
    return d


def boundaries(S: np.ndarray, kernel: int = KERNEL, lag: float = LAG, peak: float = PEAK, short: int = SHORT) -> list[int]:
    """경계가 되는 마디 번호(0은 늘 처음)."""
    a = checkerboard(S, kernel)
    b = lag_change(S) if lag else np.zeros(len(S))
    nov = a / (a.max() + 1e-9) + lag * b / (b.max() + 1e-9)
    nov /= nov.max() + 1e-9
    cand = [i for i in range(1, len(S)) if nov[i] >= peak and nov[i] == nov[max(i - short, 1):i + short + 1].max()]
    out = [0]
    for i in sorted(cand, key=lambda i: -nov[i]):  # 센 경계부터 고르고 너무 가까운 것은 버린다
        if all(abs(i - j) >= short for j in out) and len(S) - i >= short:
            out.append(i)
    return sorted(out)


def labels(S: np.ndarray, cuts: list[int], same: float = SAME) -> list[str]:
    """구간마다 글자. 처음부터 맞춰 견준 마디들(대각선)의 평균 닮음이 same 이상이면 같은 글자."""
    edges = cuts + [len(S)]
    segs = list(zip(edges[:-1], edges[1:]))
    names: list[str] = []
    for x, (a, b) in enumerate(segs):
        best, who = same, None
        for y in range(x):
            c, d = segs[y]
            m = min(b - a, d - c)
            if max(b - a, d - c) > 2 * m:   # 길이가 두 배 넘게 다르면 같은 구간으로 보지 않는다
                continue
            v = float(np.mean([S[a + k, c + k] for k in range(m)]))
            if v > best:
                best, who = v, names[y]
        names.append(who or chr(65 + min(len(set(names)), 25)))
    return names


def find_sections(harmony: np.ndarray, full: np.ndarray, beats, bar: int = 0, meter: int = 4, sr: int = SR, **opt) -> list[dict]:
    """표시 후보 [{"s": 초, "n": 글자}]. harmony: 드럼·보컬을 뺀 반주, full: 전체 소리(sr 모노)."""
    if len(beats) < meter * 8:
        raise ValueError("박자를 찾지 못했거나 너무 짧은 곡이라 구간을 나눌 수 없어요.")
    starts, chord, tone = features(harmony, full, beats, bar, meter, sr)
    S = similarity(chord, tone, opt.get("weight", WEIGHT))
    cuts = boundaries(S, opt.get("kernel", KERNEL), opt.get("lag", LAG), opt.get("peak", PEAK), opt.get("short", SHORT))
    names = labels(S, cuts, opt.get("same", SAME))
    marks = []
    for i, n in zip(cuts, names):
        if not marks or marks[-1]["n"] != n:
            marks.append({"s": round(float(starts[i]), 3), "n": n})
    return marks


def tonal(track: str) -> bool:
    """화음을 들을 반주 트랙인가(드럼과 노래가 아닌 것)."""
    from .score import is_drum, sings
    return not is_drum(track) and not sings(track)


def load_mono(stems: dict, score: dict) -> dict[str, np.ndarray]:
    """트랙마다 SR 모노 소리(길이를 맞춤). 박을 모르는 곡은 못 쓴다."""
    import librosa
    from .audio_io import load_audio
    if not score.get("beats"):
        raise ValueError("박자를 찾지 못했거나 너무 짧은 곡이라 구간을 나눌 수 없어요.")
    mono = {}
    for k, p in stems.items():
        if k in score.get("made", []):  # 새 악기 트랙의 파일은 무음이다
            continue
        a, r = load_audio(p)
        mono[k] = librosa.resample(a.mean(0), orig_sr=r, target_sr=SR)
    if not mono:
        raise ValueError("새 악기 트랙만 있는 곡이라 들어 볼 소리가 없어요. 녹음된 트랙이 있어야 할 수 있어요.")
    n = max(len(v) for v in mono.values())
    return {k: np.pad(v, (0, n - len(v))) for k, v in mono.items()}


def from_stems(stems: dict, score: dict) -> list[dict]:
    """앱에서 부를 때: 트랙 파일과 score.json 자료(박·마디)로 표시 후보를 만든다."""
    pad = load_mono(stems, score)
    full = sum(pad.values())
    tones = [k for k in pad if tonal(k)]
    harmony = sum(pad[k] for k in tones) if tones else full
    return find_sections(harmony, full, score["beats"], score.get("bar", 0), score.get("meter") or 4)
