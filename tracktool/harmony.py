"""화음·이웃 음으로 새어 든 음 가리기(3차 E4).

트랙마다 그 순간의 음(Basic Pitch 음표를 넘겨받거나, 없으면 배음 합으로 추정)을 정하고,
한 트랙의 소리 가운데 자기 음과 앞뒤 이웃 음의 배음으로 설명되지 않으면서 다른 트랙의 지금 음 배음에
꼭 맞는 성분을 그 트랙으로 옮긴다. 화음(`chords.find_chords`)은 두 군데에 쓴다.
  1) 화음에 맞지 않는 약한 음은 그 트랙의 음으로 치지 않는다(새어 든 소리일 가능성이 크다).
  2) 받을 트랙의 음이 화음에 맞을수록 옮길 근거가 크다.
옮기는 소리는 보낸 트랙에서 빼고 받는 트랙에 더하므로 트랙의 합은 그대로다(원곡과 같다면 같게 남는다).

`insight.py`는 악기 종류·효과만 추정하고 트랙 사이의 샌 소리는 판정하지 않는다. 여기서는 그 판정을
음 단위로 하고 실제로 소리를 옮긴다. 숫자(문턱·한도)는 실제 자료로 정하지 않은 처음 값이다.

쓰는 법:
    new, rep = move(tracks, sr)                       # tracks {이름: (2, 샘플) 또는 (샘플,)}
    new, rep = move(tracks, sr, notes={"piano": [(시작, 끝, MIDI, 세기), ...]})
    rep["moves"][(보낸, 받은)] → 옮긴 소리(트랙과 같은 모양), rep["share"][이름] → 옮겨 나간 비율
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import istft, stft

N_FFT = 4096
HOP = 1024
LOW, HIGH = 28, 100          # 다룰 음 (MIDI E1 ~ E7)
PARTIALS = 10                # 배음 수
TOP_HZ = 8000.0              # 이 위의 배음은 보지 않는다
CENTS = 40.0                 # 배음 자리로 치는 폭(±센트)
PICK = 6                     # 한 순간 한 트랙에서 찾는 음의 수 한도
REL = 0.3                    # 그 순간 가장 센 음의 이 비율보다 약하면 음으로 치지 않는다
FLOOR = 0.05                 # 트랙 전체에서 가장 센 음의 이 비율보다 약하면 음으로 치지 않는다
OFF_CHORD = 0.5              # 화음에 맞지 않는 음의 무게
SHARE = 0.3                  # 같은 음을 다른 트랙이 이 배 넘게 세게 내면 이 트랙의 음이 아니다(새어 든 음)
NEAR_SEC = 0.1               # 자기 트랙의 이웃 음으로 치는 앞뒤 시간
CAP = 0.8                    # 한 칸에서 옮기는 최대 비율
UNPITCHED = {"drums", "kick", "snare", "hh", "toms", "percussion", "congas", "tambourine", "triangle", "wind-chimes"}


def family(name: str) -> str:
    from .plan import PARENT
    return PARENT.get(name, name)


def _kernels(sr: int):
    """K[칸, 음]: 그 음의 배음 자리면 1에 가깝다. W: 배음 합(뒤 배음일수록 작게)."""
    freqs = np.arange(N_FFT // 2 + 1) * sr / N_FFT
    pitches = np.arange(LOW, HIGH + 1)
    f0 = 440.0 * 2 ** ((pitches - 69) / 12)
    K = np.zeros((len(freqs), len(pitches)))
    W = np.zeros_like(K)
    cents = 1200 * np.log2(np.maximum(freqs, 1.0)[:, None] / f0[None, :])
    for h in range(1, PARTIALS + 1):
        d = cents - 1200 * np.log2(h)
        # 낮은 음은 칸 하나가 몇십 센트라 폭을 칸 하나 이상으로 둔다
        width = np.maximum(CENTS, 1200 * np.log2(1 + 2 * (sr / N_FFT) / np.maximum(h * f0, 1.0)))[None, :]  # 창의 주엽(±2칸)
        g = np.exp(-0.5 * (d / (width / 2)) ** 2) * (h * f0[None, :] <= TOP_HZ)
        K = np.maximum(K, g)
        W += g * 0.85 ** (h - 1)
    return K, W / (W.sum(0, keepdims=True) + 1e-9), pitches


def _spec(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.atleast_2d(y)
    return stft(y, sr, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="even", padded=True)[2]  # (채널, 칸, 순간)


def _wave(X: np.ndarray, sr: int, n: int) -> np.ndarray:
    y = istft(X, sr, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=True)[1]
    y = y[..., :n]
    return np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, n - y.shape[-1])]) if y.shape[-1] < n else y


def estimate_roll(mag: np.ndarray, K, W, chordw=None) -> np.ndarray:
    """배음 합으로 찾은 음(Basic Pitch가 없을 때). mag (칸, 순간) → roll (음, 순간), 값은 그 음의 배음 합."""
    R = np.sqrt(mag)
    S0 = W.T @ R
    roll = np.zeros_like(S0)
    first = None
    cols = np.arange(S0.shape[1])
    for _ in range(PICK):
        S = W.T @ R
        if chordw is not None:
            S = S * chordw  # 화음에 맞지 않는 음은 더 세야 음으로 친다
        j = S.argmax(0)
        v = S[j, cols]
        first = v if first is None else first
        ok = (v >= REL * first) & (v > 1e-9)
        if not ok.any():
            break
        roll[j[ok], cols[ok]] = S0[j[ok], cols[ok]]
        R[:, ok] *= 1 - K[:, j[ok]]
    top = roll.max() if roll.size else 0.0
    roll[roll < FLOOR * top] = 0
    return roll


def notes_roll(notes, times: np.ndarray, S0: np.ndarray) -> np.ndarray:
    """음표 [(시작, 끝, MIDI, 세기)] → roll (음, 순간). 값은 그 트랙 소리에서 잰 배음 합(샌 음을 가리는 데 쓴다)."""
    roll = np.zeros_like(S0)
    for s, e, p, _v in notes or []:
        p = int(p)
        if LOW <= p <= HIGH:
            on = (times >= s) & (times < max(e, s + 1e-3))
            roll[p - LOW, on] = np.maximum(S0[p - LOW, on], 1e-6)
    return roll


def chord_weight(chords: list[dict], times: np.ndarray, pitches: np.ndarray) -> np.ndarray:
    """(음, 순간): 그 순간 화음의 구성음이면 1, 아니면 OFF_CHORD. 화음을 모르는 순간은 1."""
    from .chords import SHAPES
    w = np.ones((len(pitches), len(times)))
    for c in chords or []:
        pcs = {(c["root"] + s) % 12 for s in SHAPES[c["shape"]][0]}
        on = (times >= c["start"]) & (times < c["end"])
        off = np.array([p % 12 not in pcs for p in pitches])
        w[np.ix_(off, on)] = OFF_CHORD
    return w


def find_chords_for(tracks: dict[str, np.ndarray], sr: int, beats=None) -> list[dict]:
    """드럼·보컬을 뺀 반주와 베이스로 화음을 찾는다(앱의 chords.find_chords 그대로)."""
    import librosa

    from . import beats as B
    from .chords import SR as CSR, find_chords
    mono = {k: np.atleast_2d(y).mean(0) for k, y in tracks.items()}
    harm = sum((y for k, y in mono.items() if k not in UNPITCHED and family(k) not in ("vocals", "bass") and k != "bass"), np.zeros(1))
    bass = mono.get("bass")
    if np.ndim(harm) == 0 or len(np.atleast_1d(harm)) < 2:
        return []
    h = librosa.resample(np.asarray(harm, np.float32), orig_sr=sr, target_sr=CSR)
    b = librosa.resample(np.asarray(bass, np.float32), orig_sr=sr, target_sr=CSR) if bass is not None else None
    if beats is None:
        allm = librosa.resample(np.asarray(sum(mono.values()), np.float32), orig_sr=sr, target_sr=B.SR)
        beats = B.find(allm)
    beats = list(beats)
    if beats and beats[-1] < len(h) / CSR - 0.05:
        beats.append(len(h) / CSR)  # 마지막 박 뒤도 화음에 넣는다
    return find_chords(h, b, beats)


def basic_pitch_notes(tracks: dict[str, np.ndarray], sr: int) -> dict[str, list]:
    """Basic Pitch(notes.py의 모델)로 트랙마다 음표를 찾는다. 설치 안 됐으면 notes.NotesUnavailable."""
    import tempfile
    from pathlib import Path

    import soundfile as sf

    from .notes import _model
    model = _model()
    from basic_pitch.inference import predict
    out = {}
    with tempfile.TemporaryDirectory() as d:
        for k, y in tracks.items():
            if k in UNPITCHED:
                continue
            p = Path(d) / "x.wav"
            sf.write(p, np.atleast_2d(y).mean(0), sr)
            ev = predict(str(p), model, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=80)[2]
            out[k] = [(float(s), float(e), int(q), float(v)) for s, e, q, v, *_ in ev]
    return out


def move(tracks: dict[str, np.ndarray], sr: int, notes: dict[str, list] | None = None, chords: list[dict] | None | bool = None,
         beats=None, from_unpitched: bool = False, cap: float = CAP) -> tuple[dict[str, np.ndarray], dict]:
    """트랙 사이에 새어 든 음을 주인에게 옮긴다. 합은 그대로.
    notes: 트랙별 음표(없는 트랙은 배음 합으로 추정). chords: 화음 목록, None이면 찾고 False면 쓰지 않는다.
    from_unpitched: 드럼처럼 음높이 없는 트랙에서도 빼낼지(기본은 받지도 주지도 않는다)."""
    names = list(tracks)
    shape = {k: np.shape(tracks[k]) for k in names}
    if len(set(shape.values())) != 1:
        raise ValueError("트랙의 채널 수와 길이가 같아야 합니다")
    n = shape[names[0]][-1]
    X = {k: _spec(np.asarray(tracks[k], np.float64), sr) for k in names}
    times = np.arange(next(iter(X.values())).shape[-1]) * HOP / sr
    K, W, pitches = _kernels(sr)
    if chords is None:
        try:
            chords = find_chords_for(tracks, sr, beats)
        except Exception:  # 화음을 못 찾아도 음만으로 한다
            chords = []
    cw = chord_weight(chords or [], times, pitches)
    pitched = [k for k in names if k not in UNPITCHED]
    mag = {k: np.abs(X[k]).mean(0) for k in names}
    S0 = {k: W.T @ mag[k] for k in pitched}  # 음의 세기(진폭 그대로): 트랙끼리 견줄 때 쓴다
    roll = {}
    for k in pitched:
        if notes and k in notes:
            roll[k] = notes_roll(notes[k], times, S0[k])
            roll[k][roll[k] * cw < FLOOR * roll[k].max()] = 0  # 화음에 맞지 않는 약한 음표는 버린다
        else:
            roll[k] = estimate_roll(mag[k], K, W, cw)
    # 같은 음을 다른 트랙(다른 갈래)이 훨씬 세게 내면 이 트랙의 음이 아니라 새어 든 음이다
    own = {}
    for a in pitched:
        r = roll[a].copy()
        for b in pitched:
            if b != a and family(b) != family(a):
                r[(roll[b] > 0) & (S0[a] * cw < SHARE * S0[b])] = 0
        own[a] = r
    near = max(1, int(round(NEAR_SEC * sr / HOP)))
    expl = {k: np.clip(K @ (own[k] > 0), 0, 1) for k in pitched}                        # 지금 음
    near_expl = {k: maximum_filter1d(expl[k], 2 * near + 1, axis=1) for k in pitched}    # 앞뒤 이웃 음까지
    fit = {k: np.clip(K @ ((own[k] > 0) * cw), 0, 1) for k in pitched}                  # 받을 근거: 화음에 맞는 지금 음
    out = {k: np.asarray(tracks[k], np.float64).copy().reshape(-1, n) for k in names}
    moves, share, misfit = {}, {}, {}
    total = {k: float((np.abs(X[k]) ** 2).sum()) + 1e-12 for k in names}
    for a in names:
        if a in UNPITCHED and not from_unpitched:
            continue
        mine = near_expl[a] if a in near_expl else np.zeros((K.shape[0], len(times)))
        cand = [b for b in pitched if b != a and family(b) != family(a)]
        e = np.abs(X[a]) ** 2
        misfit[a] = float((e * (1 - mine)[None]).sum() / total[a])
        if not cand:
            continue
        F = np.stack([fit[b] for b in cand])
        fb = F.max(0)
        m = cap * np.clip(fb - mine, 0, 1) * (fb > 0.4)
        # 여러 트랙의 음이 맞으면(옥타브·같은 음) 그 칸에 이미 소리가 큰 트랙에 더 많이 준다
        P = F * (F > 0.4) * np.stack([mag[b] for b in cand])
        P = P / (P.sum(0, keepdims=True) + 1e-12)
        for j, b in enumerate(cand):
            mj = m * P[j]
            if mj.max() <= 1e-6:
                continue
            d = _wave(X[a] * mj[None], sr, n).reshape(-1, n)
            moves[(a, b)] = d.reshape(shape[a])
            out[a] -= d
            out[b] += d
        share[a] = float((e * m[None] ** 2).sum() / total[a])
    res = {k: out[k].reshape(shape[k]).astype(np.asarray(tracks[k]).dtype) for k in names}
    return res, {"moves": moves, "share": share, "misfit": misfit, "chords": chords or []}


def owner_rate(moves: dict, truth: dict[str, np.ndarray], part_of, sr: int) -> dict:
    """정답 트랙으로 옮긴 소리가 맞는 주인에게 갔는지 잰다.
    truth {갈래: (2, 샘플)}, part_of(트랙 이름) → 갈래. 각 칸의 옮긴 에너지를 정답의 그 칸 몫(|S|²/Σ|S|²)으로 나눈다.
    반환 {right: 받은 갈래 몫, back: 보낸 갈래 몫(잘못 뺀 것), other: 그 밖, energy: 다른 갈래로 옮긴 양, same_part: 같은 갈래 안에서 옮긴 양}."""
    T = {p: np.abs(_spec(y, sr)) ** 2 for p, y in truth.items()}
    tot = sum(T.values()) + 1e-12
    right = back = allm = same = 0.0
    for (a, b), d in moves.items():
        D = np.abs(_spec(np.asarray(d, np.float64), sr)) ** 2
        D = D.reshape(-1, *D.shape[-2:])
        pa, pb = part_of(a), part_of(b)
        en = float(D.sum())
        if pa == pb:
            same += en
            continue
        ch = min(D.shape[0], next(iter(T.values())).shape[0])
        allm += en
        right += float((D[:ch] * T[pb][:ch] / tot[:ch]).sum()) if pb in T else 0.0
        back += float((D[:ch] * T[pa][:ch] / tot[:ch]).sum()) if pa in T else 0.0
    return {"right": right / allm if allm else float("nan"), "back": back / allm if allm else float("nan"),
            "other": 1 - (right + back) / allm if allm else float("nan"), "energy": allm, "same_part": same}
