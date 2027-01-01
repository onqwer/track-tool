"""드럼 다시 치기: 킥·스네어·하이햇·탐·심벌을 친 때를 찾고, 고른 타격의 소리만 원본에서 떼어 낸다.

'드럼' 트랙의 타점은 ADTOF 모델(tracktool/adtof.py)로 찾는다(MDB Drums 12곡: 전체 F1 67.1 → 86.3, docs/CLOUD_TASKS.md N6).
모델을 쓰지 못하면, 또 따로 꺼낸 킥·스네어·하이햇·탐 트랙은 아래의 예전 방법(find_hits)으로 찾는다.

분리 모델은 '드럼'과 함께 킥·스네어·하이햇·탐을 따로도 내놓는다(raw 폴더). 예전 방법은 그 원자료에서 찾는다.
 1. 주파수마다 소리가 갑자기 커진 양(스펙트럼 변화량)의 봉우리를 후보로 본다.
 2. 그 트랙의 평소 타격보다 QUIET dB 넘게 작으면 버린다.
 3. 킥·스네어·탐은 서로 새어 들므로, 탐은 킥과 스네어보다, 스네어는 탐보다 클 때만 인정한다.
값은 녹음된 드럼 음색으로 만든 시험 곡 3개로 정하고 다른 3개로 확인했다(docs/LOGIC_PLAN.md 5단계)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from .plan import RAW_GAIN

PITCH = {"kick": 36, "snare": 38, "hh": 42, "toms": 45}  # 표준 MIDI 드럼 번호. 분리 모델이 따로 내놓는 네 가지
CYMBAL = 49  # 심벌(크래시 1). ADTOF는 크래시와 라이드를 가르지 못해 모두 이 번호로 낸다
PART = {v: k for k, v in PITCH.items()} | {CYMBAL: "cymbal"}
NAMES = {36: "킥", 38: "스네어", 42: "하이햇", 45: "탐", CYMBAL: "심벌"}
# ADTOF는 친 때보다 이르게 낸다. 시작을 샘플까지 아는 합성 드럼에서 잰 만큼 늦춰 적는다(초). 탐과 심벌은 재지 않아 그대로 둔다.
# IDMT-SMT-Drums 95곡에서 한 번 확인: 20ms 전체 F1 88.3 → 89.4(95% +0.1 ~ +2.0), 50ms는 그대로(tests/measure_drum_late.py)
LATE = {"kick": 0.005, "snare": 0.009, "hh": 0.0095}
HOP, RISE, QUIET, GAP = 256, 0.1, 14.0, 0.05


def _feature(x: np.ndarray, sr: int):
    """(커진 양, 뒤 0.07초의 가장 큰 소리) — 256샘플마다."""
    import librosa
    from scipy.ndimage import maximum_filter1d
    X = np.abs(librosa.stft(x, n_fft=1024, hop_length=HOP))
    L = np.log1p(300 * (librosa.filters.mel(sr=sr, n_fft=1024, n_mels=48, fmin=30) @ X))
    old = np.maximum(L[:, :-2], np.vstack([L[:1, :-2], L[:-1, :-2]]))  # 이웃 높이까지 봐서 음이 흔들리는 것은 세지 않는다
    up = np.concatenate([[0, 0], np.maximum(L[:, 2:] - old, 0).mean(0)])
    return up, maximum_filter1d(np.sqrt((X ** 2).sum(0)), 13, origin=-6)


def find_hits(parts: dict[str, np.ndarray], sr: int) -> dict[str, list[tuple[float, float]]]:
    """{kick·snare·hh·toms: 모노 소리} → {이름: [(시각, 세기 0~1)]}"""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    feats = {k: _feature(x, sr) for k, x in parts.items() if k in PITCH and len(x) > 2048 and np.abs(x).max() > 1e-3}
    out: dict[str, list] = {}
    for k, (up, loud) in feats.items():
        top = np.percentile(up[up > 0], 99) if (up > 0).any() else 1.0
        i = np.flatnonzero((up == maximum_filter1d(up, 2 * int(GAP * sr / HOP) + 1)) & (up > uniform_filter1d(up, 41) + RISE * top))
        if not len(i):
            continue
        usual = float(np.percentile(loud[i], 90))
        ok = loud[i] > usual * 10 ** (-QUIET / 20)
        for rival in {"toms": ("kick", "snare"), "snare": ("toms",)}.get(k, ()):
            if rival in feats:
                r = feats[rival][1]
                ok &= loud[i] > r[np.minimum(i, len(r) - 1)]
        out[k] = [(round(j * HOP / sr, 3), round(float(np.clip(0.8 * loud[j] / usual, 0.05, 1)), 2)) for j in i[ok]]
    return out


def _readable(p: Path) -> bool:
    """받다 만 것처럼 깨진 원자료 하나 때문에 악보 전체를 못 만드는 일이 없게 한다."""
    try:
        return sf.info(str(p)).frames > 0
    except (sf.LibsndfileError, OSError):
        return False


def _raw(stems, track: str) -> dict[str, Path]:
    """track 안에 든 타악기들의 원자료 {이름: 경로}. 따로 둔 킥은 '드럼'에 들어 있지 않다."""
    from .score import COPY
    from .separate import root
    if root(track) in PITCH:
        return {root(track): Path(stems[track])}
    if COPY.sub("", track) != "drums":  # 복제한 드럼은 같은 드럼이지만, 나눈 조각의 원자료는 따로 없다
        return {}
    from .separate import HITS_DIR
    folder, out = Path(stems[track]).parent / "raw", {}
    for k in PITCH:
        if k in stems:
            continue
        for p in (folder / f"{k}.flac", folder / HITS_DIR / f"{k}.flac"):  # 고르는 목록에 없던 것은 hits에 있다(separate)
            if _readable(p):
                out[k] = p
                break
    return out


def _heard(x: np.ndarray, whole: np.ndarray, sr: int) -> bool:
    """x가 whole(드럼 트랙) 안에서 정말 들리는 소리인지: 0.1초 구간 가운데 whole보다 20dB 이내로 크고 -50dBFS를 넘는 곳이
    곡의 5% 이상(plan.choose_stems가 트랙을 따로 둘 때와 같은 기준). 다른 소리만 새어 든 원자료에서 타점을 지어내지 않게 한다."""
    from .plan import FRAME_SEC, MIN_ACTIVE
    f = max(1, int(sr * FRAME_SEC))
    k = min(len(x), len(whole)) // f
    if not k:
        return False
    rms = lambda y: np.sqrt((y[:k * f].reshape(k, f).astype(np.float64) ** 2).mean(1))  # noqa: E731
    a, b = rms(x), rms(whole)
    return float(((a > b * 0.1) & (a > 10 ** (-50 / 20))).mean()) >= MIN_ACTIVE


# 모델이 찾은 하이햇을 하이햇 원자료에서 정말 소리가 나는지로 거르는가(재기용: TRACKTOOL_HH_CHECK=1이면 켠다).
# 켜면 MDB 12곡에서 진짜 하이햇 549개와 가짜 188개가 지워져 전체 F1이 86.3 → 80.9로 나빠진다. 진짜 하이햇도 원자료에서는 아주 작다.
HH_CHECK = False


def _mono(p: Path, runs=None) -> tuple[np.ndarray, int]:
    """트랙·원자료 파일 → 원래 크기의 모노. raw의 FLAC은 절반 크기로 저장돼 있어 되돌리고, 구간 편집을 따라 옮긴다."""
    from .arrange import render
    a, sr = sf.read(str(p), dtype="float32", always_2d=True)
    x = a.mean(1)
    if p.suffix == ".flac":
        x = x / np.float32(RAW_GAIN)
        if runs:
            x = render(x[None], runs, sr)[0]
    return x, sr


def _heard_at(hh: np.ndarray, whole: np.ndarray, sr: int, times: list[float]) -> list[bool]:
    """타격마다: 그 시각부터 0.1초 동안 하이햇 원자료가 드럼 트랙보다 20dB 이내로 크고 -50dBFS를 넘는가
    (plan.choose_stems가 트랙을 따로 둘 때 '들리는 구간'으로 보는 기준과 같다)."""
    from .plan import FRAME_SEC
    f = max(1, int(sr * FRAME_SEC))
    rms = lambda y, a: float(np.sqrt(np.mean(np.square(y[a:a + f], dtype=np.float64)))) if a < len(y) else 0.0  # noqa: E731
    out = []
    for t in times:
        a = max(int(round(t * sr)), 0)
        h = rms(hh, a)
        out.append(h > 0.1 * rms(whole, a) and h > 10 ** (-50 / 20))
    return out


def _hh_source(stems, track: str, parts: dict[str, Path]) -> Path | None | bool:
    """하이햇을 거를 원자료. 나눌 때 무음이라 남기지 않았으면 False(모두 없는 하이햇), 알 길이 없으면 None(거르지 않는다).

    raw/hits 폴더가 없는 예전 작업은 들리는 하이햇의 원자료도 지웠으므로(MDB 12곡 가운데 9곡) 없다고 단정하지 않는다."""
    from .separate import HITS_DIR
    if "hh" in parts:
        return parts["hh"]
    return False if (Path(stems[track]).parent / "raw" / HITS_DIR).is_dir() else None


def model_hits(x: np.ndarray, sr: int, parts: dict[str, np.ndarray] | None = None, hh=None, check: bool | None = None,
               want=None) -> dict[str, list[tuple[float, float]]]:
    """드럼 트랙 소리(원래 크기, 모노) → {kick·snare·hh·toms·cymbal: [(시각, 세기 0~1)]}. 모델을 쓰지 못하면 adtof.Unavailable.

    parts: 세기를 잴 원자료 {이름: 소리}(없는 갈래와 심벌은 드럼 트랙 소리로 잰다). hh: 하이햇 원자료 소리, False면 하이햇을 모두 뺀다.
    want: 낼 갈래(없으면 모두). 세기는 find_hits처럼 타격 뒤 0.07초의 가장 큰 소리 ÷ 그 갈래의 평소(90%) 타격."""
    from . import adtof
    found = adtof.hear(x, sr)
    check = os.environ.get("TRACKTOOL_HH_CHECK", "1" if HH_CHECK else "0") != "0" if check is None else check
    if check and found.get("hh") and hh is not None:
        found["hh"] = [] if hh is False else [t for t, ok in zip(found["hh"], _heard_at(hh, x, sr, found["hh"])) if ok]
    loud_of: dict = {}
    out: dict[str, list] = {}
    for k, times in found.items():
        if not times or (want is not None and k not in want):
            continue
        src = (parts or {}).get(k)
        key = k if src is not None and len(src) > 2048 else "whole"
        if key not in loud_of:
            loud_of[key] = _feature(src if key == k else x, sr)[1]
        loud = loud_of[key]
        j = np.minimum(np.round(np.asarray(times) * sr / HOP).astype(int), len(loud) - 1)
        usual = float(np.percentile(loud[j], 90)) or 1.0
        out[k] = [(round(t, 3), round(float(np.clip(0.8 * loud[i] / usual, 0.05, 1)), 2)) for t, i in zip(times, j)]
    return out


def _to_notes(track: str, hits: dict[str, list[tuple[float, float]]], late: dict[str, float] | None = None) -> list[dict]:
    """late: 갈래마다 늦춰 적을 시간(초). 소리를 떼는 자리는 늦추지 않으므로(_place) 늦춘 만큼을 음표에 함께 적는다."""
    notes = []
    for k, got in hits.items():
        p, d = PITCH.get(k, CYMBAL), (late or {}).get(k, 0)
        got = [(round(s + d, 4), v) for s, v in got] if d else got
        for i, (s, v) in enumerate(got):
            e = min(s + 0.12, got[i + 1][0]) if i + 1 < len(got) else s + 0.12
            notes.append({"t": track, "s": s, "e": round(max(e, s + 0.03), 3), "p": p, "v": v, **({"late": d} if d else {})})
    return notes


def hits_in(stems, score: dict | None = None, why: list | None = None) -> list[dict]:
    """모든 드럼 트랙의 타점을 음표 자료로. score에 구간 편집이 있으면 원자료도 같은 자리로 옮겨 본다.

    '드럼' 트랙과 거기서 나눈 조각(drums-1), 다른 트랙 속에서 나온 드럼(other-ai-drums)은 ADTOF로 찾는다. 따로 꺼낸 킥·스네어·하이햇·탐 트랙이 있으면 그 갈래는 드럼 트랙에 들어 있지 않으므로
    드럼 트랙에서 찾은 것은 버리고 그 트랙에서 예전 방법으로 찾는다. 모델을 쓰지 못하면 까닭을 why에 넣고 예전 방법으로 찾는다."""
    from . import adtof
    from .arrange import render, runs_of
    from .score import COPY
    from .separate import HITS_DIR, root
    notes = []
    for track in stems:
        parts = _raw(stems, track)
        runs = runs_of(score or {}, track)
        if root(track) == "drums":
            try:
                x, sr = _mono(Path(stems[track]), runs)
                raws = {k: _mono(p, runs)[0] for k, p in parts.items()}
                src = _hh_source(stems, track, parts) if COPY.sub("", track) == "drums" else None
                hh = src if src is None or src is False else raws["hh"] if src == parts.get("hh") else _mono(src, runs)[0]
                want = [k for k in adtof.NAMES if "-ai-drums" in track or k not in stems]  # 따로 꺼낸 갈래는 드럼 트랙에 없다. 다른 트랙 속에서 나온 드럼에는 있을 수 있다
                notes += _to_notes(track, model_hits(x, sr, raws, hh, want=want), LATE)
                continue
            except adtof.Unavailable as e:
                if why is not None and str(e) not in why:
                    why.append(str(e))
        if not parts:
            continue
        x, whole = {}, None
        for k, p in parts.items():
            a, sr = sf.read(str(p), dtype="float32", always_2d=True)
            x[k] = a.mean(1)
            if runs and p.suffix == ".flac":
                x[k] = render(x[k][None], runs, sr)[0]
            if p.parent.name == HITS_DIR:  # 고르는 목록에서 빠진 원자료는 드럼 트랙 안에서 정말 들릴 때만 쓴다
                if whole is None:
                    w, wsr = sf.read(str(stems[track]), dtype="float32", always_2d=True)
                    whole = w.mean(1) if wsr == sr else np.zeros(0, np.float32)
                if not _heard(x[k] / RAW_GAIN, whole, sr):
                    del x[k]
        notes += _to_notes(track, find_hits(x, sr))
    return notes


LEAD = 0.01      # 타격 앞에 함께 떼는 시간(초)
RING = {"hh": 0.6}  # 여운을 따라가는 최대 시간(초). 나머지는 1초
NFFT, STEP = 2048, 512
TURNS, HOLD = 20, 0.05  # 되풀이 횟수, 모델이 나눈 소리에 붙들어 두는 힘. 시험 곡 5개로 정함(docs/LOGIC_PLAN.md 5단계)
BRIGHT = 4000.0  # 하이햇을 묶을 때 보는 가장 낮은 주파수
SAME, FEW, KINDS = 0.5, 3, 3  # 이만큼 닮으면 같은 소리, 본을 만들 최소 타격 수, 한 종류를 나누는 최대 수


def _at(note: dict) -> float:
    """모델이 들은 시각. 적은 시각은 여기서 LATE만큼 늦춘 것이다. 늦춘 데서 떼면 타격의 첫머리가 남는다(스네어의 나쁜 10%가 0.7 → 5.1dB)."""
    return note["s"] - note.get("late", 0)


def _place(note: dict, sr: int) -> int:
    return int(round(_at(note) * sr)) - int(LEAD * sr)


def _paste(out: np.ndarray, part: np.ndarray, at: int, gain: float = 1.0) -> None:
    a, b = max(at, 0), min(at + part.shape[1], out.shape[1])
    if b > a:
        out[:, a:b] += part[:, a - at:b - at] * gain


def _clip(folder, name: str) -> np.ndarray:
    return sf.read(str(Path(folder) / "hits" / name), dtype="float32", always_2d=True)[0].T


def _keep(folder, part: np.ndarray, sr: int) -> str:
    """떼어 낸 타격을 조각 파일로 둔다. 다시 옮길 때 원자료에서 또 떼지 않아 소리가 그대로다."""
    import hashlib

    from .audio_io import save_audio
    part = np.ascontiguousarray(part, np.float32)
    name = hashlib.sha1(part.tobytes()).hexdigest()[:16] + ".wav"
    if not (Path(folder) / "hits" / name).is_file():
        save_audio(part, sr, Path(folder) / "hits" / name, "float")
    return name


_shapes: dict = {}


_known: dict = {}


def _runs(folder, track: str):
    """구간을 고친 드럼이면 원자료를 지금 자리로 옮기는 목록."""
    from .arrange import runs_of
    p = Path(folder) / "score.json"
    try:
        key = (str(p), p.stat().st_mtime_ns)
        if key not in _known:
            score = json.loads(p.read_text(encoding="utf-8"))
            _known.clear()
            _known[key] = {k: score.get(k) for k in ("runs", "time")}
        return runs_of(_known[key], track)
    except (OSError, ValueError, AttributeError):
        return None


def _wave(path, a: int, size: int, runs=None) -> np.ndarray:
    if runs and str(path).endswith(".flac"):
        from .arrange import part_of
        lead = max(-a, 0)
        out, at = np.zeros((2, size), np.float32), min(lead, size)
        for s, n in part_of(runs, max(a, 0), size - at):
            if s is not None:
                x = _wave(path, s, n)
                out[:, at:at + n] = x if len(x) == 2 else x[:1]
            at += n
        return out
    with sf.SoundFile(str(path)) as f:
        f.seek(min(max(a, 0), f.frames))
        x = f.read(max(size + min(a, 0), 0), dtype="float32", always_2d=True).T / (RAW_GAIN if str(path).endswith(".flac") else 1)
    x = np.pad(x, ((0, 0), (max(-a, 0), 0)))
    return np.pad(x, ((0, 0), (0, size - x.shape[1])))


def _shift(x: np.ndarray, ref: np.ndarray, most: int) -> int:
    """ref에 가장 잘 겹치도록 x를 앞당길 샘플 수(-most~most)."""
    n = 1 << int(np.ceil(np.log2(len(x) + len(ref))))
    c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(ref, n)), n)
    c = np.concatenate([c[-most:], c[:most + 1]])
    return int(np.argmax(c)) - most


def _groups(raw: np.ndarray, pos: list[int], sr: int, low: float = 0) -> list[tuple]:
    """같은 소리끼리 묶는다(닫힌·열린 하이햇, 높은·낮은 탐). [(pos의 번호들, 시작 샘플들, 크기들, 닮은 정도들)]

    한 종류라도 치는 법이 다르면 파형이 전혀 다르다. 한 본으로 섞으면 본도, 거기 맞춘 타격도 모두 틀린다."""
    slack, head = int(0.008 * sr), int((LEAD + 0.05) * sr)
    x = raw.mean(0)
    if low:  # 하이햇 원자료에 샌 킥·스네어가 "다른 하이햇"으로 묶이지 않게 높은 소리만 본다
        from scipy.signal import butter, sosfiltfilt
        x = sosfiltfilt(butter(4, low, "high", fs=sr, output="sos"), x).astype(np.float32)
    wide = np.pad(x, (2 * slack, head + 4 * slack))
    look = [wide[min(q, raw.shape[1]) + slack:][:head + 2 * slack] for q in pos]
    left, out = [i for i, w in enumerate(look) if len(w) == head + 2 * slack and (w ** 2).sum() > 0], []
    while len(left) >= (FEW if out else 6) and len(out) < KINDS:
        # 기준은 다른 타격과 가장 많이 닮은 타격. 크기로 고르면 다른 소리가 겹친 타격이 뽑힌다
        some = left[:: max(len(left) // 48, 1)]
        X = np.stack([look[i] / np.sqrt((look[i] ** 2).sum()) for i in some])
        Z = np.fft.rfft(X, 2 * X.shape[1])
        near = [np.median(np.abs(np.fft.irfft(Z * np.conj(z), axis=1)).max(1)) for z in Z]
        ref = look[some[int(np.argmax(near))]][slack:slack + head]
        good = left
        for _ in range(4):  # 맞추고 평균 내기를 되풀이하면 시작이 샘플 단위로 맞는다
            off = {i: min(max(_shift(look[i], ref, 2 * slack), 0), 2 * slack) for i in left}
            cut = {i: look[i][off[i]:off[i] + head] for i in left}
            like = {i: float(c @ ref) / float(np.sqrt((c @ c) * (ref @ ref)) + 1e-12) for i, c in cut.items()}
            g = {i: max(float(c @ ref) / (float(ref @ ref) + 1e-12), 0.02) for i, c in cut.items()}
            good = [i for i in left if like[i] >= SAME]
            if len(good) < FEW:
                break
            ref = sum(g[i] * cut[i] for i in good) / sum(g[i] ** 2 for i in good)
        if len(good) < FEW:
            break
        out.append((good, [pos[i] - slack + off[i] for i in good], [g[i] for i in good], [like[i] for i in good]))
        left = [i for i in left if like[i] < SAME]
    return out


def _fit(audio: np.ndarray, parts: dict[str, np.ndarray], notes: list[dict], track: str, sr: int) -> dict:
    """드럼 소리를 '치는 법마다 하나뿐인 본래 소리 × 타격마다의 크기'로 설명한다.

    스네어는 늘 하이햇과 함께 울려도 하이햇은 혼자 울릴 때가 있다. 그래서 한 종류를 뺀 나머지에서 다음 종류를
    평균 내는 일을 번갈아 되풀이하면 서로가 깨끗해진다. 돌려주는 값의 kinds: {(종류, 치는 법): (소리, {음표 번호: (시작 샘플, 크기, 길이)})}"""
    R, got, alike = audio.astype(np.float32).copy(), {}, {}
    head, n = int((LEAD + 0.05) * sr), audio.shape[1]
    for k, raw in parts.items():
        ids = [i for i, x in enumerate(notes) if x["t"] == track and x["p"] == PITCH[k] and not x.get("w")]
        if len(ids) < 6:
            continue
        size = int((RING.get(k, 1.0) + LEAD) * sr)
        pos = [_place(notes[i], sr) for i in ids]
        for c, (who, at, g, like) in enumerate(_groups(raw, pos, sr, BRIGHT if k == "hh" else 0)):
            room = [min(size, n - x) for x in at]
            if k == "hh":  # 하이햇은 다음 하이햇이 울림을 끊는다
                room = [min(m, max(min((q for q in pos if q > x + head // 2), default=n) - x, head)) for m, x in zip(room, at)]
            got[k, c] = [[ids[i] for i in who], at, g, room, np.zeros((2, size), np.float32), raw]
            alike.update({ids[i]: v for i, v in zip(who, like)})
    for turn in range(TURNS):
        for k, h in got.items():
            ids, at, g, room, T, raw = h[:6]
            up, down = np.zeros_like(T), np.full(T.shape[1], 1e-9, np.float32)
            src = raw if turn == 0 else R  # 첫 바퀴는 모델이 나눈 소리에서 시작한다
            for a, x, m in zip(at, g, room):
                s = max(-a, 0)
                c = src[:, a + s:a + m]
                up[:, s:s + c.shape[1]] += x * (c + (x * T[:, s:s + c.shape[1]] if turn else 0))
                down[s:s + c.shape[1]] += x * x
            if turn == 0:
                h.append(up / down)  # 모델이 나눈 소리의 평균
            pull = HOLD * float(sum(x * x for x in g))  # 되풀이하는 동안 모델의 답에서 너무 멀어지지 않게 붙든다
            new = (up + pull * h[6]) / (down + pull)
            f = int(0.03 * sr)
            new[:, -f:] *= np.linspace(1, 0, f)
            for i, (a, x, m) in enumerate(zip(at, g, room)):
                s = max(-a, 0)
                e = R[:, a + s:a + m]
                m = s + e.shape[1]
                e += x * T[:, s:m]
                q = new[:, s:s + min(head * 3, m - s)]
                g[i] = max(float((e[:, :q.shape[1]] * q).sum()) / (float((q ** 2).sum()) + 1e-9), 0.0)
                e -= g[i] * new[:, s:m]
            h[4] = new
    return {"left": R, "alike": alike, "kinds": {k: (h[4], {i: (a, x, m) for i, a, x, m in zip(*h[:4])}) for k, h in got.items()}}


def _explain(stems, folder, track: str, audio: np.ndarray, sr: int, notes: list[dict]) -> dict:
    """지금 드럼 소리에서 옮겨 놓은 조각을 뺀 뒤 _fit. 같은 소리면 다시 계산하지 않는다."""
    import hashlib
    base = audio.copy()
    for n in notes:
        if n["t"] == track and n.get("w"):
            _paste(base, _clip(folder, n["w"]), _place(n, sr), -1)
    mine = [(i, _at(n), n["p"]) for i, n in enumerate(notes) if n["t"] == track and not n.get("w")]
    key = hashlib.sha1(np.ascontiguousarray(audio[:, ::7]).tobytes() + repr(mine).encode()).hexdigest()
    if key not in _shapes:
        size = audio.shape[1]
        runs = _runs(folder, track)
        raws = {k: _wave(p, 0, size, runs) for k, p in _raw(stems, track).items()}
        _shapes.clear()  # 곡 하나치만 둔다
        _shapes[key] = _fit(base, raws, notes, track, sr)
    return _shapes[key]


def lift(stems, folder, track: str, audio: np.ndarray, sr: int, note: dict, notes: list[dict], fit: dict | None = None) -> np.ndarray:
    """audio(지금 드럼 소리)에서 타격 하나의 소리를 떼어 돌려준다. 놓인 자리는 _place(note)부터.

    되풀이되는 본래 소리는 파형으로 떼고, 거기서 벗어난 부분(사람이 칠 때마다 다른 소리)은 원자료의 비율로 나눈다."""
    import librosa
    if note.get("w"):
        return _clip(folder, note["w"])
    lo, own = _place(note, sr), PART.get(note["p"])
    later = [_at(n) for n in notes if n["t"] == track and n["p"] == note["p"] and _at(n) > _at(note) + 0.02 and not n.get("w")]
    end = min([_at(note) + RING.get(own, 1.0), *(s - LEAD for s in later), audio.shape[1] / sr])
    size = max(int(end * sr) - lo, int(0.03 * sr))
    a, b = lo - 2 * NFFT, lo + size + 2 * NFFT  # 가장자리가 흐려지지 않게 넉넉히 본다
    cut = lambda x: np.pad(x[:, max(a, 0):max(min(b, x.shape[1]), 0)], ((0, 0), (max(-a, 0), max(b - x.shape[1], 0))))  # noqa: E731
    parts, wave_, rest = _raw(stems, track), None, 1.0
    if own in parts:
        fit = fit or _explain(stems, folder, track, audio, sr, notes)
        y = cut(fit["left"])
        index = next(i for i, n in enumerate(notes) if n is note)
        for T, where in (v for (k, _), v in fit["kinds"].items() if k == own and index in v[1]):
            at, g, m = where[index]
            wave_ = np.zeros_like(y)
            _paste(wave_, T[:, :m], at - a, g)
            rest = 1 - max(fit["alike"][index], 0) ** 2  # 본이 이미 설명한 만큼은 나머지에서 더 가져오지 않는다
            if own == "hh" and any(n["t"] == track and n["p"] != note["p"] and abs(_at(n) - _at(note)) < 0.04 for n in notes):
                rest = 0.0  # 훨씬 큰 킥·스네어와 겹친 때 남은 소리는 거의 그쪽 것이다
        if len(parts) > 1:
            F = lambda x: librosa.stft(x, n_fft=NFFT, hop_length=STEP)  # noqa: E731
            runs = _runs(folder, track)
            power = {k: (np.abs(F(_wave(p, a, y.shape[1], runs))) ** 2).mean(0) for k, p in parts.items()}
            y = librosa.istft(F(y) * (power[own] / (sum(power.values()) + 1e-12)), hop_length=STEP, n_fft=NFFT, length=y.shape[1])
    else:
        y = cut(audio)
    part = y[:, lo - a:lo - a + size] * np.float32(rest)
    i, o = int(0.003 * sr), min(int(0.03 * sr), size // 2)
    part[:, :i] *= np.linspace(0, 1, i)
    part[:, -o:] *= np.linspace(1, 0, o)
    if wave_ is not None:
        whole = wave_[:, lo - a:]
        tail = max(size, min(int((RING.get(own, 1.0) + LEAD) * sr), whole.shape[1]))
        part = np.pad(part, ((0, 0), (0, tail - size))) + whole[:, :tail]  # 본래 소리의 여운은 다음 타격이 있어도 끝까지 함께 옮긴다
        part[:, :i] *= np.linspace(0, 1, i)
        part[:, -i:] *= np.linspace(1, 0, i)
    return part


def stuck(stems, folder, track: str, note: dict, sr: int) -> bool:
    """늘이거나 줄인 구간의 타격이라 원자료로 되짚어 떼어 낼 수 없다."""
    from .arrange import part_of
    runs = _runs(folder, track)
    return bool(runs) and not note.get("w") and _raw(stems, track).get(PART.get(note["p"])) != Path(stems[track]) and part_of(runs, int(_at(note) * sr), 1)[0][0] is None


def edit_hits(stems, folder, track: str, audio: np.ndarray, sr: int, notes: list[dict], new: dict[int, dict | None]) -> np.ndarray:
    """notes(전체 음표)에서 new의 번호들을 새 자리·세기로 옮긴 소리. None이면 지운다. notes의 해당 칸도 새 값으로 바뀐다."""
    out, was = audio.copy(), list(notes)  # 처음 상태에서 한 번만 분석해 모두 뗀 다음 놓는다
    if any(stuck(stems, folder, track, was[i], sr) for i in new):
        raise ValueError("늘이거나 줄인 구간의 타격은 따로 옮길 수 없어요. 늘이기 전에 옮기거나 되돌려 주세요.")
    from concurrent.futures import ThreadPoolExecutor
    parts = _raw(stems, track)
    fit = _explain(stems, folder, track, audio, sr, was) if any(not was[i].get("w") and PART.get(was[i]["p"]) in parts for i in new) else None
    with ThreadPoolExecutor(4) as ex:
        lifted = ex.map(lambda i: lift(stems, folder, track, audio, sr, was[i], was, fit), new)
    for (i, to), part in zip(new.items(), lifted):
        n = was[i]
        _paste(out, part, _place(n, sr), -1)
        if to is None:
            continue
        part = part * np.float32(to.pop("gain", 1.0))
        _paste(out, part, _place(to, sr))
        notes[i] = {**to, "w": _keep(folder, part, sr)}
    return out


def new_hit(stems, folder, track: str, audio: np.ndarray, sr: int, notes: list[dict], at: float, pitch: int) -> tuple[np.ndarray, dict]:
    """at에 타격을 하나 더한다. 그 트랙에서 다른 타격과 가장 덜 겹치는 같은 종류의 소리를 쓴다."""
    mine = [n for n in notes if n["t"] == track and n["p"] in PART]
    if not mine:
        raise ValueError("이 트랙에는 본뜰 타격이 없어서 새로 넣을 수 없어요.")
    pitch = min({n["p"] for n in mine}, key=lambda p: abs(p - pitch))
    usual = float(np.median([n["v"] for n in mine if n["p"] == pitch]))
    gap = lambda n: min([abs(m["s"] - n["s"]) for m in mine if m is not n and m["p"] != pitch], default=1.0)  # noqa: E731
    best = max((n for n in mine if n["p"] == pitch), key=lambda n: min(gap(n), 0.3) - 0.3 * abs(n["v"] - usual))
    part = lift(stems, folder, track, audio, sr, best, notes)
    new = {**{k: v for k, v in best.items() if k != "f"}, "s": round(at, 3), "e": round(at + 0.12, 3), "w": _keep(folder, part, sr)}
    out = audio.copy()
    _paste(out, part, _place(new, sr))
    return out, new
