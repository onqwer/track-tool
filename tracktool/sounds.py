"""소리 바꾸기: 내 소리 파일로 연주하기와 드럼 타격마다 소리 바꾸기.

트랙의 "소리"(session.json의 voice)에 적는 값:
  gm0·kit0…            녹음 악기와 드럼 키트(play.py)
  own_<지문>           작업 폴더 own에 복사해 둔 내 소리
  hits:36=kit25,38=own_…  드럼 트랙에서 킥은 kit25의 킥으로, 스네어는 내 소리로. 적지 않은 종류는 원래 소리
원래 트랙 파일은 건드리지 않으므로 값을 비우면 처음 소리로 돌아간다."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from . import drums, play
from .audio_io import load_audio, save_audio, to_stereo

FOLDER, LIST = "own", "names.json"
LONGEST = 20.0   # 내 소리의 최대 길이(초)
RING = 3.0       # 새 타격이 울리는 최대 시간(초)
OWN = r"own_[0-9a-f]{12}"
HITS = re.compile(rf"hits:(36|38|42|45)=(kit\d+|{OWN})(,(36|38|42|45)=(kit\d+|{OWN}))*")


def names(folder) -> dict[str, str]:
    """넣어 둔 내 소리 {own_지문: 이름}. 파일이 없어진 것은 뺀다."""
    try:
        got = json.loads((Path(folder) / FOLDER / LIST).read_text(encoding="utf-8"))
        return {k: str(v) for k, v in got.items() if re.fullmatch(OWN, k) and (Path(folder) / FOLDER / f"{k}.wav").is_file()}
    except (OSError, ValueError, AttributeError):
        return {}


def hits_of(voice: str) -> dict[int, str]:
    """"hits:…"을 {타격 종류(MIDI 번호): 소리}로."""
    return {int(p): v for p, v in (x.split("=") for x in voice[5:].split(","))} if HITS.fullmatch(voice or "") else {}


def usable(voice: str, folder) -> str:
    """지금 쓸 수 있는 값이면 그대로, 아니면 빈 값(원래 소리). 타격마다 따로 본다."""
    ok = lambda v: v in play.KINDS or v in mine  # noqa: E731
    mine = names(folder) if "own_" in (voice or "") else {}
    if (voice or "").startswith("hits:"):
        good = {p: v for p, v in hits_of(voice).items() if ok(v)}
        return "hits:" + ",".join(f"{p}={v}" for p, v in sorted(good.items())) if good else ""
    return voice if ok(voice) else ""


def label(voice: str, folder) -> str:
    mine = names(folder) | play.KINDS
    if voice.startswith("hits:"):
        return ", ".join(f"{drums.NAMES[p]} → {mine.get(v, '?')}" for p, v in sorted(hits_of(voice).items()))
    return mine.get(voice, "?")


def keep(folder, file) -> str:
    """소리 파일을 작업 폴더에 복사해 둔다. 원본을 옮기거나 지워도 작업이 그대로 열린다. 앞의 빈 소리는 잘라 낸다."""
    try:
        a, sr = load_audio(file)
    except Exception as e:  # noqa: BLE001 — 형식마다 나는 오류가 다르다
        raise ValueError("소리 파일을 읽지 못했어요. WAV·FLAC·MP3인지 확인해 주세요.") from e
    a = to_stereo(a)
    loud = np.abs(a).max(0) if a.size else np.zeros(1)
    if loud.max() < 1e-4:
        raise ValueError("소리가 없는 파일이에요.")
    first = max(int(np.argmax(loud > loud.max() * 0.01)) - int(0.002 * sr), 0)
    a = a[:, first:]
    if a.shape[1] > LONGEST * sr:
        raise ValueError(f"{LONGEST:.0f}초보다 긴 소리는 넣을 수 없어요. 한 음이나 한 번 친 소리를 넣어 주세요.")
    a = np.ascontiguousarray(a * (0.7 / np.abs(a).max()), np.float32)
    key = "own_" + hashlib.sha1(a.tobytes() + str(sr).encode()).hexdigest()[:12]
    home = Path(folder) / FOLDER
    home.mkdir(parents=True, exist_ok=True)
    save_audio(a, sr, home / f"{key}.wav", "float")
    p, tmp = home / LIST, home / (LIST + ".part")
    tmp.write_text(json.dumps(names(folder) | {key: " ".join(Path(file).stem.split())[:40] or "내 소리"}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return key


def _load(folder, voice: str, sr: int) -> np.ndarray:
    a, rate = load_audio(Path(folder) / FOLDER / f"{voice}.wav")
    a = to_stereo(a)
    if rate != sr:
        import librosa
        a = librosa.resample(a, orig_sr=rate, target_sr=sr)
    return a.astype(np.float32)


def pitch_of(x: np.ndarray, sr: int) -> int | None:
    """한 음을 담은 소리의 MIDI 높이. 북소리·잡음처럼 높이가 없으면 None."""
    import librosa
    y = x[int(0.03 * sr):int(2 * sr)]
    if len(y) < 0.1 * sr:
        return None
    f, _, p = librosa.pyin(np.pad(y, (0, max(4096 - len(y), 0))), fmin=32, fmax=2100, sr=sr, frame_length=4096)
    f = f[~np.isnan(f)]
    return int(round(float(librosa.hz_to_midi(np.median(f))))) if len(f) >= 0.3 * len(p) else None


def instrument(folder, voice: str, sr: int):
    """내 소리 하나로 만든 악기. 다른 높이는 빠르기를 바꿔 낸다. 높이가 없는 소리는 어느 음이나 그대로 낸다."""
    a = _load(folder, voice, sr)
    p, gap, n = pitch_of(a.mean(0), sr), int(0.05 * sr), a.shape[1]
    v = play.Sampled(np.pad(a, ((0, 0), (gap, gap))), [(gap / sr, (gap + max(n, int(0.09 * sr))) / sr, p if p is not None else 60, 1.0)], sr)
    if not v.zones:
        raise ValueError("이 소리로는 연주할 수 없어요. 더 길거나 큰 소리를 넣어 주세요.")
    if p is None:
        tone = v.tone
        v.tone = lambda pitch, size: tone(60, size)
    return v


BEFORE, AFTER = 0.022, 0.05  # 타격이 커지는 순간을 찾는 범위: 적힌 시각의 앞뒤(초)


def _rise(x: np.ndarray, sr: int) -> int:
    """4ms 전보다 소리가 빠르게 커지기 시작하는 곳(샘플). 앞에서 울리던 소리가 있어도 그것과 견줘 찾는다."""
    n, g = max(int(0.001 * sr), 1), int(0.004 * sr)
    e = np.sqrt(np.convolve(x.mean(0) ** 2, np.ones(n) / n)[:x.shape[1]])
    up = e[g:] - e[:-g]
    return int(np.argmax(up > 0.5 * up.max())) + g // 2 if up.size and up.max() > 0 else 0


def dress(stems, folder, track: str, audio: np.ndarray, sr: int, notes: list[dict], new: dict[int, str]) -> np.ndarray:
    """드럼에서 고른 종류의 타격을 떼어 내고 그 자리에 새 소리를 놓는다. 친 때와 타격마다의 크기는 원래 연주를 따른다.
    찾지 못한 타격, 심벌, 늘이거나 줄인 구간의 타격은 원래 소리로 남는다."""
    out = audio.copy()
    for pitch, voice in new.items():
        ids = [i for i, n in enumerate(notes) if n["t"] == track and n["p"] == pitch and not drums.stuck(stems, folder, track, n, sr)]
        if not ids:
            continue
        part = audio - drums.edit_hits(stems, folder, track, audio, sr, [dict(n) for n in notes], {i: None for i in ids})
        out -= part
        tone = play.Font(voice, sr).tone(pitch, int(RING * sr)) if voice in play.KITS else _load(folder, voice, sr)
        ahead, body = int(BEFORE * sr), int(AFTER * sr)
        first = max(_rise(np.pad(tone[:, :body], ((0, 0), (ahead, 0))), sr) - ahead, 0)
        raw = drums._raw(stems, track).get(drums.PART[pitch]) if pitch == 45 else None  # 드문 탐은 떼어 낸 소리에 킥·스네어가 섞여 있어 원자료로 때를 찾는다
        runs = drums._runs(folder, track) if raw else None
        size = float(np.sqrt((tone[:, first:first + body] ** 2).mean()))
        if size < 1e-6:
            continue
        spots = []
        for i in ids:
            a = max(int(drums._at(notes[i]) * sr) - ahead, 0)
            look = drums._wave(raw, a, ahead + body, runs) if raw and not notes[i].get("w") else part[:, a:a + ahead + body]
            a += _rise(look, sr)
            spots.append((a, float(np.sqrt((part[:, a:a + body] ** 2).mean())) / size if a < part.shape[1] else 0.0))
        spots.sort()
        usual = float(np.median([g for _, g in spots]))
        for j, (a, g) in enumerate(spots):
            w = tone * min(g, 3 * usual)
            if pitch == 42 and j + 1 < len(spots):  # 하이햇은 다음 하이햇이 울림을 끊는다
                w = w[:, :max(spots[j + 1][0] - a + first, 1)].copy()
                f = min(int(0.005 * sr), w.shape[1])
                w[:, -f:] *= np.linspace(1, 0, f)
            room = out.shape[1] - (a - first)
            if w.shape[1] > room > 0:  # 곡 끝에 걸린 새 소리만 뚝 끊기지 않게 줄인다. 원래 소리는 손대지 않는다
                w, f = w[:, :room].copy(), min(int(0.01 * sr), room)
                w[:, -f:] *= np.linspace(1, 0, f, dtype=np.float32)
            drums._paste(out, w, a - first)
    return out
