"""노트 보기: 박자·화음 진행·트랙별 음표·파형을 한 시간축에 모은 자료를 만들고, 고른 음표의 소리를 다른 트랙으로 옮긴다.

음표는 트랙마다 따로 뽑으므로 새어 나온 같은 음이 여러 트랙에 잡힌다. 같은 때 같은 높이의 음은 가장 크게 들리는 트랙에만
남기고, 그래도 엉뚱한 트랙에 있는 음은 곡의 흐름으로 가려 제 트랙으로 옮긴다(owner.py, f에 원래 트랙이 남는다). 소리 자체는 자동으로 옮기지 않는다: 악보를 아는 합성곡에서
자동으로 옮기면 분리 품질이 오르지 않았다(겹친 배음이 함께 딸려 감). 소리는 사람이 음표를 골라 옮긴다."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_io import load_audio, save_audio, to_stereo
from .chords import SR, bar_offset, chord_name, find_chords
from .notes import _model, midi_name
from .owner import Song, fix, gather, judge

VERSION = 3
FILE = "score.json"
MIX_MP3 = "score_mix.mp3"
UNPITCHED = {"drums", "kick", "snare", "hh", "toms", "percussion", "congas", "tambourine", "triangle", "timpani", "wind-chimes"}
VOICES = {"vocals", "lead-vocal", "back-vocal"}
PEAKS = 20            # 1초에 그릴 파형 점 수
SAME = 0.06           # 시작이 이 안에 있으면 같은 음(초)
SURE = dict(onset_threshold=0.6, frame_threshold=0.3, minimum_note_length=80)    # 노트로 보여 줄 음표
WIDE = dict(onset_threshold=0.4, frame_threshold=0.25, minimum_note_length=60)   # 주인을 가릴 때 견줄 후보(연습 때와 같은 값)
AUDIBLE = 10 ** (-55 / 20)  # 이보다 조용한 곳의 음표는 거의 무음에서 잘못 뽑힌 것
NFFT, HOP = 4096, 1024
EASY = {"7": "", "maj7": "", "m7": "m"}


def _hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def _signature(stems) -> list:
    return [VERSION] + [[k, os.stat(p).st_mtime_ns] for k, p in stems.items()]


def load_score(stems: dict, folder: str | os.PathLike) -> dict | None:
    """저장해 둔 자료. 트랙이 바뀌었으면 None."""
    try:
        s = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))
        now = _signature(stems)  # 다시 열면 트랙 순서가 달라질 수 있어 순서는 보지 않는다
        return s if s["sig"][0] == VERSION and sorted(s["sig"][1:]) == sorted(now[1:]) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save(score: dict, stems, folder) -> dict:
    score["sig"] = _signature(stems)
    p = Path(folder) / FILE
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(score, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return score


def _peaks(mono: np.ndarray, sr: int) -> list[int]:
    n = max(int(np.ceil(len(mono) / sr * PEAKS)), 1)
    v = np.array([np.abs(x).max() if x.size else 0 for x in np.array_split(mono, n)])
    return np.round(v / max(v.max(), 1e-3) * 100).astype(int).tolist()


def _named(chords: list[dict], easy: bool) -> list[dict]:
    flats = sum(c["root"] in (1, 3, 6, 8, 10) and "m" != c["shape"][:1] for c in chords) > \
        sum(c["root"] in (1, 6, 8) and c["shape"][:1] == "m" for c in chords)
    out = []
    for c in chords:
        n = chord_name(c["root"], EASY.get(c["shape"], c["shape"]) if easy else c["shape"], flats)
        if out and out[-1]["n"] == n and abs(out[-1]["e"] - c["start"]) < 1e-6:
            out[-1]["e"] = round(c["end"], 3)
        else:
            out.append({"s": round(c["start"], 3), "e": round(c["end"], 3), "n": n})
    return out


def _loudness(spec: np.ndarray, pitch: int, start: float, end: float, sr: int) -> float:
    a = int(start * sr / HOP)
    b = min(max(int(end * sr / HOP), a + 2), a + 20)
    bins = [i for k in (1, 2, 3) for i in range(round(_hz(pitch) * k * NFFT / sr) - 1, round(_hz(pitch) * k * NFFT / sr) + 2)
            if 0 < i < spec.shape[0]]
    part = spec[bins, a:b]
    return float(part.mean()) if part.size else 0.0


def pick_owner(found: dict[str, list], loud: Callable[[str, int, float, float], float]) -> list[dict]:
    """트랙별 음표 → 같은 음이 여러 트랙에 있으면 그 음이 가장 크게 들리는 트랙에만 남긴 목록."""
    every = sorted((s, p, k, e, v) for k, ns in found.items() for s, e, p, v in ns)
    groups: list[list] = []
    recent: dict[int, list] = {}
    for n in every:
        g = recent.get(n[1])
        if g and n[0] - g[0][0] < SAME and all(n[2] != x[2] for x in g):
            g.append(n)
        else:
            recent[n[1]] = g = [n]
            groups.append(g)
    out = []
    for g in groups:
        s, p, k, e, v = max(g, key=lambda n: loud(n[2], n[1], n[0], n[3]))
        out.append({"t": k, "s": round(s, 3), "e": round(max(e, s + 0.05), 3), "p": int(p), "v": round(float(v), 2)})
    return out


def _rise(spec: np.ndarray, pitch: int, at: float, sr: int) -> float:
    """그 음이 시작하는 순간 앞뒤 0.02~0.09초의 크기 변화(dB). 새로 친 음이면 커진다."""
    bins = [i for k in (1, 2, 3) for i in range(round(_hz(pitch) * k * NFFT / sr) - 1, round(_hz(pitch) * k * NFFT / sr) + 2)
            if 0 < i < spec.shape[0]]
    f, near, far = int(at * sr / HOP), max(round(0.023 * sr / HOP), 1), max(round(0.093 * sr / HOP), 2)
    after, before = spec[bins, f + near:f + far], spec[bins, max(f - far, 0):max(f - near, 1)]
    if not after.size or not before.size:
        return 0.0
    return float(10 * np.log10((after.mean() + 1e-9) / (before.mean() + 1e-9)))


def drop_ghosts(notes: list[dict], rise: Callable[[dict], float]) -> list[dict]:
    """가짜 음표를 버린다. 기준값은 악보를 아는 합성곡 4개로 정한 근사값(맞는 음표 52→76%, 찾은 음표 91→79%).
    1. 같은 음이 울리는 중인데 커지지 않았으면 다시 친 것이 아니라 앞 음의 이어짐이다.
    2. 아래 음의 배음 자리(옥타브, 옥타브+5도 등)에서 더 약하게 잡힌 음은 그 음의 배음이다.
    3. 짧고 약하게 잡힌 음은 잡음이다."""
    keep: list[dict] = []
    for n in sorted(notes, key=lambda n: (n["s"], n["p"])):
        same = [m for m in keep[-200:] if m["p"] == n["p"] and m["s"] < n["s"] - 0.03 and m["e"] > n["s"] - 0.08]
        if same and rise(n) < 0:
            last = max(same, key=lambda m: m["e"])
            if last["t"] == n["t"]:
                last["e"] = max(last["e"], n["e"])
            continue
        keep.append(dict(n))
    out = []
    for i, n in enumerate(keep):
        around = keep[max(i - 200, 0):i + 40]
        if n["v"] < 0.5 and any(n["p"] - m["p"] in (12, 19, 24, 28, 31, 34, 36) and m["s"] < n["s"] + 0.05 and m["e"] > n["s"] + 0.03
                                and m["v"] > n["v"] for m in around):
            continue
        if n["v"] < 0.4 and n["e"] - n["s"] < 0.2:
            continue
        out.append(n)
    return out


def _padded(path, sr: int, size: int) -> np.ndarray:
    a = to_stereo(load_audio(path, sr=sr)[0])
    return np.pad(a, ((0, 0), (0, size - a.shape[1])))


def build_score(stems: dict[str, str | os.PathLike], folder: str | os.PathLike,
                progress: Callable[[float, str], None] | None = None) -> dict:
    import librosa
    model = _model()  # 설치 안 됐으면 여기서 NotesUnavailable
    from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP
    from basic_pitch.inference import predict
    from basic_pitch.note_creation import model_output_to_notes

    from .player import write_mp3

    report = progress or (lambda f, m: None)
    report(0.02, "트랙 읽는 중")
    mono, spec, peaks = {}, {}, {}
    sr = load_audio(next(iter(stems.values())))[1]
    audio = {k: to_stereo(load_audio(p, sr=sr)[0]) for k, p in stems.items()}
    size = max(a.shape[1] for a in audio.values())  # 직접 불러온 트랙은 길이가 다를 수 있다
    mix, band = np.zeros((2, size), np.float32), np.zeros((2, size), np.float32)
    for k in stems:
        a = audio.pop(k)
        a = np.pad(a, ((0, 0), (0, size - a.shape[1])))
        mix += a
        m = a.mean(0)
        peaks[k] = _peaks(m, sr)
        mono[k] = librosa.resample(m, orig_sr=sr, target_sr=SR)
        if k not in UNPITCHED:
            spec[k] = np.abs(librosa.stft(m, n_fft=NFFT, hop_length=HOP)) ** 2
        if k not in VOICES:
            band += a
    seconds = mix.shape[1] / sr
    write_mp3(mix, sr, Path(folder) / MIX_MP3)

    report(0.12, "박자와 화음 찾는 중")
    y = sum(mono.values())
    beats = []
    if np.abs(y).max() > 1e-3 and seconds > 3:
        _, f = librosa.beat.beat_track(y=y, sr=SR, trim=False)
        beats = librosa.frames_to_time(f, sr=SR).tolist()
    tones = [k for k in stems if k not in UNPITCHED and k not in VOICES]
    chords = []
    if len(beats) >= 3 and tones:
        step = float(np.median(np.diff(beats)))
        edges = beats + [min(beats[-1] + step, seconds)]
        harmony = sum(mono[k] for k in tones)
        chords = find_chords(harmony, mono.get("bass", harmony), edges)
    offset = bar_offset(chords, beats) if chords else 0

    def notes_in(path, y):
        """(보여 줄 음표, 넉넉히 뽑은 후보)"""
        if np.abs(y).max() < 1e-3:
            return [], []
        level = lambda a, b: float(np.sqrt(np.mean(y[int(a * SR):max(int(b * SR), int(a * SR) + 1)] ** 2 + 1e-12)))  # noqa: E731
        pick = lambda ev: [(float(e[0]), float(e[1]), int(e[2]), float(e[3])) for e in ev if level(e[0], e[1]) > AUDIBLE]  # noqa: E731
        heard, _, ev = predict(str(path), model, **SURE)
        wide = model_output_to_notes(heard, onset_thresh=WIDE["onset_threshold"], frame_thresh=WIDE["frame_threshold"],
                                     min_note_len=int(np.round(WIDE["minimum_note_length"] / 1000 * AUDIO_SAMPLE_RATE / FFT_HOP)))[1]
        return pick(ev), pick(wide)

    found, wide = {}, {}
    for i, k in enumerate(spec):
        report(0.2 + 0.55 * i / len(spec), f"음표 뽑는 중 ({i + 1}/{len(spec)} 트랙)")
        found[k], wide[k] = notes_in(stems[k], mono[k])
    notes = pick_owner(found, lambda k, p, s, e: _loudness(spec[k], p, s, e, sr))
    notes = drop_ghosts(notes, lambda n: _rise(spec[n["t"]], n["p"], n["s"], sr))
    maybe = []
    tools = [k for k in tones if np.abs(mono[k]).max() >= 1e-3]
    if len(tools) > 1:
        report(0.75, "틀린 자리의 음표 찾는 중")
        whole = Path(folder) / "_band.wav"
        try:
            save_audio(band, sr, whole, "float")
            every = gather({k: wide[k] for k in tools} | {"mix": notes_in(whole, sum(mono[k] for k in mono if k not in VOICES))[1]})
        finally:
            whole.unlink(missing_ok=True)
        if every:
            song = Song(every, tools, lambda k: _padded(stems[k], sr, size), sr, float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5)
            notes, maybe = fix(notes, song, judge(song))
    report(0.98, "정리하는 중")
    return _save({"seconds": round(seconds, 3), "beats": [round(b, 3) for b in beats], "bar": offset, "tracks": list(stems),
                  "peaks": peaks, "chords": _named(chords, False), "easy": _named(chords, True), "notes": notes, "maybe": maybe}, stems, folder)


def notes_by_track(score: dict) -> dict[str, list]:
    out: dict[str, list] = {}
    for n in score["notes"]:
        out.setdefault(n["t"], []).append((n["s"], n["e"], n["p"], n["v"]))
    return out


def _mask(shape, notes, others, sr: int) -> np.ndarray:
    """고른 음표가 가져갈 비율(0~1). 같은 트랙의 고르지 않은 음과 배음 자리가 겹치면, k번째 배음의 크기를
    1/k로 어림해(근사값) 그 비율로 나눈다."""
    def draw(ns):
        m = np.zeros(shape, np.float32)
        for n in ns:
            a, b = max(int(n["s"] * sr / HOP) - 1, 0), int(n["e"] * sr / HOP) + 3
            for k in range(1, 25):
                c = round(_hz(n["p"]) * k * NFFT / sr)
                if c > shape[0] - 3:
                    break
                for d, w in ((-2, .5), (-1, 1), (0, 1), (1, 1), (2, .5)):
                    if c + d > 0:
                        m[c + d, a:b] = np.maximum(m[c + d, a:b], w / k)
        return m
    mine, other = draw(notes), draw(others)
    edge = np.zeros(shape, np.float32)  # 배음 자리의 가장자리는 절반만
    for n in notes:
        a, b = max(int(n["s"] * sr / HOP) - 1, 0), int(n["e"] * sr / HOP) + 3
        for k in range(1, 25):
            c = round(_hz(n["p"]) * k * NFFT / sr)
            if c > shape[0] - 3:
                break
            edge[max(c - 2, 1):c + 3, a:b] = np.maximum(edge[max(c - 2, 1):c + 3, a:b], 0.5)
            edge[max(c - 1, 1):c + 2, a:b] = 1
    return edge * mine / (mine + other + 1e-9)


def _ring_out(note: dict, rest: list[dict], power: np.ndarray, sr: int) -> dict:
    """검출된 끝 뒤로 남은 여운까지 따라간 음표. 같은 높이의 다음 음이 시작하거나 30dB 줄면 멈춘다(최대 2초)."""
    c = round(_hz(note["p"]) * NFFT / sr)
    line = power[max(c - 1, 0):c + 2].max(0)
    a, b = int(note["s"] * sr / HOP), min(int(note["e"] * sr / HOP) + 1, len(line))
    if b <= a:
        return note
    peak, stop = line[a:b].max(), b + int(2 * sr / HOP)
    nxt = [n["s"] for n in rest if n["p"] == note["p"] and n["s"] > note["s"] + 0.05]
    stop = min(stop, len(line), int(min(nxt) * sr / HOP) - 1 if nxt else len(line))
    while b < stop and line[b] > peak * 1e-3:
        b += 1
    return {**note, "e": max(note["e"], b * HOP / sr)}


def move_notes(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, ids: list[int], target: str | None) -> tuple[dict, set[str]]:
    """음표 번호(ids)의 소리를 target 트랙으로 옮긴다(None이면 지운다). 반환 (새 자료, 바뀐 트랙). 옮길 때 두 트랙의 합은 그대로다."""
    import librosa
    score = load_score(stems, folder)
    if score is None:
        raise ValueError("트랙이 바뀌었어요. '노트 만들기'를 다시 눌러 주세요.")
    if target is not None and target not in stems:
        raise ValueError("옮길 트랙을 골라 주세요.")
    chosen = {i for i in ids if 0 <= i < len(score["notes"]) and score["notes"][i]["t"] != target}
    if not chosen:
        raise ValueError("다른 트랙으로 옮길 음표를 먼저 골라 주세요.")
    dst, rate = load_audio(stems[target]) if target else (None, 0)
    dst = to_stereo(dst) if target else None
    new, changed = {}, {target} if target else set()
    for src in {score["notes"][i]["t"] for i in chosen}:
        a, sr = load_audio(stems[src])
        a = to_stereo(a)
        if target and (sr != rate or a.shape != dst.shape):
            raise ValueError("길이나 샘플레이트가 다른 트랙끼리는 옮길 수 없어요.")
        X = librosa.stft(a, n_fft=NFFT, hop_length=HOP)
        mine = [n for i, n in enumerate(score["notes"]) if i in chosen and n["t"] == src]
        rest = [n for i, n in enumerate(score["notes"]) if i not in chosen and n["t"] == src]
        power = (np.abs(X) ** 2).sum(0)
        same = [n for n in score["notes"] if n["t"] == src]
        mine = [_ring_out(n, same, power, sr) for n in mine]
        part = librosa.istft(X * _mask(X.shape[-2:], mine, rest, sr), hop_length=HOP, n_fft=NFFT, length=a.shape[1])
        new[src] = a - part
        if target:
            dst = dst + part
        changed.add(src)
    if target:
        new[target] = dst
    for k, a in new.items():
        tmp = Path(stems[k]).with_suffix(".part")
        save_audio(a, sr, tmp, "float")
        os.replace(tmp, stems[k])
        score["peaks"][k] = _peaks(a.mean(0), sr)
    if target:
        for i in chosen:
            score["notes"][i]["t"] = target
            score["notes"][i].pop("f", None)
    else:
        score["notes"] = [n for i, n in enumerate(score["notes"]) if i not in chosen]
    return _save(score, stems, folder), changed


def put_back(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, ids: list[int]) -> dict:
    """자동으로 바로잡은 음표를 원래 트랙으로 되돌린다. 소리는 옮긴 적이 없으므로 음표만 바뀐다."""
    score = load_score(stems, folder)
    if score is None:
        raise ValueError("트랙이 바뀌었어요. '노트 만들기'를 다시 눌러 주세요.")
    mine = [score["notes"][i] for i in set(ids) if 0 <= i < len(score["notes"]) and score["notes"][i].get("f")]
    if not mine:
        raise ValueError("자동으로 옮긴 음표를 먼저 골라 주세요. '옮긴 음표 고르기'를 누르면 모두 골라집니다.")
    for n in mine:
        n["t"] = n.pop("f")
    return _save(score, stems, folder)


def note_text(n: dict) -> str:
    return f"{midi_name(n['p'])} {int(n['s']) // 60}:{n['s'] % 60:04.1f}"
