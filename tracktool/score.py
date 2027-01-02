"""노트 보기: 박자·화음 진행·트랙별 음표·파형을 한 시간축에 모은 자료를 만들고, 고른 음표의 소리를 다른 트랙으로 옮긴다.

음표는 트랙마다 따로 뽑으므로 새어 나온 같은 음이 여러 트랙에 잡힌다. 같은 때 같은 높이의 음은 가장 크게 들리는 트랙에만
남기고, 그래도 엉뚱한 트랙에 있는 음은 곡의 흐름으로 가려 제 트랙으로 옮긴다(owner.py, f에 원래 트랙이 남는다). 소리 자체는 자동으로 옮기지 않는다: 악보를 아는 합성곡에서
자동으로 옮기면 분리 품질이 오르지 않았다(겹친 배음이 함께 딸려 감). 소리는 사람이 음표를 골라 옮긴다."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from . import attack, chord_ai, notes_ai, sing, session
from .audio_io import load_audio, save_audio, swap_files, tidy, to_stereo
from .beats import REVISION, can_listen, change, find, settle
from .chords import FLAT, SHARP, TONES, SR, bar_offset, chord_name, find_chords
from .notes import _model, midi_name
from .owner import Song, fix, gather, judge
from .separate import root

VERSION = 3
EAR = 2               # 음표를 찾는 방식의 판. 2 = 정말 다시 친 순간만(attack.py), 3 = MuScriptor와 함께(notes_ai.py, 쓸 수 있는 PC에서만)
FILE = "score.json"
PLAIN = "view.json"   # 음표를 만들기 전에 보여 줄 파형만 든 자료
UNDO, UNDO_MB = 10, 500  # 되돌릴 수 있는 횟수와 그동안 둘 예전 트랙 파일의 한도(MB)
UNDO_MOST = 1500      # 곡 전체를 고치면 한 번에 수백 MB라, 이보다 많으면 마지막 하나만 남긴다(MB)
UNDO_LOST, UNDO_FREE, LOST = 40, 5, "lost"  # 트랙을 지운 일은 40번까지, 디스크가 5GB 넘게 비어 있는 동안 남긴다. LOST는 그 표시 파일
UNPITCHED = {"drums", "kick", "snare", "hh", "toms", "percussion", "congas", "tambourine", "triangle", "timpani", "wind-chimes"}
VOICES = {"vocals", "lead-vocal", "back-vocal"}
LOOP = re.compile(r"loop\d+")   # 넣은 루프 트랙의 이름
COPY = re.compile(r"-copy\d+$")  # 복제한 트랙 이름의 꼬리
PEAKS = 20            # 1초에 그릴 파형 점 수
SAME = 0.06           # 시작이 이 안에 있으면 같은 음(초)
SURE = dict(onset_threshold=0.6, frame_threshold=0.3, minimum_note_length=80)    # 노트로 보여 줄 음표
WIDE = dict(onset_threshold=0.4, frame_threshold=0.25, minimum_note_length=60)   # 주인을 가릴 때 견줄 후보(연습 때와 같은 값)
AUDIBLE = 10 ** (-55 / 20)  # 이보다 조용한 곳의 음표는 거의 무음에서 잘못 뽑힌 것
NFFT, HOP = 4096, 1024
EASY = {"7": "", "maj7": "", "m7": "m", "6": "", "m6": "m", "m7b5": "dim", "dim7": "dim", "7sus4": "sus4"}


def key_fields(spans: list[dict]) -> dict:
    """화음 모델이 낸 조 → score.json에 넣을 값. 곡 전체의 조(key)는 시간의 합이 가장 긴 조, 구간마다의 조(keys)는 시각과 함께.
    조가 없으면 아무것도 넣지 않는다(그러면 악보가 지금처럼 음 분포로 조를 어림한다)."""
    main = chord_ai.main_key(spans)
    return {"key": main, "keys": spans} if main else {}


def is_drum(track: str) -> bool:
    """드럼·타악기인가. 나눈 조각(drums-1)도 본다."""
    return root(track) in UNPITCHED


def ear() -> int:
    """지금 이 PC에서 음표를 찾는 방식의 판"""
    return 3 if notes_ai.ready() else EAR


def _hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def _signature(stems) -> list:
    return [VERSION] + [[k, os.stat(p).st_mtime_ns] for k, p in stems.items()]


def load_score(stems: dict, folder: str | os.PathLike) -> dict | None:
    """저장해 둔 자료. 트랙이 바뀌었으면 None."""
    try:
        s = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))
        return s if s["sig"][0] == VERSION and _fits(s, stems) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _sum(path) -> str:
    """파일 내용의 지문."""
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        while block := f.read(2 ** 20):
            h.update(block)
    return h.hexdigest()


_looked: dict[tuple, bool] = {}  # 고친 시각이 달라 내용까지 견줘 본 파일. 같은 파일을 거듭 읽지 않게
_looking = threading.Lock()  # _looked를 고칠 때


def _same(score: dict, track: str, path) -> bool:
    """path가 이 노트를 저장할 때의 그 트랙 소리인가.

    고친 시각이 같으면 그대로 믿는다. 작업 폴더를 zip이나 다른 PC로 옮기면 시각만 달라지므로, 그때는 내용을 견주고 같으면 시각을
    적어 둔 값으로 되돌린다. 0.22.0까지의 노트에는 지문(sums)이 없고, 줄였다 푼 작업(pack.py)은 끝자리가 달라 지문이 어긋난다.
    그런 것은 노트에 든 파형으로 견준다."""
    at, now = dict(score["sig"][1:]).get(track), os.stat(path)
    if at is None or at == now.st_mtime_ns:
        return at is not None
    if at <= 0:  # 트랙을 원자료에서 다시 만들었다(forget)
        return False
    key = (str(path), now.st_size, now.st_mtime_ns, at)
    if (got := _looked.get(key)) is not None:
        return got
    same = (score.get("sums") or {}).get(track) == _sum(path)
    if not same and len(peaks := (score.get("peaks") or {}).get(track) or []) > 1:
        a, sr = load_audio(path)
        mine = _peaks(a.mean(0), sr)
        same = len(mine) == len(peaks) and max(abs(x - y) for x, y in zip(mine, peaks)) <= 1
    _remember(key, same)
    if same:
        try:
            os.utime(path, ns=(now.st_atime_ns, at))
            _remember(key[:2] + (os.stat(path).st_mtime_ns, at), True)  # 시각을 성기게 적는 디스크에서는 꼭 같아지지 않는다
        except OSError:  # 듣는 중이거나 읽기 전용이면 다음에
            pass
    return same  # 기억에서 다시 읽지 않는다: 그사이 다른 스레드가 지웠을 수 있다


def _remember(key: tuple, same: bool) -> None:
    """_looked에 넣는다. _fits가 스레드 넷으로 함께 부르므로, 2,000개를 넘을 때 오래된 것을 지우는 일과 넣는 일을 한 번에 하나씩."""
    with _looking:
        while len(_looked) >= 2000:
            _looked.pop(next(iter(_looked)))
        _looked[key] = same


def _fits(score: dict, stems) -> bool:
    """이 트랙들이 노트를 저장할 때의 그 트랙들인가(순서는 다시 열면 달라질 수 있어 보지 않는다)."""
    if {k for k, _ in score["sig"][1:]} != set(stems):
        return False
    with ThreadPoolExecutor(4) as ex:
        return all(list(ex.map(lambda k: _same(score, k, stems[k]), stems)))


def forget(folder, tracks) -> None:
    """tracks를 원자료에서 다시 만들었다: 소리가 비슷해 보여도 예전 노트를 그대로 쓰지 않는다."""
    try:
        s = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))
        s["sig"] = s["sig"][:1] + [[k, 0 if k in tracks else at] for k, at in s["sig"][1:]]
    except (OSError, ValueError, KeyError, TypeError):
        return
    swap_files([(_write(Path(folder) / FILE, s), Path(folder) / FILE)])


def _write(p: Path, score: dict) -> Path:
    """p에 놓을 파일을 옆에 다 쓴다. 디스크까지 내려 써서, 바꿔치기한 뒤 전원이 나가도 빈 파일이 남지 않는다."""
    tmp = p.with_suffix(".part")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(score, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _save(score: dict, stems, folder, parts: dict[str, Path | None] | None = None, order=None) -> dict:
    """노트를 저장한다. parts가 있으면 되돌릴 수 있는 편집이다: 바뀐 트랙 {이름: 새 파일, 없앨 트랙은 None}까지 한꺼번에 바꾼다.

    노트를 먼저 다 써 두고 소리와 함께 제자리에 놓으므로, 디스크가 차거나 파일이 잠겨 멈추면 소리도 노트도 처음 그대로다.
    트랙이 늘거나 줄면 다 바꾼 뒤에 stems도 고친다(order는 그때의 순서)."""
    parts = {} if (plain := parts is None) else parts
    home = _home(stems)
    after = {k: p for k, p in stems.items() if parts.get(k, p) is not None} | {k: str(home / f"{k}.wav") for k, p in parts.items() if p and k not in stems}
    if order:
        after = {k: after[k] for k in order}
    if set(after) != set(stems):
        score["tracks"] = list(after)
        score["made"] = [k for k in score.get("made", []) if k in after]
        if score.get("auto"):
            score["auto"] = {k: v for k, v in score["auto"].items() if k in after}
    files = {k: parts.get(k) or p for k, p in after.items()}
    had, sums = dict((score.get("sig") or [0])[1:]), score.get("sums") or {}
    score["sig"] = _signature(files)
    kept = {k: sums[k] for k, at in score["sig"][1:] if k in sums and had.get(k) == at}
    new = [k for k in files if k not in kept]
    with ThreadPoolExecutor(4) as ex:
        score["sums"] = kept | dict(zip(new, ex.map(_sum, (files[k] for k in new))))
    tmp = _write(Path(folder) / FILE, score)
    try:
        if plain:
            swap_files([(tmp, Path(folder) / FILE)])
        else:
            _swap(stems, folder, parts, tmp)
    finally:
        tmp.unlink(missing_ok=True)
    if list(after) != list(stems):
        stems.clear()
        stems.update(after)
    return score


def load_view(stems: dict, folder) -> dict:
    """화면에 그릴 자료. 노트를 아직 만들지 않았으면 파형만 있는 자료를 만들어, 음표 없이도 듣고 섞을 수 있게 한다."""
    s = load_score(stems, folder)
    if s:
        return s | {"file": FILE}
    p = Path(folder) / PLAIN
    now = _signature(stems)
    try:
        s = json.loads(p.read_text(encoding="utf-8"))
        if sorted(s["sig"][1:]) == sorted(now[1:]) and s["sig"][0] == VERSION:
            return s | {"file": PLAIN}
    except (OSError, ValueError, KeyError, TypeError):
        pass

    def look(path):
        a, sr = load_audio(path)
        return a.shape[1] / sr, _peaks(a.mean(0), sr)
    with ThreadPoolExecutor(4) as ex:
        got = dict(zip(stems, ex.map(look, stems.values())))
    s = {"seconds": round(max(n for n, _ in got.values()), 3), "beats": [], "bar": 0, "tracks": list(stems), "peaks": {k: v for k, (_, v) in got.items()},
         "chords": [], "easy": [], "notes": [], "maybe": [], "sig": now}
    tmp = p.with_name(f"{PLAIN}.{threading.get_ident()}.part")  # 두 기기에서 함께 열어도 반쯤 쓴 파일을 읽지 않게
    tmp.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    try:
        os.replace(tmp, p)
    except PermissionError:  # 다른 화면이 같은 내용을 읽는 중이다
        tmp.unlink(missing_ok=True)
        if not p.is_file():
            raise
    return s | {"file": PLAIN}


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
    kept, carried = _carry(stems, folder)
    mono, spec, peaks, full, voice = {}, {}, {}, {}, {}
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
        if k in kept:
            continue
        mono[k] = librosa.resample(m, orig_sr=sr, target_sr=SR)
        if not is_drum(k):
            spec[k] = np.abs(librosa.stft(m, n_fft=NFFT, hop_length=HOP)) ** 2
            if not sings(k):
                full[k] = m if sr == attack.SR else librosa.resample(m, orig_sr=sr, target_sr=attack.SR)
            elif np.abs(m).max() >= 1e-3:
                voice[k] = m if sr == sing.SR else librosa.resample(m, orig_sr=sr, target_sr=sing.SR)
        if not sings(k):
            band += a
    seconds = mix.shape[1] / sr
    write_mp3(mix, sr, mix_mp3(stems, folder))

    report(0.12, "박자와 화음 찾는 중")
    y = sum(mono.values()) if mono else np.zeros(int(seconds * SR), np.float32)
    beats, first, beats_by = [], None, ""
    if np.abs(y).max() > 1e-3 and seconds > 3:
        beats, first, beats_by = find(y)
    tones = [k for k in mono if not is_drum(k) and not sings(k)]
    chords, by, spans = [], "SheetSage2", []
    if tones and np.abs(mix).max() > 1e-3:
        report(0.13, "화음 모델 불러오는 중 (처음 한 번은 2.8GB를 받아 오래 걸려요)")
        try:  # 모델은 나누지 않은 곡으로 재서 골랐으므로 여기서도 곡 전체를 듣는다
            got = chord_ai.hear(mix.mean(0), sr, lambda f: report(0.13 + 0.07 * f, "화음 듣는 중"))
            chords, spans = got["chords"], got["keys"]
        except chord_ai.ChordsUnavailable as e:
            by = f"기본: {e}"
            report(0.13, f"{e} 기본 방법으로 화음을 찾는 중")
    if by != "SheetSage2" and len(beats) >= 3 and tones:
        step = float(np.median(np.diff(beats)))
        edges = beats + [min(beats[-1] + step, seconds)]
        harmony = sum(mono[k] for k in tones)
        chords = find_chords(harmony, mono.get("bass", harmony), edges)
    offset = first if first is not None else bar_offset(chords, beats) if chords else 0

    def notes_in(path, y):
        """(보여 줄 음표, 넉넉히 뽑은 후보, 모델이 낸 값)"""
        if np.abs(y).max() < 1e-3:
            return [], [], None
        level = lambda a, b: float(np.sqrt(np.mean(y[int(a * SR):max(int(b * SR), int(a * SR) + 1)] ** 2 + 1e-12)))  # noqa: E731
        pick = lambda ev: [(float(e[0]), float(e[1]), int(e[2]), float(e[3])) for e in ev if level(e[0], e[1]) > AUDIBLE]  # noqa: E731
        heard, _, ev = predict(str(path), model, **SURE)
        wide = model_output_to_notes(heard, onset_thresh=WIDE["onset_threshold"], frame_thresh=WIDE["frame_threshold"],
                                     min_note_len=int(np.round(WIDE["minimum_note_length"] / 1000 * AUDIO_SAMPLE_RATE / FFT_HOP)))[1]
        return pick(ev), pick(wide), heard

    found, wide, heard = {}, {}, {}
    for i, k in enumerate(spec):
        report(0.2 + 0.55 * i / len(spec), f"음표 뽑는 중 ({i + 1}/{len(spec)} 트랙)")
        found[k], wide[k], heard[k] = notes_in(stems[k], mono[k])
    notes = pick_owner(found, lambda k, p, s, e: _loudness(spec[k], p, s, e, sr))
    notes = drop_ghosts(notes, lambda n: _rise(spec[n["t"]], n["p"], n["s"], sr))
    # 악기 트랙은 소리가 정말 다시 시작한 순간만 음표로 삼는다. 트랙마다 따로 보므로 두 악기가 같은 음을 함께 쳐도 둘 다 남는다
    played = attack.find_notes({k: attack.Track(full.pop(k), heard[k]["note"], heard[k]["onset"]) for k in list(full) if heard.get(k)},
                               report=lambda i, n: report(0.68 + 0.07 * i / n, f"다시 친 음과 이어진 음 가르는 중 ({i + 1}/{n} 트랙)"))
    sung, sung_why = {}, ""
    if voice and not sing.off():
        report(0.69, "노래를 음표로 적는 중 (처음 한 번은 모델 185MB를 받아요)")
        try:
            sung = sing.listen(voice)
        except sing.Unavailable as e:
            sung_why = str(e)
        for k, got in sung.items():
            if not got:  # 소리가 있는데 하나도 못 적었으면 예전 방법의 답을 남긴다
                continue
            loud = lambda s, e: float(np.sqrt(np.mean(voice[k][int(s * sing.SR):max(int(e * sing.SR), int(s * sing.SR) + 1)] ** 2 + 1e-12)))  # noqa: E731, B023
            got = [(s, min(e, seconds), p, loud(s, e)) for s, e, p in got if s < seconds - 0.02]
            big = np.percentile([x[3] for x in got], 90) if got else 1
            played[k] = [(s, e, p, float(np.clip(1 + 20 * np.log10(v / big) / 40, 0.2, 1))) for s, e, p, v in got if v > AUDIBLE]
    now, notes_by = ear(), "기본"
    tools = [k for k in played if k not in sung]
    if now > EAR and tools:
        report(0.7, "두 번째 귀(MuScriptor)를 불러오는 중")
        try:
            more = notes_ai.listen({k: stems[k] for k in tools}, lambda f: report(0.71 + 0.04 * f, f"두 번째 귀로 듣는 중 ({round(100 * f)}%, 오래 걸려요)"))
            for k in tools:
                app = played[k]
                big = np.percentile([_loudness(spec[k], p, s, e, sr) for s, e, p, _ in app], 90) if app else 0
                force = lambda s, e, p: float(np.clip(1 + 10 * np.log10(max(_loudness(spec[k], p, s, e, sr), 1e-12) / big) / 40, 0.2, 1)) if big > 0 else 0.6  # noqa: E731, B023
                played[k] = [n for n in notes_ai.combine(k, app, found[k], more[k], force) if n[0] < seconds - 0.02]
            notes_by = "MuScriptor"
        except notes_ai.EarUnavailable as e:
            notes_by = f"기본: {e}"
    notes = sorted([n for n in notes if n["t"] not in played] + [{"t": k, "s": round(s, 3), "e": round(e, 3), "p": p, "v": round(v, 2)} for k, ns in played.items() for s, e, p, v in ns],
                   key=lambda n: (n["s"], n["p"]))
    maybe = []
    tools = [k for k in tones if np.abs(mono[k]).max() >= 1e-3]
    if len(tools) > 1:
        report(0.75, "틀린 자리의 음표 찾는 중")
        whole = Path(folder) / "_band.wav"
        try:
            save_audio(band, sr, whole, "float")
            every = gather({k: wide[k] for k in tools} | {"mix": notes_in(whole, sum(mono[k] for k in mono if not sings(k)))[1]})
        finally:
            whole.unlink(missing_ok=True)
        if every:
            song = Song(every, tools, lambda k: _padded(stems[k], sr, size), sr, float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5)
            notes, maybe = fix(notes, song, judge(song))
    report(0.96, "드럼 타점 찾는 중 (처음 한 번은 타점 모델 3.6MB를 받아요)")
    from .drums import hits_in
    why: list[str] = []
    notes = notes + hits_in({k: p for k, p in stems.items() if k not in kept}, carried, why) + carried["notes"]
    if why:
        report(0.99, f"{why[0]} 드럼 타점은 기본 방법으로 찾았어요.")
    score = _save({"seconds": round(seconds, 3), "beats": [round(b, 3) for b in beats], "bar": offset, "meter": 4, "fine": 1, "beats_by": beats_by, "tracks": list(stems),
                  "peaks": peaks, "chords": _named(chords, False), "easy": _named(chords, True), "chords_by": by, **({"hits_by": f"기본: {why[0]}"} if why else {}), **key_fields(spans), "notes": notes, "maybe": maybe, "hits": 1, "ear": now, "notes_by": notes_by, **({"sung": 1} if not sung_why and (sung or not voice) and not sing.off() else {}), **({"sung_by": f"기본: {sung_why}"} if sung_why else {}), **{k: v for k, v in carried.items() if k != "notes" and (v or k == "made")}}, stems, folder)
    for old in ("undo", "redo", "hits"):  # 예전 트랙의 되돌리기 자료는 쓸 수 없다. 새 노트를 무사히 쓴 다음에 지운다
        shutil.rmtree(Path(folder) / old, ignore_errors=True)
    session.restart_log(folder)
    return score


def _carry(stems, folder) -> tuple[set[str], dict]:
    """노트를 다시 만들 때 분석하지 않고 예전 음표를 이어받을 트랙. 새 악기 트랙은 음표가 곧 소리이고, 복제한 트랙은 원본과 같은
    음이라 함께 분석하면 음표가 한쪽으로 몰린다."""
    try:
        old = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))
        same = {k for k in stems if _same(old, k, stems[k])}
        made = [k for k in old.get("made", []) if k in stems]
        kept = {*made, *(k for k in stems if (COPY.search(k) or LOOP.fullmatch(k)) and k in same)}
        return kept, {"made": made, "notes": [n for n in old["notes"] if n["t"] in kept], "time": old.get("time"), "marks": old.get("marks"), "auto": {k: v for k, v in (old.get("auto") or {}).items() if k in stems},
                      "runs": {k: v for k, v in (old.get("runs") or {}).items() if k in same}}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set(), {"made": [], "notes": []}


def notes_by_track(score: dict) -> dict[str, list]:
    out: dict[str, list] = {}
    for n in score["notes"]:
        out.setdefault(n["t"], []).append((n["s"], n["e"], n["p"], n["v"]))
    return out


def neat(score: dict, grid: float = 1.0) -> dict:
    """악기 연주와 악보에 쓸 정리한 음표: 시작과 길이를 박자 자리로 grid(0~1)만큼 옮긴 자료. 저장된 음표는 원래 소리와 맞물려 있어 건드리지 않는다.
    직접 넣은 음표(새 악기 트랙)와 드럼은 그대로 둔다."""
    from .tidy import tidy_score
    pick = [k for k in score["tracks"] if not is_drum(k) and k not in score.get("made", [])]
    return tidy_score(score, grid, pick, join=False) if grid and pick and len(score.get("beats") or []) > 2 else score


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
    first, start = line[max(b - 2, a):b + 1].max(), b
    while b < stop and line[b] > peak * 1e-3:
        # 여운이면 계속 작아진다. 1초에 25dB보다 느리게 줄거나 다시 커지면 음표를 못 찾은 다른 연주가 이어지는 것이다
        if line[b] > first * 10 ** (0.2 - 2.5 * (b - start) * HOP / sr):
            break
        b += 1
    if line[b:b + 1].size and line[b] > first * 0.1 and b - start < 0.4 * sr / HOP:
        b = start  # 줄다가 금방 되살아났으면 여운이 아니라 이어진 연주다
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
    made = set(score.get("made", []))
    soft = {i for i in chosen if score["notes"][i]["t"] in made}
    if target and chosen and (target in made or soft):
        if target not in made or soft != chosen:
            raise ValueError("원래 트랙의 음과 새 악기 트랙의 음은 서로 옮길 수 없어요. 새 악기 트랙끼리는 옮길 수 있어요.")
        for i in chosen:
            score["notes"][i]["t"] = target
        return _save(score, stems, folder, {}), set()
    if soft and soft == chosen:
        score["notes"] = [n for i, n in enumerate(score["notes"]) if i not in chosen]
        return _save(score, stems, folder, {}), set()
    hits = {i for i in chosen if is_drum(score["notes"][i]["t"]) and i not in soft}
    if hits and target:
        raise ValueError("드럼 타격은 다른 트랙으로 옮길 수 없어요. 위치·세기를 바꾸거나 지울 수 있어요.")
    if hits:
        chosen -= hits
        if not chosen:
            return _erase_hits(score, stems, folder, hits)
        raise ValueError("드럼 타격과 다른 음표는 따로 지워 주세요.")
    if not chosen:
        raise ValueError("다른 트랙으로 옮길 음표를 먼저 골라 주세요.")
    dst, rate = load_audio(stems[target]) if target else (None, 0)
    dst = to_stereo(dst) if target else None
    new, changed = {}, {target} if target else set()
    for src in {score["notes"][i]["t"] for i in chosen - soft}:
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
    if target:
        for i in chosen:
            score["notes"][i]["t"] = target
            score["notes"][i].pop("f", None)
    else:
        score["notes"] = [n for i, n in enumerate(score["notes"]) if i not in chosen]
    whole = mix_mp3(stems, folder)
    _replace(score, stems, folder, new, sr)
    if target and whole.is_file():  # 옮길 때는 합이 그대로라 다시 만들지 않아도 된다. 지우면 달라진다
        try:
            shutil.copyfile(whole, mix_mp3(stems, folder))
        except OSError:  # 편집은 이미 끝났다. 들을 때 다시 만든다
            mix_mp3(stems, folder).unlink(missing_ok=True)
    return score, changed


def _erase_hits(score, stems, folder, ids) -> tuple[dict, set[str]]:
    from .drums import edit_hits
    new, notes, sr = {}, [dict(n) for n in score["notes"]], 0
    for k in {notes[i]["t"] for i in ids}:
        a, sr = load_audio(stems[k])
        new[k] = edit_hits(stems, folder, k, to_stereo(a), sr, notes, {i: None for i in ids if notes[i]["t"] == k})
    score["notes"] = [n for i, n in enumerate(score["notes"]) if i not in ids]
    return _replace(score, stems, folder, new, sr), set(new)


def add_hits(stems, folder) -> dict | None:
    """드럼 타점이 없던 예전 노트에 타점을 더한다. 되돌리기 자료에도 같이 넣어 되돌려도 사라지지 않게 한다."""
    score = load_score(stems, folder)
    if score is None or score.get("hits"):
        return score
    from .drums import hits_in
    hits = hits_in(stems)
    for d in _undo_dirs(folder):
        try:
            old = json.loads((d / FILE).read_text(encoding="utf-8"))
            if not old.get("hits"):
                old["notes"] += hits
                old["hits"] = 1
                swap_files([(_write(d / FILE, old), d / FILE)])
        except (OSError, ValueError, KeyError):
            pass
    score["notes"] += hits
    score["hits"] = 1
    return _save(score, stems, folder)


def sings(track: str) -> bool:
    """노래 트랙인가. 복제한 것과 더 나눈 조각(vocals-1, lead-vocal-melody)도 노래다."""
    return root(track) in VOICES


def old_ear(stems, folder) -> str:
    """지금 노트를 예전 방식으로 찾았으면 "fresh"(열 때 새로 찾는다: 고친 적이 없고 오래 걸리지 않음) 또는 "edited"(알려만 준다), 아니면 "".
    두 번째 귀만 빠진 노트는 새로 찾는 데 10분 넘게 걸릴 수 있어, 고친 적이 없어도 열 때 만들지 않고 알려만 준다."""
    score = load_score(stems, folder)
    if score is None:
        return ""
    from .drums import PART  # 0.37.0까지는 나눈 드럼 조각(drums-1)을 음높이가 있는 악기로 적었다
    if any(n["p"] not in PART and is_drum(n["t"]) and n["t"] not in score.get("made", []) for n in score["notes"]):
        return "edited"
    if (score.get("ear") or 0) >= ear():  # 노래 전용 모델(sing.py)을 쓰기 전에 적은 노래
        return "edited" if not score.get("sung") and not sing.off() and any(sings(k) for k in score["tracks"]) else ""
    return "edited" if (score.get("ear") or 0) >= EAR or can_undo(stems, folder) or can_redo(stems, folder) else "fresh"


def _between(shape, note: dict, others: list[dict], sr: int) -> np.ndarray:
    """배음 사이의 소리(뜯는 소리, 활 긋는 소리)에서 이 음의 몫. 혼자 나는 동안은 모두 이 음의 것이고, 겹치는 동안은
    막 시작한 음이 갖는다. 함께 시작했으면 똑같이 나눈다(근사값). 다른 음의 배음 자리는 건드리지 않는다."""
    span = lambda n: (max(int(n["s"] * sr / HOP) - 1, 0), int(n["e"] * sr / HOP) + 3)  # noqa: E731
    fresh = int(0.08 * sr / HOP) + 2
    a, b = span(note)
    mine, rest = np.zeros(shape[1], np.float32), np.zeros(shape[1], np.float32)
    mine[a:b], mine[a:min(a + fresh, b)] = 0.1, 1
    comb = np.zeros(shape, bool)
    for n in others:
        c, d = span(n)
        w = np.zeros(shape[1], np.float32)
        w[c:d], w[c:min(c + fresh, d)] = 0.1, 1
        rest += w
        for k in range(1, 25):
            f = round(_hz(n["p"]) * k * NFFT / sr)
            if f > shape[0] - 3:
                break
            comb[max(f - 2, 1):f + 3, c:d] = True
    return np.where(comb, 0, mine / (mine + rest + 1e-9)).astype(np.float32)


def _one(a: np.ndarray, sr: int, note: dict, same: list[dict]) -> tuple[np.ndarray, int]:
    """음 하나의 소리를 원본에서 떼어 낸다 → (소리, 시작 샘플). 그 음의 둘레만 계산한다."""
    import librosa
    lo = max(int((note["s"] - 0.25) * sr) // HOP * HOP, 0)
    hi = min(int((note["e"] + 2.3) * sr), a.shape[1])
    y = a[:, lo:hi]
    if y.shape[1] < NFFT:
        y = np.pad(y, ((0, 0), (0, NFFT - y.shape[1])))
    at = lo / sr
    move = lambda n: {**n, "s": n["s"] - at, "e": n["e"] - at}  # noqa: E731
    near = [move(n) for n in same if n is not note and n["e"] > at - 1 and n["s"] < hi / sr]
    near = [n for n in near if n["e"] > 0]
    for n in near:
        n["s"] = max(n["s"], 0.0)
    X = librosa.stft(y, n_fft=NFFT, hop_length=HOP)
    mine = _ring_out(move(note), near + [move(note)], (np.abs(X) ** 2).sum(0), sr)
    M, gap = _mask(X.shape[-2:], [mine], near, sr), _between(X.shape[-2:], mine, near, sr)
    # 그 순간 소리의 대부분이 이 음의 배음일 때만 배음 사이까지 갖는다. 아니면 음표를 못 찾은 다른 소리가 함께 나는 것이다
    P = (np.abs(X) ** 2).mean(0)
    known = _mask(X.shape[-2:], [mine, *near], [], sr) > 0
    clear = (P * known).sum(0) / (P.sum(0) + 1e-12)
    M = np.maximum(M, gap * np.clip((clear - 0.8) / 0.15, 0, 1))
    part = librosa.istft(X * M, hop_length=HOP, n_fft=NFFT, length=y.shape[1])
    # 짧은 음은 분석 창이 앞뒤로 번지므로 시간에서도 다듬는다
    when = np.arange(part.shape[1]) / sr
    part = part * (np.clip((when - mine["s"] + 0.04) / 0.02, 0, 1) * np.clip((mine["e"] + 0.07 - when) / 0.05, 0, 1)).astype(np.float32)
    return part[:, :hi - lo], lo


def change_notes(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, ids: list[int], up: int = 0, later: float = 0.0,
                 longer: float = 0.0, louder: float = 0.0, snap: float = 0.0, legato: bool = False, swing: bool = False,
                 ups: dict[int, int] | None = None, pull: float = 1.0, at: dict[int, float] | None = None) -> dict:
    """고른 음의 높이(반음)·위치(초)·길이(초)·세기(dB)를 바꾼다. snap은 한 박을 몇으로 나눈 자리에 맞출지(0이면 안 맞춤). swing이면 둘째 자리를 셋잇단만큼 늦춘다.
    pull은 맞추는 세기(0~1). 0.5면 박자까지의 거리를 절반만 줄여 연주의 느낌을 남긴다.
    at은 음마다 다른 시작 시각 {번호: 초}(고른 음 모두).
    ups는 음마다 다르게 올릴 반음 수 {번호: 반음}.
    legato는 같은 트랙의 다음 음이 시작할 때까지로 길이를 맞춘다(빈틈은 잇고 겹침은 줄인다).
    원본에서 그 음의 소리만 떼어 내 바꾸고, 나머지 소리는 비트까지 그대로 둔다."""
    from .play import reshape
    score = load_score(stems, folder)
    if score is None:
        raise ValueError("트랙이 바뀌었어요. 다시 열어 주세요.")
    chosen = sorted({i for i in ids if 0 <= i < len(score["notes"])})
    if not chosen:
        raise ValueError("바꿀 음표를 먼저 골라 주세요.")
    grid = _grid(score["beats"], snap, swing) if snap else None
    if snap and grid is None:
        raise ValueError("박자를 찾지 못한 곡이라 맞출 수 없어요.")
    parts, fresh = {}, {}
    try:
        for k in dict.fromkeys(score["notes"][i]["t"] for i in chosen):
            soft = k in score.get("made", [])  # 새 악기 트랙은 음표만 바꾸면 그대로 연주된다
            a, sr = (np.zeros((2, 0), np.float32), SR) if soft else load_audio(stems[k])
            a = to_stereo(a)
            if is_drum(k) and not soft:
                if up or longer or legato or ups:
                    raise ValueError("드럼 타격은 높이와 길이를 바꿀 수 없어요. 위치와 세기는 바꿀 수 있어요.")
                from .drums import edit_hits
                want = {}
                for i in [i for i in chosen if score["notes"][i]["t"] == k]:
                    n = score["notes"][i]
                    s = at[i] if at else _toward(grid, n["s"], pull) if snap else n["s"] + later
                    s = round(min(max(s, 0.0), a.shape[1] / sr - 0.05), 3)
                    want[i] = {**n, "s": s, "e": round(s + n["e"] - n["s"], 3), "gain": 10 ** (louder / 20),
                               "v": round(float(np.clip(n["v"] * 10 ** (louder / 20), 0.05, 1)), 3)}
                notes = [dict(n) for n in score["notes"]]
                out = edit_hits(stems, folder, k, a, sr, notes, want)
                fresh |= {i: notes[i] for i in want}
                parts[k] = Path(str(stems[k]) + ".part")
                save_audio(out, sr, parts[k], "float")
                score["peaks"][k] = _peaks(out.mean(0), sr)
                continue
            same, out, end = [n for n in score["notes"] if n["t"] == k], a.copy(), score["seconds"] if soft else a.shape[1] / sr
            for i in [i for i in chosen if score["notes"][i]["t"] == k]:
                n = score["notes"][i]
                s = at[i] if at else _toward(grid, n["s"], pull) if snap else n["s"] + later
                size = max(n["e"] - n["s"] + longer, 0.05)
                if legato:  # 0.05초 안에 함께 시작한 음은 같은 화음이다
                    after = [m["s"] for m in same if m["s"] > n["s"] + 0.05]
                    if not after or min(after) - n["s"] > 8:  # 뒤에 이을 음이 없다
                        continue
                    size = max(min(after) - s, 0.05)  # 자리도 함께 옮겼으면 옮긴 자리부터 잰다
                s = min(max(s, 0.0), end - 0.05)
                new = {**n, "s": round(s, 3), "e": round(min(s + size, end), 3), "p": min(max(int(n["p"] + (ups.get(i, 0) if ups else up)), 0 if soft else 21), 127 if soft else 108),
                       "v": round(float(np.clip(n["v"] * 10 ** (louder / 20), 0.05, 1)), 3)}
                fresh[i] = new
                if soft:
                    continue
                part, lo = _one(a, sr, n, same)
                gain = 10 ** (louder / 20)
                hi = lo + part.shape[1]
                if new["p"] == n["p"] and new["s"] == n["s"] and new["e"] == n["e"]:
                    out[:, lo:hi] += part * (gain - 1)
                else:
                    out[:, lo:hi] -= part
                    left = min(lo, int(new["s"] * sr)) - int(0.3 * sr)
                    left = max(left, 0)
                    right = min(max(hi, int(new["e"] * sr) + (hi - int(n["e"] * sr)) + sr // 5), a.shape[1])
                    room = np.zeros((2, right - left), np.float32)
                    room[:, lo - left:hi - left] = part
                    rel = lambda m: {**m, "s": m["s"] - left / sr, "e": m["e"] - left / sr}  # noqa: E731
                    out[:, left:right] += reshape(room, rel(n), rel(new), sr) * gain
            if soft or not any(score["notes"][i]["t"] == k for i in fresh):  # 이을 음이 없어 하나도 바뀌지 않은 트랙은 두고 간다
                continue
            parts[k] = Path(str(stems[k]) + ".part")
            save_audio(out, sr, parts[k], "float")
            score["peaks"][k] = _peaks(out.mean(0), sr)
        if not fresh:
            raise ValueError("뒤에 이어 붙일 음이 없어요.")
        for i, n in fresh.items():
            score["notes"][i] = n
        return _save(score, stems, folder, parts)
    finally:
        for p in parts.values():
            p.unlink(missing_ok=True)


def _grid(beats: list[float], parts: float, swing: bool = False) -> np.ndarray | None:
    """박 사이를 parts로 나눈 자리들(초). swing이면 짝마다 뒤엣것이 2:1로 늦다."""
    if len(beats) < 2:
        return None
    b = np.array(beats)
    return np.concatenate([b[:-1] + np.diff(b) * (j + (1 / 3 if swing and j % 2 else 0)) / parts for j in range(int(parts))] + [b[-1:]])


def _toward(grid: np.ndarray, at: float, pull: float) -> float:
    """at을 가장 가까운 자리 쪽으로 pull만큼(1이면 그 자리까지) 옮긴 시각."""
    return at + (float(grid[np.abs(grid - at).argmin()]) - at) * min(max(pull, 0.0), 1.0)


def edit_beats(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, how: str, at: float = 0.0, value: float = 0.0) -> dict:
    """박을 고친다(beats.change의 규칙). "found"는 처음 찾은 박으로, "fine"은 소리가 커지는 순간에 다시 맞추기. 소리는 바뀌지 않는다."""
    score = _open(stems, folder)
    first = score.get("found") or {k: score.get(k) for k in ("beats", "bar", "meter")}
    if how == "found":
        if "found" not in score:
            raise ValueError("박을 고친 적이 없어요.")
        now = first
    elif how == "fine":
        import librosa
        audio, sr = _all({k: p for k, p in stems.items() if k not in score.get("made", [])})
        y = librosa.resample(sum(audio.values()).mean(0), orig_sr=sr, target_sr=SR)
        now = {"beats": settle(np.array(score["beats"]) + (0.028 if score.get("fine") else 0), y).tolist()}
        score["fine"] = 1
    else:
        now = dict(zip(("beats", "bar", "meter"), change(score["beats"], score["bar"], score.get("meter") or 4, how, at, value, score["seconds"])))
    score.update({k: v for k, v in now.items() if v is not None}, found=first)
    score["beats"] = [round(b, 3) for b in score["beats"]]
    if how == "found":
        score.pop("found")
        score["meter"] = first.get("meter") or 4
    return _save(score, stems, folder, {})


def renew_beats(stems: dict[str, str | os.PathLike], folder: str | os.PathLike) -> bool:
    """박을 예전 방법으로 찾은 작업이면 박만 새로 찾는다. 음표·화음·소리는 그대로다. 사람이 고친 박은 건드리지 않는다."""
    score = load_score(stems, folder)
    if not score or score.get("beats_by") == "BeatThis" or "found" in score or not score.get("beats"):
        return False
    if score.get("beats_tried") == REVISION or not can_listen():  # 들어도 박을 못 찾은 곡을 열 때마다 다시 듣지 않는다
        return False
    import librosa
    audio, sr = _all({k: p for k, p in stems.items() if k not in score.get("made", [])})
    if not audio:
        return False
    beats, first, by = find(librosa.resample(sum(audio.values()).mean(0), orig_sr=sr, target_sr=SR))
    if by != "BeatThis":  # 메모리가 모자라는 등 이번에만 못 들었을 수 있으니 적지 않는다
        return False
    if len(beats) < 4 or first is None:
        _save(score | {"beats_tried": REVISION}, stems, folder)
        return False
    _save(score | {"beats": [round(b, 3) for b in beats], "bar": first, "meter": 4, "fine": 1, "beats_by": by}, stems, folder)
    return True


def parse_chord(name: str) -> tuple[int, str]:
    """"F#m7" → (6, "m7")"""
    root = name[:2] if name[1:2] in ("#", "b") else name[:1]
    names = SHARP if root in SHARP else FLAT
    if root not in names or name[len(root):] not in TONES:
        raise ValueError("알 수 없는 화음이에요.")
    return names.index(root), name[len(root):]


def set_chord(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, start: float, end: float, name: str) -> dict:
    """[start, end)의 화음을 name으로 바꾼다. 빈 이름이면 화음 없음."""
    score = _open(stems, folder)
    start, end = max(float(start), 0.0), min(float(end), score["seconds"])
    if end - start < 0.1:
        raise ValueError("화음 칸이 너무 짧아요.")
    kind = parse_chord(name)[1] if name else ""
    for key in ("chords", "easy"):
        out = [{**c, "s": round(max(a, c["s"]), 3), "e": round(min(b, c["e"]), 3)} for c in score[key] for a, b in ((0, start), (end, 1e9)) if min(b, c["e"]) - max(a, c["s"]) > 0.05]
        if name:
            out.append({"s": round(start, 3), "e": round(end, 3), "n": name if key == "chords" else name[:len(name) - len(kind)] + EASY.get(kind, kind)})
        score[key] = sorted(out, key=lambda c: c["s"])
    return _save(score, stems, folder, {})


def set_auto(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, track: str, kind: str, points: list) -> dict:
    """트랙의 볼륨("gain", dB)·좌우("pan", -1~1) 자동화 점 [[초, 값]]을 통째로 바꾼다. 원본 파일은 그대로다."""
    from .effects import LIMITS, tidy_points
    score = _open(stems, folder)
    if track not in stems or kind not in LIMITS:
        raise ValueError("자동화를 그릴 트랙을 골라 주세요.")
    new = tidy_points(points, *LIMITS[kind], score["seconds"])
    every = score.setdefault("auto", {})
    every[track] = {k: v for k, v in {**every.get(track, {}), kind: new}.items() if v}
    if not every[track]:
        del every[track]
    return _save(score, stems, folder, {})


def tops(stems, folder) -> dict[str, float]:
    """트랙마다 가장 큰 순간(dBFS). 트랙이 바뀔 때만 다시 잰다."""
    p, now = Path(folder) / "tops.json", sorted(_signature(stems)[1:])
    try:
        got = json.loads(p.read_text(encoding="utf-8"))
        if got["sig"] == now:
            return got["top"]
        old = {k: got["top"][k] for k, m in got["sig"] if [k, m] in now}
    except (OSError, ValueError, KeyError, TypeError):
        old = {}
    look = lambda k: round(float(20 * np.log10(np.abs(load_audio(stems[k])[0]).max(initial=0) + 1e-6)), 1)  # noqa: E731
    new = [k for k in stems if k not in old]
    with ThreadPoolExecutor(3) as ex:
        old.update(zip(new, ex.map(look, new)))
    p.write_text(json.dumps({"sig": now, "top": old}, ensure_ascii=False), encoding="utf-8")
    return old


def fit_chords(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, ids: list[int]) -> dict:
    """고른 음을 그때 울리는 화음의 가장 가까운 음으로 옮긴다. 이미 화음 안에 있는 음은 건드리지 않는다."""
    score, ups = _open(stems, folder), {}
    pitched = [i for i in ids if 0 <= i < len(score["notes"]) and not is_drum(score["notes"][i]["t"])]
    if not pitched:
        raise ValueError("화음에 맞출 음표를 먼저 골라 주세요.")
    for i in pitched:
        n = score["notes"][i]
        over = lambda c: min(c["e"], n["e"]) - max(c["s"], n["s"])  # noqa: E731
        c = max(score["chords"], key=over, default=None)
        if c is None or over(c) <= 0:
            continue
        root, kind = parse_chord(c["n"])
        tones = {(root + s) % 12 for s in TONES[kind]}
        ups[i] = next(d for d in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6) if (n["p"] + d) % 12 in tones)
    move = {i: d for i, d in ups.items() if d}
    if not move:
        raise ValueError("고른 음이 모두 화음 안에 있거나, 그 자리에 화음이 없어요.")
    return change_notes(stems, folder, list(move), ups=move)


def _notes_in(score, stems, ids, drums: str):
    """고른 음을 트랙별로. 새 악기 트랙과 드럼은 이 방법으로 고치지 않는다."""
    out: dict[str, list[int]] = {}
    for i in sorted({i for i in ids if 0 <= i < len(score["notes"])}):
        k = score["notes"][i]["t"]
        if k in score.get("made", []):
            raise ValueError("새 악기 트랙은 음표를 옮기면 바로 연주돼요. 이 기능은 녹음된 소리에만 씁니다.")
        if is_drum(k):
            raise ValueError(drums)
        out.setdefault(k, []).append(i)
    if not out:
        raise ValueError("고칠 음표를 먼저 골라 주세요.")
    return out


def tune_notes(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, ids: list[int], cents: float = 0.0, fit: bool = True, flat: float = 0.0) -> dict:
    """한 번에 한 음만 나는 소리(노래·베이스·관악)의 음정을 센트 단위로 고친다. fit이면 가장 가까운 반음에 맞추고, cents를 더하고,
    flat(0~1)만큼 떨림을 줄인다. 고친 음 앞뒤 0.1초 밖은 비트까지 그대로다."""
    from . import flex as X
    score, new, skipped, loud = _open(stems, folder), {}, 0, 0.0
    for k, chosen in _notes_in(score, stems, ids, "드럼은 음정을 고칠 수 없어요.").items():
        a, sr = load_audio(stems[k])
        a, chosen = to_stereo(a), sorted(chosen, key=lambda i: score["notes"][i]["s"])
        groups: list[list[int]] = []
        for i in chosen:  # 이어진 음은 함께 고쳐야 이음매가 없다
            if groups and score["notes"][i]["s"] < max(score["notes"][j]["e"] for j in groups[-1]) + 0.25 and score["notes"][i]["s"] - score["notes"][groups[-1][0]]["s"] < 20:
                groups[-1].append(i)
            else:
                groups.append([i])
        out = a.copy()
        for g in groups:
            ns = [score["notes"][i] for i in g]
            lo = max(int((ns[0]["s"] - 0.1) * sr), 0)
            hi = min(int((max(n["e"] for n in ns) + 0.1) * sr), a.shape[1])
            room = int(0.06 * sr)  # 음높이를 재려면 앞뒤가 조금 더 필요하다
            left = max(lo - room, 0)
            y = a[:, left:min(hi + room, a.shape[1])]
            spans = []
            for j, n in enumerate(ns):
                end = min(n["e"], ns[j + 1]["s"]) if j + 1 < len(ns) else n["e"]
                spans.append({"s": max(int((n["s"] - left / sr) / X.STEP), 0), "e": int((end - left / sr) / X.STEP), "p": n["p"], "fit": fit, "by": cents})
            near = lambda t: next((q["p"] for q in spans if q["s"] <= t / X.STEP + 1e-6 < q["e"]), None)  # noqa: E731, B023
            f, like = X.pitch_curve(y.mean(0), sr, near)
            curve = X.tune_curve(f, like, spans, flat)
            skipped += sum(q["at"] is None for q in spans)
            loud = max(loud, float(np.abs(y).max(initial=0)))
            if np.abs(curve).max() < 0.5:
                continue
            z = X.shift_pitch(y, sr, 2 ** (curve / 1200), f, like)[:, lo - left:hi - left]
            w, e = np.ones(hi - lo, np.float32), int(X.EDGE * sr)
            w[:e], w[-e:] = np.linspace(0, 1, e), np.linspace(1, 0, e)
            out[:, lo:hi] = a[:, lo:hi] + (z - a[:, lo:hi]) * w
            for i, q in zip(g, spans):
                if q["at"] is not None:
                    to = (round(q["at"] / 100) if fit else q["at"] / 100) + cents / 100
                    score["notes"][i]["p"] = int(np.clip(round(to), 0, 127))
        if not np.array_equal(out, a):
            new[k] = out
    if not new and loud < 1e-3:
        raise ValueError("고른 음의 자리에 소리가 거의 없어 고칠 수 없어요.")
    if not new:
        raise ValueError("음높이를 찾지 못했어요. 여러 음이 함께 나는 소리(화음·코러스)는 이 방법으로 고칠 수 없어요." if skipped else "이미 음정이 맞아 고칠 것이 없어요.")
    return _replace(score, stems, folder, new, sr)


def flex_notes(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, ids: list[int], later: float = 0.0, snap: float = 0.0, swing: bool = False, pull: float = 1.0) -> dict:
    """고른 음이 시작하는 때를 옮기되, 음을 떼어 내지 않고 앞뒤 사이의 소리를 늘이거나 줄인다. 앞뒤 음의 타점은 제자리다."""
    from . import flex as X
    score, new = _open(stems, folder), {}
    grid = _grid(score["beats"], snap, swing) if snap else None
    if snap and grid is None:
        raise ValueError("박자를 찾지 못한 곡이라 맞출 수 없어요.")
    for k, chosen in _notes_in(score, stems, ids, "드럼은 '박자 맞추기'를 쓰면 타격마다 따로 옮겨져요.").items():
        a, sr = load_audio(stems[k])
        a, end = to_stereo(a), a.shape[1] / sr
        starts: list[list] = []  # [시각, 고른 음인가, 새 시각]
        picked = {score["notes"][i]["s"] for i in chosen}
        for s in sorted(n["s"] for n in score["notes"] if n["t"] == k):
            if starts and s - starts[-1][0] < 0.05:
                starts[-1][1] |= s in picked
            else:
                starts.append([s, s in picked, s])
        for q in starts:
            if q[1]:
                q[2] = _toward(grid, q[0], pull) if snap else q[0] + later
        points = [[0.0, False, 0.0], *starts, [end, False, end]]
        # 앞뒤 타점을 넘지 않게. 원래 0.06초보다 가까웠으면 그 간격까지
        gap = [min(0.06, q[0] - p[0]) if i else 0.0 for i, (p, q) in enumerate(zip(points, points[1:]))]
        for j in range(1, len(points) - 1):
            if points[j][1]:
                points[j][2] = max(points[j][2], points[j - 1][2] + gap[j - 1])
        for j in range(len(points) - 2, 0, -1):
            if points[j][1]:
                points[j][2] = min(points[j][2], points[j + 1][2] - gap[j])
        moved = [j for j in range(1, len(points) - 1) if abs(points[j][2] - points[j][0]) > 5e-4]
        if not moved:
            continue
        # 옮긴 타점 둘레만: 바로 앞뒤의 제자리 타점(멀면 2초)까지
        out, j = a.copy(), 0
        ways = [(0.0, 0.0)]
        while j < len(moved):
            first = last = moved[j]
            while j + 1 < len(moved) and moved[j + 1] == last + 1:
                j += 1
                last = moved[j]
            j += 1
            t0 = max(points[first - 1][0], min(points[first][0], points[first][2]) - 2)
            t1 = min(points[last + 1][0], max(points[last][0], points[last][2]) + 2)
            lead = X.LEAD if points[last + 1][0] == t1 and last + 2 < len(points) else 0.0  # 다음 음이 시작하기 직전도 그대로
            lo, hi = int(t0 * sr), int((t1 - lead) * sr)
            hits = [(p[0] - lo / sr, p[2] - lo / sr) for p in points[first:last + 1]]
            if points[first - 1][0] == t0 and first > 1:
                hits.insert(0, (t0 - lo / sr, t0 - lo / sr))
            y = X.warp(a[:, lo:hi], sr, hits)
            e = min(int(0.004 * sr), hi - lo)
            y[:, -e:] = y[:, -e:] * np.linspace(1, 0, e, dtype=np.float32) + a[:, hi - e:hi] * np.linspace(0, 1, e, dtype=np.float32)
            out[:, lo:hi] = y
            ways += [(t0, t0), *((p[0], p[2]) for p in points[first:last + 1]), (t1, t1)]
        x, y = np.array(sorted({*ways, (end, end)})).T
        for n in score["notes"]:
            if n["t"] == k:
                near = next((p for p in starts if 0 <= n["s"] - p[0] < 0.05), None)
                s = n["s"] + near[2] - near[0] if near else float(np.interp(n["s"], x, y))
                n["s"], n["e"] = round(s, 3), round(max(float(np.interp(n["e"], x, y)), s + 0.05), 3)
        new[k] = out
    if not new:
        raise ValueError("이미 제자리라 옮길 것이 없어요.")
    return _replace(score, stems, folder, new, sr)


def add_note(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, track: str, start: float, pitch: int, length: float) -> dict:
    """음표 하나를 새로 넣는다. 그 트랙에서 뽑은 가장 가까운 음의 소리로 연주해 더한다."""
    from .play import Sampled, perform
    score = load_score(stems, folder)
    if score is None or track not in stems:
        raise ValueError("트랙이 바뀌었어요. 다시 열어 주세요.")
    notes = notes_by_track(score).get(track)
    if track in score.get("made", []):
        end = score["seconds"]
        if not (0 <= start < end - 0.05 and 0 <= pitch <= 127):
            raise ValueError("그 자리에는 음표를 넣을 수 없어요.")
        score["notes"].append({"t": track, "s": round(start, 3), "e": round(min(start + max(length, 0.05), end), 3), "p": int(pitch),
                               "v": round(float(np.median([n[3] for n in notes])), 4) if notes else 0.8})
        return _save(score, stems, folder, {})
    if not notes:
        raise ValueError("이 트랙에는 본뜰 음표가 없어서 새로 넣을 수 없어요.")
    a, sr = load_audio(stems[track])
    a = to_stereo(a)
    end = a.shape[1] / sr
    if not (0 <= start < end - 0.05 and 21 <= pitch <= 108):
        raise ValueError("그 자리에는 음표를 넣을 수 없어요.")
    if is_drum(track):
        from .drums import new_hit
        out, new = new_hit(stems, folder, track, a, sr, score["notes"], start, pitch)
        score["notes"].append(new)
        return _replace(score, stems, folder, {track: out}, sr)
    voice = Sampled(a, notes, sr)
    if not voice.zones:
        raise ValueError("이 트랙에서 깨끗한 소리를 뽑지 못해 새로 넣을 수 없어요.")
    v = round(float(np.median([n[3] for n in notes])), 2)
    new = {"t": track, "s": round(start, 3), "e": round(min(start + max(length, 0.05), end), 3), "p": int(pitch), "v": v}
    out = a + perform([(new["s"], new["e"], new["p"], v)], end, sr, voice)[:, :a.shape[1]]
    score["notes"].append(new)
    return _replace(score, stems, folder, {track: out}, sr)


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
    return _save(score, stems, folder, {})


def mix_mp3(stems, folder) -> Path:
    """노트 보기의 '전체' 소리. 트랙이 바뀌면 이름도 바뀐다: 듣는 중인 파일은 윈도우가 잠가서 덮어쓸 수 없다."""
    sign = json.dumps(sorted(_signature(stems)[1:]), ensure_ascii=False)
    return Path(folder) / f"score_mix.{hashlib.sha1(sign.encode()).hexdigest()[:12]}.mp3"


def ready_mix(stems, folder) -> Path:
    """'전체' 소리 파일. 없으면 지금 트랙들로 만들고, 오래된 것은 되돌리기에 쓸 만큼만 남긴다."""
    from .player import write_mp3
    out = mix_mp3(stems, folder)
    if not out.is_file():
        got = [load_audio(p) for p in stems.values()]
        sr = got[0][1]
        audio = [to_stereo(a if r == sr else load_audio(p, sr=sr)[0]) for (a, r), p in zip(got, stems.values())]
        mix = np.zeros((2, max(a.shape[1] for a in audio)), np.float32)
        for a in audio:
            mix[:, :a.shape[1]] += a
        write_mp3(mix, sr, out)
    tidy(folder, r"score_mix(\.\w+)?\.mp3", out, UNDO)
    return out


def _undo_dirs(folder) -> list[Path]:
    root = Path(folder) / "undo"
    return sorted((d for d in root.iterdir() if d.is_dir() and d.name.isdigit()), key=lambda d: int(d.name)) if root.is_dir() else []


def _home(stems) -> Path:
    """트랙 파일을 두는 폴더."""
    return Path(next(iter(stems.values()))).parent


def _swap(stems, folder, parts: dict[str, Path | None], score: Path) -> None:
    """지금 노트와 바뀔 트랙을 undo 폴더로 치우고 새 파일과 새 노트(score)를 제자리에 놓는다(None이면 트랙이 없어지고, stems에 없던 이름이면 새로 생긴다).
    중간에 실패하면 모두 제자리로 돌린다."""
    folder, old = Path(folder), _undo_dirs(folder)
    d = folder / "undo" / str(int(old[-1].name) + 1 if old else 1)
    d.mkdir(parents=True)
    try:
        shutil.copy2(folder / FILE, d / FILE)
        (d / "tracks.json").write_text(json.dumps(list(parts), ensure_ascii=False), encoding="utf-8")
        if parts and not any(parts.values()):
            (d / LOST).touch()
        home = _home(stems)
        swap_files([m for i, (k, new) in enumerate(parts.items())
                    for m in (*([(stems[k], d / f"{i}.wav")] if k in stems else []), *([(new, stems.get(k, home / f"{k}.wav"))] if new else []))] + [(score, folder / FILE)])
    except BaseException:
        if not list(d.glob("*.wav")):  # 제자리로 못 돌린 소리가 있으면 여기 있는 것이 하나뿐이다
            shutil.rmtree(d, ignore_errors=True)
        raise
    room, dirs = UNDO_MB * 2 ** 20, _undo_dirs(folder)[::-1]  # 새것부터 본다. 3번은 되도록 남긴다
    # 지운 트랙의 소리는 여기에만 있다. 되살릴 수 있게 그때까지의 편집은 크기와 횟수를 넘어도 남긴다(디스크에 자리가 있으면)
    keep = max((i for i, x in enumerate(dirs[:UNDO_LOST]) if (x / LOST).is_file()), default=-1) if shutil.disk_usage(folder).free > UNDO_FREE * 2 ** 30 else -1
    for i, x in enumerate(dirs):
        room -= sum(f.stat().st_size for f in x.iterdir())
        if i <= keep:
            continue
        if i >= UNDO or (i >= 3 and room < 0) or (i and room < (UNDO_MB - UNDO_MOST) * 2 ** 20):
            shutil.rmtree(x, ignore_errors=True)
    shutil.rmtree(folder / "redo", ignore_errors=True)  # 새로 고쳤으면 '다시 하기'할 것이 없다
    try:
        session.drop_redo(folder)
    except OSError:  # 편집은 이미 끝났다
        pass


def _beside(stems, d: Path, score: str, kind: str) -> dict[str, Path | None] | None:
    """d에 치워 둔 것으로 갈 수 있으면 {바뀔 트랙: 그때의 파일(그때 없던 트랙은 None)}. 그 뒤에 트랙을 다시 나눴으면 None."""
    try:
        names = json.loads((d / "tracks.json").read_text(encoding="utf-8"))
        there = {k: p if (p := d / f"{i}.{kind}").is_file() else None for i, k in enumerate(names)}
        then = json.loads((d / score).read_text(encoding="utf-8"))
        files = {k: p for k, p in stems.items() if k not in there} | {k: p for k, p in there.items() if p}
        return there if _fits(then, files) and load_score(stems, d.parent.parent) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _last(folder, back: bool) -> Path | None:
    root = Path(folder) / ("undo" if back else "redo")
    dirs = [d for d in root.iterdir() if d.is_dir() and d.name.isdigit()] if root.is_dir() else []
    return (max if back else min)(dirs, key=lambda d: int(d.name), default=None)


def _can(stems, folder, back: bool) -> str:
    """"note"(음표 편집) 또는 "merge"(트랙이 늘거나 줄어드는 일), 없으면 빈 글자."""
    d = _last(folder, back)
    there = _beside(stems, d, FILE if back else "now.json", "wav" if back else "now") if d else None
    if there is None:
        return ""
    return "note" if all((p is not None) == (k in stems) for k, p in there.items()) else "merge"


def can_undo(stems, folder) -> str:
    return _can(stems, folder, True)


def can_redo(stems, folder) -> str:
    return _can(stems, folder, False)


def _go(stems, folder, back: bool) -> dict:
    """치워 둔 파일과 지금 파일을 맞바꾼다. 파일을 그대로 가져오므로 소리가 똑같이 돌아온다. stems의 트랙과 순서도 그때로 바뀐다."""
    folder, d = Path(folder), _last(folder, back)
    mine, theirs = ("now", "wav") if back else ("wav", "now")
    old, new = ("now.json", FILE) if back else (FILE, "now.json")
    there = _beside(stems, d, new, theirs) if d else None
    if there is None:
        raise ValueError("되돌릴 편집이 없어요." if back else "다시 할 편집이 없어요.")
    home = _home(stems)
    where = {k: stems.get(k, str(home / f"{k}.wav")) for k in there}
    swap_files([m for i, (k, p) in enumerate(there.items()) for m in (*([(stems[k], d / f"{i}.{mine}")] if k in stems else []), *([(p, where[k])] if p else []))]
               + [(folder / FILE, d / old), (d / new, folder / FILE)])
    os.utime(folder / FILE)  # 화면이 새 자료로 알아보게
    to = folder / ("redo" if back else "undo")
    to.mkdir(exist_ok=True)
    try:
        os.replace(d, to / d.name)
    except OSError:
        shutil.rmtree(d, ignore_errors=True)
    left = {k: p for k, p in stems.items() if k not in there} | {k: where[k] for k, p in there.items() if p}
    score = json.loads((folder / FILE).read_text(encoding="utf-8"))
    order = {k: i for i, k in enumerate(score.get("tracks") or [])}
    stems.clear()
    stems.update({k: left[k] for k in sorted(left, key=lambda k: order.get(k, len(order)))})
    return load_score(stems, folder)


def undo(stems: dict[str, str | os.PathLike], folder: str | os.PathLike) -> dict:
    """마지막 편집(음표·트랙 합치기·더하기·지우기)을 되돌린다."""
    return _go(stems, folder, True)


def redo(stems: dict[str, str | os.PathLike], folder: str | os.PathLike) -> dict:
    """되돌린 편집을 다시 한다."""
    return _go(stems, folder, False)


def _replace(score, stems, folder, new: dict[str, np.ndarray | None], sr: int) -> dict:
    """바뀐 트랙 소리(None이면 트랙을 없앤다)와 고친 노트를 함께 저장한다. 되돌릴 수 있다."""
    home = _home(stems)
    parts = {k: Path(str(stems.get(k, home / f"{k}.wav")) + ".part") if a is not None else None for k, a in new.items()}
    try:
        for k, a in new.items():
            if a is None:
                score["peaks"].pop(k, None)
            else:
                save_audio(a, sr, parts[k], "float")
                score["peaks"][k] = _peaks(a.mean(0), sr)
        return _save(score, stems, folder, parts)
    finally:
        for p in parts.values():
            if p:
                p.unlink(missing_ok=True)


def _all(stems) -> tuple[dict[str, np.ndarray], int]:
    got = {k: load_audio(p) for k, p in stems.items()}
    sr = next(iter(got.values()))[1]
    if len({(r, a.shape[-1]) for a, r in got.values()}) > 1:
        raise ValueError("길이나 샘플레이트가 다른 트랙이 섞여 있어서 할 수 없어요.")
    return {k: to_stereo(a) for k, (a, _) in got.items()}, sr


def merge_tracks(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, names: list[str]) -> dict:
    """한 악기가 갈라진 트랙들을 가장 큰 트랙 하나로 더한다. stems에서 나머지 이름은 빠진다. 되돌릴 수 있다."""
    score, names = load_score(stems, folder), [k for k in dict.fromkeys(names) if k in stems]
    if score is None:
        raise ValueError("트랙이 바뀌었어요. 다시 열어 주세요.")
    if len(names) < 2:
        raise ValueError("합칠 트랙을 둘 이상 골라 주세요.")
    made = [k for k in names if k in score.get("made", [])]
    if 0 < len(made) < len(names):
        raise ValueError("새 악기 트랙은 새 악기 트랙끼리만 합칠 수 있어요.")
    if not made and 0 < len([k for k in names if is_drum(k)]) < len(names):
        raise ValueError("드럼 트랙은 드럼끼리만 합칠 수 있어요.")
    audio, sr = _all({k: stems[k] for k in names})
    to = max(names, key=lambda k: float((audio[k] ** 2).sum()))
    for n in score["notes"] + score.get("maybe", []):
        if n["t"] in names:
            n["t"] = to
        if n.get("f") in names:
            n.pop("f")
    return _replace(score, stems, folder, {to: sum(audio.values()), **{k: None for k in names if k != to}}, sr)


def give_sound(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, parts: dict[str, np.ndarray], target: str) -> int:
    """트랙마다 찾은 소리(parts: {트랙: 그 안에 섞인 소리})를 빼서 target 트랙에 더한다. 그 소리로 친 음표도 함께 간다 → 옮긴 음표 수.
    모든 트랙의 합은 그대로이고, 한 번에 되돌릴 수 있다."""
    import librosa
    score = _open(stems, folder)
    if target not in stems or not set(parts) <= set(stems):
        raise ValueError("그 사이에 트랙이 바뀌었어요. 다시 말해 주세요.")
    made = set(score.get("made", []))
    if target in made or made & set(parts):
        raise ValueError("새 악기 트랙은 음표로 연주하는 트랙이라 옮길 소리가 없어요.")
    audio, sr = _all({k: stems[k] for k in (target, *parts)})
    new, came = {target: audio[target].copy()}, set()
    for k, x in parts.items():
        new[k] = audio[k] - x
        new[target] = new[target] + x
        mine = [] if is_drum(k) or is_drum(target) else [n for n in score["notes"] + score.get("maybe", []) if n["t"] == k]
        if not mine:
            continue
        a, b = (np.abs(librosa.stft(librosa.resample(y.mean(0), orig_sr=sr, target_sr=SR), n_fft=NFFT, hop_length=HOP)) ** 2 for y in (x, new[k]))
        for n in mine:
            if _loudness(a, n["p"], n["s"], n["e"], SR) > _loudness(b, n["p"], n["s"], n["e"], SR):
                n["t"] = target
                n.pop("f", None)
                came.add(id(n))
    count = sum(id(n) in came for n in score["notes"])
    kept: list[dict] = []   # 두 트랙에서 한 음으로 잡혔던 것은 하나로
    for n in sorted(score["notes"], key=lambda n: (n["t"] != target, n["p"], n["s"])):
        o = kept[-1] if kept else None
        if o and (id(n) in came or id(o) in came) and n["t"] == target == o["t"] and n["p"] == o["p"] and min(n["e"], o["e"]) - n["s"] > 0.5 * min(n["e"] - n["s"], o["e"] - o["s"]):
            o["e"] = max(o["e"], n["e"])
            o["v"] = max(o.get("v", 0), n.get("v", 0))
        else:
            kept.append(n)
    score["notes"] = sorted(kept, key=lambda n: (n["s"], n["p"]))
    _replace(score, stems, folder, new, sr)
    return count


def _fresh_name(form: str, taken) -> str:
    return next(n for i in range(1, 10000) if (n := form.format(i)) not in taken)


def _open(stems, folder) -> dict:
    score = load_score(stems, folder)
    if score is None:
        raise ValueError("노트가 있어야 할 수 있어요. 작업을 다시 열어 주세요.")
    return score


def drop_tracks(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, names: list[str]) -> dict:
    """트랙을 지운다. stems에서도 빠진다. 되돌릴 수 있다."""
    score, names = _open(stems, folder), [k for k in dict.fromkeys(names) if k in stems]
    if not names:
        raise ValueError("지울 트랙을 골라 주세요.")
    if len(names) == len(stems):
        raise ValueError("모든 트랙을 지울 수는 없어요. 하나는 남겨 주세요.")
    for key in ("notes", "maybe"):
        score[key] = [n for n in score.get(key, []) if n["t"] not in names]
        for n in score[key]:
            if n.get("f") in names:
                n.pop("f")
    return _replace(score, stems, folder, {k: None for k in names}, 0)


def copy_tracks(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, names: list[str], taken=()) -> dict[str, str]:
    """트랙을 소리·음표째 복제해 바로 뒤에 둔다 → {새 트랙: 원래 트랙}. taken은 지운 트랙처럼 다시 쓰면 안 되는 이름."""
    score, names = _open(stems, folder), [k for k in stems if k in names]
    if not names:
        raise ValueError("복제할 트랙을 골라 주세요.")
    new, made = {}, score.setdefault("made", [])
    for k in names:
        new[_fresh_name("part{}" if k in made else COPY.sub("", k) + "-copy{}", {*stems, *new, *taken})] = k
    score["notes"] += [{x: v for x, v in n.items() if x != "f"} | {"t": c} for c, k in new.items() for n in score["notes"] if n["t"] == k]
    made += [c for c, k in new.items() if k in made]
    if score.get("auto"):
        score["auto"].update({c: score["auto"][k] for c, k in new.items() if k in score["auto"]})
    if score.get("runs"):
        score["runs"].update({c: score["runs"][k] for c, k in new.items() if k in score["runs"]})
    parts = {n: _home(stems) / f"{n}.wav.part" for n in new}
    try:
        for n, k in new.items():
            shutil.copyfile(stems[k], parts[n])
            score["peaks"][n] = score["peaks"].get(k, [0])
        _save(score, stems, folder, parts, [x for k in stems for x in (k, *(c for c, o in new.items() if o == k))])
    finally:
        for p in parts.values():
            p.unlink(missing_ok=True)
    return new


def owners(score: dict, name: str, pieces: dict[str, str | os.PathLike]) -> list[int]:
    """name의 음표마다 그 음이 가장 크게 들리는 조각의 번호. 음높이가 있는 음은 그 음의 배음에서, 드럼은 치는 순간의 전체 크기로 잰다.
    음높이가 있는 음은 드럼 조각에, 드럼 타점은 음높이가 있는 조각에 주지 않는다(그런 조각뿐이면 가린다)."""
    import librosa
    mine = [n for n in score["notes"] if n["t"] == name]
    fits = [i for i, k in enumerate(pieces) if is_drum(k) == is_drum(name)] or list(range(len(pieces)))
    size = np.zeros((len(mine), len(fits)))
    for j, i in enumerate(fits):
        a, sr = load_audio(list(pieces.values())[i])
        a = a.mean(0)
        if is_drum(name):
            size[:, j] = [float(np.sum(a[int(n["s"] * sr):int((n["s"] + 0.05) * sr)] ** 2)) for n in mine]
        else:
            spec = np.abs(librosa.stft(librosa.resample(a, orig_sr=sr, target_sr=SR), n_fft=NFFT, hop_length=HOP)) ** 2
            size[:, j] = [_loudness(spec, n["p"], n["s"], n["e"], SR) for n in mine]
    return [fits[j] for j in size.argmax(1)] if mine else []


def join_track(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, base: str, parts: list[str]) -> dict:
    """나눈 조각들을 나누기 전 이름(base)의 트랙 하나로 더한다. 음표도 함께 온다. 되돌릴 수 있다."""
    score = _open(stems, folder)
    audio, sr = _all({k: stems[k] for k in parts})
    whole = sum(audio.values())
    for n in score["notes"] + score.get("maybe", []):
        if n["t"] in parts:
            n["t"] = base
        if n.get("f") in parts:
            n.pop("f")
    for key in ("auto", "runs"):
        for k in parts:
            old = (score.get(key) or {}).pop(k, None)
            if old is not None:
                score[key].setdefault(base, old)
    for k in parts:
        score["peaks"].pop(k, None)
    score["peaks"][base] = _peaks(whole.mean(0), sr)
    tmp = _home(stems) / f"{base}.wav.part"
    try:
        save_audio(whole, sr, tmp, "float")
        return _save(score, stems, folder, {k: None for k in parts} | {base: tmp}, [base if k == parts[0] else k for k in stems if k == parts[0] or k not in parts])
    finally:
        tmp.unlink(missing_ok=True)


def split_track(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, name: str, pieces: dict[str, str | os.PathLike], owner: list[int], more=()) -> dict:
    """트랙 하나를 소리와 음표째 여러 트랙으로 나눠 그 자리에 둔다. owner: 그 트랙의 음표마다 몇 번째 조각인지. 음표는 고친 것까지 그대로 옮겨 가고, 되돌릴 수 있다.
    pieces의 파일은 제자리로 옮겨진다. more: 조각에서 새로 찾은 음표."""
    score, new = _open(stems, folder), list(pieces)
    mine = [n for n in score["notes"] if n["t"] == name]
    if len(mine) != len(owner):
        raise ValueError("그사이 노트가 바뀌었어요. 다시 해 주세요.")
    for n in score.get("maybe", []):  # 흐린 음은 가장 가까운 음을 따라간다
        if n["t"] == name:
            near = min(range(len(mine)), key=lambda i: abs(mine[i]["s"] - n["s"]) + abs(mine[i]["p"] - n["p"]) / 12)
            n["t"] = new[owner[near]]
    for n, j in zip(mine, owner):
        n["t"] = new[j]
    score["notes"] += list(more)
    for key in ("auto", "runs"):
        if name in (score.get(key) or {}):
            old = score[key].pop(name)
            score[key].update({k: old for k in new})
    score["peaks"].pop(name, None)
    for k, p in pieces.items():
        a, sr = load_audio(p)
        score["peaks"][k] = _peaks(a.mean(0), sr)
    return _save(score, stems, folder, {name: None} | {k: Path(p) for k, p in pieces.items()}, [x for k in stems for x in (new if k == name else [k])])


def add_audio(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, audio: np.ndarray, sr: int, taken=()) -> str:
    """곡과 같은 길이의 소리를 새 트랙(루프)으로 맨 끝에 둔다 → 트랙 이름. 음표는 만들지 않는다."""
    score, name = _open(stems, folder), _fresh_name("loop{}", {*stems, *taken})
    _replace(score, stems, folder, {name: audio}, sr)
    return name


def make_tracks(stems: dict[str, str | os.PathLike], folder: str | os.PathLike, parts: list[list[tuple]], taken=()) -> list[str]:
    """새 악기 트랙을 만든다. parts는 트랙마다의 음표 [(시작, 끝, 음높이, 세기)] → 새 트랙 이름들.

    소리 파일은 무음이고, 들을 때와 내보낼 때 고른 악기가 음표를 연주한다."""
    score = _open(stems, folder)
    a, sr = load_audio(next(iter(stems.values())))
    names = []
    for _ in parts:
        names.append(_fresh_name("part{}", {*stems, *names, *taken}))
    for k, notes in zip(names, parts):
        score["notes"] += [{"t": k, "s": round(s, 3), "e": round(e, 3), "p": int(p), "v": round(float(v), 4)} for s, e, p, v in sorted(notes)]
    score.setdefault("made", []).extend(names)
    _replace(score, stems, folder, {k: np.zeros((2, a.shape[1]), np.float32) for k in names}, sr)
    return names


def keep_made(stems: dict[str, str], folder: str | os.PathLike, room: int) -> list[str]:
    """원래 트랙들을 다시 만든 뒤(그때 폴더가 비워진다) 새 악기 트랙을 되살린다. 음표는 build_score가 이어받는다."""
    try:
        made = json.loads((Path(folder) / FILE).read_text(encoding="utf-8")).get("made", [])[:max(room, 0)]
    except (OSError, ValueError, AttributeError):
        return []
    a, sr = load_audio(next(iter(stems.values()))) if made else (None, 0)
    for k in made:
        stems[k] = str(save_audio(np.zeros((2, a.shape[1]), np.float32), sr, _home(stems) / f"{k}.wav", "float"))
    return made


def clean_stems(stems: dict[str, str | os.PathLike], folder: str | os.PathLike) -> list[str]:
    """이미 분리해 둔 작업에서 쉬는 트랙에 새어 든 소리를 주인 트랙으로 옮긴다. 바뀐 트랙 이름을 돌려준다."""
    from .clean import clean_tracks
    score = load_score(stems, folder)
    if score is None:
        raise ValueError("트랙이 바뀌었어요. 다시 열어 주세요.")
    audio, sr = _all({k: p for k, p in stems.items() if k not in score.get("made", [])})
    new = clean_tracks(audio, sr)
    new = {k: a for k, a in new.items() if np.abs(a - audio[k]).max() > 1e-5}
    if not new:
        raise ValueError("옮길 만큼 새어 든 소리가 없어요.")
    _replace(score, stems, folder, new, sr)
    return list(new)


def note_text(n: dict) -> str:
    return f"{midi_name(n['p'])} {int(n['s']) // 60}:{n['s'] % 60:04.1f}"
