"""트랙 듣기: 누른 트랙만 받아 바로 재생하는 가벼운 플레이어.

Gradio의 오디오 상자는 화면을 열 때 모든 트랙의 원본 WAV를 끝까지 받은 뒤에야 재생된다(2분 33초 12트랙 = 647MB).
폰에서는 사실상 재생되지 않으므로, 듣기용 MP3를 따로 만들고 재생을 누를 때만 이어서 받는다.
편집·내보내기·받기에는 원본 WAV를 그대로 쓴다."""
from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf

from .audio_io import for_mp3, load_audio, tidy

BARS = 200
AUDIBLE = 10 ** (-45 / 20)  # 1초 평균 음량이 이보다 크면 들리는 소리로 본다
SKIP_FROM = 3               # 앞의 무음이 이보다 길면 소리가 나는 곳부터 재생
MP3_LEVEL = 0.4             # 192kbps


def file_url(path: Path) -> str:
    return f"/gradio_api/file={quote(str(path.resolve()).replace(os.sep, '/'), safe='/')}?v={path.stat().st_mtime_ns}"


def write_mp3(audio: np.ndarray, sr: int, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    audio, sr = for_mp3(audio, sr)
    sf.write(str(tmp), np.clip(audio, -1, 1).T, sr, format="MP3", subtype="MPEG_LAYER_III",
             bitrate_mode="CONSTANT", compression_level=MP3_LEVEL)
    os.replace(tmp, path)
    return path


def first_sound(audio: np.ndarray, sr: int) -> int | None:
    """처음으로 들리는 소리가 나는 초. 끝까지 조용하면 None."""
    for s in range(0, max(audio.shape[1], 1), sr):
        part = audio[:, s:s + sr]
        if part.size and np.sqrt(np.mean(part ** 2)) > AUDIBLE:
            return s // sr
    return None


def _wave_svg(audio: np.ndarray) -> str:
    peaks = np.array([np.abs(p).max() if p.size else 0 for p in np.array_split(audio, BARS, axis=1)])
    h = np.maximum(peaks / max(peaks.max(), AUDIBLE) * 38, 0.5)
    d = "".join(f"M{i + .5} {20 - v / 2:.1f}v{v:.1f}" for i, v in enumerate(h))
    return f'<svg class="tt-wave" viewBox="0 0 {BARS} 40" preserveAspectRatio="none" aria-hidden="true"><path d="{d}"/></svg>'


def _listen(folder: Path, wav: Path) -> Path:
    """듣기용 파일 이름에 원본의 시각을 넣는다. 듣는 중인 파일은 윈도우가 잠가서 덮어쓸 수 없다."""
    return folder / f"{wav.stem}.{wav.stat().st_mtime_ns}.mp3"


def player_html(label: str, wav: str | os.PathLike, listen_dir: Path) -> str:
    wav = Path(wav)
    mp3 = _listen(listen_dir, wav)
    audio, sr = load_audio(wav)
    if not mp3.is_file():
        write_mp3(audio, sr, mp3)
    tidy(listen_dir, re.escape(wav.stem) + r"(\.\d+)?\.mp3", mp3)
    start = first_sound(audio, sr)
    note, at = "", 0
    if start is None:
        note = "거의 소리가 없는 트랙이에요."
    elif start > SKIP_FROM:
        note, at = f"{start // 60}:{start % 60:02d}부터 소리가 나서 거기서 재생을 시작해요.", start
    sec = audio.shape[1] / sr
    name = html.escape(label)
    return (f'<div class="tt-player" data-sec="{sec:.2f}" data-from="{at}"><div class="tt-head">'
            f'<button type="button" class="tt-play" aria-label="{name} 재생" aria-pressed="false">▶</button><b>{name}</b>'
            f'<span class="tt-time">0:00 / {int(sec) // 60}:{int(sec) % 60:02d}</span>'
            f'<a href="{file_url(wav)}" download="{html.escape(wav.name)}" title="{name} 원본 WAV 받기">받기</a></div>'
            f'<div class="tt-seek" role="slider" tabindex="0" aria-label="{name} 재생 위치" aria-valuemin="0" aria-valuemax="{int(sec)}" '
            f'aria-valuenow="0">{_wave_svg(audio)}<i class="tt-pos"></i></div>'
            f'<audio preload="none" src="{file_url(mp3)}"></audio>'
            + (f"<small>{note}</small>" if note else "") + "</div>")


def score_rev(work_dir: str | os.PathLike) -> str:
    """노트 자료의 판 번호. 화면이 보고 있던 음표 번호가 아직 맞는지 가린다."""
    return str((Path(work_dir) / "score.json").stat().st_mtime_ns)


def score_html(view: dict, labels: dict[str, str], stems: dict[str, str | os.PathLike], work_dir: str | os.PathLike,
               to: list[str] = (), undo: str = "", titles: dict[str, str] | None = None,
               voices: dict[str, str] | None = None, kinds: list | None = None, redo: str = "", drums: list[str] = (),
               saved: dict[str, list] | None = None, more: dict | None = None) -> str:
    """악보·파형 자리. 그리고 재생하는 일은 assets/score.js가 한다."""
    from .score import FILE, ready_mix
    d = Path(work_dir)
    conf = {"data": file_url(d / view["file"]), "mix": file_url(ready_mix(stems, d)), "labels": labels, "titles": titles or labels, "voices": voices or {}, "kinds": kinds or [], "dir": d.name, "tracks": list(stems),
            "to": list(to), "undo": undo, "redo": redo, "drums": list(drums), "set": saved or {}, "rev": score_rev(d) if view["file"] == FILE else "",
            "made": [], "colors": {}, "names": {}, "most": 16, **(more or {})}
    return f'<div class="tt-score" data-conf="{html.escape(json.dumps(conf, ensure_ascii=False))}"></div>'
