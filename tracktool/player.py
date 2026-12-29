"""트랙 듣기: 누른 트랙만 받아 바로 재생하는 가벼운 플레이어.

Gradio의 오디오 상자는 화면을 열 때 모든 트랙의 원본 WAV를 끝까지 받은 뒤에야 재생된다(2분 33초 12트랙 = 647MB).
폰에서는 사실상 재생되지 않으므로, 듣기용 MP3를 따로 만들고 재생을 누를 때만 이어서 받는다.
편집·내보내기·받기에는 원본 WAV를 그대로 쓴다."""
from __future__ import annotations

import html
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf

from .audio_io import load_audio

BARS = 200
AUDIBLE = 10 ** (-45 / 20)  # 1초 평균 음량이 이보다 크면 들리는 소리로 본다
SKIP_FROM = 3               # 앞의 무음이 이보다 길면 소리가 나는 곳부터 재생
MP3_LEVEL = 0.4             # 192kbps


def file_url(path: Path) -> str:
    return f"/gradio_api/file={quote(str(path.resolve()).replace(os.sep, '/'), safe='/')}?v={path.stat().st_mtime_ns}"


def write_mp3(audio: np.ndarray, sr: int, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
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


def player_html(label: str, wav: str | os.PathLike, listen_dir: Path) -> str:
    wav = Path(wav)
    mp3 = listen_dir / f"{wav.stem}.mp3"
    audio, sr = load_audio(wav)
    if not mp3.is_file() or mp3.stat().st_mtime_ns < wav.stat().st_mtime_ns:
        write_mp3(audio, sr, mp3)
    start = first_sound(audio, sr)
    note, at = "", ""
    if start is None:
        note = "거의 소리가 없는 트랙이에요."
    elif start > SKIP_FROM:
        note, at = f"{start // 60}:{start % 60:02d}부터 소리가 나서 거기서 재생을 시작해요.", f"#t={start}"
    name = html.escape(label)
    return (f'<div class="tt-player"><div class="tt-head"><b>{name}</b>'
            f'<a href="{file_url(wav)}" download="{html.escape(wav.name)}">원본 받기</a></div>{_wave_svg(audio)}'
            f'<audio controls preload="none" aria-label="{name} 재생" src="{file_url(mp3)}{at}"></audio>'
            + (f"<small>{note}</small>" if note else "") + "</div>")


def mp3_path(work_dir: str | os.PathLike, index: int, wav: str | os.PathLike) -> Path:
    # 불러온 트랙은 폴더가 달라도 파일 이름이 같을 수 있어 트랙마다 폴더를 나눈다
    return Path(work_dir) / "stems" / "listen" / f"{index:02d}" / f"{Path(wav).stem}.mp3"


def score_html(score: dict, labels: dict[str, str], stems: dict[str, str | os.PathLike], work_dir: str | os.PathLike) -> str:
    """노트 보기 자리. 그리는 일은 assets/score.js가 한다."""
    d = Path(work_dir)
    audio = {"": file_url(d / "score_mix.mp3")} | {k: file_url(mp3_path(d, i, p)) for i, (k, p) in enumerate(stems.items())}
    conf = {"data": file_url(d / "score.json"), "audio": audio, "labels": labels, "dir": d.name}
    return f'<div class="tt-score" data-conf="{html.escape(json.dumps(conf, ensure_ascii=False))}"></div>'


def players(labels: dict[str, str], stems: dict[str, str | os.PathLike], work_dir: str | os.PathLike) -> list[str]:
    """트랙 순서대로 플레이어 HTML. 듣기용 파일은 작업 폴더의 stems/listen에 둔다."""
    jobs = [(labels[n], p, mp3_path(work_dir, i, p).parent) for i, (n, p) in enumerate(stems.items())]
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(lambda j: player_html(*j), jobs))
