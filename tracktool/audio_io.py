"""오디오 읽기/쓰기 공통 함수. 배열 모양은 항상 (채널, 샘플) float32."""
from __future__ import annotations

import os
import re
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

EXPORT_FORMATS = {
    "wav": ("WAV", "PCM_24"),
    "wav16": ("WAV", "PCM_16"),
    "flac": ("FLAC", "PCM_24"),
    "mp3": ("MP3", "MPEG_LAYER_III"),
}


def load_audio(path: str | os.PathLike, sr: int | None = None) -> tuple[np.ndarray, int]:
    """파일을 (채널, 샘플) 배열로 읽는다. sr을 주면 그 샘플레이트로 변환한다."""
    path = str(path)
    try:
        data, file_sr = sf.read(path, dtype="float32", always_2d=True)
        audio = data.T
    except Exception:
        # soundfile이 못 읽는 형식(m4a, webm 등)은 ffmpeg로 WAV로 바꿔서 읽는다
        import tempfile
        from .fetch import to_wav
        with tempfile.TemporaryDirectory() as td:
            wav = to_wav(path, Path(td) / "conv.wav")
            data, file_sr = sf.read(str(wav), dtype="float32", always_2d=True)
        audio = data.T
    np.nan_to_num(audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0)  # 깨진 값 하나가 뒤의 계산을 모두 망가뜨린다
    if sr is not None and sr != file_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr, axis=-1).astype(np.float32)
        file_sr = sr
    return np.ascontiguousarray(audio), int(file_sr)


def to_stereo(audio: np.ndarray) -> np.ndarray:
    if audio.shape[0] == 1:
        return np.repeat(audio, 2, axis=0)
    if audio.shape[0] > 2:
        # 채널 순서: 앞왼쪽·앞오른쪽·가운데·저음·뒤(옆)… 보컬은 보통 가운데에 있어 앞 두 개만 쓰면 사라진다
        n, half = audio.shape[0], np.float32(0.7071)
        out = audio[:2].copy()
        if n != 4:  # 4채널은 앞 둘·뒤 둘이라 가운데가 없다
            out += half * audio[2]
        rear = audio[2:] if n == 4 else audio[4:] if n >= 6 else audio[3:]
        for i in range(0, len(rear) - 1, 2):
            out += half * rear[i:i + 2]
        return out / max(1.0, float(np.abs(out).max(initial=0)))
    return audio


MP3_RATES = {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000}


def for_mp3(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """MP3는 48kHz까지만 담는다. 88.2·96·192kHz 같은 소리는 48kHz로 바꾼다."""
    if sr in MP3_RATES:
        return audio, sr
    import librosa
    return librosa.resample(np.asarray(audio, np.float32), orig_sr=sr, target_sr=48000, axis=-1), 48000


def save_audio(audio: np.ndarray, sr: int, path: str | os.PathLike, fmt: str = "wav") -> Path:
    """(채널, 샘플) 배열을 저장한다. fmt: wav | wav16 | flac | mp3 | float(내부용 32비트 WAV)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    if fmt == "float":
        sf.write(str(path), audio.T, sr, format="WAV", subtype="FLOAT")
        return path
    audio = np.clip(audio, -1.0, 1.0)
    container, subtype = EXPORT_FORMATS[fmt]
    if fmt == "mp3":
        audio, sr = for_mp3(audio, sr)
        audio = np.clip(audio, -1.0, 1.0)
    sf.write(str(path), audio.T, sr, format=container, subtype=subtype)
    return path


def _move(a, b) -> None:
    for i in range(20):
        try:
            return os.replace(a, b)
        except PermissionError:  # 백신이나 다른 화면이 잠깐 읽는 중이면 기다린다(1초)
            if i == 19:
                raise
            time.sleep(0.05)


def swap_files(moves: list[tuple]) -> None:
    """(지금 자리, 새 자리) 순서로 옮긴다. 하나라도 실패하면 모두 제자리로 돌린다.

    윈도우는 누가 받고 있는 파일을 옮기거나 지우지 못하게 하므로, 여러 파일을 바꾸다 중간에 멈출 수 있다."""
    done = []
    try:
        for a, b in moves:
            _move(a, b)
            done.append((a, b))
    except BaseException:
        for a, b in reversed(done):
            try:
                _move(b, a)
            except OSError:  # 하나를 못 돌려도 나머지는 돌린다
                traceback.print_exc()
        raise


def discard(paths) -> None:
    """지운다. 하나라도 쓰는 중이면 아무것도 지우지 않고 PermissionError."""
    paths = [Path(p) for p in paths if Path(p).exists()]
    aside = [p.with_name(p.name + ".old") for p in paths]
    swap_files(list(zip(paths, aside)))
    for p in aside:
        p.unlink(missing_ok=True)


def tidy(folder, pattern: str, keep: Path, spare: int = 0) -> None:
    """folder에서 이름이 pattern에 맞는 예전 파일을 지운다. keep과 최근 spare개는 두고, 듣는 중이라 잠긴 것은 다음에 지운다."""
    old = [f for f in Path(folder).iterdir() if f != keep and re.fullmatch(pattern, f.name)]
    for f in sorted(old, key=lambda f: f.stat().st_mtime_ns, reverse=True)[spare:]:
        try:
            f.unlink()
        except OSError:
            pass
