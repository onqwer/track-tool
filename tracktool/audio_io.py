"""오디오 읽기/쓰기 공통 함수. 배열 모양은 항상 (채널, 샘플) float32."""
from __future__ import annotations

import os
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
    if sr is not None and sr != file_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr, axis=-1).astype(np.float32)
        file_sr = sr
    return np.ascontiguousarray(audio), int(file_sr)


def to_stereo(audio: np.ndarray) -> np.ndarray:
    if audio.shape[0] == 1:
        return np.repeat(audio, 2, axis=0)
    if audio.shape[0] > 2:
        return audio[:2]
    return audio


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
        try:
            sf.write(str(path), audio.T, sr, format=container, subtype=subtype)
            return path
        except Exception:
            return _save_mp3_lameenc(audio, sr, path)
    sf.write(str(path), audio.T, sr, format=container, subtype=subtype)
    return path


def _save_mp3_lameenc(audio: np.ndarray, sr: int, path: Path) -> Path:
    import lameenc  # Demucs 설치 시 함께 설치됨
    stereo = to_stereo(audio)
    pcm = (stereo.T * 32767).astype("<i2").tobytes()
    enc = lameenc.Encoder()
    enc.set_bit_rate(320)
    enc.set_in_sample_rate(sr)
    enc.set_channels(2)
    enc.set_quality(2)
    path.write_bytes(enc.encode(pcm) + enc.flush())
    return path
