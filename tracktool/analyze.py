"""트랙 분석: 길이, 음량(피크·RMS), BPM, 키(조성), 구간별 음량, 파형·스펙트로그램 그림."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from .audio_io import load_audio

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Schmuckler 조성 프로파일
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-9)))


@dataclass
class Analysis:
    name: str
    duration_sec: float
    samplerate: int
    channels: int
    peak_dbfs: float
    rms_dbfs: float
    bpm: float | None
    key: str | None
    key_confidence: float | None
    silent_ratio: float
    sections: list[dict] = field(default_factory=list)  # [{start, end, rms_dbfs}]
    beat_times: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        m, s = divmod(self.duration_sec, 60)
        lines = [
            f"### {self.name}",
            "| 항목 | 값 |", "|---|---|",
            f"| 길이 | {int(m)}분 {s:04.1f}초 |",
            f"| 샘플레이트 / 채널 | {self.samplerate} Hz / {self.channels}ch |",
            f"| 피크 | {self.peak_dbfs:.1f} dBFS |",
            f"| 평균 음량(RMS) | {self.rms_dbfs:.1f} dBFS |",
            f"| BPM | {self.bpm:.1f} |" if self.bpm else "| BPM | 판별 불가 |",
            (f"| 키(조성) | {self.key} (신뢰도 {self.key_confidence:.2f}) |" if self.key else "| 키(조성) | 판별 불가 |"),
            f"| 무음 비율 | {self.silent_ratio * 100:.0f}% |",
        ]
        if self.sections:
            loud = max(self.sections, key=lambda x: x["rms_dbfs"])
            lines.append(f"| 가장 큰 구간 | {loud['start']:.0f}~{loud['end']:.0f}초 ({loud['rms_dbfs']:.1f} dBFS) |")
        return "\n".join(lines)


def estimate_key(mono: np.ndarray, sr: int) -> tuple[str | None, float | None]:
    import librosa
    if np.max(np.abs(mono)) < 1e-4:
        return None, None
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr).mean(axis=1)
    if chroma.sum() <= 0:
        return None, None
    best, best_r, scores = None, -2.0, []
    for i in range(12):
        for prof, label in ((MAJOR, "장조"), (MINOR, "단조")):
            r = float(np.corrcoef(np.roll(prof, i), chroma)[0, 1])
            scores.append(r)
            if r > best_r:
                best_r, best = r, f"{NOTES[i]} {label}"
    return best, best_r


def analyze(path: str | os.PathLike, name: str | None = None, section_sec: float = 10.0,
            with_key: bool = True) -> Analysis:
    import librosa

    audio, sr = load_audio(path)
    mono = audio.mean(axis=0)
    duration = len(mono) / sr
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0

    # 분석은 22.05kHz 모노로
    y = librosa.resample(mono, orig_sr=sr, target_sr=22050) if sr != 22050 else mono
    asr = 22050

    frame_rms = librosa.feature.rms(y=y)[0]
    silent_ratio = float(np.mean(frame_rms < 10 ** (-50 / 20))) if frame_rms.size else 1.0

    bpm, beats = None, []
    if rms > 1e-4 and duration > 3:
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=asr)
        tempo = float(np.atleast_1d(tempo)[0])
        if tempo > 0:
            bpm = tempo
            beats = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=asr)]

    key, conf = estimate_key(y, asr) if with_key else (None, None)

    sections = []
    step = int(section_sec * sr)
    for start in range(0, len(mono), max(step, 1)):
        seg = mono[start:start + step]
        if seg.size == 0:
            continue
        sections.append({"start": round(start / sr, 2), "end": round((start + seg.size) / sr, 2),
                         "rms_dbfs": round(_db(float(np.sqrt(np.mean(seg ** 2)))), 1)})

    return Analysis(name=name or Path(path).stem, duration_sec=round(duration, 3), samplerate=sr,
                    channels=audio.shape[0], peak_dbfs=round(_db(peak), 2), rms_dbfs=round(_db(rms), 2),
                    bpm=round(bpm, 1) if bpm else None, key=key,
                    key_confidence=round(conf, 3) if conf is not None else None,
                    silent_ratio=round(silent_ratio, 3), sections=sections, beat_times=beats)


def plot_waveform(path: str | os.PathLike, out_png: str | os.PathLike, beats: list[float] | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    audio, sr = load_audio(path)
    n = audio.shape[1]
    step = max(1, n // 4000)  # 그림용으로 줄이기
    t = np.arange(0, n, step) / sr
    fig, ax = plt.subplots(figsize=(12, 3), dpi=100)
    colors = ["#3b82f6", "#ef4444"]
    for c in range(min(audio.shape[0], 2)):
        seg = audio[c, : (n // step) * step].reshape(-1, step)
        ax.fill_between(t[: seg.shape[0]], seg.min(axis=1), seg.max(axis=1), color=colors[c], alpha=0.5,
                        linewidth=0, label=["L", "R"][c] if audio.shape[0] > 1 else "mono")
    for b in (beats or [])[::4]:
        ax.axvline(b, color="#999", linewidth=0.4, alpha=0.6)
    ax.set_xlim(0, n / sr)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Waveform - {Path(path).stem}")
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def plot_spectrogram(path: str | os.PathLike, out_png: str | os.PathLike) -> Path:
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    audio, sr = load_audio(path)
    y = audio.mean(axis=0)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=512)), ref=np.max)
    fig, ax = plt.subplots(figsize=(12, 4), dpi=100)
    img = librosa.display.specshow(S, sr=sr, hop_length=512, x_axis="time", y_axis="log", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(f"Spectrogram - {Path(path).stem}")
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
