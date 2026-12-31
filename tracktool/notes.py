"""음표 분석: Spotify Basic Pitch(Apache-2.0, 모델이 패키지에 들어 있어 따로 받을 것 없음)로
트랙에서 음표를 뽑아 MIDI 파일, 음표 목록(CSV), 피아노롤 그림을 만든다. (선택 설치: install_extra.bat)"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .separate import kind as instrument

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class NotesUnavailable(Exception):
    pass


def _model():
    try:
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch.inference import Model
    except ImportError as e:
        raise NotesUnavailable("음표 분석 기능이 설치되지 않았습니다. install_extra.bat을 실행해 주세요.") from e
    for suf in (FilenameSuffix.onnx, FilenameSuffix.tflite, FilenameSuffix.tf):
        p = build_icassp_2022_model_path(suf)
        try:
            return Model(p)
        except Exception:
            continue
    raise NotesUnavailable("Basic Pitch 모델을 불러오지 못했습니다. install_extra.bat을 다시 실행해 주세요.")


def midi_name(n: int) -> str:
    return f"{NOTE_NAMES[n % 12]}{n // 12 - 1}"


def transcribe(path: str | os.PathLike, out_dir: str | os.PathLike, name: str | None = None,
               onset: float = 0.5, frame: float = 0.3, min_ms: float = 80, bpm: float | None = None) -> dict:
    model = _model()  # 설치 안 됐으면 여기서 NotesUnavailable로 안내한다
    from basic_pitch.inference import predict

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or Path(path).stem
    _, midi, events = predict(str(path), model, onset_threshold=onset, frame_threshold=frame,
                              minimum_note_length=min_ms, midi_tempo=bpm or 120)
    notes = sorted(((float(s), float(e), int(p), float(v)) for s, e, p, v, *_ in events), key=lambda x: (x[0], x[2]))
    mid = out_dir / f"{name}.mid"
    midi.write(str(mid))
    csv_p = out_dir / f"{name}_notes.csv"
    with open(csv_p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["시작(초)", "끝(초)", "음", "MIDI번호", "세기"])
        for s, e, p, v in notes:
            w.writerow([f"{s:.3f}", f"{e:.3f}", midi_name(p), p, f"{v:.2f}"])
    png = plot_pianoroll(notes, out_dir / f"{name}_pianoroll.png", title=name)
    return {"notes": notes, "midi": mid, "csv": csv_p, "png": png, "summary": summarize(notes, name)}


# 악기를 고르지 않은 트랙을 MIDI에 적을 때의 General MIDI 번호. 받는 쪽에서 모두 피아노로 울리지 않게 한다
PROGRAMS = {"vocals": 53, "lead-vocal": 53, "back-vocal": 52, "bass": 33, "guitar": 25, "acoustic-guitar": 25, "electric-guitar": 27, "synth": 81,
            "strings": 48, "bowed_strings": 48, "wind": 73, "brass": 61, "organ": 16}


def write_notes(tracks: dict[str, list], out_dir: str | os.PathLike, bpm: float | None = None, names: dict[str, str] | None = None,
                voices: dict[str, str] | None = None, meter: int = 4) -> list[Path]:
    """트랙별 음표 {이름: [(시작, 끝, 음, 세기)]} → [트랙이 나뉜 MIDI 파일 하나, 음표 목록 CSV]. names는 보여 줄 이름, voices는 고른 악기."""
    import pretty_midi
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mid = pretty_midi.PrettyMIDI(initial_tempo=bpm or 120, resolution=1920)  # 한 칸이 1ms보다 훨씬 짧게
    mid.time_signature_changes.append(pretty_midi.TimeSignature(meter, 4, 0.0))
    rows = []
    for name, notes in tracks.items():
        kind = (voices or {}).get(name, "")
        num = int(kind[3 if kind[0] == "k" else 2:]) if re.fullmatch(r"(gm|kit)\d+", kind) else PROGRAMS.get(re.sub(r"-.*", "", instrument(name)), PROGRAMS.get(instrument(name), 0))
        label = (names or {}).get(name, name)
        ins = pretty_midi.Instrument(program=num, name=label.encode("utf-8").decode("latin-1"),  # MIDI 라이브러리가 한글을 바로 못 쓴다
                                     is_drum=kind.startswith(("kit", "hits:")) or not kind and instrument(re.sub(r"-copy\d+$", "", name)) in ("drums", "kick", "snare", "hh", "toms", "percussion"))
        for s, e, p, v in sorted(notes):
            ins.notes.append(pretty_midi.Note(int(np.clip(round(v * 127), 1, 127)), int(p), float(s), float(max(e, s + 0.01))))
            rows.append([label, f"{s:.3f}", f"{e:.3f}", midi_name(p), p, f"{v:.2f}"])
        mid.instruments.append(ins)
    a, b = out_dir / "음표.mid", out_dir / "음표.csv"
    mid.write(str(a))
    with open(b, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["트랙", "시작(초)", "끝(초)", "음", "MIDI번호", "세기"], *rows])
    return [a, b]


def read_midi(path: str | os.PathLike) -> list[dict]:
    """MIDI 파일의 트랙들 [{"name", "program", "drums", "notes": [(시작, 끝, 음, 세기)]}]. 음이 없는 트랙은 뺀다."""
    import pretty_midi
    try:
        mid = pretty_midi.PrettyMIDI(str(path))
    except Exception as e:  # 깨진 파일마다 나는 오류가 다르다
        raise ValueError("MIDI 파일을 읽지 못했어요. .mid 파일이 맞는지 확인해 주세요.") from e
    out = []
    for ins in mid.instruments:
        name = ins.name.strip("\x00 ")
        for code in ("utf-8", "cp949"):
            try:
                name = name.encode("latin-1").decode(code)
                break
            except UnicodeError:
                continue
        notes = sorted((float(n.start), float(max(n.end, n.start + 0.01)), int(n.pitch), round(n.velocity / 127, 4)) for n in ins.notes)
        if notes:
            out.append({"name": name, "program": int(ins.program), "drums": bool(ins.is_drum), "notes": notes})
    return out


def summarize(notes, name="") -> str:
    if not notes:
        return f"### 음표 분석 · {name}\n음표가 검출되지 않았습니다 (드럼처럼 음높이가 없는 트랙일 수 있어요)."
    pitches = [p for _, _, p, _ in notes]
    pcs = Counter(NOTE_NAMES[p % 12] for p in pitches).most_common(5)
    dur = notes[-1][1] - notes[0][0]
    return "\n".join([
        f"### 음표 분석 · {name}", "| 항목 | 값 |", "|---|---|",
        f"| 음표 수 | {len(notes)}개 |",
        f"| 음역 | {midi_name(min(pitches))} ~ {midi_name(max(pitches))} |",
        f"| 많이 나온 음 | {', '.join(f'{n}({c})' for n, c in pcs)} |",
        f"| 초당 음표 | {len(notes) / max(dur, 1e-3):.1f}개 |",
        "", "MIDI 파일은 DAW(FL Studio, Cubase, Ableton 등)에 끌어다 놓으면 바로 쓸 수 있어요.",
    ])


def plot_pianoroll(notes, out_png, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4), dpi=100)
    if notes:
        for s, e, p, v in notes:
            ax.add_patch(plt.Rectangle((s, p - 0.4), e - s, 0.8, color=plt.cm.viridis(min(v, 1.0)), linewidth=0))
        lo = min(n[2] for n in notes) - 2
        hi = max(n[2] for n in notes) + 2
        ax.set_xlim(0, max(n[1] for n in notes))
        ax.set_ylim(lo, hi)
        ticks = [p for p in range(lo, hi + 1) if p % 12 == 0] or [lo]
        ax.set_yticks(ticks)
        ax.set_yticklabels([midi_name(t) for t in ticks])
    ax.set_xlabel("time (s)")
    ax.set_title(f"Piano roll - {title}")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_png = Path(out_png)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
