"""트랙 구성: 모델이 찾은 소리 중 어떤 트랙을 따로 둘지 고르고, 나머지는 '나머지(other)' 하나로 모은다.

모델의 트랙은 서로 겹친다(드럼 안에 킥, 우쿨렐레와 만돌린에 같은 소리). 그래서 음량이 아니라
'원곡에서 뺐을 때 남은 소리가 얼마나 줄어드는가'로 하나씩 고른다. 이미 고른 트랙과 겹치면 줄지 않으므로 빠진다.
'나머지' = 원곡 - 고른 트랙들의 합 이라서, 저장한 트랙을 모두 더하면 언제나 원곡이 된다."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio_io import load_audio, save_audio

MERGE_TARGET = "other"
MIX_FILE = "_mix.wav"
STATS_FILE = "_plan.json"
RAW_GAIN = 0.5        # 고를 수 있는 전체 트랙(raw)은 FLAC이라 1을 넘으면 잘리므로 절반 크기로 저장
FRAME_SEC = 0.1
MAX_AUTO = 15         # '나머지'까지 16트랙 (화면의 줄 수)
MIN_GAIN = 0.01       # 남은 소리를 원곡의 1% 이상 줄여야 따로 둠
MIN_ACTIVE = 0.05     # 곡의 5% 이상에서 들려야 따로 둠
MIN_LISTED = 0.002    # 원곡의 0.2% 이상이면 직접 고를 수 있게 남김
PARENT_BIAS = 0.9     # 묶음(보컬)이 세부(코러스)와 거의 같은 효과면 묶음을 고름

# 묶음 → 안에 든 세부 트랙
CHILDREN = {
    "vocals": ["lead-vocal", "back-vocal"],
    "drums": ["kick", "snare", "hh", "toms"],
    "percussion": ["congas", "tambourine", "triangle", "timpani", "bells", "glockenspiel", "marimba", "wind-chimes"],
    "guitar": ["acoustic-guitar", "electric-guitar"],
    "keys": ["piano", "digital-piano", "organ", "harpsichord", "accordion", "synth"],
    "bowed_strings": ["violin", "viola", "cello", "double-bass"],
    "wind": ["brass", "woodwind", "trumpet", "trombone", "french-horn", "tuba", "saxophone", "flute", "clarinet", "oboe",
             "bassoon", "harmonica"],
}
PARENT = {c: p for p, cs in CHILDREN.items() for c in cs}


@dataclass
class StemStat:
    name: str
    share: float        # 원곡 에너지 대비 이 트랙의 크기 (겹치는 트랙이 있어 합이 1이 아닐 수 있음)
    active: float       # 곡에서 이 트랙 소리가 뚜렷하게 나는 시간 비율 (0~1)
    rms_dbfs: float
    keep: bool
    reason: str


def choose_stems(names: list[str], gram: np.ndarray, dot: np.ndarray, energy: float, frames: np.ndarray,
                 mix_frames: np.ndarray, samples: int) -> list[StemStat]:
    """gram: 트랙끼리의 내적, dot: 트랙과 원곡의 내적, energy: 원곡 에너지, frames: 트랙별 구간 음량."""
    from .separate import STEM_KO
    energy = max(energy, 1e-12)
    own = np.diag(gram)
    # 뚜렷한 소리 = 그 순간 전체 소리보다 20dB 이내로 크고, 절대 음량도 -50dBFS 이상
    active = ((frames > mix_frames * 0.1) & (frames > 10 ** (-50 / 20))).mean(1)
    kept: list[int] = []
    while len(kept) < MAX_AUTO:
        gain = 2 * (dot - gram[:, kept].sum(1)) - own  # 이 트랙까지 뺐을 때 줄어드는 에너지
        gain[active < MIN_ACTIVE] = -np.inf
        gain[kept] = -np.inf
        i = int(np.argmax(gain))
        if not gain[i] >= MIN_GAIN * energy:
            break
        up = PARENT.get(names[i])
        if up in names and gain[names.index(up)] >= PARENT_BIAS * gain[i]:
            i = names.index(up)
        kept.append(i)

    stats = []
    for i, k in enumerate(names):
        share = own[i] / energy
        if i not in kept and share < MIN_LISTED:
            continue
        if i in kept:
            why = "소리가 충분히 있어 따로 둠"
        elif active[i] < MIN_ACTIVE:
            why = f"들리는 시간이 {MIN_ACTIVE * 100:.0f}% 미만"
        else:
            over = max(kept, key=lambda j: gram[i, j], default=None)
            why = (f"{STEM_KO.get(names[over], names[over])} 트랙과 겹치는 소리"
                   if over is not None and gram[i, over] > 0.5 * own[i] else "소리가 작음")
        rms = 10 * np.log10(max(own[i] / (2 * samples), 1e-18))
        stats.append(StemStat(k, round(float(share), 4), round(float(active[i]), 3), round(float(rms), 1), i in kept, why))
    return sorted(stats, key=lambda s: -s.share)


def save_stats(stats: list[StemStat], raw_dir: str | os.PathLike) -> None:
    (Path(raw_dir) / STATS_FILE).write_text(json.dumps([asdict(s) for s in stats], ensure_ascii=False), encoding="utf-8")


def load_stats(raw: dict[str, str | os.PathLike]) -> list[StemStat]:
    """남겨 둔 raw 트랙의 판단 표. 예전에 분리해서 표가 저장되지 않은 작업은 소리에서 다시 계산한다."""
    raw_dir = Path(next(iter(raw.values()))).parent
    try:
        return [StemStat(**s) for s in json.loads((raw_dir / STATS_FILE).read_text(encoding="utf-8")) if s["name"] in raw]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    names = list(raw)
    files = [sf.SoundFile(str(p)) for p in (raw_dir / MIX_FILE, *raw.values())]
    try:
        frame = int(files[0].samplerate * FRAME_SEC)
        gram, rms, n = np.zeros((len(files),) * 2), [], files[0].frames
        for s in range(0, n, frame * 100):
            size = min(frame * 100, -(-(n - s) // frame) * frame)  # 마지막은 한 칸(0.1초)만 무음으로 채운다
            x = np.stack([f.read(size, dtype="float32", always_2d=True, fill_value=0) for f in files])
            x[1:] /= RAW_GAIN
            flat = x.reshape(len(files), -1).astype(np.float64)
            gram += flat @ flat.T
            rms.append(np.sqrt((flat.reshape(len(files), -1, frame * x.shape[2]) ** 2).mean(-1)))
    finally:
        for f in files:
            f.close()
    frames = np.concatenate(rms, 1)
    stats = choose_stems(names, gram[1:, 1:], gram[1:, 0], gram[0, 0], frames[1:], frames[0], n)
    save_stats(stats, raw_dir)
    return stats


def mark_kept(stats: list[StemStat], kept) -> None:
    """실제로 따로 둔 트랙에 맞춰 판단 표를 고친다."""
    for s in stats:
        if (s.name in kept) != s.keep:
            s.keep, s.reason = s.name in kept, "직접 바꿈"


def _fit(tracks: list[np.ndarray], target: np.ndarray) -> np.ndarray:
    """target에 가장 가까워지도록 tracks를 더할 때의 트랙별 크기(최소제곱)."""
    dot = lambda a, b: float(np.sum(a * b, dtype=np.float64))  # noqa: E731
    gram = np.array([[dot(a, b) for b in tracks] for a in tracks])
    return np.linalg.lstsq(gram, np.array([dot(a, target) for a in tracks]), rcond=1e-6)[0]


def _split_groups(tracks: dict[str, np.ndarray], mix: np.ndarray) -> None:
    """세부 트랙(리드 보컬)의 크기를 바로잡고, 함께 고른 묶음(보컬)에서는 겹치는 만큼만 뺀다.

    모델은 세부 트랙을 원곡보다 크게 내놓기도 한다(실제 곡에서 리드 보컬이 1.9배). 그대로 빼면 묶음에
    세부 트랙이 뒤집힌 소리로 남는다. 그래서 원곡에 맞는 크기보다 크면 줄이고, 묶음에서 빼는 양은
    묶음 안에 실제로 든 만큼을 넘지 않게 한다. 어느 경우에도 남는 차이는 '나머지'로 가서 합은 원곡이다."""
    children = [k for k in tracks if k in PARENT]
    if not children:
        return
    leaves = [k for k in tracks if not any(c in tracks for c in CHILDREN.get(k, []))]
    size = dict(zip(leaves, _fit([tracks[k] for k in leaves], mix)))
    for up, names in CHILDREN.items():
        inside = [c for c in names if c in tracks]
        if up in tracks and inside:
            share = _fit([tracks[c] for c in inside], tracks[up])
            for c, s in zip(inside, share):
                tracks[up] = tracks[up] - tracks[c] * np.float32(np.clip(s, 0, np.clip(size[c], 0, 1)))
    for c in children:
        if size[c] < 1:
            tracks[c] = tracks[c] * np.float32(max(size[c], 0))


def apply_plan(raw: dict[str, str | os.PathLike], keep: list[str], out_dir: str | os.PathLike) -> dict[str, Path]:
    """keep의 트랙을 out_dir에 저장하고, 원곡에서 그 트랙들을 뺀 소리를 '나머지'로 저장한다(raw는 그대로 둠)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = [k for k in raw if k in set(keep)]
    tracks = {}
    for k in keep:
        a, sr = load_audio(raw[k])
        tracks[k] = a / RAW_GAIN
    rest, sr = load_audio(Path(next(iter(raw.values()))).parent / MIX_FILE if raw else out_dir / "raw" / MIX_FILE)
    _split_groups(tracks, rest)
    for a in tracks.values():
        rest = rest - a
    for old in out_dir.glob("*.wav"):
        old.unlink()
    return {k: save_audio(a, sr, out_dir / f"{k}.wav", fmt="float") for k, a in {**tracks, MERGE_TARGET: rest}.items()}


def plan_markdown(stats: list[StemStat]) -> str:
    from .separate import STEM_KO
    ko = lambda s: STEM_KO.get(s.name, s.name)  # noqa: E731
    kept = [s for s in stats if s.keep]
    lines = [f"**곡 분석 결과: {len(kept) + 1}트랙으로 분리** ({', '.join([ko(s) for s in kept] + [STEM_KO[MERGE_TARGET]])})", "",
             "| 트랙 | 크기 | 들리는 시간 | 판단 |", "|---|---|---|---|"]
    for s in stats:
        lines.append(f"| {ko(s)} | {s.share * 100:.1f}% | {s.active * 100:.0f}% | {'✅ 따로' if s.keep else '➖ 뺌'} · {s.reason} |")
    lines += ["", "크기는 원곡 대비 비율이고, 드럼과 킥처럼 서로 겹치는 트랙이 있어 합이 100%를 넘을 수 있어요. "
              "따로 두지 않은 소리는 모두 '나머지' 트랙에 들어가서, 모든 트랙을 더하면 원곡이 됩니다.",
              "아래 체크박스로 따로 둘 트랙을 바꾸고 '이 구성으로 다시 만들기'를 누르면 분리를 다시 하지 않고 바로 바뀝니다."]
    return "\n".join(lines)
