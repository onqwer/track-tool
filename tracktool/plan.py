"""트랙 구성: 모델이 찾은 소리 중 어떤 트랙을 따로 둘지 고르고, 나머지는 '나머지(other)' 하나로 모은다.

모델의 트랙은 서로 겹친다(드럼 안에 킥, 우쿨렐레와 만돌린에 같은 소리). 그래서 음량이 아니라
'원곡에서 뺐을 때 남은 소리가 얼마나 줄어드는가'로 하나씩 고른다. 이미 고른 트랙과 겹치면 줄지 않으므로 빠진다.
'나머지' = 원곡 - 고른 트랙들의 합 이라서, 저장한 트랙을 모두 더하면 언제나 원곡이 된다."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio_io import load_audio, save_audio

MERGE_TARGET = "other"
MIX_FILE = "_mix.wav"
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


def apply_plan(raw: dict[str, str | os.PathLike], keep: list[str], out_dir: str | os.PathLike) -> dict[str, Path]:
    """keep의 트랙을 out_dir에 저장하고, 원곡에서 그 트랙들을 뺀 소리를 '나머지'로 저장한다(raw는 그대로 둠)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = [k for k in raw if k in set(keep)]
    tracks = {}
    for k in keep:
        a, sr = load_audio(raw[k])
        tracks[k] = a / RAW_GAIN
    # 묶음과 세부를 함께 골랐고 세부가 묶음 안에 들어 있으면, 묶음에서 빼서 같은 소리가 두 번 나지 않게 한다
    for k in keep:
        up = PARENT.get(k)
        if up in tracks and np.vdot(tracks[k], tracks[up]) > 0.5 * np.vdot(tracks[k], tracks[k]):
            tracks[up] = tracks[up] - tracks[k]
    rest, sr = load_audio(Path(next(iter(raw.values()))).parent / MIX_FILE if raw else out_dir / "raw" / MIX_FILE)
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
