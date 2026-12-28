"""자동 트랙 구성: 6트랙으로 분리한 뒤 트랙마다 소리가 실제로 있는지 분석해서
의미 있는 트랙만 따로 두고, 거의 없거나 새어 들어온 소리뿐인 트랙은 '기타 반주(other)'에 합친다."""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .audio_io import load_audio, save_audio, to_stereo

MERGE_TARGET = "other"
CORE = {"vocals", "drums", "bass"}

# 트랙 종류별 기준: (최소 음량 비중, 최소 활동 비율)
# 기타·피아노는 6트랙 모델에서 다른 소리가 새어 들어오기 쉬워 기준을 높게 둔다.
THRESHOLDS = {"core": (0.01, 0.05), "guitar": (0.04, 0.15), "piano": (0.04, 0.15), "default": (0.03, 0.10)}


@dataclass
class StemStat:
    name: str
    share: float        # 전체 트랙 에너지 중 이 트랙의 비중 (0~1)
    active: float       # 곡에서 이 트랙 소리가 뚜렷하게 나는 시간 비율 (0~1)
    rms_dbfs: float
    keep: bool
    reason: str


def _frames_rms(mono: np.ndarray, sr: int, win: float = 0.1) -> np.ndarray:
    n = int(sr * win)
    k = len(mono) // n
    if k == 0:
        return np.array([np.sqrt(np.mean(mono ** 2))]) if mono.size else np.zeros(1)
    return np.sqrt(np.mean(mono[: k * n].reshape(k, n) ** 2, axis=1))


def analyze_stems(stems: dict[str, str | os.PathLike]) -> list[StemStat]:
    arrays, sr = {}, None
    for k, p in stems.items():
        a, s = load_audio(p, sr=sr)
        sr = sr or s
        arrays[k] = a.mean(axis=0)
    n = min(len(a) for a in arrays.values())
    arrays = {k: a[:n] for k, a in arrays.items()}
    mix = sum(arrays.values())
    mix_frames = _frames_rms(mix, sr)
    energy = {k: float(np.sum(a.astype(np.float64) ** 2)) for k, a in arrays.items()}
    total = sum(energy.values()) or 1.0

    stats = []
    for k, a in arrays.items():
        fr = _frames_rms(a, sr)
        m = min(len(fr), len(mix_frames))
        # 뚜렷한 소리 = 그 순간 전체 소리보다 20dB 이내로 크고, 절대 음량도 -50dBFS 이상
        audible = (fr[:m] > mix_frames[:m] * 0.1) & (fr[:m] > 10 ** (-50 / 20))
        active = float(np.mean(audible)) if m else 0.0
        share = energy[k] / total
        rms = float(20 * np.log10(max(np.sqrt(np.mean(a ** 2)), 1e-9)))
        kind = "core" if k in CORE else (k if k in THRESHOLDS else "default")
        min_share, min_active = THRESHOLDS[kind]
        if k == MERGE_TARGET:
            keep, reason = True, "나머지 소리를 모으는 트랙이라 항상 둠"
        elif share >= min_share and active >= min_active:
            keep, reason = True, "소리가 충분히 있어 따로 둠"
        elif share < min_share and active < min_active:
            keep, reason = False, "소리가 거의 없어 기타 반주에 합침"
        elif share < min_share:
            keep, reason = False, f"음량 비중이 {min_share * 100:.0f}% 미만이라 기타 반주에 합침"
        else:
            keep, reason = False, f"들리는 시간이 {min_active * 100:.0f}% 미만이라 기타 반주에 합침"
        stats.append(StemStat(k, round(share, 4), round(active, 3), round(rms, 1), keep, reason))
    return stats


def refine_with_classifier(stats: list[StemStat], stems: dict, classify_fn=None) -> list[StemStat]:
    """악기 인식 결과로 판단을 보정한다: 기타·피아노·보컬 트랙에서 해당 악기 소리가
    거의 안 잡히면(5% 미만) 합치고, 뚜렷하게 잡히면(30% 이상) 음량 비중 1% 이상일 때 따로 둔다."""
    from .insight import classify, instrument_score, label_ko
    classify_fn = classify_fn or classify
    for s in stats:
        if s.name not in ("guitar", "piano", "vocals") or s.share < 0.002:
            continue
        labels = classify_fn(stems[s.name])
        score = instrument_score(s.name, labels)
        top = label_ko(labels[0][0]) if labels else "-"
        if score is None:
            continue
        if s.keep and score < 0.05:
            s.keep, s.reason = False, f"악기 인식에서 해당 소리가 거의 안 잡혀({score * 100:.0f}%, 주로 {top}) 합침"
        elif not s.keep and score >= 0.30 and s.share >= 0.01:
            s.keep, s.reason = True, f"음량은 작지만 악기 인식에서 뚜렷하게 잡혀({score * 100:.0f}%) 따로 둠"
        else:
            s.reason += f" · 악기 인식 {score * 100:.0f}%"
    return stats


def apply_plan(raw: dict[str, str | os.PathLike], keep: list[str], out_dir: str | os.PathLike) -> dict[str, Path]:
    """keep에 없는 트랙을 other에 더해 out_dir에 새 트랙 묶음을 만든다(원본 6트랙은 그대로 둠)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.wav"):
        old.unlink()
    keep = set(keep) | ({MERGE_TARGET} if MERGE_TARGET in raw else set())
    if not (keep & set(raw)):
        keep = set(raw)
    arrays, sr = {}, None
    for k, p in raw.items():
        a, s = load_audio(p, sr=sr)
        sr = sr or s
        arrays[k] = to_stereo(a)
    n = max(a.shape[1] for a in arrays.values())
    arrays = {k: np.pad(a, ((0, 0), (0, n - a.shape[1]))) for k, a in arrays.items()}

    target = MERGE_TARGET if MERGE_TARGET in keep else sorted(keep & set(raw))[0]
    merged = {k: arrays[k].copy() for k in raw if k in keep}
    for k in raw:
        if k not in keep:
            merged[target] += arrays[k]
    result = {}
    for k in raw:  # 원래 순서 유지
        if k in merged:
            result[k] = save_audio(merged[k], sr, out_dir / f"{k}.wav", fmt="float")
    return result


def plan_markdown(stats: list[StemStat]) -> str:
    from .separate import STEM_KO
    kept = [s for s in stats if s.keep]
    lines = [f"**곡 분석 결과: {len(kept)}트랙으로 분리** ({', '.join(STEM_KO.get(s.name, s.name) for s in kept)})", "",
             "| 트랙 | 음량 비중 | 들리는 시간 | 판단 |", "|---|---|---|---|"]
    for s in sorted(stats, key=lambda x: -x.share):
        mark = "✅ 따로" if s.keep else "➕ 합침"
        lines.append(f"| {STEM_KO.get(s.name, s.name)} | {s.share * 100:.1f}% | {s.active * 100:.0f}% | {mark} · {s.reason} |")
    lines.append("")
    lines.append("아래 체크박스로 따로 둘 트랙을 바꾸고 '이 구성으로 다시 만들기'를 누르면 분리를 다시 하지 않고 바로 바뀝니다.")
    return "\n".join(lines)
