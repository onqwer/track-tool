"""트랙 구성: 모델이 찾은 소리 중 어떤 트랙을 따로 둘지 고르고, 나머지는 '나머지(other)' 하나로 모은다.

모델의 트랙은 서로 겹친다(드럼 안에 킥, 우쿨렐레와 만돌린에 같은 소리). 그래서 음량이 아니라
'원곡에서 뺐을 때 남은 소리가 얼마나 줄어드는가'로 하나씩 고른다. 이미 고른 트랙과 겹치면 줄지 않으므로 빠진다.
'나머지' = 원곡 - 고른 트랙들의 합 이라서, 저장한 트랙을 모두 더하면 언제나 원곡이 된다."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio_io import discard, load_audio, save_audio

MERGE_TARGET = "other"
MIX_FILE = "_mix.wav"
STATS_FILE = "_plan2.json"  # 고르는 규칙이 바뀌면 이름을 바꿔 다시 계산하게 한다
EXACT_FILE = "_exact.json"  # 최고 품질로 찾은 트랙의 이름. 이 트랙들은 더하면 원곡인 그대로 쓰고 보정하지 않는다
RAW_GAIN = 0.5        # 고를 수 있는 전체 트랙(raw)은 FLAC이라 1을 넘으면 잘리므로 절반 크기로 저장
FRAME_SEC = 0.1
MAX_GROW = 3.0        # 작게 나온 트랙을 키우는 한도(배). 근거 없이 정한 안전값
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
FOLDED = "드럼 트랙에 합쳐 둠"   # 모델이 드럼에서 빠뜨린 킥·하이햇 등. 자동으로 고를 때는 드럼 트랙 하나로 합친다
SPLIT_NAME = re.compile(r"(-(\d+|low|melody|arp|chords|pick|rest|ai-[a-z_]+(-[a-z_]+)*))+$")  # 겹·성부로 나눈 트랙 이름의 꼬리 (synth-1, synth-melody)
# 세부가 서로 다른 악기인 묶음. 보컬·드럼의 세부는 한 연주의 부분이라 자동으로는 쪼개지 않는다
NO_BASS = {"bass", "drums", "kick", "snare", "hh", "toms", "vocals", "lead-vocal", "back-vocal"}  # 베이스를 빼지 않는 트랙
MIXED = ("percussion", "guitar", "keys", "bowed_strings", "wind")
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
                 mix_frames: np.ndarray, samples: int, exact=(), hits: float | None = None, drums_rule: bool = True) -> list[StemStat]:
    """gram: 트랙끼리의 내적, dot: 트랙과 원곡의 내적, energy: 원곡 에너지, frames: 트랙별 구간 음량.
    exact: 최고 품질로 찾은 트랙. 들리면 먼저 따로 둔다.
    hits: 드럼 원자료에서 타점 모델이 친 때를 찾은 0.1초 칸의 비율(separate.drum_hit_share). None이면 재지 않았다.
    drums_rule: False면 작은 드럼을 붙잡는 규칙을 쓰지 않는다(재기용, tests/why_stems.py)."""
    from .separate import STEM_KO
    energy = max(energy, 1e-12)
    own = np.diag(gram)
    # 뚜렷한 소리 = 그 순간 전체 소리보다 20dB 이내로 크고, 절대 음량도 -50dBFS 이상
    active = ((frames > mix_frames * 0.1) & (frames > 10 ** (-50 / 20))).mean(1)
    kept = [names.index(k) for k in exact if k in names and active[names.index(k)] >= MIN_ACTIVE and own[names.index(k)] >= MIN_LISTED * energy]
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
    kept = _split_mixed(names, kept, gram, dot, energy, active)
    b = names.index("bass") if "bass" in names else -1
    d = names.index("drums") if "drums" in names else -1
    must = {b, d} - {-1}

    def add(i):
        """i를 따로 두고, 트랙 수가 넘치면 붙잡아 둘 트랙(베이스·드럼)이 아닌 마지막 트랙을 뺀다"""
        nonlocal kept
        kept = kept + [i]
        while len(kept) > MAX_AUTO:
            j = max(k for k, x in enumerate(kept) if x not in must)
            kept = kept[:j] + kept[j + 1:]

    # 드럼 트랙이 없으면 그 곡의 타점은 하나도 나오지 않는다(재즈처럼 드럼이 작은 곡). 작아도 목록에 들 만큼 있고(0.2%)
    # 곡의 5% 이상에서 타점 모델이 친 때를 찾으면 따로 둔다. 새어 든 소리만 있는 곡에서는 타점이 거의 나오지 않는다.
    # 타점을 재지 못했으면 베이스와 같은 규칙(들리는 시간 5%, 에너지 1%)을 쓴다
    drums_kept = ""
    if drums_rule and d >= 0 and d not in kept and own[d] >= MIN_LISTED * energy:
        if hits is not None and hits >= MIN_ACTIVE:
            drums_kept = f"드럼 소리가 작지만 곡의 {hits * 100:.0f}%에서 타점이 들려 따로 둠"
        elif hits is None and active[d] >= MIN_ACTIVE and own[d] >= MIN_GAIN * energy:
            drums_kept = "드럼은 곡의 기둥이라 들리면 따로 둠"
        if drums_kept:
            add(d)
    # 신디 베이스는 '신스' 안에도 들어 있어 겹친다고 빠지기 쉽다. 베이스는 곡의 기둥이라 들리면 늘 따로 두고,
    # 겹친 만큼은 apply_plan이 다른 트랙에서 뺀다
    if b >= 0 and b not in kept and active[b] >= MIN_ACTIVE and own[b] >= MIN_GAIN * energy:
        add(b)

    stats = []
    for i, k in enumerate(names):
        share = own[i] / energy
        if i not in kept and share < MIN_LISTED:
            continue
        if i in kept:
            why = drums_kept if i == d and drums_kept else "소리가 충분히 있어 따로 둠"
        elif active[i] < MIN_ACTIVE:
            why = f"들리는 시간이 {MIN_ACTIVE * 100:.0f}% 미만"
        else:
            over = max(kept, key=lambda j: gram[i, j], default=None)
            why = (f"{STEM_KO.get(names[over], names[over])} 트랙과 겹치는 소리"
                   if over is not None and gram[i, over] > 0.5 * own[i] else "소리가 작음")
        rms = 10 * np.log10(max(own[i] / (2 * samples), 1e-18))
        fold = i in kept and PARENT.get(k) == "drums" and "drums" in names and names.index("drums") in kept
        stats.append(StemStat(k, round(float(share), 4), round(float(active[i]), 3), round(float(rms), 1), i in kept and not fold, FOLDED if fold else why))
    return sorted(stats, key=lambda s: -s.share)


def _split_mixed(names, kept, gram, dot, energy, active) -> list[int]:
    """묶음 하나에 다른 악기가 둘 이상 들어 있으면 묶음 대신 그 악기들을 따로 둔다(피아노+기타가 '건반'이 되는 것 방지).
    원곡에서 설명하지 못하는 소리가 1% 넘게 늘면 묶음을 그대로 둔다."""
    left = lambda ks: energy - 2 * dot[ks].sum() + gram[np.ix_(ks, ks)].sum()  # noqa: E731
    for up in MIXED:
        if up not in names or names.index(up) not in kept:
            continue
        p = names.index(up)
        inside = [names.index(c) for c in CHILDREN[up] if c in names]
        base, pick = [k for k in kept if k != p and k not in inside], []
        while len(base) + len(pick) < MAX_AUTO:
            rest = [(left(base + pick) - left(base + pick + [c]), c) for c in inside if c not in pick and active[c] >= MIN_ACTIVE]
            if not rest or max(rest)[0] < MIN_GAIN * energy:
                break
            pick.append(max(rest)[1])
        if len(pick) >= 2 and left(base + pick) <= left(kept) + MIN_GAIN * energy:
            kept = base + pick
    return kept


def save_stats(stats: list[StemStat], raw_dir: str | os.PathLike) -> None:
    (Path(raw_dir) / STATS_FILE).write_text(json.dumps([asdict(s) for s in stats], ensure_ascii=False), encoding="utf-8")


def _exact(raw_dir: str | os.PathLike) -> list[str]:
    try:
        return list(json.loads((Path(raw_dir) / EXACT_FILE).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return []


def load_stats(raw: dict[str, str | os.PathLike]) -> list[StemStat]:
    """남겨 둔 raw 트랙의 판단 표. 예전에 분리해서 표가 저장되지 않은 작업은 소리에서 다시 계산한다."""
    raw_dir = Path(next(iter(raw.values()))).parent
    try:
        stats = [StemStat(**s) for s in json.loads((raw_dir / STATS_FILE).read_text(encoding="utf-8")) if s["name"] in raw]
        if any(s.name == "drums" and s.keep for s in stats):  # 0.19.0까지는 드럼과 킥을 함께 따로 두기도 했다
            for s in stats:
                if s.keep and PARENT.get(s.name) == "drums":
                    s.keep, s.reason = False, FOLDED
        return stats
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
    stats = choose_stems(names, gram[1:, 1:], gram[1:, 0], gram[0, 0], frames[1:], frames[0], n, _exact(raw_dir))
    save_stats(stats, raw_dir)
    return stats


def mark_kept(stats: list[StemStat], kept) -> None:
    """실제로 따로 둔 트랙에 맞춰 판단 표를 고친다."""
    kept = {SPLIT_NAME.sub("", k) for k in kept}  # 겹으로 나눈 트랙(synth-1…)은 원래 트랙을 따로 둔 것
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
    bass = tracks.get("bass")
    if bass is not None:
        for k in tracks:
            if k not in NO_BASS:
                share = float(_fit([bass], tracks[k])[0])
                if share > 0.3:  # 우연히 비슷한 정도가 아니라 실제로 들어 있을 때만
                    tracks[k] = tracks[k] - bass * np.float32(min(share, 1))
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


def _grow(tracks: dict[str, np.ndarray], mix: np.ndarray) -> None:
    """모델이 원곡보다 작게 내놓은 트랙을 원곡에 맞는 크기로 키운다.

    그대로 두면 모자란 만큼 같은 악기가 '나머지'에도 남는다(실제 곡에서 신스가 절반 이하로 나옴).
    드럼과 킥처럼 서로 겹치는 트랙을 함께 고른 경우는 크기를 가를 수 없어 건드리지 않는다."""
    if not tracks:
        return
    for k, size in zip(list(tracks), _fit(list(tracks.values()), mix)):
        family = {PARENT.get(k), *CHILDREN.get(k, [])} | set(CHILDREN.get(PARENT.get(k), [])) - {k}
        if size > 1 and not family & set(tracks):
            tracks[k] = tracks[k] * np.float32(min(size, MAX_GROW))


def folded(stats: list[StemStat], keep) -> list[str]:
    """드럼 트랙에 합칠 세부 드럼. 모델의 '드럼'에는 킥이 일부만 들어 있을 때가 많아(실제 녹음 50곡 가운데 12곡) 드럼만 들으면
    킥이 빈다. 사용자가 킥을 따로 두겠다고 직접 골랐으면(keep에 있으면) 합치지 않는다."""
    return [s.name for s in stats if s.reason == FOLDED and s.name not in keep] if "drums" in keep else []


def fold_drums(tracks: dict[str, np.ndarray], parts: list[str]) -> None:
    """parts를 드럼 트랙에 더한다(합은 그대로). 모든 보정이 끝난 뒤에 부른다: 먼저 합치면 돌려주기가 배우는 소리 모양이
    뭉개져 덜 되찾는다(실제 녹음 짝수 25곡에서 드럼 10.37 → 10.10dB)."""
    for k in parts:
        if k in tracks:
            tracks["drums"] = tracks["drums"] + tracks.pop(k)


def _rivals(raw, tracks) -> dict[str, np.ndarray]:
    """따로 두지 않기로 한 악기. 그 소리는 다른 트랙에 주지 말고 '나머지'에 남겨야 한다."""
    family = {x for k in tracks for x in (k, PARENT.get(k), *CHILDREN.get(k, []), *CHILDREN.get(PARENT.get(k), []))}
    return {s.name: load_audio(raw[s.name])[0] / RAW_GAIN for s in load_stats(raw) if s.keep and s.name not in family}


def _apply_exact(raw, tracks: dict[str, np.ndarray], mix: np.ndarray, sr: int, exact: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """최고 품질로 찾은 트랙(보컬·드럼·베이스)은 그대로 두고, 그 안의 세부 트랙은 거기서만 떼어 낸다.
    다른 악기의 보정(크기 맞추기·돌려주기·새는 소리 줄이기)은 셋을 뺀 소리 안에서만 한다. 그래서 셋의 품질이 보정에 깎이지 않는다."""
    from .clean import clean_tracks
    from .restore import give_back
    from .separate import BEATS, VOICE
    host = lambda k: "vocals" if k in VOICE else "drums" if k in BEATS else None  # noqa: E731
    whole = {k: tracks[k] if k in tracks else load_audio(raw[k])[0] / RAW_GAIN for k in exact if k in raw}
    band = mix - sum(whole.values()) if whole else mix.copy()
    out = {}
    for h, a in whole.items():
        inside = {k: x for k, x in tracks.items() if k != h and host(k) == h}
        if inside:
            _split_groups(inside, a)
            for (k, x), size in zip(list(inside.items()), _fit(list(inside.values()), a)):
                out[k] = x * np.float32(np.clip(size, 0, 1))
                a = a - out[k]
        whole[h] = a
    others = {k: x for k, x in tracks.items() if k not in whole and k not in out}
    rest = band
    if others:
        _split_groups(others, band)
        _grow(others, band)
        rest = band - sum(others.values())
        rest = give_back(others, rest, sr, {k: x for k, x in _rivals(raw, others).items() if k not in whole and host(k) not in whole})
        band = rest + sum(others.values())
        others = clean_tracks({**others, MERGE_TARGET: rest}, sr)
        others.pop(MERGE_TARGET)
        rest = band - sum(others.values())
    out.update(others)
    for h, a in whole.items():
        if h in tracks:
            out[h] = a
        else:
            rest = rest + a
    return {k: out[k] for k in tracks}, rest


def apply_plan(raw: dict[str, str | os.PathLike], keep: list[str], out_dir: str | os.PathLike) -> dict[str, Path]:
    """keep의 트랙을 out_dir에 저장하고, 원곡에서 그 트랙들을 뺀 소리를 '나머지'로 저장한다(raw는 그대로 둠)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = folded(load_stats(raw), keep) if raw else []
    keep = [k for k in raw if k in {*keep, *parts}]
    tracks = {}
    for k in keep:
        a, sr = load_audio(raw[k])
        tracks[k] = a / RAW_GAIN
    rest, sr = load_audio(Path(next(iter(raw.values()))).parent / MIX_FILE if raw else out_dir / "raw" / MIX_FILE)
    exact = _exact(Path(next(iter(raw.values()))).parent) if raw else []
    if exact:
        tracks = {k: a for k, a in tracks.items() if k not in parts}  # 드럼에서 찾은 킥은 이미 드럼 안에 있다
        tracks, rest = _apply_exact(raw, tracks, rest, sr, exact)
    else:
        _split_groups(tracks, rest)
        _grow(tracks, rest)
        for a in tracks.values():
            rest = rest - a
    if tracks and not exact:
        from .restore import give_back
        rest = give_back(tracks, rest, sr, _rivals(raw, tracks))
        from .clean import clean_tracks
        whole = rest + sum(tracks.values())
        tracks = clean_tracks({**tracks, MERGE_TARGET: rest}, sr)
        tracks.pop(MERGE_TARGET)
        rest = whole - sum(tracks.values())
        fold_drums(tracks, parts)
    new = {}
    try:
        for k, a in {**tracks, MERGE_TARGET: rest}.items():  # 다 쓴 뒤에 바꿔야 도중에 실패해도 있던 트랙이 남는다
            new[k] = out_dir / f"{k}.new"
            save_audio(a, sr, new[k], fmt="float")
        discard(out_dir.glob("*.wav"))
        for k, p in new.items():
            os.replace(p, out_dir / f"{k}.wav")
        return {k: out_dir / f"{k}.wav" for k in new}
    finally:
        for p in new.values():
            p.unlink(missing_ok=True)


def plan_markdown(stats: list[StemStat]) -> str:
    from .separate import STEM_KO
    ko = lambda s: STEM_KO.get(s.name, s.name)  # noqa: E731
    kept = [s for s in stats if s.keep]
    lines = [f"**곡 분석 결과: {len(kept) + 1}트랙으로 분리** ({', '.join([ko(s) for s in kept] + [STEM_KO[MERGE_TARGET]])})", "",
             "| 트랙 | 크기 | 들리는 시간 | 판단 |", "|---|---|---|---|"]
    for s in stats:
        lines.append(f"| {ko(s)} | {s.share * 100:.1f}% | {s.active * 100:.0f}% | {'✅ 따로' if s.keep else '↪ 합침' if s.reason == FOLDED else '➖ 뺌'} · {s.reason} |")
    lines += ["", "크기는 원곡 대비 비율이고, 드럼과 킥처럼 서로 겹치는 트랙이 있어 합이 100%를 넘을 수 있어요. "
              "따로 두지 않은 소리는 모두 '나머지' 트랙에 들어가서, 모든 트랙을 더하면 원곡이 됩니다.",
              "아래 체크박스로 따로 둘 트랙을 바꾸고 '이 구성으로 다시 만들기'를 누르면 분리를 다시 하지 않고 바로 바뀝니다."]
    return "\n".join(lines)
