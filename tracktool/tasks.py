"""AI 대화에 맡기는 일: 단추 하나로는 안 되고, 재고 판단하고 여러 곳을 고쳐야 하는 일.

give: 다른 트랙에 섞인 소리를 찾아 제 트랙으로 옮긴다(소리와 음표).
shorten: 곡을 말한 길이로 줄인다(자연스럽게 이어지는 자리만 골라 자른다).
polish: 연주자의 버릇에서 벗어나 박자가 튀는 음만 고친다.
balance: 믹스를 재서 고치고, 고친 소리를 다시 재어 앞뒤를 견준다.
모두 되돌릴 수 있게 저장하고, 한 일을 잰 값과 함께 글로 돌려준다."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from . import effects, mix_ai, polish as polish_by, session, shorten as shorten_by
from .arrange import edit_part
from .audio_io import load_audio, save_audio, to_stereo
from .separate import STEM_KO, find_in, root
from .score import change_notes, give_sound, is_drum, load_score, set_auto, sings

Say = Callable[[float, str], None]
VOCAL = {"vocals", "lead-vocal", "back-vocal"}
CLIP = 12.0   # 앞뒤를 견줘 들려줄 길이(초)


def clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def josa(word: str, pair: str) -> str:
    """받침에 맞는 조사를 붙인다: josa("보컬", "으로/로") → "보컬로". 한글로 끝나지 않으면 둘 다 적는다."""
    a, b = pair.split("/")
    last = word[-1:]
    if not "가" <= last <= "힣":
        return f"{word}{a}({b})"
    end = (ord(last) - 0xAC00) % 28
    return word + (b if not end or a == "으로" and end == 8 else a)


def spans(x: np.ndarray, sr: int, gap: float = 1.0) -> list[tuple[float, float]]:
    """소리가 들리는 구간들(가장 큰 곳보다 30dB 안, 0.1초마다)."""
    e = mix_ai._rms(x, sr, 0.1)
    out: list[list[float]] = []
    for i in np.flatnonzero(e > max(e.max() - 30, -60)):
        t = i * 0.1
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t + 0.1
        else:
            out.append([t, t + 0.1])
    return [(a, b) for a, b in out if b - a >= 0.2]


def give(stems: dict, folder, froms: list[str] | None, to: str, label: Callable[[str], str], say: Say, device: str = "auto", model=None) -> list[str]:
    """froms 트랙(None이면 모든 트랙)에 섞인 to의 소리를 to로 옮긴다 → 결과 글 줄들."""
    score = load_score(stems, folder)
    if score is None:
        raise ValueError("노트가 있어야 할 수 있어요. 작업을 다시 열어 주세요.")
    made, want = set(score.get("made", [])), root(to)
    same = VOCAL if want in VOCAL else {want}
    if to in made:
        raise ValueError("새 악기 트랙에는 소리를 옮길 수 없어요.")
    look = [k for k in (froms or stems) if k != to and k not in made and (froms or root(k) not in same)]
    if not look:
        raise ValueError("살펴볼 다른 트랙이 없어요.")
    found, clean = {}, []
    own = model is None and len(look) > 1
    if own:
        from . import mega
        from .separate import pick_device
        model = mega.load_mega(mega.cached_model(None), pick_device(device))
    try:
        for i, k in enumerate(look):
            got = find_in(stems[k], want, device, lambda f, m, i=i, k=k: say((i + f) / len(look) * 0.9, f"{label(k)}에서 {m}"), model)
            if got and spans(*got):   # 들리는 곳이 없으면 찌꺼기다
                found[k] = got
            else:
                clean.append(k)
    finally:
        if own:
            model = None
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if not found:
        raise ValueError(f"{', '.join(map(label, look))}에서 섞인 {STEM_KO.get(want, want)} 소리를 찾지 못했어요. 바꾼 것은 없어요.")
    say(0.95, "소리와 음표를 옮기는 중")
    lines = []
    for k, (x, sr) in found.items():
        at = spans(x, sr)
        where = ", ".join(f"{clock(a)}~{clock(b)}" for a, b in at[:6]) + (f" 등 {len(at)}곳" if len(at) > 6 else "")
        lines.append(f"{label(k)}에서 {STEM_KO.get(want, want)} 소리 {sum(b - a for a, b in at):.0f}초를 찾아 {josa(label(to), '으로/로')} 옮겼어요: {where}")
        whole = to_stereo(load_audio(stems[k])[0]).astype(np.float64)
        if np.sum((whole - x) ** 2) < .5 * np.sum(whole ** 2):   # 모델이 그 트랙의 악기 자체를 다른 이름으로 들었을 수도 있다
            lines.append(f"⚠️ {label(k)} 소리의 절반 넘게 옮겨 갔어요. 섞인 것이 아니라 {label(k)} 자체일 수 있으니 들어 보고, 아니면 되돌리세요.")
    n = give_sound(stems, folder, {k: x for k, (x, _) in found.items()}, to)
    lines.append(f"음표 {n}개도 함께 옮겼어요." if n else "함께 옮길 음표는 없었어요.")
    if want == "synth":   # 안 본 곡에서도 가운데값 64%만 되찾았다. 나머지 악기는 78~99%(tests/measure_move.py)
        lines.append("신스는 소리가 가지각색이라 섞인 것의 일부만 찾을 때가 많아요. 아직 남아 들릴 수 있어요.")
    if clean:
        lines.append(f"{', '.join(map(label, clean))}에는 섞인 것이 없었어요.")
    return lines


def length_ko(t: float) -> str:
    m, s = divmod(round(t), 60)
    return " ".join(x for x in (f"{m}분" if m else "", f"{s}초" if s or not m else "") if x)


def shorten(stems: dict, folder, seconds: float, say: Say) -> tuple[list[str], list[float]]:
    """곡을 seconds초쯤으로 줄인다 → (결과 글 줄들, 줄인 곡에서 이어 붙인 자리(초))."""
    score = load_score(stems, folder)
    if score is None:
        raise ValueError("노트가 있어야 할 수 있어요. 작업을 다시 열어 주세요.")
    total = float(score["seconds"])
    if seconds < 15:
        raise ValueError("15초보다 짧게는 줄일 수 없어요.")
    if seconds > total * 0.95:
        raise ValueError(f"이 곡은 {length_ko(total)}라서 {length_ko(seconds)}로 줄일 것이 없어요.")
    say(0.1, "이어 붙여도 자연스러운 자리를 찾는 중")
    keep = shorten_by.from_stems(stems, score, seconds)
    say(0.7, "이어 붙이는 중")
    edit_part(stems, folder, "keep", 0, 0, keep=keep)
    at = np.cumsum([b - a for a, b in keep])
    rows = [f"{length_ko(total)} → {length_ko(at[-1])}. 원래 곡에서 남긴 곳: " + ", ".join(f"{clock(a)}~{clock(b)}" for a, b in keep)]
    joins = [float(x) for x in at[:-1]]
    if joins:
        rows.append("이어 붙인 자리: " + ", ".join(clock(x) for x in joins) + ". 노래 중간을 피해 마디가 바뀌는 곳에서 이었어요. 한번 들어 보세요.")
    return rows, joins


def _places(times: list[float]) -> str:
    at = list(dict.fromkeys(clock(t) for t in sorted(times)))
    return ", ".join(at[:8]) + (f" 등 {len(at)}곳" if len(at) > 8 else "")


def polish(stems: dict, folder, on: list[str] | None, label: Callable[[str], str], say: Say) -> tuple[list[str], list[Path], int]:
    """on(None이면 모든 트랙)에서 박자가 튀는 음만 제자리로 → (결과 글, [앞, 뒤 소리], 되돌리는 횟수)."""
    score = load_score(stems, folder)
    if score is None:
        raise ValueError("노트가 있어야 할 수 있어요. 작업을 다시 열어 주세요.")
    if not score.get("beats"):
        raise ValueError("박자를 찾지 못한 곡이라 어느 음이 튀는지 알 수 없어요.")
    look = [k for k in (on or stems) if k in stems]
    played = [k for k in look if not sings(k) and not is_drum(k)]
    rest = ([f"{', '.join(map(label, v))}: 노래는 어느 음이 틀렸는지 확실하게 가려낼 수 없어 손대지 않았어요. 모든 음을 맞추려면 \"{label(v[0])} 음정 맞춰 줘\"라고 하세요."] if (v := [k for k in look if sings(k)]) else []) + (
        [f"{', '.join(map(label, d))}: 타격을 모두 맞추려면 \"{label(d[0])} 박자 맞춰 줘\"라고 하세요."] if (d := [k for k in look if is_drum(k)]) else [])
    if not played:
        raise ValueError(" ".join(rest))
    rows, move = [], {}
    say(0.1, "박자에서 튀는 음을 찾는 중")
    for k in played:
        ids = [i for i, x in enumerate(score["notes"]) if x["t"] == k]
        starts = [score["notes"][i]["s"] for i in ids]
        bad = polish_by.late(starts, score["beats"], [x["s"] for x in score["notes"] if x["t"] != k])
        move |= {ids[i]: v for i, v in bad.items()}
        if bad:
            rows.append(f"{label(k)}: 음 {len(ids)}개 가운데 {len(bad)}개가 튀어 제자리로 옮겼어요. {_places([starts[i] for i in bad])}")
        elif ids:
            rows.append(f"{label(k)}: 음 {len(ids)}개에서 뚜렷하게 튀는 음을 찾지 못했어요.")
    if not move:
        return rows + rest + ["바꾼 것은 없어요."], [], 0
    before = {k: load_audio(p) for k, p in stems.items()}
    say(0.3, "튀는 음을 옮기는 중")
    change_notes(stems, folder, list(move), at=move)
    rows += ["다른 악기와 함께 친 음과 나머지 음은 연주의 느낌이 남게 그대로 두었어요.", *rest]
    say(0.9, "앞뒤를 들려줄 준비 중")
    sr = next(iter(before.values()))[1]
    size = max(a.shape[1] for a, _ in before.values())
    fit = lambda a: np.pad(to_stereo(a), ((0, 0), (0, max(size - a.shape[1], 0))))[:, :size]  # noqa: E731
    return rows, listen({k: fit(a) for k, (a, _) in before.items()}, {k: fit(load_audio(stems[k])[0]) for k in before}, sr, Path(folder)), 1


def _say_value(what: str, v: float) -> str:
    k, f = what.split(".")
    if f == "side":
        return "가운데" if abs(v) < 0.5 else f"{'오른쪽' if v > 0 else '왼쪽'}으로 {abs(v):.1f}dB"
    if f == "uneven":
        return f"{v:.1f}dB 오르내림"
    if f == "over":
        return f"반주보다 {abs(v):.1f}dB {'큼' if v >= 0 else '작음'}"
    return f"{v:+.1f}dB"


NAMES = {"level": "크기", "over": "크기", "low": "저음", "mud": "웅웅거리는 음역(180~420Hz)", "mid": "가운데 음역", "clear": "또렷한 음역(1.7~4.3kHz)", "air": "맑은 고음", "side": "좌우", "uneven": "크기의 들쭉날쭉함"}


def what_ko(what: str) -> str:
    k, f = what.split(".")
    return f"{'곡 전체' if k == 'mix' else mix_ai.PART_KO[k]} {NAMES[f]}"


def balance(stems: dict, folder, tracks: dict[str, np.ndarray], sr: int, wishes: list[str], fix: bool, label: Callable[[str], str], say: Say) -> tuple[list[str], list[Path], int]:
    """tracks: 지금 들리는 그대로의 소리(볼륨·효과까지 건 것, 끈 트랙은 뺀 것). → (결과 글 줄들, [고치기 전 소리, 고친 소리], 모두 되돌리려면 몇 번인지)"""
    groups: dict[str, list[str]] = {}
    for k in tracks:
        groups.setdefault(mix_ai.part_of(k), []).append(k)
    parts = {p: sum(tracks[k] for k in ks) for p, ks in groups.items()}
    if not any(np.abs(x).max(initial=0) > 1e-5 for x in parts.values()):
        raise ValueError("들리는 소리가 없어요. 볼륨이나 끈 트랙을 살펴봐 주세요.")
    if len(parts) == 1 and any(mix_ai.WISHES[w][0].endswith(("level", "over", "uneven")) for w in wishes):
        raise ValueError("지금 한 가지 소리만 들려서 크기를 견줄 데가 없어요. 다른 트랙도 켜고 다시 말해 주세요.")
    say(0.1, "곡을 재는 중")
    plan, span = mix_ai.prescribe(parts, sr, wishes), mix_ai.usual()
    asked = {mix_ai.WISHES[w][0] for w in wishes}
    lost = [w for w in wishes if mix_ai.WISHES[w][0] not in plan["now"]]
    rows = [f"{mix_ai.WISHES[w][2]}: 그 소리가 이 곡에서 거의 들리지 않아 잴 수 없었어요." for w in lost]
    usual = lambda what: f"전문가 곡은 보통 {_say_value(what, span[what][1])} ~ {_say_value(what, span[what][5])}"  # noqa: E731
    found = [f for f in plan["found"] if abs(f["to"] - f["now"]) >= 0.3]
    same = [f for f in plan["found"] if f not in found]
    rows += [f"{f['why']}: {josa(what_ko(f['what']), '이/가')} 이미 전문가 곡들의 끝자리({_say_value(f['what'], f['now'])})예요. 더 바꾸지 않았어요." for f in same]
    if not found:
        if not asked:
            rows.append("잰 값이 모두 전문가가 믹스한 곡들의 범위 안이에요. 억지로 바꿀 곳이 없어요.")
        return rows, [], 0
    if not fix:
        return rows + [f"{what_ko(f['what'])}: 지금 {_say_value(f['what'], f['now'])} ({usual(f['what'])})" for f in found], [], 0
    say(0.5, "고친 소리를 다시 재는 중")
    kept = session.values(folder, stems)
    tight = _fit(plan, groups, kept)
    if not any(plan[x] for x in ("gain", "eq", "pan", "ride")):
        return rows + tight, [], 0
    done = mix_ai.treat(parts, sr, plan)
    after = mix_ai.measure(done, sr)
    for p, ks in groups.items():
        for k in ks:
            v = kept[k]
            v["gain"] = float(v["gain"]) + plan["gain"].get(p, 0.0)
            v["pan"] = float(np.clip(float(v["pan"]) + plan["pan"].get(p, 0.0), -1, 1))
            fx = dict(v["fx"] or {})
            for field, x in plan["eq"].get(p, {}).items():
                fx[field] = x if field == "midf" else float(fx.get(field, 0.0)) + x
            v["fx"] = effects.clean(fx)
    steps = 0
    if plan["ride"]:
        old = (load_score(stems, folder) or {}).get("auto") or {}
        for k in groups["vocals"]:
            was = np.array((old.get(k) or {}).get("gain") or [[0.0, 0.0]])
            set_auto(stems, folder, k, "gain", [[t, g + float(np.interp(t, was[:, 0], was[:, 1]))] for t, g in plan["ride"]])
            steps += 1
    steps += session.put(folder, kept)
    for f in found:
        rows.append((f"{f['why']} → " if f["why"] else "") + f"{what_ko(f['what'])}: {_say_value(f['what'], f['now'])} → {_say_value(f['what'], after.get(f['what'], f['now']))} ({usual(f['what'])})")
    did = [f"{mix_ai.PART_KO[p]} 볼륨 {g:+.1f}dB" for p, g in plan["gain"].items()]
    did += [f"{mix_ai.PART_KO[p]} {'저음' if f == 'low' else '고음' if f == 'high' else str(e['midf']) + 'Hz'} {x:+.1f}dB" for p, e in plan["eq"].items() for f, x in e.items() if f != "midf"]
    did += [f"{mix_ai.PART_KO[p]} 좌우 {x * 100:+.0f}%" for p, x in plan["pan"].items()] + ["보컬 볼륨이 반주를 따라가게"] * bool(plan["ride"])
    rows += ["한 일: " + ", ".join(did), *tight]
    say(0.9, "앞뒤를 들려줄 준비 중")
    return rows, listen(parts, done, sr, Path(folder)), steps


GAIN = (-30.0, 12.0)   # 화면 볼륨 막대의 끝


def _fit(plan: dict, groups: dict[str, list[str]], kept: dict) -> list[str]:
    """처방을 지금 걸린 값 위에 그대로 더할 수 있는 만큼으로 줄인다(plan을 고친다) → 못 한 것의 설명.
    저장할 때 잘리면 잰 값과 들리는 소리가 달라진다."""
    notes = []

    def room(x: float, values: list[float], lo: float, hi: float) -> float:
        return round(float(np.clip(x, min(0.0, max(lo - v for v in values)), max(0.0, min(hi - v for v in values)))), 2)

    for p, g in list(plan["gain"].items()):
        plan["gain"][p] = room(g, [float(kept[k]["gain"]) for k in groups[p]], *GAIN)
        if abs(plan["gain"][p] - g) > 0.05:
            notes.append(f"{mix_ai.PART_KO[p]} 볼륨은 막대 끝까지만 움직일 수 있어요.")
    for p, e in list(plan["eq"].items()):
        on = [kept[k]["fx"] or {} for k in groups[p]]
        if "mid" in e and any(f.get("mid") and f.get("midf", effects.RANGE["midf"][2]) != e["midf"] for f in on):
            e.pop("mid"), e.pop("midf")   # 가운데 음 효과는 하나뿐이라, 사용자가 다른 높이에 걸어 둔 것을 옮기게 된다
            notes.append(f"{mix_ai.PART_KO[p]}에는 이미 걸어 둔 가운데 음 효과가 있어 그대로 두었어요.")
        for field in [f for f in e if f != "midf"]:
            e[field] = room(e[field], [float(f.get(field, 0.0)) for f in on], *effects.RANGE[field][:2])
    plan["gain"] = {p: g for p, g in plan["gain"].items() if g}
    plan["eq"] = {p: e for p, e in plan["eq"].items() if any(x for f, x in e.items() if f != "midf")}
    return notes


def listen(before: dict[str, np.ndarray], after: dict[str, np.ndarray], sr: int, folder: Path) -> list[Path]:
    """가장 많이 달라진 CLIP초를 앞뒤로. 커져서 좋게 들리는 착각이 없게 두 소리의 크기를 맞춘다."""
    a, b = sum(before.values()), sum(after.values())
    b = b * np.float32(10 ** ((mix_ai.lufs(a, sr) - mix_ai.lufs(b, sr)) / 20))
    n = min(int(CLIP * sr), a.shape[1])
    d, loud = mix_ai._rms(a - b, sr, 1.0), mix_ai._rms(a, sr, 1.0)
    score = np.where(loud > loud.max() - 12, 10 ** (d / 10), 0)
    w = max(min(int(CLIP), len(score)), 1)
    at = int(np.convolve(score, np.ones(w), "valid").argmax()) * sr
    a, b = a[:, at:at + n], b[:, at:at + n]
    top = max(float(np.abs(a).max()), float(np.abs(b).max()), 1e-6)
    scale = np.float32(min(1.0, 0.95 / top))
    out = folder / "ai"
    out.mkdir(exist_ok=True)
    import time
    tag = time.time_ns()
    for old in sorted(out.glob("*.mp3"))[:-10]:
        old.unlink(missing_ok=True)
    return [Path(save_audio(x * scale, sr, out / f"{tag}_{n}.mp3", "mp3")) for n, x in (("1", a), ("2", b))]
