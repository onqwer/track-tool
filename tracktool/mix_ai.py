"""믹스 진단과 처방: 곡을 재서 전문가가 믹스한 곡들의 범위와 견주고, 벗어난 것만 고친다.

기준(assets/mix.json)은 MUSDB18-HQ 학습용 100곡의 악기별 소리에서 잰 분포다(tests/knowledge/measure_mix.py). 값은 곡마다 다르므로
가운데로 몰지 않는다: 10~90% 안이면 그 곡의 취향으로 보고 그대로 두고, 밖이면 범위의 가장자리까지만 옮긴다."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .remaster import lufs, tone
from .separate import BEATS, VOICE, root

ASSET = Path(__file__).parent / "assets" / "mix.json"
PARTS = ("vocals", "drums", "bass", "other")
PART_KO = {"vocals": "보컬", "drums": "드럼", "bass": "베이스", "other": "반주"}
BANDS = 40 * 2 ** (np.arange(25) / 3)   # remaster.tone과 같은 자리
AREAS = {"low": (40, 110), "mud": (180, 420), "mid": (500, 1300), "clear": (1700, 4300), "air": (6000, 10500)}
WINDOW = 3.0   # 짧은 동안의 크기(초)
RIDE = 1.0     # 자동화 점의 간격(초). 사이는 곧은 선으로 잇는다


def part_of(track: str) -> str:
    k = root(track)
    return "vocals" if k in VOICE else "drums" if k in BEATS else "bass" if k in ("bass", "double-bass") else "other"


def _rms(x: np.ndarray, sr: int, sec: float) -> np.ndarray:
    """sec초마다의 크기(dB)."""
    n = max(int(sec * sr), 1)
    m = x.shape[1] // n
    if not m:
        return np.array([-120.0])
    return 10 * np.log10((x[:, :m * n].reshape(x.shape[0], m, n) ** 2).mean((0, 2), dtype=np.float64) + 1e-12)


def area(curve: np.ndarray, name: str) -> float:
    lo, hi = AREAS[name]
    return float(curve[(BANDS >= lo) & (BANDS <= hi)].mean())


def measure(parts: dict[str, np.ndarray], sr: int) -> dict[str, float]:
    """부분(보컬·드럼·베이스·반주)마다 잰 값. 모두 전체 크기와 상관없는 상대값(dB)이다."""
    whole = sum(parts.values())
    all_lufs, out = lufs(whole, sr), {}
    curve = tone(whole, sr)[1]
    out |= {f"mix.{a}": area(curve, a) for a in AREAS}
    for k, x in parts.items():
        own = lufs(x, sr)
        if own < all_lufs - 30:   # 거의 쉬는 부분은 재지 않는다
            continue
        if len(parts) > 1:   # 혼자면 견줄 데가 없다
            out[f"{k}.level"] = own - all_lufs
        c = tone(x, sr)[1]
        out |= {f"{k}.{a}": area(c, a) for a in AREAS}
        e = (x.astype(np.float64) ** 2).sum(1) + 1e-12
        out[f"{k}.side"] = float(10 * np.log10(e[1] / e[0]))   # 오른쪽이 크면 +
    if "vocals.level" in out and len(parts) > 1:
        v, b = _rms(parts["vocals"], sr, WINDOW), _rms(whole - parts["vocals"], sr, WINDOW)
        on = v > np.percentile(v, 90) - 15
        gap = (v - b)[on & (b > -60)]
        if len(gap) >= 5:
            out["vocals.over"] = float(np.median(gap))               # 노래하는 동안 반주보다 얼마나 큰가
            out["vocals.uneven"] = float(np.percentile(gap, 90) - np.percentile(gap, 10))   # 그 차이가 얼마나 들쭉날쭉한가
    return out


def usual() -> dict[str, list[float]]:
    """{값 이름: [5, 10, 25, 50, 75, 90, 95%]}"""
    return json.loads(ASSET.read_text(encoding="utf-8"))["usual"]


# ── 처방 ─────────────────────────────────────────────────────────────
CHECK = ("vocals.over", "drums.level", "bass.level", "other.level", "vocals.mud", "vocals.clear", "other.mud", "bass.low", "drums.clear",
         "vocals.side", "drums.side", "bass.side", "vocals.uneven")   # 말이 없을 때 살피는 것
EQ = {"low": ("low", None), "mud": ("mid", 280), "mid": ("mid", 800), "clear": ("mid", 2700), "air": ("high", None)}
MOST = {"gain": 9.0, "eq": 6.0}   # 한 번에 옮기는 한도(dB) — 안전값
# 사용자의 말 → (어느 부분의 어떤 값, 방향). 부분이 "mix"면 줄일 때는 그 음역을 가장 많이 내는 부분을, 키울 때는 그 음역이 가장 모자란 부분을 고친다
WISHES = {
    "vocal_up": ("vocals.over", 1, "보컬이 묻힘"), "vocal_down": ("vocals.over", -1, "보컬만 튐"), "vocal_even": ("vocals.uneven", -1, "보컬 크기가 들쭉날쭉함"),
    "vocal_clear": ("vocals.clear", 1, "보컬이 또렷하지 않음"), "vocal_soft": ("vocals.clear", -1, "보컬이 날카로움"),
    "drums_up": ("drums.level", 1, "드럼이 약함"), "drums_down": ("drums.level", -1, "드럼이 시끄러움"),
    "bass_up": ("bass.level", 1, "베이스가 약함"), "bass_down": ("bass.level", -1, "베이스가 과함"),
    "band_down": ("other.level", -1, "반주가 시끄러움"), "band_up": ("other.level", 1, "반주가 약함"),
    "less_mud": ("mix.mud", -1, "답답하고 웅웅거림"), "less_harsh": ("mix.clear", -1, "날카롭고 귀가 아픔"), "brighter": ("mix.air", 1, "먹먹하고 어두움"),
    "more_low": ("mix.low", 1, "저음이 허전함"), "less_low": ("mix.low", -1, "저음이 과함"),
}


def aim(now: float, span: list[float], way: int) -> float:
    """사용자가 방향을 말했을 때의 목표: 전문가 곡들의 분포에서 지금보다 그 방향의 다음 자리(가운데 → 25·75% → 10·90% → 5·95%)."""
    steps = [v for v in (span[3:] if way > 0 else span[3::-1]) if (v - now) * way >= 1.0]
    return steps[0] if steps else now


def _load(parts: dict[str, np.ndarray], gain: dict[str, float]) -> dict[str, np.ndarray]:
    return {k: x * np.float32(10 ** (gain.get(k, 0.0) / 20)) for k, x in parts.items()}


def _weight(parts: dict[str, np.ndarray], sr: int, where: str) -> str:
    """그 음역의 소리를 가장 많이 내는 부분."""
    from scipy.signal import butter, sosfilt
    sos = butter(2, AREAS[where], "band", fs=sr, output="sos")
    return max(parts, key=lambda k: float((sosfilt(sos, parts[k].mean(0)) ** 2).sum()))


def _short(now: dict[str, float], spans: dict, where: str) -> str | None:
    """그 음역이 전문가 곡의 가운데보다 가장 모자란 부분. 저음은 저음을 맡는 베이스와 드럼에서만 찾는다."""
    who = [k for k in (("bass", "drums") if where == "low" else PARTS) if f"{k}.{where}" in now]
    return min(who, key=lambda k: now[f"{k}.{where}"] - spans[f"{k}.{where}"][3]) if who else None


def find(now: dict[str, float], wishes=(), spans: dict | None = None) -> list[dict]:
    """잰 값에서 고칠 것 [{"what", "now", "to", "why"}]. 말한 것은 그 방향으로, 말이 없으면 전문가 곡의 5~95% 밖인 것만."""
    spans, out = spans or usual(), []
    for w in wishes:
        what, way, why = WISHES[w]
        if what in now:
            to = aim(now[what], spans[what], way)
            out.append({"what": what, "now": now[what], "to": to, "why": why, "asked": True})
    if not wishes:
        for what in CHECK:
            if what in now and what in spans:
                lo, hi = spans[what][0], spans[what][-1]
                if what == "vocals.uneven":
                    lo = -np.inf
                if not lo <= now[what] <= hi:
                    out.append({"what": what, "now": now[what], "to": hi if now[what] > hi else lo, "why": "", "asked": False})
    return [f for f in out if f["asked"] or abs(f["to"] - f["now"]) >= 0.5]


def prescribe(parts: dict[str, np.ndarray], sr: int, wishes=(), spans: dict | None = None) -> dict:
    """→ {"found": 고칠 것, "gain": {부분: dB}, "eq": {부분: {fx 값}}, "pan": {부분: 값}, "ride": [[초, dB]], "now", "after"}"""
    spans = spans or usual()
    now = measure(parts, sr)
    found = find(now, wishes, spans)
    got: dict = {"found": found, "gain": {}, "eq": {}, "pan": {}, "ride": [], "now": now}
    for f in found:
        k, what = f["what"].split(".")
        need = f["to"] - f["now"]
        if what in EQ:
            who = k if k != "mix" else _weight(parts, sr, what) if need < 0 else _short(now, spans, what) or _weight(parts, sr, what)
            f["who"] = who
            field, freq = EQ[what]
            db = float(np.clip(need, -MOST["eq"], MOST["eq"]))
            put = got["eq"].setdefault(who, {})
            if field == "mid" and "mid" in put and abs(put["mid"]) >= abs(db):
                continue   # 가운데 EQ는 하나뿐이라 더 크게 어긋난 것을 고친다
            put[field] = round(db, 1)
            if freq:
                put["midf"] = freq
        elif what in ("level", "over"):
            got["gain"][k] = 0.0
        elif what == "side":
            r = 10 ** (need / 20)
            got["pan"][k] = round(float(np.clip(1 - 1 / r if r > 1 else r - 1, -1, 1)), 2)
        elif what == "uneven":
            got["ride"] = ride_points(parts, sr, f["to"])
    # 크기는 서로 얽혀 있어 실제로 더해 보고 다시 재며 맞춘다
    want = {f["what"]: f["to"] for f in found if f["what"].split(".")[1] in ("level", "over")}
    for _ in range(4):
        if not want:
            break
        made = levels(_load(parts, got["gain"]), sr)
        for what, to in want.items():
            k = what.split(".")[0]
            got["gain"][k] = float(np.clip(got["gain"][k] + to - made.get(what, to), -MOST["gain"], MOST["gain"]))
    got["gain"] = {k: round(v, 1) for k, v in got["gain"].items() if abs(v) >= 0.3}
    return got


def levels(parts: dict[str, np.ndarray], sr: int) -> dict[str, float]:
    """measure 가운데 크기만(빠르게)."""
    whole = sum(parts.values())
    base = lufs(whole, sr)
    out = {f"{k}.level": lufs(x, sr) - base for k, x in parts.items()}
    if "vocals" in parts and len(parts) > 1:
        v, b = _rms(parts["vocals"], sr, WINDOW), _rms(whole - parts["vocals"], sr, WINDOW)
        gap = (v - b)[(v > np.percentile(v, 90) - 15) & (b > -60)]
        if len(gap) >= 5:
            out["vocals.over"] = float(np.median(gap))
    return out


def ride_points(parts: dict[str, np.ndarray], sr: int, to: float) -> list[list[float]]:
    """보컬이 반주에 비해 작아지고 커지는 것을 따라가며 잡는 볼륨 자동화. to: 남길 들쭉날쭉함(dB).
    조용히 부른 것까지 평평하게 만들지 않도록 차이를 to/지금 비율로만 줄인다."""
    whole = sum(parts.values())
    v, b = _rms(parts["vocals"], sr, RIDE), _rms(whole - parts["vocals"], sr, RIDE)
    on = (v > np.percentile(v, 90) - 15) & (b > -60)
    if on.sum() < 5:
        return []
    gap = v - b
    mid = float(np.median(gap[on]))
    spread = float(np.percentile(gap[on], 90) - np.percentile(gap[on], 10))
    keep = min(to / max(spread, 1e-6), 1.0)
    t = (np.arange(len(v)) + 0.5) * RIDE
    g = np.interp(t, t[on], np.clip((mid - gap[on]) * (1 - keep), -6, 6))
    return [[round(float(a), 2), round(float(x), 1)] for a, x in zip(t, g)]


def treat(parts: dict[str, np.ndarray], sr: int, plan: dict) -> dict[str, np.ndarray]:
    """처방대로 고친 소리(다시 재고 들려줄 때)."""
    from . import effects
    out = {}
    for k, x in parts.items():
        y = effects.apply(x, sr, plan["eq"].get(k))
        if k == "vocals" and plan["ride"]:
            y = effects.ride(y, sr, {"gain": plan["ride"]})
        p = plan["pan"].get(k, 0.0)
        g = 10 ** (plan["gain"].get(k, 0.0) / 20)
        out[k] = y * np.array([[g * min(1, 1 - p)], [g * min(1, 1 + p)]], np.float32)
    return out
