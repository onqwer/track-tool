"""구간 편집: 곡 전체나 고른 트랙의 한 구간을 빼고, 되풀이하고, 복사해 붙이고, 옮긴다.

편집은 "원래 소리의 몇 번째 샘플부터 몇 개를 차례로 놓는가"라는 목록 [(시작 | None, 길이)]로 정한다. None은 무음이다.
그 목록 하나로 소리·음표·박·화음·표시를 함께 옮기므로 서로 어긋나지 않는다. 이어지는 조각은 비트까지 그대로 옮기고,
끊긴 이음매만 FADE초 겹친다. 겹치는 곳은 이음매 앞쪽이라 새 구간의 첫소리(치는 순간)는 깎이지 않는다."""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio_io import load_audio, save_audio, to_stereo

FADE = 0.005
EDGE = 0.002    # 박·음표 시각은 0.001초로 반올림되어 있어, 경계에 걸친 것은 이만큼 너그럽게 본다
EARLY = 0.06    # 구간보다 이만큼 먼저 시작한 음까지는 그 구간의 음으로 본다(사람은 박보다 조금 먼저 치기도 한다)
SPARE = 500     # 구간을 고친 뒤에도 남겨 둘 디스크(MB)
Runs = list[tuple[int | None, int]]


def tidy_runs(runs) -> Runs:
    """길이 0인 조각을 버리고 이어지는 조각을 하나로."""
    out: Runs = []
    for s, n in runs:
        if n <= 0:
            continue
        if out and (out[-1][0] is None) == (s is None) and (s is None or out[-1][0] + out[-1][1] == s):
            out[-1] = (out[-1][0], out[-1][1] + n)
        else:
            out.append((s, n))
    return out


def part_of(runs: Runs, a: int, n: int) -> Runs:
    """runs가 만든 소리에서 a부터 n개. 끝을 넘으면 무음."""
    out, at, end = [], 0, a + n
    for s, m in runs:
        lo, hi = max(a, at), min(end, at + m)
        if hi > lo:
            out.append((None if s is None else s + lo - at, hi - lo))
        at += m
    return out + [(None, end - max(at, a))] if end > at else out


def compose(old: Runs, new: Runs) -> Runs:
    """old로 만든 소리를 다시 new로 고친 결과를 처음 소리에서 곧바로 만드는 목록."""
    return tidy_runs(x for s, n in new for x in ([(None, n)] if s is None else part_of(old, s, n)))


def plan(op: str, n: int, a: int, b: int, at: int = 0, times: int = 1, whole: bool = True) -> Runs:
    """길이 n인 소리의 [a, b)에 op를 한 목록. whole이면 곡 전체(길이가 바뀜), 아니면 트랙만(길이 그대로, 놓는 자리를 덮어씀)."""
    size, all_ = b - a, [(0, n)]
    if op == "cut":
        return tidy_runs(part_of(all_, 0, a) + ([] if whole else [(None, size)]) + part_of(all_, b, n - b))
    if op == "blank":  # 구간 앞에 그 길이만큼 빈 자리
        return tidy_runs(part_of(all_, 0, a) + [(None, size)] + part_of(all_, a, n - a))
    if op == "repeat":
        op, at = "copy", b
    if op not in ("copy", "move"):
        raise ValueError("알 수 없는 구간 편집이에요.")
    piece = [(a, size)] * times
    if whole:
        if op == "copy":
            return tidy_runs(part_of(all_, 0, at) + piece + part_of(all_, at, n - at))
        if a < at < b:
            raise ValueError("옮길 구간 안으로는 옮길 수 없어요.")
        rest = plan("cut", n, a, b)
        to = at if at <= a else at - size
        return tidy_runs(part_of(rest, 0, to) + piece + part_of(rest, to, n - size - to))
    base = plan("cut", n, a, b, whole=False) if op == "move" else all_
    end = min(at + size * times, n)
    return tidy_runs(part_of(base, 0, at) + part_of(piece, 0, end - at) + part_of(base, end, n - end))


def render(x: np.ndarray, runs: Runs, sr: int) -> np.ndarray:
    """목록대로 이어 붙인 소리. x는 (채널, 샘플)."""
    n, out, at, f = x.shape[1], np.zeros((x.shape[0], sum(m for _, m in runs)), np.float32), 0, int(FADE * sr)
    for i, (s, m) in enumerate(runs):
        if s is not None:
            out[:, at:at + m] = x[:, s:s + m]
        end = at + m
        nxt = runs[i + 1][0] if i + 1 < len(runs) else -1
        if nxt == -1:
            if s is not None and s + m < n:  # 곡의 새 끝
                k = min(f, m)
                out[:, end - k:end] *= _down(k)
        else:
            k = min(f, m)
            out[:, end - k:end] *= _down(k)
            if nxt is not None:
                lead = x[:, max(nxt - k, 0):nxt]
                if lead.shape[1]:
                    out[:, end - lead.shape[1]:end] += lead * (1 - _down(k))[k - lead.shape[1]:]
        at = end
    if runs and runs[0][0]:  # 곡의 새 처음: 치는 순간을 깎지 않게 아주 짧게
        k = min(int(0.001 * sr), out.shape[1])
        out[:, :k] *= 1 - _down(k)
    return out


def _down(k: int) -> np.ndarray:
    return (0.5 + 0.5 * np.cos(np.pi * (np.arange(k) + 0.5) / max(k, 1))).astype(np.float32)


def _pieces(runs: Runs, sr: int):
    """(원래 시작 | None, 길이, 새 시작) — 모두 초."""
    at = 0
    for s, m in runs:
        yield (None if s is None else s / sr), m / sr, at / sr
        at += m


def move_points(times, runs: Runs, sr: int) -> list[tuple[float, int]]:
    """시각들 → [(새 시각, 원래 번호)]"""
    return [(to + t - s, i) for s, m, to in _pieces(runs, sr) if s is not None
            for i, t in enumerate(times) if s - EDGE <= t < s + m - EDGE]


def move_notes(notes: list[dict], runs: Runs, sr: int, clip=None) -> list[dict]:
    """음표들을 목록대로. 시작이 잘려 나간 음은 버리고(다시 친 음이 아니다), 끝이 잘린 음은 짧아진다.
    clip(음표)는 옮긴 드럼 타격의 조각 길이(초): 조각이 온전히 남지 않으면 조각 정보를 버린다."""
    out = []
    for s, m, to in _pieces(runs, sr):
        if s is None:
            continue
        for n in notes:
            late = n["s"] - s
            if not -EARLY < late < m - (EARLY if s + m < n["e"] else EDGE):
                continue
            a, e = max(late, 0.0), min(n["e"] - s, m)
            if e - a < 0.02:
                continue
            new = {**n, "s": round(to + a, 3), "e": round(to + e, 3)}
            if n.get("w") and clip and (late < 0.02 or late + clip(n) > m - FADE):
                new.pop("w")
            out.append(new)
    return sorted(out, key=lambda n: (n["s"], n["p"]))


def move_chords(chords: list[dict], runs: Runs, sr: int) -> list[dict]:
    out: list[dict] = []
    for s, m, to in _pieces(runs, sr):
        for c in chords if s is not None else ():
            a, e = max(c["s"], s), min(c["e"], s + m)
            if e - a < 0.05:
                continue
            a, e = round(to + a - s, 3), round(to + e - s, 3)
            if out and out[-1]["n"] == c["n"] and abs(out[-1]["e"] - a) < EDGE:
                out[-1]["e"] = e
            else:
                out.append({**c, "s": a, "e": e})
    return out


def move_beats(beats: list[float], bar: int, runs: Runs, sr: int, meter: int = 4) -> tuple[list[float], int]:
    """(박, 마디 첫 박 번호). 빈 자리에는 곡의 빠르기로 박을 채운다. 마디 줄은 가장 많은 첫 박이 제자리에 오게 한다."""
    if len(beats) < 2:
        return [round(t, 3) for t, _ in move_points(beats, runs, sr)], bar
    step = float(np.median(np.diff(beats)))
    got = [(t, (i - bar) % meter == 0) for t, i in move_points(beats, runs, sr)]
    for s, m, to in _pieces(runs, sr):
        if s is None:
            got += [(to + i * step, None) for i in range(int(round(m / step)))]
    out: list[tuple] = []
    for t, first in sorted(got, key=lambda x: x[0]):
        if not out or t - out[-1][0] > 0.4 * step:
            out.append((t, first))
    votes = [sum(first is True for i, (_, first) in enumerate(out) if i % meter == k) for k in range(meter)]
    return [round(t, 3) for t, _ in out], int(np.argmax(votes)) if any(votes) else 0


def _length(stems) -> tuple[int, int]:
    got = {(i.frames, i.samplerate) for i in (sf.info(str(p)) for p in stems.values())}
    if len(got) != 1:
        raise ValueError("길이나 샘플레이트가 다른 트랙이 섞여 있어서 구간을 고칠 수 없어요.")
    return got.pop()


def runs_of(score: dict, track: str) -> Runs | None:
    """분리 원자료(raw)를 지금 트랙과 같은 시간으로 옮기는 목록. 구간을 고친 적이 없으면 None."""
    got = (score.get("runs") or {}).get(track) or score.get("time")
    return [(s, n) for s, n in got] if got else None


def edit_part(stems: dict, folder, op: str, start: float, end: float, at: float = 0.0, times: int = 1, names: list[str] | None = None,
              keep: list[tuple[float, float]] | None = None) -> dict:
    """keep을 주면 그 구간들(초)만 차례로 이어 남긴다(곡 전체, 한 번에 되돌린다). 아니면 [start, end)초를 고친다. names가 없으면 곡 전체(음표·박·화음·표시가 함께 움직인다), 있으면 그 트랙들만."""
    from . import score as S
    score = S._open(stems, folder)
    n, sr = _length(stems)
    a, b, to = (min(max(int(round(float(t) * sr)), 0), n) for t in (start, end, at))
    if keep is None and b - a < int(0.05 * sr):
        raise ValueError("고칠 구간이 너무 짧아요. 반복 구간을 먼저 고르세요.")
    whole, times = names is None, min(max(int(times), 1), 16)
    on = list(stems) if whole else [k for k in stems if k in names]
    if not on:
        raise ValueError("구간을 고칠 트랙을 왼쪽에서 골라 주세요.")
    if not whole and op == "blank":
        raise ValueError("빈 자리는 곡 전체에만 넣을 수 있어요.")
    if not whole and op in ("copy", "repeat") and (b if op == "repeat" else to) >= n:
        raise ValueError("곡이 끝난 뒤에는 붙일 수 없어요.")
    if keep is not None:
        cut = [(min(max(int(round(x * sr)), 0), n), min(max(int(round(y * sr)), 0), n)) for x, y in keep]
        runs = tidy_runs([(x, y - x) for x, y in cut if y > x])
    else:
        runs = plan(op, n, a, b, to, 1 if op == "move" else times, whole)  # 옮기기는 늘 한 번이다
    size = sum(m for _, m in runs)
    if size < sr // 10:
        raise ValueError("곡 전체를 뺄 수는 없어요.")
    if size > 3600 * sr:
        raise ValueError("한 시간이 넘는 곡은 만들 수 없어요.")
    if runs == [(0, n)]:
        raise ValueError("바뀌는 것이 없어요.")
    need, free = size * 8 * len(on) / 2 ** 30 + SPARE / 1024, shutil.disk_usage(folder).free / 2 ** 30
    if free < need:
        raise ValueError(f"PC의 디스크가 모자라요. {need:.1f}GB가 비어 있어야 하는데 {free:.1f}GB 남았어요.")
    parts = {k: Path(str(stems[k]) + ".part") for k in on}

    def work(k):
        y = render(to_stereo(load_audio(stems[k])[0]), runs, sr)
        save_audio(y, sr, parts[k], "float")
        return S._peaks(y.mean(0), sr)
    try:
        with ThreadPoolExecutor(3) as ex:
            score["peaks"].update(zip(on, ex.map(work, on)))
        _follow(score, on, whole, runs, n, sr, size, folder)
        return S._save(score, stems, folder, parts)
    finally:
        for p in parts.values():
            p.unlink(missing_ok=True)


def _follow(score: dict, on: list[str], whole: bool, runs: Runs, n: int, sr: int, size: int, folder) -> None:
    """옮긴 소리를 따라 음표·자동화·박·화음·표시를 고친다."""
    def clip(note):
        try:
            i = sf.info(str(Path(folder) / "hits" / note["w"]))
            return i.frames / i.samplerate
        except (OSError, sf.LibsndfileError):
            return 1e9
    for key in ("notes", "maybe"):
        old = score.get(key) or []
        score[key] = [x for x in old if x["t"] not in on] + move_notes([x for x in old if x["t"] in on], runs, sr, clip)
    if score.get("auto"):
        from .effects import move_points as move_auto
        score["auto"] |= {k: {q: move_auto(p, runs, sr) for q, p in v.items()} for k, v in score["auto"].items() if k in on}
    was = {k: runs_of(score, k) or [(0, n)] for k in on}
    if whole:
        score["beats"], score["bar"] = move_beats(score["beats"], score["bar"], runs, sr, score.get("meter") or 4)
        if score.get("found"):
            f = score["found"]
            f["beats"], f["bar"] = move_beats(f["beats"], f["bar"], runs, sr, f.get("meter") or 4)
        for key in ("chords", "easy", "keys"):
            if key in score:  # 조(keys)가 없는 예전 노트는 그대로 둔다
                score[key] = move_chords(score[key], runs, sr)
        if "keys" in score:  # 곡 전체의 조도 남은 구간에서 다시 고른다. 남은 조가 없으면 둘 다 빼서 악보가 음으로 어림하게 한다
            from .score import key_fields
            kept = score.pop("keys")
            score.pop("key", None)
            score.update(key_fields(kept))
        marks = score.get("marks") or []
        score["marks"] = [{**marks[i], "s": round(t, 3)} for t, i in move_points([m["s"] for m in marks], runs, sr)]
        score["seconds"] = round(size / sr, 3)
        score["time"] = compose([(s, m) for s, m in score.get("time") or [(0, n)]], runs)
        score["runs"] = {k: compose(was[k], runs) for k in score.get("runs") or {} if k in was}
    else:
        score["runs"] = {**(score.get("runs") or {}), **{k: compose(was[k], runs) for k in on}}


def _stretch_points(points: list, a: float, b: float, stop: float, rate: float) -> list:
    """늘인 구간을 따라 자동화 점을 옮긴다. 구간 앞과, 덮인 뒤의 곡선은 그대로다."""
    if not points:
        return points
    p = np.array(points, float)
    at = lambda t: float(np.interp(t, p[:, 0], p[:, 1]))  # noqa: E731
    end = min(a + (b - a) * rate, stop)
    out = [q for q in p.tolist() if q[0] < a] + [[a, at(a)]]
    out += [[a + (t - a) * rate, v] for t, v in p.tolist() if a < t < b and a + (t - a) * rate < end - 0.001]
    out += [[end - 0.001, at(a + (end - 0.001 - a) / rate)]] + [[max(end, b), at(max(end, b))]] + [q for q in p.tolist() if q[0] > max(end, b)]
    keep = [q for i, q in enumerate(out) if i in (0, len(out) - 1) or not (abs(out[i - 1][1] - q[1]) < 1e-6 and abs(out[i + 1][1] - q[1]) < 1e-6)]
    return [[round(t, 3), round(v, 3)] for t, v in keep]


def stretch_part(stems: dict, folder, start: float, end: float, size: float, names: list[str]) -> dict:
    """고른 트랙의 [start, end)초를 size초로 늘이거나 줄인다. 타점은 그대로 옮기고 사이만 늘인다. 늘어난 만큼 뒤를 덮고, 줄면 빈다."""
    from . import flex, score as S
    score, on = S._open(stems, folder), [k for k in stems if k in (names or [])]
    n, sr = _length(stems)
    a, b = (min(max(int(round(float(t) * sr)), 0), n) for t in (start, end))
    m = int(round(float(size) * sr))
    if not on:
        raise ValueError("늘일 트랙을 왼쪽에서 골라 주세요.")
    if b - a < sr // 10 or not 0.5 <= m / max(b - a, 1) <= 2:
        raise ValueError("구간은 절반에서 두 배까지만 늘이거나 줄일 수 있어요.")
    stop, made, new = min(a + m, n), score.get("made", []), {}
    for k in on:
        x = to_stereo(load_audio(stems[k])[0])
        hits = sorted({round(q["s"] - a / sr, 3) for q in score["notes"] if q["t"] == k and a / sr - EDGE <= q["s"] < b / sr - 0.02})
        runs = plan("cut", n, a, b, whole=False)
        y = render(x, runs, sr)
        if k not in made:
            part, f = flex.stretch(x[:, a:b], sr, m, [max(h, 0) for h in hits]), int(FADE * sr)
            part[:, -f:] *= _down(f)
            y[:, stop:] = x[:, stop:] if stop > b else y[:, stop:]
            y[:, a:stop] = part[:, :stop - a]
        new[k] = y
        rate = m / (b - a)
        for key in ("notes", "maybe"):
            keep = []
            for q in score.get(key) or []:
                if q["t"] != k:
                    keep.append(q)
                elif a / sr - EDGE <= q["s"] < b / sr - EDGE:
                    s = a / sr + (q["s"] - a / sr) * rate
                    if s < stop / sr - 0.02:
                        keep.append({u: v for u, v in q.items() if u != "w"} | {"s": round(s, 3), "e": round(min(a / sr + (min(q["e"], b / sr) - a / sr) * rate, stop / sr), 3)})
                elif q["s"] < a / sr or q["s"] >= stop / sr - EDGE:
                    keep.append(q | {"e": min(q["e"], round(a / sr, 3))} if q["s"] < a / sr < q["e"] else q)
            score[key] = keep
        if (score.get("auto") or {}).get(k):
            score["auto"] = score["auto"] | {k: {w: _stretch_points(p, a / sr, b / sr, stop / sr, rate) for w, p in score["auto"][k].items()}}
        # 늘인 곳은 원자료로 되짚을 수 없다
        score["runs"] = {**(score.get("runs") or {}), k: compose(runs_of(score, k) or [(0, n)], tidy_runs([(0, a), (None, stop - a)] + (part_of([(0, n)], stop, n - stop) if stop > b else [(None, b - stop)] + part_of([(0, n)], b, n - b))))}
    return S._replace(score, stems, folder, new, sr)


def again(stems: dict, folder) -> dict | None:
    """트랙 구성을 원자료에서 새로 만든 뒤, 곡 전체에 했던 구간 편집을 새 트랙에도 똑같이 한다."""
    try:
        old = json.loads((Path(folder) / "score.json").read_text(encoding="utf-8"))
        runs = [(s, int(n)) for s, n in old.get("time") or []]
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    if not runs:
        return None
    for p in stems.values():
        x, sr = load_audio(p)
        save_audio(render(to_stereo(x), runs, sr), sr, p, "float")
    return old


NAME = 24


def set_marks(stems: dict, folder, marks: list[dict]) -> dict:
    """표시(구간 이름)를 통째로 바꾼다. 소리는 그대로이고 되돌릴 수 있다."""
    from . import score as S
    score = S._open(stems, folder)
    new = {}
    for m in marks:
        s, name = round(min(max(float(m["s"]), 0.0), score["seconds"]), 3), " ".join(str(m["n"]).split())[:NAME]
        if name:
            new[s] = {"s": s, "n": name}
    score["marks"] = [new[s] for s in sorted(new)][:200]
    return S._save(score, stems, folder, {})
