"""작업 저장: 볼륨·좌우·끄기·이것만·악기와 내보내기 설정을 작업 폴더의 session.json 하나에 둔다.

볼륨·좌우·악기를 바꾼 일은 음표 편집과 한 줄로 되돌린다. 음표 편집은 undo 폴더에 1, 2, 3…으로 쌓이므로(score.py),
설정을 바꿀 때 "몇 번째 음표 편집 뒤였는지"(after)를 적어 두면 무엇이 더 나중 일인지 알 수 있다.
끄기·이것만은 들어 보려고 누르는 일이 많아 저장만 하고 되돌리기에는 넣지 않는다."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from . import effects

FILE = "session.json"
OLD_VOICES = "voices.json"  # 0.7.2까지는 악기만 따로 저장했다
KEYS = ("gain", "pan", "mute", "solo", "voice", "fx")
LOGGED = ("gain", "pan", "voice", "fx")
PLAIN = {"gain": 0.0, "pan": 0.0, "mute": False, "solo": False, "voice": "", "fx": {}}
STEPS = 100    # 기억하는 설정 변경 수
JOIN = 1.5     # 막대를 끄는 동안처럼 이 시간(초) 안에 같은 값을 또 바꾸면 한 번으로 친다
_lock = threading.RLock()


def _clean(v: dict) -> dict:
    """저장 파일이나 화면에서 온 값을 쓸 수 있는 값으로."""
    num = lambda k, lo, hi: round(min(max(float(v.get(k) or 0), lo), hi), 2)  # noqa: E731
    return {"gain": num("gain", -60, 24), "pan": num("pan", -1, 1), "mute": bool(v.get("mute")), "solo": bool(v.get("solo")), "voice": str(v.get("voice") or ""), "fx": effects.clean(v.get("fx"))}


def load(folder) -> dict:
    """{"tracks": {이름: 값}, "log": [설정 변경], "redo": [되돌린 설정 변경], "export": {...}}. 없거나 깨졌으면 처음 값."""
    s = {"tracks": {}, "log": [], "redo": [], "export": {}, "names": {}, "colors": {}, "order": [], "grid": 1.0}
    try:
        got = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))
        s["tracks"] = {str(k): _clean(v) for k, v in got["tracks"].items()}
        s["export"] = dict(got.get("export") or {})
        s["grid"] = min(max(float(got.get("grid", 1.0)), 0.0), 1.0)
        s["names"] = {str(k): "".join(c for c in str(v) if c.isprintable() or c == "\u200d") for k, v in (got.get("names") or {}).items()}
        s["colors"] = {str(k): v for k, v in (got.get("colors") or {}).items() if re.fullmatch("#[0-9a-fA-F]{6}", str(v))}
        s["order"] = [str(k) for k in got.get("order") or []]
        for k in ("log", "redo"):
            s[k] = [{"after": int(e["after"]), "at": float(e["at"]), "set": [[str(t), str(f), a, b] for t, f, a, b in e["set"] if f in LOGGED]} for e in got.get(k) or []]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        if not (Path(folder) / FILE).is_file():
            try:
                old = json.loads((Path(folder) / OLD_VOICES).read_text(encoding="utf-8"))
                s["tracks"] = {str(k): PLAIN | {"voice": str(v)} for k, v in old.items()}
            except (OSError, ValueError, AttributeError):
                pass
    return s


def _save(folder, s: dict) -> None:
    p = Path(folder) / FILE
    tmp = p.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, **s}, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())  # 바꿔치기한 뒤 전원이 나가도 빈 파일이 남지 않게
    for i in range(20):
        try:
            return os.replace(tmp, p)
        except PermissionError:  # 백신이나 다른 화면이 잠깐 읽는 중
            if i == 19:
                raise
            time.sleep(0.05)


def values(folder, names) -> dict[str, dict]:
    """트랙마다 저장된 값. 처음 보는 트랙은 처음 값."""
    t = load(folder)["tracks"]
    return {k: dict(t.get(k, PLAIN)) for k in names}


def _last(folder) -> int:
    from .score import _undo_dirs
    d = _undo_dirs(folder)
    return int(d[-1].name) if d else 0


def put(folder, new: dict[str, dict], log: bool = True) -> bool:
    """화면의 값을 저장한다. 바뀐 것이 없으면 아무것도 하지 않는다."""
    with _lock:
        s = load(folder)
        diff = []
        for k, v in new.items():
            was, v = s["tracks"].get(k, PLAIN), _clean(PLAIN | v)
            diff += [[k, f, was[f], v[f]] for f in KEYS if was[f] != v[f]]
            s["tracks"][k] = v
        if not diff:
            return False
        kept, now = [d for d in diff if d[1] in LOGGED], time.time()
        if kept and log:
            e, after = s["log"][-1] if s["log"] else None, _last(folder)
            if e and e["after"] == after and now - e["at"] < JOIN and not s["redo"] and [d[:2] for d in e["set"]] == [d[:2] for d in kept]:
                e["set"], e["at"] = [[*a[:3], b[3]] for a, b in zip(e["set"], kept)], now
            else:
                s["log"].append({"after": after, "at": now, "set": kept})
            s["log"], s["redo"] = s["log"][-STEPS:], []
        _save(folder, s)
        if kept and log:
            import shutil
            shutil.rmtree(Path(folder) / "redo", ignore_errors=True)  # 새로 바꿨으면 '다시 하기'할 것이 없다
        return True


def _top(s: dict, key: str, names) -> dict | None:
    """그 줄의 맨 위 변경. 지금 없는 트랙만 바꾼 것은 건너뛴다."""
    while s[key] and not any(d[0] in names and d[2] != d[3] for d in s[key][-1]["set"]):
        s[key].pop()
    return s[key][-1] if s[key] else None


def next_steps(stems, folder) -> tuple[str, str]:
    """(되돌릴 것, 다시 할 것). 값은 "set"(설정) · "note"(음표) · "merge"(트랙 합치기) · ""(없음)."""
    from .score import can_undo, can_redo
    s, note = load(folder), can_undo(stems, folder)
    e = _top(s, "log", stems)
    back = "set" if e and (not note or e["after"] >= _last(folder)) else note
    e, again = _top(s, "redo", stems), can_redo(stems, folder)
    first = min((int(d.name) for d in (Path(folder) / "redo").iterdir() if d.name.isdigit()), default=0) if again else 0
    return back, "set" if e and (not again or e["after"] < first) else again


def step(stems, folder, back: bool = True) -> dict[str, dict]:
    """마지막 설정 변경을 되돌리거나(back) 다시 한다 → 지금 값."""
    with _lock:
        s = load(folder)
        a, b = ("log", "redo") if back else ("redo", "log")
        if not _top(s, a, stems):
            raise ValueError("되돌릴 설정이 없어요." if back else "다시 할 설정이 없어요.")
        e = s[a].pop()
        for k, f, was, now in e["set"]:
            s["tracks"][k] = _clean(s["tracks"].get(k, PLAIN) | {f: was if back else now})
        e["at"] = 0.0  # 되돌린 뒤 곧바로 바꾼 것과 합쳐지지 않게
        s[b].append(e)
        _save(folder, s)
        return {k: dict(s["tracks"].get(k, PLAIN)) for k in stems}


def put_grid(folder, grid: float) -> None:
    """악기로 연주할 때 박자에 맞추는 정도(0~1)."""
    with _lock:
        s = load(folder)
        if s["grid"] != (grid := min(max(float(grid), 0.0), 1.0)):
            s["grid"] = grid
            _save(folder, s)


def _change(folder, how) -> None:
    with _lock:
        if (Path(folder) / FILE).is_file():
            s = load(folder)
            how(s)
            _save(folder, s)


def drop_redo(folder) -> None:
    """음표를 새로 고쳤다: 되돌려 둔 설정 변경은 더 이상 다시 할 수 없다."""
    if load(folder)["redo"]:
        _change(folder, lambda s: s.update(redo=[]))


def restart_log(folder) -> None:
    """음표 편집 기록이 처음부터 다시 시작된다. 그때까지의 설정 변경은 모두 그 앞의 일이다."""
    _change(folder, lambda s: s.update(redo=[], log=[e | {"after": 0} for e in s["log"]]))


def reset(folder, keep=()) -> None:
    """트랙 구성을 새로 만들었다: keep(새 악기 트랙) 말고는 트랙 값을 처음으로. 내보내기 설정은 둔다."""
    with _lock:
        s = load(folder)
        _save(folder, s | {k: {t: v for t, v in s[k].items() if t in keep} for k in ("tracks", "names", "colors")} | {"log": [], "redo": [], "order": []})


def hand_over(folder, new: dict[str, str | dict]) -> None:
    """{새 트랙: 값을 물려줄 예전 트랙 또는 처음 값}. 나눈 조각은 나누기 전 트랙과 같은 볼륨으로 들린다."""
    with _lock:
        s = load(folder)
        for k, old in new.items():
            s["tracks"][k] = _clean(PLAIN | old) if isinstance(old, dict) else dict(s["tracks"].get(old, PLAIN))
        _save(folder, s)


NAME = 40  # 트랙 이름의 최대 글자 수


def describe(folder, kind: str, new: dict[str, str]) -> None:
    """kind: "names"(이름) 또는 "colors"(색). 빈 값이면 처음으로 돌아간다. 화면에 보이는 것만 바뀌고 파일 이름은 그대로다."""
    with _lock:
        s = load(folder)
        for k, v in new.items():
            v = " ".join("".join(c if c.isprintable() or c.isspace() or c == "\u200d" else "" for c in str(v or "")).split())[:NAME]  # 안 보이는 글자는 XML을 깨뜨린다
            if kind == "colors" and v and not re.fullmatch("#[0-9a-fA-F]{6}", v):
                raise ValueError("쓸 수 없는 색이에요.")
            if v:
                s[kind][k] = v
            else:
                s[kind].pop(k, None)
        _save(folder, s)


def put_order(folder, names) -> None:
    with _lock:
        _save(folder, load(folder) | {"order": list(names)})


def arrange(folder, stems: dict) -> None:
    """stems를 저장해 둔 순서로 바꾼다. 순서를 정한 뒤에 생긴 트랙은 지금 바로 앞에 있는 트랙을 따라간다."""
    order = {k: i for i, k in enumerate(load(folder)["order"])}
    if not order:
        return
    at, rank = -1, {}
    for i, k in enumerate(stems):
        at = order.get(k, at)
        rank[k] = (at, i if k not in order else -1)
    left = dict(stems)
    stems.clear()
    stems.update({k: left[k] for k in sorted(left, key=rank.get)})


def put_export(folder, value: dict) -> None:
    with _lock:
        s = load(folder)
        if s["export"] != value:
            _save(folder, s | {"export": value})
