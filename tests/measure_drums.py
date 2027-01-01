"""드럼 타점 채점: 앱(tracktool/drums.py의 find_hits)이 나눈 드럼 소리에서 타점을 얼마나 맞게 찾는지 악기마다 잰다(N1).

python tests/measure_drums.py 나눈소리폴더 정답폴더 [--each] [--json 결과.json]
python tests/measure_drums.py --hits 타점폴더 정답폴더 [--each] [--json 결과.json]
- --hits: 소리 대신 다른 방법(tests/run_adtof.py 등)이 찾은 타점을 잰다. 타점폴더에 곡마다 "곡 이름.txt", 한 줄은 정답과 같은
  "시각<탭>이름"(이름은 아래 표의 것). 이때는 심벌·그 밖도 낸 것을 그대로 센다.
- 나눈소리폴더: 곡마다 하위 폴더 하나. 그 안에 kick·snare·hh·toms 소리(.wav 또는 .flac). 없는 악기는 앱이 아무것도
  내지 않은 것으로 센다(정답은 모두 놓침).
- 정답폴더: MDB Drums의 annotations 폴더(안에 subclass/가 있으면 그것을, 없으면 class/를 쓴다) 또는 글자 파일이 든 폴더.
  파일 이름 "MusicDelta_Rock_subclass.txt"의 곡 이름은 "MusicDelta_Rock"이고, 나눈소리폴더의 하위 폴더 이름과 같아야 한다.
  한 줄은 "시각<탭>이름"(앞뒤 빈칸은 있어도 된다).
- 맞음: 시작이 50ms 안이고 한 타격에 하나씩 짝지은 것(같은 악기끼리). 20ms 기준도 함께 낸다.
- 낸 것 가운데 맞은 비율(P), 정답 가운데 찾은 비율(R), F1, 놓친 수, 헛것 수. 곡을 모두 합쳐 센다.
- 앱이 찾지 않는 악기(심벌, 그 밖의 타악기)도 빼지 않는다. 낸 것이 0이라 모두 놓침으로 센다.
- 소리와 정답 파일은 저장소에 올리지 않는다(MDB Drums는 CC BY-NC-SA 4.0). 곡 이름은 --each일 때만 번호로 찍는다.

이름을 묶은 표(MDB Drums 논문 Southall 외 2017의 이름. subclass 21개와 class 6개):
| 묶음 | subclass 이름 | class 이름 |
|---|---|---|
| kick 킥 | KD | KD |
| snare 스네어 | SD, SDB(브러시), SDD(드래그), SDF(플램), SDG(고스트), SDNS(스네어 줄 없음), SST(사이드 스틱) | SD |
| hh 하이햇 | CHH(닫힘), OHH(열림), PHH(페달) | HH |
| toms 탐 | HIT, MHT, HFT, LFT | TT |
| cymbal 심벌 | RDC(라이드), RDB(라이드 벨), CRC(크래시), CHC(차이나), SPC(스플래시) | CY |
| other 그 밖 | TMB(탬버린), 표에 없는 이름 | OT |
- SST(사이드 스틱)는 스네어를 치는 것이라 스네어에 넣었다. MDB의 class 파일은 SST와 TMB를 OT로 묶으므로 subclass와
  class의 스네어 수가 SST 수(38)만큼 다르다. 그래서 subclass를 먼저 쓴다.
- 표에 없는 이름은 버리지 않고 other로 세며, 그 이름을 따로 찍는다."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FOUND = ("kick", "snare", "hh", "toms")      # 앱이 찾는 악기(drums.PITCH와 같은 이름)
GROUPS = FOUND + ("cymbal", "other")
TOLS = (0.05, 0.02)
NAMES = {"kick": "킥", "snare": "스네어", "hh": "하이햇", "toms": "탐", "cymbal": "심벌", "other": "그 밖", "all": "전체"}
GROUP = {"KD": "kick", "SD": "snare", "SDB": "snare", "SDD": "snare", "SDF": "snare", "SDG": "snare", "SDNS": "snare", "SST": "snare",
         "HH": "hh", "CHH": "hh", "OHH": "hh", "PHH": "hh",
         "TT": "toms", "HIT": "toms", "MHT": "toms", "HFT": "toms", "LFT": "toms",
         "CY": "cymbal", "RDC": "cymbal", "RDB": "cymbal", "CRC": "cymbal", "CHC": "cymbal", "SPC": "cymbal",
         "OT": "other", "TMB": "other"}
SOUND = (".wav", ".flac")
EPS = 1e-9  # 50ms와 20ms 경계의 값은 맞음으로 센다(소수 오차 때문에 놓치지 않게)


def read_truth(path) -> tuple[dict[str, list[float]], Counter]:
    """정답 글자 파일 → ({묶음: [시각]}, 표에 없던 이름의 수)"""
    out: dict[str, list[float]] = {g: [] for g in GROUPS}
    unknown: Counter = Counter()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        t, name = float(parts[0]), parts[1].upper()
        g = GROUP.get(name)
        if g is None:
            unknown[name] += 1
            g = "other"
        out[g].append(t)
    return {g: sorted(v) for g, v in out.items()}, unknown


def match(est, ref, tol: float) -> int:
    """한 타격에 하나씩 짝지은 수. 시각을 늘어놓고 앞에서부터 짝지으면 짝의 수가 가장 많아진다(창 너비가 모두 같으므로)."""
    est, ref = sorted(est), sorted(ref)
    i = j = n = 0
    while i < len(est) and j < len(ref):
        d = est[i] - ref[j]
        if abs(d) <= tol + EPS:
            n, i, j = n + 1, i + 1, j + 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return n


def count(est: dict[str, list[float]], ref: dict[str, list[float]], tol: float) -> dict[str, dict[str, int]]:
    """{묶음: {hit, est, ref}}. 정답 쪽 묶음은 모두 센다(앱이 내지 않는 악기 포함)."""
    out = {}
    for g in GROUPS:
        e, r = est.get(g, []), ref.get(g, [])
        out[g] = {"hit": match(e, r, tol), "est": len(e), "ref": len(r)}
    return out


def add(total: dict, part: dict) -> dict:
    for g, c in part.items():
        t = total.setdefault(g, {"hit": 0, "est": 0, "ref": 0})
        for k in t:
            t[k] += c[k]
    return total


def rates(c: dict[str, int]) -> dict:
    """수 → P·R·F1·놓침·헛것. 낸 것이 없으면 P는 None(정의되지 않음), F1은 정답이 있을 때 0."""
    hit, est, ref = c["hit"], c["est"], c["ref"]
    p = hit / est if est else None
    r = hit / ref if ref else None
    f = 2 * hit / (est + ref) if est + ref else None
    return {"P": p, "R": r, "F1": f, "miss": ref - hit, "extra": est - hit, "hit": hit, "est": est, "ref": ref}


def summary(counts: dict[float, dict]) -> dict:
    """{기준: {묶음: 수}} → {기준: {묶음·전체: 비율}}"""
    out = {}
    for tol, by in counts.items():
        allc = {"hit": 0, "est": 0, "ref": 0}
        for c in by.values():
            for k in allc:
                allc[k] += c[k]
        out[tol] = {**{g: rates(by[g]) for g in GROUPS if g in by}, "all": rates(allc)}
    return out


def truth_files(folder) -> dict[str, Path]:
    """정답폴더 → {곡 이름: 파일}"""
    folder = Path(folder)
    for sub in ("subclass", "class"):
        if (folder / sub).is_dir():
            folder = folder / sub
            break
    return {re.sub(r"_(sub)?class$", "", p.stem): p for p in sorted(folder.glob("*.txt"))}


def load_parts(folder) -> tuple[dict, int]:
    import numpy as np
    import soundfile as sf
    parts, sr = {}, 0
    for k in FOUND:
        for ext in SOUND:
            p = Path(folder) / f"{k}{ext}"
            if p.exists():
                a, sr = sf.read(str(p), dtype="float32", always_2d=True)
                parts[k] = np.ascontiguousarray(a.mean(1))
                break
    return parts, sr


def measure(parts_dir, truth_dir, find=None, each=False, hits=False) -> dict:
    """곡을 모두 재서 {기준: {묶음: 수}}, 곡 수, 빠진 곡 수를 돌려준다. hits면 parts_dir은 곡마다 타점 글자 파일이 든 폴더."""
    if find is None and not hits:
        from tracktool.drums import find_hits as find
    counts = {tol: {} for tol in TOLS}
    songs, skipped, unknown = 0, 0, Counter()
    for no, (song, tf) in enumerate(truth_files(truth_dir).items()):
        folder = Path(parts_dir) / (f"{song}.txt" if hits else song)
        if not (folder.is_file() if hits else folder.is_dir()):
            skipped += 1
            continue
        ref, odd = read_truth(tf)
        unknown += odd
        if hits:
            est, _ = read_truth(folder)
        else:
            parts, sr = load_parts(folder)
            got = find(parts, sr) if parts else {}
            est = {g: [float(h[0]) for h in got.get(g, [])] for g in FOUND}
        songs += 1
        for tol in TOLS:
            one = count(est, ref, tol)
            add(counts[tol], one)
            if each:
                r = rates({k: sum(c[k] for c in one.values()) for k in ("hit", "est", "ref")})
                print(f"곡{no} {int(tol * 1000)}ms: F1 {fmt(r['F1'])}, 놓침 {r['miss']}, 헛것 {r['extra']}")
    return {"counts": counts, "songs": songs, "skipped": skipped, "unknown": dict(unknown)}


def fmt(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def report(result: dict, hits=False) -> str:
    lines = [f"곡 {result['songs']}개 (나눈 소리가 없어 뺀 곡 {result['skipped']}개)"]
    if result["unknown"]:
        lines.append("표에 없어 '그 밖'으로 센 이름: " + ", ".join(f"{k} {v}개" for k, v in sorted(result["unknown"].items())))
    for tol, by in summary(result["counts"]).items():
        lines.append(f"\n## {int(round(tol * 1000))}ms")
        lines.append("| 악기 | 맞은 비율(P) | 찾은 비율(R) | F1 | 놓침 | 헛것 | 정답 수 | 낸 수 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for g, r in by.items():
            note = "" if hits or g in FOUND or g == "all" else " (앱이 찾지 않음)"
            lines.append(f"| {NAMES[g]}{note} | {fmt(r['P'])} | {fmt(r['R'])} | {fmt(r['F1'])} | {r['miss']} | {r['extra']} | {r['ref']} | {r['est']} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parts")
    ap.add_argument("truth")
    ap.add_argument("--each", action="store_true", help="곡마다(번호로) 찍기")
    ap.add_argument("--json", help="결과를 이 파일에 쓰기")
    ap.add_argument("--hits", action="store_true", help="첫 폴더가 소리가 아니라 곡마다 타점 글자 파일이 든 폴더")
    a = ap.parse_args(argv)
    result = measure(a.parts, a.truth, each=a.each, hits=a.hits)
    print(report(result, hits=a.hits))
    if a.json:
        out = {f"{int(round(t * 1000))}ms": v for t, v in summary(result["counts"]).items()}
        Path(a.json).write_text(json.dumps({**out, "songs": result["songs"], "skipped": result["skipped"], "unknown": result["unknown"]},
                                           ensure_ascii=False, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
