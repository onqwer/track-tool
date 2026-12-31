"""메뉴별 채점판. 잠근 문항(questions/*.txt)과 잰 기록(results.csv)으로 메뉴 점수를 낸다.

   python tests/parity/board.py check                     # 문항 형식과 잠금 확인
   python tests/parity/board.py lock A                    # 메뉴 A의 새 기능을 잠금(이미 잠근 기능은 바꿀 수 없음)
   python tests/parity/board.py add A01-R1 통과 "끊김 0회" --ver 0.22.0 --by 자동
   python tests/parity/board.py score --ver 0.22.0 [--out 폴더]   # 그 판의 메뉴 점수. --out이면 점수판.csv와 문항.csv도 씀

문항 한 줄: 종류 문항 => 합격 기준 @재는법 ^근거 [!]
   종류 R 결과(8개 이상), S 세부 설정(6), X 거친 상황(3), H 조작(3)
        V 참고(점수에 세지 않음. 로직 등과 견준 값과 중간 목표)
   재는법 a 자동, h 손, e 귀, k 다른 앱과 견줌
   근거 L 로직 설명서, C 큐베이스 설명서, M 기억(설명서로 확인 못 함), D 이 계획이 정함
   ! 꼭 통과할 기준
기준은 낮추지 않는다(사용자, 2026-12-31). 소리를 듣고 맞히는 기능도 정확도 99%가 기준이고, 로직과 견준 값은 참고로만 적는다.
분리의 99%는 틀린 소리가 그 트랙 에너지의 1% 이하, 곧 SDR 20dB로 본다(이 채점판의 해석).
대신하는 방법은 통과로 적지 않는다. 진짜 기능이 앱에서 될 때만 '통과'다.
꼭 통과할 기준을 하나라도 못 넘은 기능은 문항 전부를 0점으로 센다. 안 잰 문항은 불합격으로 센다.
점수는 --ver로 정한 판의 기록만 센다. 앞 판의 통과는 넘어오지 않는다. 코드가 바뀌면 판 이름도 바꾼다(예: 0.22.0+커밋).
한 판에서 같은 문항을 여러 번 재면 모두 통과해야 통과다. 사고는 다시 재도 그 판에서 지워지지 않는다.
다른 판에서 사고가 났던 문항은 이 판에서 사고 없이 통과해야 메뉴가 달성된다."""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEED = {"R": 8, "S": 6, "X": 3, "H": 3}
KIND = {"R": "결과", "S": "세부 설정", "X": "거친 상황", "H": "조작", "V": "참고"}
HOW = {"a": "자동", "h": "손", "e": "귀", "k": "견줌"}
FROM = {"L": "로직 설명서", "C": "큐베이스 설명서", "M": "기억", "D": "이 계획"}
LINE = re.compile(r"^([RSXHV]) (.+?) => (.+?) @([ahek]) \^([LCMD])( !)?$")
COLS = ["문항", "날짜", "판", "값", "결과", "사고", "잰사람"]


def load(folder: Path) -> dict[str, list[dict]]:
    """{기능: [문항]}. 형식이 틀리면 ValueError."""
    got: dict[str, list[dict]] = {}
    for f in sorted((folder / "questions").glob("*.txt")):
        feat, n = None, Counter()
        for i, raw in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            if raw.startswith("# "):
                feat, n = raw[2:].strip(), Counter()
                if feat in got or feat[0] != f.stem:
                    raise ValueError(f"{f.name}:{i} 기능 번호가 겹치거나 다른 메뉴: {feat}")
                got[feat] = []
                continue
            m = LINE.match(raw)
            if not m or feat is None:
                raise ValueError(f"{f.name}:{i} 형식이 틀림: {raw}")
            k, ask, ok, how, src, must = m.groups()
            n[k] += 1
            got[feat].append({"id": f"{feat}-{k}{n[k]}", "kind": k, "ask": ask, "ok": ok, "how": how, "src": src, "must": bool(must), "raw": raw})
    return got


def digest(items: list[dict]) -> str:
    return hashlib.sha256("\n".join(q["raw"] for q in items).encode()).hexdigest()


def features(folder: Path) -> dict[str, dict]:
    with open(folder / "features.csv", encoding="utf-8-sig", newline="") as f:
        return {r["번호"]: r for r in csv.DictReader(f)}


def locks(folder: Path) -> dict:
    p = folder / "lock.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def check(folder: Path) -> list[str]:
    qs, feats, lk, bad = load(folder), features(folder), locks(folder), []
    for f, items in qs.items():
        n = Counter(q["kind"] for q in items)
        bad += [f"{f}: {KIND[k]} 문항 {n[k]}개(최소 {v})" for k, v in NEED.items() if n[k] < v]
        if not any(q["must"] for q in items):
            bad.append(f"{f}: 꼭 통과할 기준이 없음")
        if f not in feats:
            bad.append(f"{f}: 기능 목록에 없음")
        if f in lk and lk[f]["sha256"] != digest(items):
            bad.append(f"{f}: 잠근 뒤 문항이 바뀜")
    bad += [f"{f}: 잠근 기능의 문항이 사라짐" for f in lk if f not in qs]
    return bad


def lock(folder: Path, menu: str) -> list[str]:
    bad = check(folder)
    if bad:
        raise SystemExit("잠그지 않음\n" + "\n".join(bad))
    lk, new = locks(folder), []
    for f, items in load(folder).items():
        if f[0] == menu and f not in lk:
            lk[f] = {"sha256": digest(items), "문항": len(items), "잠근날": datetime.now().strftime("%Y-%m-%d")}
            new.append(f)
    (folder / "lock.json").write_text(json.dumps(dict(sorted(lk.items())), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return new


def records(folder: Path) -> list[dict]:
    p = folder / "results.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def results(folder: Path, ver: str) -> dict[str, dict]:
    """그 판에서 잰 문항마다 하나. 한 번이라도 불합격이나 사고가 있었으면 그 기록을 남긴다."""
    got: dict[str, dict] = {}
    for r in records(folder):
        if r["판"] == ver and (r["문항"] not in got or good(got[r["문항"]])):
            got[r["문항"]] = r
    return got


def good(r: dict | None) -> bool:
    return bool(r) and r["결과"] == "통과" and not r["사고"]


def add(folder: Path, qid: str, passed: str, value: str, ver: str, by: str, accident: str):
    feat = qid.split("-")[0]
    if not ver.strip():
        raise SystemExit("판 이름이 비었음")
    qs = load(folder)
    if qid not in {q["id"] for q in qs.get(feat, [])}:
        raise SystemExit(f"그런 문항이 없음: {qid}")
    if feat not in locks(folder):
        raise SystemExit(f"{feat}의 문항을 먼저 잠가야 함")
    p, new = folder / "results.csv", not (folder / "results.csv").exists()
    with open(p, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        w.writerow([qid, datetime.now().strftime("%Y-%m-%d %H:%M"), ver, value, passed, accident, by])


def score(folder: Path, ver: str) -> list[dict]:
    """메뉴마다 점수. 문항이 아직 없는 기능은 20문항을 모두 틀린 것으로 센다."""
    qs, res, rows, lk, log = load(folder), results(folder, ver), [], locks(folder), records(folder)
    menus: dict[str, list[dict]] = {}
    for f in features(folder).values():
        menus.setdefault(f["번호"][0], []).append(f)
    for m, feats in sorted(menus.items()):
        total = won = done = 0
        weak, miss, unwritten = [], [], []
        for f in feats:
            items = [q for q in qs.get(f["번호"], []) if q["kind"] != "V"] if f["번호"] in lk else []
            if not items:
                unwritten.append(f["번호"])
            hit = [q for q in items if good(res.get(q["id"]))]
            size = len(items) or sum(NEED.values())
            if not items or any(q["must"] and q not in hit for q in items):
                miss.append(f["번호"])
                hit = []
            total, done = total + size, done + sum(q["id"] in res for q in items)
            won += len(hit)
            if len(hit) < .95 * size:
                weak.append(f["번호"])
        bad = [r for r in log if r["문항"][0] == m and r["사고"]]
        accidents = sum(r["판"] == ver for r in bad)
        again = {r["문항"] for r in bad if r["판"] != ver and not good(res.get(r["문항"]))}
        ok = won >= .99 * total and not weak and not miss and not accidents and not again
        rows.append({"메뉴": m, "이름": feats[0]["분야"], "기능": len(feats), "문항": total, "잰 문항": done, "통과": won,
                     "점수": round(100 * won / total, 1), "95% 안 되는 기능": len(weak),
                     "꼭 통과 못 한 기능": len(miss), "사고": accidents, "다시 확인할 앞 사고": len(again), "문항 없는 기능": len(unwritten), "판정": "달성" if ok else "미달"})
    return rows


def write(folder: Path, out: Path, ver: str):
    out.mkdir(parents=True, exist_ok=True)
    rows, res, feats = score(folder, ver), results(folder, ver), features(folder)
    with open(out / "점수판.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    with open(out / "문항.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["번호", "기능", "종류", "문항", "합격 기준", "재는 법", "근거", "꼭 통과", "결과", "값", "날짜"])
        for k, items in load(folder).items():
            for q in items:
                r = res.get(q["id"], {})
                w.writerow([q["id"], feats[k]["기능"], KIND[q["kind"]], q["ask"], q["ok"], HOW[q["how"]], FROM[q["src"]],
                            "예" if q["must"] else "", r.get("결과", "안 잼"), r.get("값", ""), r.get("날짜", "")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, default=HERE)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("check")
    sub.add_parser("lock").add_argument("menu")
    a = sub.add_parser("add")
    a.add_argument("id")
    a.add_argument("passed", choices=["통과", "불합격"])
    a.add_argument("value")
    a.add_argument("--ver", required=True)
    a.add_argument("--by", required=True)
    a.add_argument("--accident", default="", help="자료 잃음·꺼짐·끊김이 있었으면 그 내용")
    s = sub.add_parser("score")
    s.add_argument("--ver", required=True)
    s.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.what == "check":
        bad = check(a.folder)
        print("\n".join(bad) or f"문제 없음. 기능 {len(load(a.folder))}개, 문항 {sum(map(len, load(a.folder).values()))}개")
        sys.exit(bool(bad))
    elif a.what == "lock":
        print("새로 잠금:", " ".join(lock(a.folder, a.menu)) or "없음")
    elif a.what == "add":
        add(a.folder, a.id, a.passed, a.value, a.ver, a.by, a.accident)
    else:
        for r in score(a.folder, a.ver):
            print(f"{r['메뉴']} {r['이름']}: {r['점수']}점 {r['판정']} (통과 {r['통과']}/{r['문항']}, 잰 문항 {r['잰 문항']}, 사고 {r['사고']}, 문항 없는 기능 {r['문항 없는 기능']})")
        if a.out:
            write(a.folder, a.out, a.ver)


if __name__ == "__main__":
    main()
