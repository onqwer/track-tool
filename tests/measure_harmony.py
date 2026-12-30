"""E4: 옮긴 소리가 맞는 주인에게 간 비율을 정답 트랙으로 잰다(재는 도구, 합격/불합격 아님).
   python tests/measure_harmony.py 저장폴더 --part 짝 [--json 결과.jsonl]
저장폴더는 tests/measure_real.py cache 로 만든 것. SDR은 measure_real.py score --method tests/method_harmony.py 로 잰다.
'맞음'은 다른 갈래(드럼·보컬·베이스·나머지)로 옮긴 에너지 가운데 정답에서 받은 갈래의 몫, '잘못 뺌'은 보낸 갈래의 몫.
같은 갈래 안(예: 기타→건반)에서 옮긴 것은 SDR에 보이지 않아 따로 센다."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_real as MR  # noqa: E402
import method_harmony as M  # noqa: E402
from tracktool import harmony as H  # noqa: E402


def part_of(name):
    return next((p for p, s in MR.PARTS.items() if name in s), "o")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--part", choices=["짝", "홀"])
    ap.add_argument("--json")
    a = ap.parse_args()
    files = [f for f in sorted(a.folder.glob("*.npz")) if not a.part or (int(f.stem) % 2 == 1) == (a.part == "홀")]
    rows, R, B, E, pairs = [], 0.0, 0.0, 0.0, Counter()
    for f in files:
        z = np.load(f)
        raw = {k[2:]: z[k] for k in z.files if k[:2] == "R_"}
        mix, true = z["mix"], {k: z["T_" + k] for k in MR.NAMES}
        if min(np.sqrt((true[k] ** 2).mean()) for k in "db") <= 3e-3:  # measure_real.score와 같은 곡만
            continue
        new = M.raw(raw, mix)
        rep = M.LAST["rep"]
        r = H.owner_rate(rep["moves"], true, part_of, MR.SR)
        now, aft = MR.points(MR.finish(raw, mix), true, mix), MR.points(MR.finish(new, mix), true, mix)
        for (s, d), y in rep["moves"].items():
            if part_of(s) != part_of(d):
                pairs[f"{s}→{d}"] += float((y ** 2).sum())
        if r["energy"] > 0:
            R, B, E = R + r["right"] * r["energy"], B + r["back"] * r["energy"], E + r["energy"]
        mixe = float((mix ** 2).sum())
        rows.append({"i": int(f.stem), "name": str(z["name"]), **{k: round(v, 4) for k, v in r.items() if k in ("right", "back", "other")},
                     "moved_pct": round(100 * r["energy"] / mixe, 3), "same_part_pct": round(100 * r["same_part"] / mixe, 3),
                     "now": now, "new": aft})
        print(f"{f.stem} 맞음 {r['right']:.0%} 잘못뺌 {r['back']:.0%} 옮긴양 {100 * r['energy'] / mixe:.2f}% | "
              + " ".join(f"{MR.NAMES[p]} {aft[p] - now[p]:+.2f}" for p in MR.NAMES), flush=True)
    if a.json:
        Path(a.json).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    if not rows:
        print("곡이 없습니다")
        return
    print(f"{len(rows)}곡, 다른 갈래로 옮긴 소리 가운데 맞는 주인 {R / E:.1%}, 잘못 뺌 {B / E:.1%} (에너지 가중)" if E else f"{len(rows)}곡, 옮긴 소리 없음")
    for p in MR.NAMES:
        d = np.array([r["new"][p] - r["now"][p] for r in rows])
        print(f"{MR.NAMES[p]:4s} SDR 차이 평균 {d.mean():+.2f} 나빠진 곡 {(d < -.1).sum()}")
    print("많이 옮긴 짝:", ", ".join(f"{k} {v:.2g}" for k, v in pairs.most_common(8)))


if __name__ == "__main__":
    main()
