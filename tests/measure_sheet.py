"""실제 곡의 음표로 오선 악보(notation.build)가 두 판에서 어떻게 달라지는지 잰다(PR #26 판정용). 읽기만 하고 곡 이름은 찍지 않는다.

python tests/measure_sheet.py 예전폴더 새폴더 score.json [...]   (예전·새: 저장소 폴더. tidy는 새 폴더의 것 하나로 맞춘다)
앱이 쓰는 grid=12와 기본값 auto를 견준다. 한 박을 12칸으로 볼 때 0·3·6·9는 16분, 4·8은 셋잇단, 나머지는 읽기 어려운 자리다."""
import importlib
import json
import sys

import numpy as np


def load(folder):
    for k in [k for k in sys.modules if k.startswith("tracktool")]:
        del sys.modules[k]
    sys.path.insert(0, folder)
    n, t = importlib.import_module("tracktool.notation"), importlib.import_module("tracktool.tidy")
    sys.path.remove(folder)
    return n, t


def main(old, new, files):
    N0, _ = load(old)
    N1, T = load(new)
    for no, f in enumerate(files):
        s = json.load(open(f, encoding="utf-8"))
        made = set(s.get("made") or [])
        pick = [t for t in s["tracks"] if T.COPY.sub("", t) not in T.UNPITCHED and t not in made]
        neat = T.tidy_score(s, 1.0, pick, join=False)
        notes = [n for n in neat["notes"] if n["t"] in s["tracks"]]
        feel = {}
        for x in neat["feel"]:
            feel[x["grid"]] = feel.get(x["grid"], 0) + 1
        print(f"곡{no}: 음 {len(notes)}, tidy가 놓은 음 {sum('q' in n for n in notes)}, 마디 {feel}")
        pos = N1._beat_pos([n["s"] for n in notes], s["beats"])
        first = None
        for name, N, g in (("예전 12", N0, 12), ("새 12", N1, 12), ("예전 auto", N0, "auto"), ("새 auto", N1, "auto")):
            m = N.build([dict(n) for n in notes], s["beats"], s.get("bar") or 0, s.get("meter") or 4, s["tracks"], s.get("key"), grid=g)
            got = {}
            for p in m["parts"]:
                got.setdefault(p["track"], []).extend((n["p"], n["start"], n["dur"]) for n in p["notes"])
            slots = np.array([x[1] / 2 % 12 for v in got.values() for x in v])
            durs = [x[2] for v in got.values() for x in v]
            hard = float(np.mean(~np.isin(slots, [0, 3, 6, 9, 4, 8])))
            trip = float(np.mean(np.isin(slots, [4, 8])))
            # 음마다 악보 자리와 tidy 자리(없으면 소리 자리)의 거리. 같은 트랙·높이에서 가장 가까운 것
            far, swing = [], []
            for n, u in zip(notes, pos):
                want = n.get("q", u)
                c = [x[1] / 24 + m["origin"] for x in got.get(n["t"], []) if x[0] == n["p"]]
                if c:
                    d = min(abs(y - want) for y in c)
                    far.append(d)
                    if "q" in n and min(abs(want % 1 * 4 - round(want % 1 * 4)) / 4, abs(want % 1 * 3 - round(want % 1 * 3)) / 3) > 1e-3:
                        swing.append(d)
            signs = sum(max(len(N.split_value(d)), 1) for d in durs)   # 붙임줄로 나뉜 음표 수(적을수록 읽기 쉬움)
            key = {(t, *x) for t, v in got.items() for x in v}
            first = first or key
            probs = len(N.check(N.to_musicxml(m)))
            print(f"   {name:7s} 음 {len(slots)}, 셋잇단 자리 {100 * trip:.1f}%, 읽기 어려운 자리 {100 * hard:.1f}%, 자리 어긋남 평균 {1000 * np.mean(far):.0f}/1000박"
                  f"(스윙 자리 {len(swing)}음 {1000 * np.mean(swing) if swing else 0:.0f}), 예전 12와 다른 음 {len(key - first)}, 음표 기호 {signs}, 형식 문제 {probs}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:]) if len(sys.argv) > 3 else print(__doc__)
