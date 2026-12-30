"""실제 곡의 저장된 음표로 tidy.py 두 판을 견준다(PR #18 판정용). 파일은 읽기만 하고, 곡 이름은 찍지 않는다. 그래픽카드를 쓰지 않는다.

python tests/measure_tidy.py 예전tidy.py 새tidy.py score.json [score.json ...]
1) 화음 치우침: 화음 악기에서 0.1초 안에 시작해 함께 울리는 음 무리(35ms 넘게 흩어진 것만)의 첫 음·가운데·끝 음이
   가장 가까운 16분 자리에서 얼마나 떨어졌는지(ms). 같은 곡의 한 음짜리 시작과 드럼의 어긋남을 0점으로 견준다.
   0점에 가까운 쪽이 맞출 자리다(정답이 없으므로 근사값).
2) 두 판의 차이: 옮긴 음, 그대로 둔 음, 셋잇단으로 본 박, 두 판에서 자리가 달라진 음, 음마다 옮긴 거리."""
import importlib.util
import json
import sys

import numpy as np


def load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main(old, new, files):
    A, B = load(old, "tidy_old"), load(new, "tidy_new")
    pool = {k: [] for k in ("첫 음", "가운데", "끝 음", "한 음", "드럼")}
    for no, f in enumerate(files):
        s = json.load(open(f, encoding="utf-8"))
        beats, bar, meter = s.get("beats") or [], s.get("bar") or 0, s.get("meter") or 4
        if len(beats) < 3 or not s.get("notes"):
            print(f"곡{no}: 음표나 박이 없음")
            continue
        made = set(s.get("made") or [])
        name = lambda n: B.COPY.sub("", n["t"])  # noqa: E731
        drums = [n for n in s["notes"] if name(n) in B.UNPITCHED]
        notes = [n for n in s["notes"] if name(n) not in B.UNPITCHED and n["t"] not in made]
        if not notes:
            continue
        ra, rb = (m.tidy_notes(notes, beats, bar, meter, 1.0, join=False) for m in (A, B))
        G = B._Grid(np.asarray(rb["beats"]), bar, meter, np.array([n["s"] for n in notes]))

        def off(t):
            q = G.snap(float(t))
            return 1000 * (float(t) - q[0]) if B._sure(q[2], q[3]) else None
        got = {k: [] for k in pool}
        got["드럼"] = [off(n["s"]) for n in drums]
        spread, n_chord = [], 0
        for t in {n["t"] for n in notes}:
            if B.COPY.sub("", t) in B.MONO:
                continue
            ns = sorted((n for n in notes if n["t"] == t), key=lambda n: n["s"])
            rs, rl = [n["s"] for n in ns], [n["e"] - n["s"] for n in ns]
            groups = [[0]]
            for i in range(1, len(ns)):
                g = groups[-1]
                if B._chord(ns, rs, rl, g, i):
                    g.append(i)
                else:
                    groups.append([i])
            for g in groups:
                on = [rs[i] for i in g]
                if len(g) == 1:
                    got["한 음"].append(off(on[0]))
                    continue
                n_chord += 1
                spread.append(on[-1] - on[0])
                if on[-1] - on[0] > .035:
                    for k, v in (("첫 음", on[0]), ("가운데", np.median(on)), ("끝 음", on[-1])):
                        got[k].append(off(v))
        qa, qb = [n.get("q") for n in ra["notes"]], [n.get("q") for n in rb["notes"]]
        same = len(qa) == len(qb)
        diff = sum(a != b and (a is None or b is None or abs(a - b) > .02) for a, b in zip(qa, qb)) if same else -1
        feels = {}
        for x in rb["feel"]:
            feels[x["grid"]] = feels.get(x["grid"], 0) + 1
        trip = 0
        for t in {n["t"] for n in notes}:
            trip += len(G.for_track([n["s"] for n in notes if n["t"] == t]).beat3)
        mv = lambda r: 1000 * np.mean([abs(y["s"] - x["s"]) for x, y in zip(notes, r["notes"])]) if len(r["notes"]) == len(notes) else -1  # noqa: E731
        print(f"곡{no}: 음 {len(notes)}, 마디 {feels}, 화음 {n_chord}개(35ms 넘게 흩어짐 {len(got['첫 음'])}, 흩어짐 가운데값 {1000 * np.median(spread) if spread else 0:.0f}ms), "
              f"셋잇단 박 {trip} | 둔 음 {ra['stats']['left']} -> {rb['stats']['left']}, 모은 음 {ra['stats']['gathered']} -> {rb['stats']['gathered']}, "
              f"자리 달라진 음 {diff}, 옮긴 거리 {mv(ra):.1f} -> {mv(rb):.1f}ms")
        line = []
        for k, v in got.items():
            ok = [x for x in v if x is not None]
            pool[k] += ok
            line.append(f"{k} {np.median(ok):+.0f}({len(ok)})" if ok else f"{k} -")
        print("   어긋남 가운데값 ms(개수): " + ", ".join(line))
    print("모두 합쳐 어긋남(ms): 가운데값, 평균, 절댓값의 평균, 확신 있는 개수")
    for k, v in pool.items():
        if v:
            print(f"  {k:4s} {np.median(v):+6.1f} {np.mean(v):+6.1f} {np.mean(np.abs(v)):6.1f} {len(v)}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__)
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3:])
