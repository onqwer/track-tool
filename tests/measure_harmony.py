"""M2 화음을 사람이 단 정답으로 잰다(test.bat에서는 돌리지 않음). 자료와 준비는 tests/measure_key.py와 같다.

    python tests/measure_harmony.py <When-in-Rome 폴더> [0|1]

- 박(4분음표)마다 박 가운데에 걸린 분석의 화음이 정답. 분석이 여럿이면 모두 같은 박만.
- 길이로 무게를 준 일치(mir_eval의 root, majmin, sevenths, bass와 같은 뜻): root 근음, majmin 근음과 장·단(장·단 3화음이 아닌 정답은 뺌),
  sevenths 근음과 ""·m·7·maj7·m7(그 밖의 정답은 뺌), bass 베이스 음.
- 바뀌는 자리: 정답이 바뀌는 박과 찾은 화음이 바뀌는 박(±1박).
- 지금 방법: chords.py의 틀 7가지·바뀌는 값·베이스 덤을 음표 분포에 그대로 옮긴 것.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_key as MK  # noqa: E402
from tracktool import chords as CH  # noqa: E402
from tracktool import harmony as H  # noqa: E402
from tracktool import key as K  # noqa: E402

SEVENTHS = {"", "m", "7", "maj7", "m7"}
SHAPE_OF = {frozenset(v[0]): k for k, v in H.SHAPES.items()}


def label(root, pcs, bass):
    iv = frozenset((p - root) % 12 for p in pcs)
    shape = SHAPE_OF.get(iv)
    if shape is None and iv == frozenset({0, 4, 10}):
        shape = "7"  # 5음을 뺀 딸림7화음
    mm = "maj" if {4, 7} <= iv else "min" if {3, 7} <= iv and 6 not in iv else None
    return root, shape, mm, bass


def truth(s):
    n = int(np.ceil(s["end"]))
    per = []
    for a in s["chords"].values():
        lab = [None] * n
        for i, c in enumerate(a):
            nxt = a[i + 1][0] if i + 1 < len(a) else n
            for b in range(max(0, int(np.ceil(c[0] - 0.5))), min(n, int(np.ceil(nxt - 0.5)))):
                lab[b] = label(c[1], c[3], c[2])
        per.append(lab)
    return [x[0] if len(set(x)) == 1 else None for x in zip(*per)]


def mm_of(shape):
    return "maj" if shape in ("", "7", "maj7", "6", "add9") else "min" if shape in ("m", "m7") else None


def old_way(ns, s):
    """chords.py의 틀·값을 음표 분포에 옮긴 것."""
    C, bass = H.beat_chroma(ns, s["beats"])
    if C is None:
        return []
    names, T, pen = CH._templates()
    N = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    score = T @ N - pen[:, None]
    roots = np.array([r for r, _ in names])
    for b in range(C.shape[1]):
        if bass[b] >= 0:
            score[roots == bass[b] % 12, b] += CH.BASS
    best = score[:, 0].copy()
    back = np.zeros(score.shape[::-1], int)
    for b in range(1, score.shape[1]):
        j = int(np.argmax(best))
        back[b] = np.where(best >= best[j] - CH.CHANGE, np.arange(len(names)), j)
        best = np.maximum(best, best[j] - CH.CHANGE) + score[:, b]
    path = [int(np.argmax(best))]
    for b in range(score.shape[1] - 1, 0, -1):
        path.append(int(back[b][path[-1]]))
    path = path[::-1]
    return [(names[k][0], names[k][1], names[k][0]) for k in path]


def per_beat(found, n):
    lab = [None] * n
    for c in found:
        a, z = c["beats"]
        for b in range(a, min(z, n)):
            lab[b] = (c["root"], c["shape"], c["bass"])
    return lab


def score(pairs):
    m = {"root": [0, 0], "majmin": [0, 0], "sevenths": [0, 0], "bass": [0, 0], "change": [0, 0, 0, 0]}
    for got, want in pairs:
        prev_g = prev_w = None
        gch, wch = [], []
        for b, (g, w) in enumerate(zip(got, want)):
            if w is not None:
                r, sh, mm, bs = w
                m["root"][1] += 1
                m["bass"][1] += 1
                if g is not None:
                    m["root"][0] += g[0] == r
                    m["bass"][0] += g[2] == bs
                if mm:
                    m["majmin"][1] += 1
                    m["majmin"][0] += g is not None and g[0] == r and mm_of(g[1]) == mm
                if sh in SEVENTHS:
                    m["sevenths"][1] += 1
                    m["sevenths"][0] += g is not None and g[0] == r and g[1] == sh
                if prev_w is not None and w[:2] != prev_w[:2]:
                    wch.append(b)
                prev_w = w
            if g is not None:
                if prev_g is not None and g[:2] != prev_g[:2]:
                    gch.append(b)
                prev_g = g
        m["change"][0] += sum(1 for x in gch if any(abs(x - y) <= 1 for y in wch))
        m["change"][1] += len(gch)
        m["change"][2] += sum(1 for y in wch if any(abs(x - y) <= 1 for x in gch))
        m["change"][3] += len(wch)
    return m


def show(name, m):
    print(f"  {name}: " + ", ".join(f"{k} {v[0] / max(v[1], 1):.1%}" for k, v in m.items() if k != "change")
          + f", 바뀌는 자리 맞은 몫 {m['change'][0] / max(m['change'][1], 1):.0%}·찾은 몫 {m['change'][2] / max(m['change'][3], 1):.0%}")


def main(path, split):
    songs = MK.load(path, split, need_global=False)
    for name in ("악보 그대로", "망가뜨림"):
        new, old = [], []
        for s in songs:
            ns = s["notes"] if name == "악보 그대로" else MK.corrupt(s["notes"], sum(map(ord, s["id"])))
            want = truth(s)
            n = len(want)
            k = K.find_key(ns, s["beats"], s["bar"], s["meter"])
            new.append((per_beat(H.find_harmony(ns, s["beats"], s["bar"], s["meter"], key=k), n), want))
            o = old_way(ns, s)
            old.append(([o[b] if b < len(o) else None for b in range(n)], want))
        print(f"{name}: {len(songs)}곡")
        show("새 방법", score(new))
        show("지금 방법", score(old))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
