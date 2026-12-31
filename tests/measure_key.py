"""M1 조성을 사람이 단 정답으로 잰다(test.bat에서는 돌리지 않음).

    git clone --depth 1 https://github.com/MarkGotham/When-in-Rome  (분석 CC BY-SA 4.0, 악보는 저마다의 라이선스)
    pip install music21                                               (BSD-3, 악보 읽기에만)
    python tests/measure_key.py <When-in-Rome 폴더> [0|1]             (0 정하는 곡, 1 확인하는 곡. 처음 한 번 5~10분)

- 악보가 저장소 안에 있거나(score.mxl) music21에 들어 있는 곡(바흐 코랄 등)만 쓴다. 사람이 단 analysis*.txt만 쓰고
  자동 분석(analysis_automatic.rntxt)은 쓰지 않는다.
- 분석의 화음 음이 옮김 없이 악보와 가장 잘 맞는 곡만 쓴다(판이 달라 옮겨 적힌 악보를 거른다).
- 곡 전체 조의 정답은 분석의 첫 조, 분석이 여럿이면 모두 같은 곡만. 구간 조는 모든 분석이 같은 박만.
- 작품 번호의 짝수가 정하는 곡, 홀수가 확인하는 곡이다. 같은 작품의 악장은 한쪽에만 둔다.
"""
import collections
import glob
import json
import os
import signal
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

try:
    import music21 as m21
except ImportError:
    sys.exit("music21이 필요합니다: pip install music21")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import key as K  # noqa: E402
from tracktool import notation as N  # noqa: E402

Q = 0.5  # 4분음표 하나 = 박 하나 = 0.5초
MOVES = ("Piano_Sonatas", "Quartets", "Orchestral", "Chamber_Other", "Variations_and_Grounds")
CH = []


def keys_of(path, mstart):
    CH.clear()
    a = m21.converter.parse(path, format="romanText")
    out = []
    for m in a.recurse().getElementsByClass(m21.stream.Measure):
        if m.measureNumber not in mstart:
            continue
        for rn in m.getElementsByClass(m21.roman.RomanNumeral):
            k = rn.key
            at = mstart[m.measureNumber] + float(rn.offset)
            tonic, mode = k.tonic.pitchClass, k.mode
            if not out or (out[-1][1], out[-1][2]) != (tonic, mode):
                out.append([at, tonic, mode])
            try:
                CH.append([at, rn.root().pitchClass, rn.bass().pitchClass, sorted({p.pitchClass for p in rn.pitches}),
                           rn.figure, rn.commonName, tonic, mode])
            except Exception:
                pass
    return out

def one(folder):
    signal.alarm(240)
    try:
        sc = glob.glob(folder + "/score.mxl")
        if sc:
            s = m21.converter.parse(sc[0])
        else:
            rj = folder + "/remote.json"
            src = json.load(open(rj)).get("remote_score_music21") if os.path.exists(rj) else None
            if not src:
                return None
            s = m21.corpus.parse(src)
        part0 = s.parts[0]
        mstart = {}
        for m in part0.getElementsByClass(m21.stream.Measure):
            mstart.setdefault(m.measureNumber, float(m.getOffsetBySite(part0)))
        ts = part0.recurse().getElementsByClass(m21.meter.TimeSignature)
        meter = ts[0].numerator if ts else 4
        notes = []
        for n in s.flatten().notes:
            for p in (n.pitches if n.isChord else [n.pitch]):
                if n.duration.quarterLength <= 0:
                    continue
                o = float(n.offset)
                notes.append([round(o, 4), round(o + float(n.duration.quarterLength), 4), int(p.midi)])
        end = float(s.highestTime)
        ans, chs = {}, {}
        for f in sorted(glob.glob(folder + "/analysis*.txt")):
            try:
                ans[os.path.basename(f)] = keys_of(f, mstart)
                chs[os.path.basename(f)] = list(CH)
            except Exception:
                pass
        if not ans or not notes:
            return None
        first = min(mstart.values()) if mstart else 0.0
        return {"id": folder.split("Corpus/", 1)[1], "meter": meter, "end": end, "notes": notes, "keys": ans, "chords": chs,
                "downbeat": mstart.get(1, first)}
    except Exception as e:
        return {"id": folder, "error": repr(e)[:200]}

def shift_fit(r, name):
    """분석의 화음 음이 악보 음과 얼마나 겹치는가, 12가지 옮김마다. 옮김 0이 가장 좋아야 같은 판."""
    ch = (r.get('chords') or {}).get(name) or []
    if len(ch) < 2:
        return None
    notes = np.array(r['notes'], float)
    fit = np.zeros(12)
    for i, c in enumerate(ch):
        a = c[0]; b = ch[i + 1][0] if i + 1 < len(ch) else r['end']
        sel = (notes[:, 0] < b) & (notes[:, 1] > a)
        if not sel.any():
            continue
        d = np.minimum(notes[sel, 1], b) - np.maximum(notes[sel, 0], a)
        pc = notes[sel, 2].astype(int) % 12
        h = np.bincount(pc, weights=d, minlength=12)
        for k in range(12):
            fit[k] += sum(h[(p + k) % 12] for p in c[3])
    return fit


def check(r):
    """모든 분석이 옮김 없이 악보와 가장 잘 맞고, 화음 음이 음표의 절반 이상을 덮어야 쓴다."""
    tot = sum(b - a for a, b, _ in r['notes'])
    for name in r['keys']:
        fit = shift_fit(r, name)
        if fit is None or fit.argmax() != 0 or fit[0] < 0.5 * tot:
            return False
    return True


def local_truth(song):
    """박마다 정답 조(모든 분석이 같은 박만), 다르면 None."""
    n = int(np.ceil(song['end']))
    per = []
    for a in song['anns']:
        lab = [None] * n
        for i, (at, t, m) in enumerate(a):
            nxt = a[i + 1][0] if i + 1 < len(a) else n
            for b in range(max(0, int(np.floor(at))), min(n, int(np.ceil(nxt)))):
                lab[b] = (t, m)
        per.append(lab)
    return [x[0] if len(set(x)) == 1 else None for x in zip(*per)]


def load(path, split, need_global=True):
    cache = Path(tempfile.gettempdir()) / "tracktool_wir.jsonl"
    if not cache.exists():
        folders = sorted({os.path.dirname(f) for f in glob.glob(f"{path}/Corpus/**/analysis*.txt", recursive=True)})
        folders = [f for f in folders if os.path.exists(f + "/score.mxl") or
                   (os.path.exists(f + "/remote.json") and "remote_score_music21" in open(f + "/remote.json", encoding="utf-8").read())]
        print(f"악보 {len(folders)}곡 읽는 중…", flush=True)
        with Pool(4) as p, open(cache, "w", encoding="utf-8") as out:
            for r in p.imap(one, folders, chunksize=4):
                if r and "error" not in r:
                    out.write(json.dumps(r) + "\n")
    rs = [json.loads(line) for line in open(cache, encoding="utf-8")]
    rs = sorted((r for r in rs if r["keys"] and all(r["keys"].values()) and check(r)), key=lambda r: r["id"])
    work = lambda i: i.rsplit("/", 1)[0] if i.startswith(MOVES) else i  # noqa: E731
    side = {w: i % 2 for i, w in enumerate(sorted({work(r["id"]) for r in rs}))}
    out = []
    for r in rs:
        if side[work(r["id"])] != split:
            continue
        first = {(a[0][1], a[0][2]) for a in r["keys"].values()}
        if len(first) != 1 and need_global:
            continue
        first = first or {None}
        out.append({"id": r["id"], "notes": [{"t": "piano", "s": a * Q, "e": b * Q, "p": p, "v": .8} for a, b, p in r["notes"]],
                    "beats": list(np.arange(int(np.ceil(r["end"])) + 2) * Q), "bar": int(round(r["downbeat"])) % max(r["meter"], 1),
                    "meter": r["meter"], "chords": r.get("chords") or {}, "global": first.pop(), "anns": list(r["keys"].values()), "end": r["end"]})
    return out


def corrupt(notes, seed):
    """뽑힌 음표처럼 망가뜨린다: 시작 ±10~40ms, 화음 흩어짐 ±50ms, 빠진 음 20%, 가짜 음 20%, 옥타브 틀림 5%."""
    rng = np.random.default_rng(seed)
    out = []
    for n in notes:
        if rng.random() < .2:
            continue
        m = dict(n)
        m["s"] += rng.uniform(.01, .04) * rng.choice([-1, 1]) + rng.uniform(-.05, .05)
        m["e"] = max(m["s"] + .03, m["e"] + rng.uniform(-.03, .03))
        if rng.random() < .05:
            m["p"] += 12 * int(rng.choice([-1, 1]))
        out.append(m)
    if notes:
        hi = max(n["e"] for n in notes)
        for _ in range(int(.2 * len(notes))):
            s = rng.uniform(0, hi)
            out.append({"t": "piano", "s": s, "e": s + rng.uniform(.05, .5), "p": int(rng.integers(40, 85)), "v": .5})
    return sorted(out, key=lambda n: n["s"])


def kind(g, t):
    if g == t:
        return "맞음"
    (a, am), (b, bm) = g, t
    if am != bm and ((am == "minor" and (a + 3) % 12 == b) or (am == "major" and (a + 9) % 12 == b)):
        return "나란한조"
    if am == bm and (a - b) % 12 in (5, 7):
        return "5도"
    return "같은으뜸음" if a == b else "그밖"


def old_key(ns):
    f, m = N.estimate_key([(n["p"], n["e"] - n["s"]) for n in ns])
    major = (f * 7) % 12
    return ((major + 9) % 12 if m == "minor" else major, m)


def main(path, split):
    songs = load(path, split)
    for name in ("악보 그대로", "망가뜨림"):
        new, old = collections.Counter(), collections.Counter()
        loc = tot = 0
        bnd = [0, 0, 0, 0]
        for s in songs:
            ns = s["notes"] if name == "악보 그대로" else corrupt(s["notes"], sum(map(ord, s["id"])))
            g = K.global_key(ns, s["beats"], s["bar"], s["meter"])
            new[kind(g[:2], tuple(s["global"]))] += 1
            old[kind(old_key(ns), tuple(s["global"]))] += 1
            truth = local_truth(s)
            secs = K.local_keys(ns, s["beats"], s["bar"], s["meter"], home=g[:2])
            lab = [None] * len(truth)
            for a, b, t, m, _ in secs:
                for x in range(max(int(np.floor(a)), 0), min(int(np.ceil(b)), len(truth))):
                    lab[x] = (t, m)
            loc += sum(1 for x, y in zip(lab, truth) if y is not None and x == tuple(y))
            tot += sum(1 for y in truth if y is not None)
            tb = [i for i in range(1, len(truth)) if truth[i] and truth[i - 1] and truth[i] != truth[i - 1]]
            pb = [int(round(a)) for a, *_ in secs[1:]]
            tol = 2 * s["meter"]
            bnd[0] += sum(1 for x in pb if any(abs(x - y) <= tol for y in tb))
            bnd[1] += len(pb)
            bnd[2] += sum(1 for y in tb if any(abs(x - y) <= tol for x in pb))
            bnd[3] += len(tb)
        n = len(songs)
        print(f"{name}: {n}곡")
        print(f"  곡 전체 조  새 방법 {new['맞음']}/{n} = {new['맞음'] / n:.1%}  {dict(new)}")
        print(f"              지금 방법(notation.estimate_key) {old['맞음']}/{n} = {old['맞음'] / n:.1%}  {dict(old)}")
        print(f"  박마다 구간 조 {loc}/{tot} = {loc / max(tot, 1):.1%} (모든 분석이 같은 박만)")
        print(f"  조바꿈 자리(±2마디): 찾은 {bnd[1]}곳 가운데 맞은 몫 {bnd[0] / max(bnd[1], 1):.0%}, 정답 {bnd[3]}곳 가운데 찾은 몫 {bnd[2] / max(bnd[3], 1):.0%}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
