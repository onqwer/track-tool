"""M4를 POP909(MIT, 사람이 만든 MIDI)로 잰다(test.bat에서는 돌리지 않음).

    git clone --depth 1 https://github.com/music-x-lab/POP909-Dataset   ;  pip install pretty_midi
    python tests/measure_recur.py <POP909-Dataset 폴더> <0|1> [곡 수]    (0 짝수 곡 = 정하는 곡, 1 홀수 = 확인하는 곡)

- 정답: POP909의 음표(MELODY·BRIDGE·PIANO)와 박(beat_midi.txt). 조성·화음 표는 쓰지 않는다.
- 망가뜨림: 빠진 음 20%, 가짜 음 20%, 시작 ±10~40ms, 옥타브 틀림 5%.
- 넣자 맞음: 넣자고 한 음이 빠진 진짜 음(같은 트랙·음높이, 시작 1/4박 안). 빼자 맞음: 빼자고 한 음이 가짜 음이나 옥타브 틀린 음.
- 변주 지움: 망가뜨리지 않은 원본에 낸 후보는 모두 진짜 음을 지우거나 없는 음을 넣는 일이므로, 그 수 / 원본 음 수.
"""
import sys, glob, os, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
POP = sys.argv[1] if len(sys.argv) > 1 else "POP909-Dataset"
import numpy as np, pretty_midi
from tracktool import recur as R

def load(split, limit=None):
    out = []
    for d in sorted(glob.glob(f'{POP}/POP909/[0-9][0-9][0-9]')):
        k = int(os.path.basename(d))
        if k % 2 != split: continue
        pm = pretty_midi.PrettyMIDI(f'{d}/{os.path.basename(d)}.mid')
        rows = np.loadtxt(f'{d}/beat_midi.txt')
        beats = rows[:, 0]; downs = np.flatnonzero(rows[:, 2] == 1)
        if len(downs) < 4: continue
        meter = int(np.median(np.diff(downs)))
        notes = []
        for ins in pm.instruments:
            t = {"MELODY": "vocals", "BRIDGE": "guitar", "PIANO": "piano"}.get(ins.name.upper(), ins.name.lower())
            notes += [{"t": t, "s": n.start, "e": n.end, "p": n.pitch, "v": n.velocity / 127} for n in ins.notes]
        out.append({"id": k, "notes": sorted(notes, key=lambda n: n["s"]), "beats": beats, "bar": int(downs[0] % meter), "meter": meter})
        if limit and len(out) >= limit: break
    return out

def corrupt(notes, seed):
    rng = np.random.default_rng(seed); out = []; kind = []
    for i, n in enumerate(notes):
        if rng.random() < .2: continue
        m = dict(n); m["s"] += rng.uniform(.01, .04) * rng.choice([-1, 1]); m["e"] = max(m["s"] + .03, m["e"])
        bad = rng.random() < .05
        if bad: m["p"] += 12 * int(rng.choice([-1, 1]))
        out.append(m); kind.append("oct" if bad else "real")
    hi = max(n["e"] for n in notes); tracks = sorted({n["t"] for n in notes})
    for _ in range(int(.2 * len(notes))):
        s = rng.uniform(0, hi); out.append({"t": str(rng.choice(tracks)), "s": s, "e": s + rng.uniform(.05, .5), "p": int(rng.integers(40, 85)), "v": .5}); kind.append("fake")
    return out, kind

def match(a, b, beats):
    """음이 같은가: 같은 트랙, 같은 음높이, 시작이 1/4박(16분) 안."""
    spb = float(np.median(np.diff(beats)))
    return a["t"] == b["t"] and a["p"] == b["p"] and abs(a["s"] - b["s"]) <= spb / 4

def f1(est, ref, beats):
    by = collections.defaultdict(list)
    for r in ref: by[(r["t"], r["p"])].append(r["s"])
    spb = float(np.median(np.diff(beats))); used = set(); hit = 0
    for e in est:
        for j, s in enumerate(by.get((e["t"], e["p"]), [])):
            if (e["t"], e["p"], j) not in used and abs(s - e["s"]) <= spb / 4:
                used.add((e["t"], e["p"], j)); hit += 1; break
    p = hit / max(len(est), 1); r = hit / max(len(ref), 1)
    return 2 * p * r / max(p + r, 1e-9)

def run(split, limit=None, tau=0.0, quiet=False):
    songs = load(split, limit)
    c = collections.Counter(); F = [0, 0]
    for s in songs:
        ref = s["notes"]
        # 변주: 원본 그대로에 내는 것은 모두 진짜 음을 지우거나 없는 음을 넣는 일
        g = R.suggest(ref, s["beats"], s["bar"], s["meter"])
        c["clean_add"] += sum(a["sure"] > tau for a in g["add"]); c["clean_doubt"] += sum(d["sure"] > tau for d in g["doubt"]); c["clean_notes"] += len(ref)
        bad, kind = corrupt(ref, s["id"])
        g = R.suggest(bad, s["beats"], s["bar"], s["meter"])
        bykey = collections.defaultdict(list)
        for r in ref: bykey[(r["t"], r["p"])].append(r)
        present = collections.defaultdict(list)
        for b in bad: present[(b["t"], b["p"])].append(b)
        adds = [a for a in g["add"] if a["sure"] > tau]
        for a in adds:
            c["add"] += 1
            c["add_ok"] += any(match(a, r, s["beats"]) for r in bykey[(a["t"], a["p"])]) and not any(match(a, b, s["beats"]) for b in present[(a["t"], a["p"])])
        doubts = [d for d in g["doubt"] if d["sure"] > tau]
        drop = {d["i"] for d in doubts}
        for d in doubts:
            c["doubt"] += 1; c["doubt_ok"] += kind[d["i"]] != "real"
        c["doubt_real"] += sum(kind[d["i"]] == "real" for d in doubts); c["real"] += kind.count("real")
        after = [b for i, b in enumerate(bad) if i not in drop] + adds
        F[0] += f1(bad, ref, s["beats"]); F[1] += f1(after, ref, s["beats"])
    n = len(songs)
    res = {"곡": n, "넣자 맞음": f"{c['add_ok']}/{c['add']}={c['add_ok']/max(c['add'],1):.1%}", "빼자 맞음": f"{c['doubt_ok']}/{c['doubt']}={c['doubt_ok']/max(c['doubt'],1):.1%}",
           "F1 고치기 전→뒤": f"{F[0]/n:.3f}→{F[1]/n:.3f}", "원본에서 바꾸자고 한 몫(변주 지움)": f"{(c['clean_add']+c['clean_doubt'])/max(c['clean_notes'],1):.2%} (넣자 {c['clean_add']}, 빼자 {c['clean_doubt']} / {c['clean_notes']}음)",
           "망친 곡의 진짜 음을 빼자고 한 몫": f"{c['doubt_real']/max(c['real'],1):.2%}"}
    if not quiet:
        for k, v in res.items(): print(f"  {k}: {v}")
    return res, c, F, n

if __name__ == "__main__":
    run(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
