"""M5를 POP909(MIT, 사람이 만든 MIDI)로 잰다(test.bat에서는 돌리지 않음).

    git clone --depth 1 https://github.com/music-x-lab/POP909-Dataset   ;  pip install pretty_midi scikit-learn
    python tests/measure_prior.py <POP909-Dataset 폴더> fit                 (짝수 곡 앞 40곡으로 무게 맞추기)
    python tests/measure_prior.py <POP909-Dataset 폴더> eval <0|1> <처음> <끝>   (예: eval 1 80 120 = 홀수 곡 81~120번째)

- 진짜 음: POP909의 음표(MELODY·BRIDGE·PIANO). 가짜 음(진짜 음의 25%만큼 더함): 옥타브(±12), 5도(±7), 옆 트랙의 음을 베낌(샘),
  다른 음의 배음 자리(+12·+19·+24, 세기 0.6배). 길이와 세기는 원래 음에서 가져와, 길이·세기로는 가를 수 없게 한다.
- 화음은 POP909의 chord_midi.txt를 '앱의 화음 찾기가 준 것' 대신으로 넣는다(정답으로 쓰지 않음). 조는 음표로 어림한다.
"""
import sys, glob, os, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
POP = sys.argv[1] if len(sys.argv) > 1 else "POP909-Dataset"
import numpy as np, pretty_midi
from tracktool import prior as PR

NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
def chords_of(d):
    out = []
    for line in open(f"{d}/chord_midi.txt"):
        a, b, lab = line.split()[:3]
        if lab == "N": continue
        root, q = lab.split(":") if ":" in lab else (lab, "maj")
        r = (NAMES[root[0]] + root[1:].count("#") - root[1:].count("b")) % 12
        out.append({"start": float(a), "end": float(b), "root": r, "quality": q.split("/")[0].split("(")[0]})
    return out

def load(split, lo, hi):
    ds = [d for d in sorted(glob.glob(f'{POP}/POP909/[0-9][0-9][0-9]')) if int(os.path.basename(d)) % 2 == split][lo:hi]
    out = []
    for d in ds:
        pm = pretty_midi.PrettyMIDI(f'{d}/{os.path.basename(d)}.mid')
        notes = []
        for ins in pm.instruments:
            t = {"MELODY": "vocals", "BRIDGE": "guitar", "PIANO": "piano"}.get(ins.name.upper(), ins.name.lower())
            notes += [{"t": t, "s": n.start, "e": n.end, "p": n.pitch, "v": n.velocity / 127} for n in ins.notes]
        out.append({"id": int(os.path.basename(d)), "notes": notes, "chords": chords_of(d)})
    return out

def fakes(notes, seed, frac=0.25):
    """가짜 음: 진짜 음을 옥타브·5도 옮긴 것, 옆 트랙 음을 베낀 것(샘), 더 낮은 음의 배음 자리. 길이·세기는 원래 음에서 가져온다."""
    rng = np.random.default_rng(seed)
    tracks = sorted({n["t"] for n in notes})
    out = [dict(n, _y=1, _k="real") for n in notes]
    for n in notes:
        if rng.random() > frac: continue
        k = rng.choice(["oct", "fifth", "leak", "ghost"])
        m = dict(n, _y=0, _k=str(k))
        if k == "oct": m["p"] += 12 * int(rng.choice([-1, 1]))
        elif k == "fifth": m["p"] += 7 * int(rng.choice([-1, 1]))
        elif k == "leak":
            m["t"] = str(rng.choice([t for t in tracks if t != n["t"]] or tracks))
        else:
            m["p"] += int(rng.choice([12, 19, 24])); m["v"] = n["v"] * 0.6
            m["t"] = str(rng.choice(tracks))
        if 0 <= m["p"] <= 127: out.append(m)
    return out

def table(songs, seed0=0, key=None, use_chords=True):
    X, Y, K, OUTK = [], [], [], []
    for s in songs:
        ns = fakes(s["notes"], s["id"] + seed0)
        clean = [{k: v for k, v in n.items() if not k.startswith("_")} for n in ns]
        scale = PR._key_set(key, clean)
        for t in sorted({n["t"] for n in ns}):
            idx, F = PR.features(clean, t, key, s["chords"] if use_chords else None)
            X.append(F); Y += [ns[i]["_y"] for i in idx]; K += [ns[i]["_k"] for i in idx]
            OUTK += [ns[i]["_y"] == 1 and ns[i]["p"] % 12 not in scale for i in idx]
    return np.vstack(X), np.array(Y), np.array(K), np.array(OUTK)

def auc(score, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, score)

if __name__ == "__main__":
    mode = sys.argv[2]
    if mode == "fit":
        from sklearn.linear_model import LogisticRegression
        X, Y, K, _ = table(load(0, 0, 40))
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(X, Y)
        w = dict(zip(PR.FEATS, np.round(lr.coef_[0], 3).tolist())); w["bias"] = round(float(lr.intercept_[0]), 3)
        print("무게", w); print("정하는 곡 AUC", round(auc(X @ lr.coef_[0], Y), 4), "음", len(Y), "가짜", int((Y == 0).sum()))
    if mode == "eval":
        songs = load(int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
        w = np.array([PR.WEIGHTS[f] for f in PR.FEATS])
        for chords in (True, False):
            X, Y, K, OUTK = table(songs, use_chords=chords)
            sc = X @ w
            print(f"== 화음 {'줌' if chords else '안 줌'}: 음 {len(Y)}, 가짜 {int((Y == 0).sum())}")
            print(f"  AUC 전체 {auc(sc, Y):.3f} | " + " ".join(f"{k} {auc(sc[(K == k) | (Y == 1)], Y[(K == k) | (Y == 1)]):.3f}" for k in ("oct", "fifth", "leak", "ghost")))
            th = np.quantile(sc[Y == 1], 0.01)  # 진짜 음의 1%를 잃는 자리
            caught = sc[Y == 0] < th
            print(f"  진짜 음 1%를 잃을 때 거른 가짜 음 {caught.mean():.1%} | " + " ".join(f"{k} {(sc[K == k] < th).mean():.1%}" for k in ("oct", "fifth", "leak", "ghost")))
            print(f"  조 밖의 진짜 음 {int(OUTK.sum())}개({OUTK.mean() / max((Y == 1).mean(), 1e-9):.1%}) 가운데 그 자리에서 잃는 몫 {(sc[OUTK] < th).mean():.1%}")
            base = auc(sc, Y)
            drop = {}
            for i, f in enumerate(PR.FEATS):
                ww = w.copy(); ww[i] = 0
                drop[f] = base - auc(X @ ww, Y)
            print("  근거마다의 몫(그 근거만 끈 때 AUC가 준 만큼): " + ", ".join(f"{f} {d:+.3f}" for f, d in sorted(drop.items(), key=lambda x: -x[1])))
