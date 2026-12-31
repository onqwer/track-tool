"""클라우드 PR 27·28·29·33·34(key, harmony, meter, recur, prior)를 정답 있는 실제 팝송(RWC 팝 고르기 곡)으로 잰다.
python tests/measure_rwc.py <rwc-annotations 폴더> midi [곡 수] [lab 폴더]  사람이 확인한 MIDI 음표와 정답 박을 준다(이상적인 입력의 위쪽 한계)
python tests/measure_rwc.py <rwc-annotations 폴더> <앱 결과 폴더> [곡 수]  앱이 실제로 뽑은 것. <폴더>/<곡 이름>/score.json, 있으면 key.lab·downbeat.lab
방법의 값은 이 곡들을 보고 바꾸지 않는다. 확인 50곡은 쓰지 않는다."""
import csv
import hashlib
import json
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import chords as CH, harmony, key as K, meter as M, notation, prior, recur  # noqa: E402

HARTE = {"": "maj", "m": "min", "7": "7", "maj7": "maj7", "m7": "min7", "dim": "dim", "sus4": "sus4", "m7b5": "hdim7", "dim7": "dim7",
         "sus2": "sus2", "6": "maj6", "add9": "maj", "m6": "min6", "aug": "aug", "7sus4": "sus4"}
PC = {n: i for names in (CH.SHARP, CH.FLAT) for i, n in enumerate(names)}


def songs(n=50):
    return sorted((f"RWC_P{i:03d}" for i in range(1, 101)), key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:min(n, 50)]


def rows(p, sep=";"):
    return [r for r in csv.reader(open(p, encoding="utf-8"), delimiter=sep) if r]


def named(rows):
    """앱에 저장된 화음 {s, e, n: "F#m7"} → {start, end, root, shape}"""
    out = []
    for c in rows:
        m = re.fullmatch(r"([A-G][#b]?)(.*)", c["n"])
        out.append({"start": c["s"], "end": c["e"], "root": PC[m[1]], "shape": m[2]})
    return out


def truth(ann, s):
    import mido
    import pretty_midi
    base = Path(ann) / "01_annotations_preprocessed"
    b = [(float(r[0]), r[1]) for r in rows(base / f"beats/RWC-P/{s}.csv")[1:]]
    c = [(float(r[0]), float(r[1]), r[2]) for r in rows(base / f"chords/RWC-P/{s}.csv")[1:]]
    path = str(base / f"MIDI_aligned/RWC-P/{s}.mid")
    notes = []
    # 노래 트랙은 실제 노래보다 옥타브 높게 적혀 있어 자료가 준 만큼 내린다(내리면 가운데 음이 62~67로 노래 음역에 든다)
    move = {r[2]: int(r[3] or 0) for r in rows(base / "MIDI_aligned/metadata_mapping_vocals.csv")[1:] if r[0] == s and r[2]}
    for ins in pretty_midi.PrettyMIDI(path).instruments:
        g, up = ins.program, move.get(ins.name, 0)
        t = ("drums" if ins.is_drum else "lead-vocal" if "MELO" in ins.name.upper() else "bass" if 32 <= g < 40 else "guitar" if 24 <= g < 32
             else "piano" if g < 24 else "synth")
        notes += [{"t": t, "s": n.start, "e": n.end, "p": n.pitch - up, "v": n.velocity / 127} for n in ins.notes if n.end > n.start]
    sig = [e.key for t in mido.MidiFile(path).tracks for e in t if e.type == "key_signature"]
    # C는 MIDI를 만들 때 손대지 않은 처음 값인지 알 수 없어 뺀다. 조표가 여럿인 곡도 뺀다
    k = sig[0] if len(set(sig)) == 1 and sig[0] != "C" else None
    return {"beats": np.array([x for x, _ in b]), "down": np.array([x for x, d in b if d == "1"]), "chords": c, "notes": sorted(notes, key=lambda n: n["s"]),
            "key": (PC[k.rstrip("m")], "minor" if k.endswith("m") else "major") if k else None}


def beat_f(a, b):
    import mir_eval
    return float(mir_eval.beat.f_measure(mir_eval.beat.trim_beats(np.asarray(a, float)), mir_eval.beat.trim_beats(np.asarray(b, float)))) if len(b) else 0.0


def chord_scores(true, got):
    import mir_eval
    if not got:
        return {}
    r = mir_eval.chord.evaluate(np.array([x[:2] for x in true]), [x[2] for x in true], np.array([(c["start"], c["end"]) for c in got], float),
                                [f"{CH.SHARP[c['root']]}:{HARTE[c['shape']]}" for c in got])
    return {"밑음": r["root"], "장·단": r["majmin"], "7음까지": r["sevenths"]}


def cover(chords, k):
    """사람이 적은 화음의 음 가운데 그 조표 안에 드는 몫"""
    t = k[0] if k[1] == "major" else (k[0] + 3) % 12
    tot = ok = 0.0
    for a, b, c in chords:
        r, _, q = c.partition(":")
        if r not in PC:
            continue
        third = 3 if q.startswith(("min", "dim", "hdim")) else 4
        tot += b - a
        ok += (b - a) * np.mean([(PC[r] + x - t) % 12 in K.SCALE["major"] for x in (0, third, 6 if "dim" in q else 7)])
    return ok / max(tot, 1e-9)


def old_key(notes):
    f, mode = notation.estimate_key([(n["p"], n["e"] - n["s"]) for n in notes if n["t"] != "drums"])
    major = (f * 7) % 12
    return ((major + 9) % 12 if mode == "minor" else major, mode)


def same_sig(a, b):
    return K.fifths(*a) == K.fifths(*b)


def hit(notes, true, tol=0.05):
    """음마다 정답 음(높이가 같고 시작이 50ms 안)과 하나씩 짝지었는가. 악기는 가리지 않는다."""
    import mir_eval
    if not notes or not true:
        return np.zeros(len(notes), bool)
    I = lambda ns: np.array([(n["s"], max(n["e"], n["s"] + .01)) for n in ns])  # noqa: E731
    P = lambda ns: 440 * 2 ** ((np.array([n["p"] for n in ns], float) - 69) / 12)  # noqa: E731
    got = np.zeros(len(notes), bool)
    for i, j in mir_eval.transcription.match_notes(I(true), P(true), I(notes), P(notes), onset_tolerance=tol, offset_ratio=None):
        got[j] = True
    return got


def f1(h, n_true):
    return 2 * h.sum() / max(len(h) + n_true, 1)


def auc(x, y):
    from scipy.stats import rankdata
    if y.all() or not y.any():
        return float("nan")
    r = rankdata(x)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def one(a):
    ann, how, labs, s = a
    T = truth(ann, s)
    out = {"song": s}
    if how == "midi":
        notes, beats = T["notes"], T["beats"]
        ref = [dict(zip(("start", "end"), c[:2]), root=PC[c[2].split(":")[0]], shape="") for c in T["chords"] if c[2][0] in "ABCDEFG" and c[2].split(":")[0] in PC]
        bar = CH.bar_offset(ref, beats)
        app_down, app_chords = beats[bar::4], None
        bars, met = int(np.argmin(abs(beats - T["down"][0]))) % 4, 4
    else:
        S = json.load(open(Path(how) / s / "score.json", encoding="utf-8"))
        notes, beats, bar, met = S["notes"], np.array(S["beats"]), S["bar"], S["meter"]
        app_down, app_chords, bars = beats[bar::met], named(S["chords"]), bar
    # 박과 첫 박 (PR 29)
    m = M.find_meter(notes, beats)
    nb = M.fix_beats(beats, m["scale"], m["shift"])
    out["박 지금"], out["박 새"] = beat_f(T["beats"], beats), beat_f(T["beats"], nb)
    out["첫 박 지금"], out["첫 박 새"] = beat_f(T["down"], app_down), beat_f(T["down"], nb[m["bar"]::m["meter"]])
    sc = M._meter_scores(notes, beats)
    mm, oo = max(sc, key=sc.get)
    out["첫 박 새(박 단위 그대로)"] = beat_f(T["down"], beats[oo::mm])
    out["meter"] = (m["meter"], m["scale"], m["shift"])
    # 조 (PR 27)
    new, old = K.find_key(notes, beats, bars, met), old_key(notes)
    if T["key"]:  # MIDI의 조표가 사람이 적은 화음과도 맞는 곡만 "확인된 조"로 따로 센다
        sure = cover(T["chords"], T["key"]) >= max(cover(T["chords"], (i, "major")) for i in range(12)) - .03
        for n, k in (("지금", old), ("새", (new["tonic"], new["mode"]))):
            out[f"조 {n}"], out[f"조표 {n}"] = float(k == T["key"]), float(same_sig(k, T["key"]))
            if sure:
                out[f"확인된 조 {n}"] = float(k == T["key"])
        out["조들"] = (T["key"], old, (new["tonic"], new["mode"]))
    # 화음 (PR 28)
    for n, c in (("새", harmony.find_harmony(notes, beats, bars, met, key=new)), ("지금", app_chords)):
        for k, v in chord_scores(T["chords"], c).items():
            out[f"화음 {k} {n}"] = v
    p = Path(labs or how) / s / "key.lab"
    if p.exists() and T["key"]:
        w = {}
        for r in rows(p, "\t"):
            w[r[2]] = w.get(r[2], 0) + float(r[1]) - float(r[0])
        out["SheetSage2 조"] = sorted(w.items(), key=lambda x: -x[1])[:3]
        q = next((k for k, _ in out["SheetSage2 조"] if k[0] in "ABCDEFG"), None)
        if q:
            t, _, mode = q.partition(":")
            k = (PC[t], "minor" if mode.startswith("min") else "major")
            out["조 모델"], out["조표 모델"] = float(k == T["key"]), float(same_sig(k, T["key"]))
            if sure:
                out["확인된 조 모델"] = float(k == T["key"])
    p = Path(how) / s / "downbeat.lab"
    if p.exists():
        out["첫 박 모델"] = beat_f(T["down"], [float(r[0]) for r in rows(p, "\t")])
        out["박 모델"] = beat_f(T["beats"], [float(r[0]) for r in rows(p.with_name("beat.lab"), "\t")])
    if how == "midi":
        return out
    # 앱이 뽑은 음으로 recur(PR 33)와 prior(PR 34)
    pitched = [n for n in notes if n["t"] != "drums" and notation.kind_of(n["t"]) != "drums"]
    true = [n for n in T["notes"] if n["t"] != "drums"]
    h = hit(pitched, true)
    out["음 F1 처음"] = f1(h, len(true))
    out["n_true"], out["n_app"], out["app_hit"] = len(true), len(pitched), int(h.sum())
    r = recur.suggest(pitched, beats, bar, met)
    bad = {d["i"] for d in r["doubt"]}
    out["doubt"], out["doubt_false"] = len(bad), int(sum(not h[i] for i in bad))
    left = [n for i, n in enumerate(pitched) if i not in bad]
    more = pitched + r["add"]
    out["add"], out["add_true"] = len(r["add"]), int(hit(more, true).sum() - h.sum())
    out["음 F1 빼자만"], out["음 F1 넣자만"] = f1(hit(left, true), len(true)), f1(hit(more, true), len(true))
    out["음 F1 둘 다"] = f1(hit(left + r["add"], true), len(true))
    X, V, Y = [], [], []
    score = np.zeros(len(pitched))
    for t in sorted({n["t"] for n in pitched}):
        idx, _ = prior.features(pitched, t, (new["tonic"], new["mode"]), app_chords)
        x = prior.score_notes(pitched, t, (new["tonic"], new["mode"]), app_chords)
        score[idx] = x
        X, V, Y = X + x, V + [pitched[i]["v"] for i in idx], Y + [bool(h[i]) for i in idx]
    out["_x"], out["_v"], out["_y"] = X, V, Y
    out["prior AUC"], out["세기 AUC"] = auc(np.array(X), np.array(Y)), auc(np.array(V), np.array(Y))
    weak = {i for i in bad if score[i] < 1.0}
    out["doubt_m5"], out["doubt_m5_false"] = len(weak), int(sum(not h[i] for i in weak))
    out["음 F1 빼자+M5"] = f1(hit([n for i, n in enumerate(pitched) if i not in weak], true), len(true))
    return out


def main():
    ann, how = sys.argv[1:3]
    pick = songs(int(sys.argv[3]) if len(sys.argv) > 3 else 50)
    labs = sys.argv[4] if len(sys.argv) > 4 else None
    if how != "midi":
        pick = [s for s in pick if (Path(how) / s / "score.json").exists()]
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(one, [(ann, how, labs, s) for s in pick]))
    rng = np.random.default_rng(0)
    ci = lambda v: np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)], (2.5, 97.5))  # noqa: E731
    print(how, len(got), "곡")
    names = [k for k in dict.fromkeys(k for g in got for k, v in g.items() if isinstance(v, float)) if k != "song"]
    for k in names:
        v = np.array([g[k] for g in got if k in g and g[k] == g[k]])
        a, b = ci(v)
        print(f"  {k}: {100 * v.mean():.1f}% ({100 * a:.1f}~{100 * b:.1f}, {len(v)}곡)")
    for new, old in [("박 새", "박 지금"), ("첫 박 새", "첫 박 지금"), ("첫 박 새(박 단위 그대로)", "첫 박 지금"), ("첫 박 모델", "첫 박 지금"), ("박 모델", "박 지금"), ("조 새", "조 지금"), ("조 모델", "조 지금"), ("확인된 조 새", "확인된 조 지금"), ("확인된 조 모델", "확인된 조 지금"),
                     ("화음 밑음 새", "화음 밑음 지금"), ("화음 장·단 새", "화음 장·단 지금"), ("화음 7음까지 새", "화음 7음까지 지금")] + [(k, "음 F1 처음") for k in names if k.startswith("음 F1 ") and k != "음 F1 처음"]:
        v = np.array([g[new] - g[old] for g in got if new in g and old in g])
        if len(v):
            a, b = ci(v)
            print(f"  {new} - {old}: {100 * v.mean():+.2f} ({100 * a:+.2f}~{100 * b:+.2f}), 나아진 곡 {(v > 1e-9).sum()} 나빠진 곡 {(v < -1e-9).sum()} / {len(v)}")
    for g in got:
        print(" ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in g.items() if k[0] != "_"})
    if how != "midi":
        S = lambda k: sum(g[k] for g in got)  # noqa: E731
        print(f"앱 음 {S('n_app')}개 가운데 정답에 있는 음 {S('app_hit')}, 정답 음 {S('n_true')}")
        for k, w in (("doubt", "doubt_false"), ("doubt_m5", "doubt_m5_false"), ("add", "add_true")):
            print(f"  {k}: {S(k)}개, 맞음 {S(w)} ({100 * S(w) / max(S(k), 1):.1f}%)  * 아무 음이나 골라도 가짜일 몫 {100 - 100 * S('app_hit') / max(S('n_app'), 1):.1f}%")
        x, v, y = (np.array(sum((g[k] for g in got), [])) for k in ("_x", "_v", "_y"))
        print(f"  prior 전체 AUC {auc(x, y):.3f}, 앱의 세기만 {auc(v, y):.3f}, 둘을 더하면(표준화 합) {auc((x - x.mean()) / x.std() + (v - v.mean()) / v.std(), y):.3f}")
        cut = np.quantile(x[y], .01)
        print(f"  진짜 음 1%를 잃을 때 거르는 가짜 음 {100 * (x[~y] < cut).mean():.1f}%")


if __name__ == "__main__":
    main()
