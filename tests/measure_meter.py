"""M3 박자를 사람이 적은 정답으로 잰다(test.bat에서는 돌리지 않음).

    git clone --depth 1 https://github.com/MarkGotham/When-in-Rome     (악보의 박자표·마디. 분석 CC BY-SA 4.0, 악보는 저마다)
    Groove MIDI: https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip 을 풀어 둔다 (CC BY 4.0)
    pip install music21 pretty_midi
    python tests/measure_meter.py <When-in-Rome 폴더> <groove 폴더(info.csv가 있는 곳)> [0|1]

- When in Rome: 악보의 박자표와 마디 위치가 정답. 박은 박자표의 박(6/8은 점4분음표), 빠르기는 곡마다 70~150bpm에서 뽑는다.
- Groove MIDI: 드러머가 클릭에 맞춰 친 연주와 박자표(info.csv). 'beat' 연주만, 첫 마디 첫 박은 0초.
- 합성 곡(3·4·5·6·7박, 드럼·베이스·화음, 못갖춘마디): 5·7박을 보려고. 방법을 거르는 데만 쓴다.
- 박을 일부러 두 배(사이 박 끼움)·절반(하나 걸러)·반 박 밀어 준 경우도 잰다. 박 단위(scale·shift)가 맞았는지와,
  고친 박에서 박자와 첫 박(마디 첫 박의 시각이 정답 첫 박과 1/4박 안)이 맞았는지.
- 작품·연주 모음 번호의 짝수가 정하는 곡, 홀수가 확인하는 곡.
"""
import collections
import csv
import glob
import json
import os
import signal
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import meter as M  # noqa: E402

MOVES = ("Piano_Sonatas", "Quartets", "Orchestral", "Chamber_Other", "Variations_and_Grounds")


def one(folder):
    import music21 as m21
    signal.alarm(240)
    try:
        sc = glob.glob(folder + "/score.mxl")
        if sc:
            s = m21.converter.parse(sc[0])
        else:
            src = json.load(open(folder + "/remote.json", encoding="utf-8")).get("remote_score_music21")
            s = m21.corpus.parse(src)
        part0 = s.parts[0]
        mstart, bars = {}, []
        for m in part0.getElementsByClass(m21.stream.Measure):
            mstart.setdefault(m.measureNumber, float(m.getOffsetBySite(part0)))
            try:
                ts = m.getContextByClass(m21.meter.TimeSignature)
                bars.append([float(m.getOffsetBySite(part0)), float(ts.barDuration.quarterLength), float(m.duration.quarterLength),
                             int(ts.beatCount), float(ts.beatDuration.quarterLength), ts.ratioString])
            except Exception:
                pass
        notes = []
        for n in s.flatten().notes:
            if n.duration.quarterLength <= 0:
                continue
            o = float(n.offset)
            for p in (n.pitches if n.isChord else [n.pitch]):
                notes.append([round(o, 4), round(o + float(n.duration.quarterLength), 4), int(p.midi)])
        first = min(mstart.values()) if mstart else 0.0
        return {"id": folder.split("Corpus/", 1)[1], "end": float(s.highestTime), "notes": notes, "bars": bars,
                "downbeat": mstart.get(1, first)}
    except Exception as e:
        return {"error": repr(e)[:200]}


def wir(path, split):
    cache = Path(tempfile.gettempdir()) / "tracktool_wir_bars.jsonl"
    if not cache.exists():
        folders = sorted({os.path.dirname(f) for f in glob.glob(f"{path}/Corpus/**/analysis*.txt", recursive=True)})
        folders = [f for f in folders if os.path.exists(f + "/score.mxl") or
                   (os.path.exists(f + "/remote.json") and "remote_score_music21" in open(f + "/remote.json", encoding="utf-8").read())]
        print(f"악보 {len(folders)}곡 읽는 중…", flush=True)
        with Pool(4) as p, open(cache, "w", encoding="utf-8") as out:
            for r in p.imap(one, folders, chunksize=4):
                if r and "error" not in r and r["bars"]:
                    out.write(json.dumps(r) + "\n")
    rs = sorted((json.loads(line) for line in open(cache, encoding="utf-8")), key=lambda r: r["id"])
    work = lambda i: i.rsplit("/", 1)[0] if i.startswith(MOVES) else i  # noqa: E731
    side = {w: i % 2 for i, w in enumerate(sorted({work(r["id"]) for r in rs}))}
    out = []
    for r in rs:
        if side[work(r["id"])] != split:
            continue
        dur = collections.Counter()
        for b in r["bars"]:
            dur[(b[3], b[4])] += b[2]
        (cnt, bq), _ = dur.most_common(1)[0]
        d = r["downbeat"] / bq if bq > 0 else 0.5
        if cnt not in M.METERS or abs(d - round(d)) > 1e-6:
            continue
        spb = 60 / np.random.default_rng(len(out) + 100 * split).uniform(70, 150)
        out.append({"id": "wir:" + r["id"], "meter": cnt, "bar": int(round(d)) % cnt,
                    "notes": [{"t": "piano", "s": a / bq * spb, "e": b / bq * spb, "p": p, "v": .8} for a, b, p in r["notes"]],
                    "beats": np.arange(int(np.ceil(r["end"] / bq)) + 2) * spb})
    return out
def groove(folder, split):
    import pretty_midi
    rows = [x for x in csv.DictReader(open(Path(folder) / 'info.csv')) if x['beat_type'] == 'beat']
    sess = sorted({x['session'] for x in rows})
    side = {s: i % 2 for i, s in enumerate(sess)}
    out = []
    for x in rows:
        if side[x['session']] != split:
            continue
        num, den = map(int, x['time_signature'].split('-'))
        meter = num // 3 if den == 8 and num % 3 == 0 else num
        pm = pretty_midi.PrettyMIDI(str(Path(folder) / x['midi_filename']))
        spb = 60 / float(x['bpm']) * (1.5 if den == 8 and num % 3 == 0 else 1) * (0.5 if den == 8 and num % 3 else 1)
        notes = [{"t": "drums", "s": n.start, "e": n.end, "p": n.pitch, "v": n.velocity / 127} for i in pm.instruments for n in i.notes]
        if not notes:
            continue
        n = int(pm.get_end_time() / spb) + 2
        out.append({"id": "groove:" + x['id'], "notes": notes, "beats": np.arange(n) * spb, "meter": meter, "bar": 0, "ts": x['time_signature']})
    return out

def synth(split, count=60):
    """대중음악 꼴 합성 곡(3·4·5·6·7박): 드럼·베이스·화음. 방법을 거르는 데만."""
    out = []
    for i in range(count):
        rng = np.random.default_rng(1000 * split + i)
        m = [3, 4, 5, 6, 7][i % 5]
        spb = 60 / rng.uniform(70, 150)
        bars = 24
        pick = int(rng.integers(0, m))  # 못갖춘마디: 첫 박 앞에 pick박
        notes = []
        roots = [0, 9, 5, 7]
        for b in range(bars):
            at = pick + b * m
            r = roots[(b // 2) % 4] + int(rng.integers(0, 1))
            for k in range(m):
                t = (at + k) * spb
                if k == 0 or (m >= 6 and k == m // 2 + (m % 2)) or (m == 4 and k == 2 and rng.random() < .7):
                    notes.append({"t": "drums", "s": t, "e": t + .1, "p": 36, "v": .9})
                elif m in (4, 6) and k % 2 == 1 or m in (3,) and k > 0 or m in (5, 7) and k in (2, 4, 6) if m == 7 else k in (2, 4):
                    notes.append({"t": "drums", "s": t, "e": t + .1, "p": 38, "v": .8})
                notes.append({"t": "drums", "s": t, "e": t + .05, "p": 42, "v": .4})
                notes.append({"t": "drums", "s": t + spb / 2, "e": t + spb / 2 + .05, "p": 42, "v": .3})
            notes.append({"t": "bass", "s": at * spb, "e": (at + m - .2) * spb, "p": 36 + r, "v": .8})
            for iv in (0, 4 if r in (0, 5, 7) else 3, 7):
                notes.append({"t": "piano", "s": at * spb, "e": (at + m) * spb, "p": 60 + (r + iv) % 12, "v": .6})
            for k in range(m * 2):
                if rng.random() < .5:
                    notes.append({"t": "vocals", "s": (at + k / 2) * spb, "e": (at + k / 2 + .45) * spb, "p": 72 + int(rng.choice([0, 2, 4, 7, 9])), "v": .7})
        n = pick + bars * m + 2
        out.append({"id": f"synth:{m}:{i}", "notes": notes, "beats": np.arange(n) * spb, "meter": m, "bar": pick % m, "ts": f"{m}"})
    return out

def judge(s, beats, want_scale, want_shift):
    """주어진 박에서 find_meter → 박 단위·박자·첫 박이 맞았나."""
    got = M.find_meter(s['notes'], beats)
    ok_unit = got['scale'] == want_scale and got['shift'] == want_shift
    nb = M.fix_beats(beats, got['scale'], got['shift'])
    down_t = nb[got['bar']] if got['bar'] < len(nb) else None
    tb = s['beats']
    true_down = tb[s['bar']::s['meter']]
    spb = tb[1] - tb[0]
    ok_down = down_t is not None and np.min(np.abs(true_down - down_t)) < 0.25 * spb
    return ok_unit, got['meter'] == s['meter'], ok_down and got['meter'] == s['meter']

def old_way(s, beats, per=1.0):
    """지금 방법: 4박 고정, 음이름이 바뀌는 박의 자리로 첫 박(chords.bar_offset과 같은 투표)."""
    sig = M._signals(s['notes'], beats)
    votes = np.zeros(4)
    for i, c in enumerate(sig['chg']):
        if c > 0.35:
            votes[i % 4] += 1
    o = int(votes.argmax())
    tb = s['beats']; spb = tb[1] - tb[0]
    true_down = tb[s['bar']::s['meter']]
    ok = o < len(beats) and np.min(np.abs(true_down - beats[o])) < 0.25 * spb and s['meter'] * per == 4
    return ok


def run(wir_path, groove_path, split):
    songs = wir(wir_path, split) + groove(groove_path, split) + synth(split)
    print("곡", len(songs), collections.Counter(s['id'].split(':')[0] + ":" + str(s['meter']) for s in songs))
    conds = {"그대로": (lambda b: b, 1.0, 0.0), "두 배로 잡힘": (lambda b: np.sort(np.concatenate([b, (b[:-1] + b[1:]) / 2])), 0.5, 0.0),
             "절반으로 잡힘": (lambda b: b[::2], 2.0, 0.0), "반 박 밀림": (lambda b: (b[:-1] + b[1:]) / 2, 1.0, 0.5)}
    for name, (f, sc, sh) in conds.items():
        c = collections.Counter(); by = collections.defaultdict(lambda: [0, 0])
        for s in songs:
            u, m, d = judge(s, f(s['beats']), sc, sh)
            c['단위'] += u; c['박자'] += m; c['첫박'] += d
            c['지금'] += old_way(s, f(s['beats']), {0.5: 2.0, 2.0: 0.5}.get(sc, 1.0))
            k = s['id'].split(':')[0] + ":" + str(s['meter']); by[k][0] += d; by[k][1] += 1
        n = len(songs)
        print(f"{name}: 박 단위 {c['단위']/n:.1%}, 박자 {c['박자']/n:.1%}, 박자+첫 박 {c['첫박']/n:.1%} (지금 방법 {c['지금']/n:.1%}) | " + " ".join(f"{k} {a}/{b}" for k, (a, b) in sorted(by.items())))

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
