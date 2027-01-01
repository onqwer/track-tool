"""정답이 있는 실제 노래로 박·화음을 잰다.
python tests/knowledge/measure.py <RWC wav 폴더> <rwc-annotations 폴더> app|<모델이 낸 폴더> [곡 수]
app은 지금 앱의 박 찾기와 화음 찾기(분리하지 않은 소리 그대로). 모델 폴더에는 곡 이름마다 beat.lab, downbeat.lab, chord.lab이 있어야 한다.
고르기 50곡만 쓴다. 확인 50곡은 방법을 다 정한 뒤에 한 번만 잰다(docs/MUSIC_KNOWLEDGE.md)."""
import csv
import hashlib
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
HARTE = {"": "maj", "m": "min", "7": "7", "maj7": "maj7", "m7": "min7", "dim": "dim", "sus4": "sus4"}


def songs(n=50):
    return sorted((f"RWC_P{i:03d}" for i in range(1, 101)), key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:min(n, 50)]


def rows(p, sep=";"):
    return [r for r in csv.reader(open(p, encoding="utf-8"), delimiter=sep) if r]


def app(wav):
    import librosa
    from tracktool import beats, chords
    y = librosa.load(wav, sr=22050, mono=True)[0]
    b = beats.find(y)[0]
    c = chords.find_chords(y, y, b)
    first = chords.bar_offset(c, b)
    return b, b[first::4], [(x["start"], x["end"], f"{chords.SHARP[x['root']]}:{HARTE[x['shape']]}") for x in c]


def one(a):
    import mir_eval
    s, wavs, ann, how = a
    if how == "app":
        b, d, c = app(f"{wavs}/{s}.wav")
    else:
        p = Path(how) / s
        b = [float(r[0]) for r in rows(p / "beat.lab", "\t")]
        d = [float(r[0]) for r in rows(p / "downbeat.lab", "\t")]
        c = [(float(r[0]), float(r[1]), r[2]) for r in rows(p / "chord.lab", "\t")]
    truth = rows(f"{ann}/01_annotations_preprocessed/beats/RWC-P/{s}.csv")[1:]
    tb = np.array([float(r[0]) for r in truth])
    td = np.array([float(r[0]) for r in truth if r[1] == "1"])
    f = lambda x, y: float(mir_eval.beat.f_measure(mir_eval.beat.trim_beats(x), mir_eval.beat.trim_beats(np.array(y))))
    tc = rows(f"{ann}/01_annotations_preprocessed/chords/RWC-P/{s}.csv")[1:]
    ti = np.array([[float(r[0]), float(r[1])] for r in tc])
    r = mir_eval.chord.evaluate(ti, [r[2] for r in tc], np.array([x[:2] for x in c], float), [x[2] for x in c]) if c else {}
    return s, {"박": f(tb, b), "첫 박": f(td, d), "화음 밑음": r.get("root", 0), "화음 장·단": r.get("majmin", 0), "화음 7음까지": r.get("sevenths", 0)}


if __name__ == "__main__":
    wavs, ann, how = sys.argv[1:4]
    pick = songs(int(sys.argv[4]) if len(sys.argv) > 4 else 50)
    if how != "app":
        pick = [s for s in pick if (Path(how) / s / "chord.lab").exists()]
    with ProcessPoolExecutor(2) as ex:
        got = dict(ex.map(one, [(s, wavs, ann, how) for s in pick]))
    rng = np.random.default_rng(0)
    print(how, len(got), "곡")
    for k in next(iter(got.values())):
        v = np.array([g[k] for g in got.values()])
        m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        print(f"  {k}: {100 * v.mean():.1f}% (95% 범위 {100 * np.percentile(m, 2.5):.1f}~{100 * np.percentile(m, 97.5):.1f})")
    Path(f"/tmp/knowledge_{Path(how).name}.json").write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
