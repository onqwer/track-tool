"""노트 만들기에 두 번째 귀(notes_ai.py)를 넣기 전과 뒤를, 정답 있는 실제 노래(RWC 팝의 고르기 곡)를 앱으로 나눈 트랙에서 견준다.
python tests/measure_ear.py <RWC wav 폴더> <rwc-annotations 폴더> <나갈 폴더> [곡 수] [이름]
이름을 주면 "뒤" 대신 그 이름으로 두 번째 귀를 켠 것만 새로 만들어 "전"과, 있으면 "뒤"와도 견준다. 곡마다 한 번만 나누고(빠르게) 같은 트랙으로 노트를 두 번 만든다.
이미 만든 곡은 건너뛰고, 점수는 늘 다시 낸다. 나눈 소리는 지운다. 음원과 결과는 저장소에 올리지 않는다."""
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NOT = {"drums", "kick", "snare", "hh", "toms", "percussion"}
SETS = {"드럼 빼고 모두": lambda t: t not in NOT, "노래 빼고": lambda t: t not in NOT and "vocal" not in t, "베이스": lambda t: t.startswith("bass"),
        "노래": lambda t: "vocal" in t}


def songs(n=50):
    return sorted((f"RWC_P{i:03d}" for i in range(1, 101)), key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:min(n, 50)]


def rows(p, sep=";"):
    return [r for r in csv.reader(open(p, encoding="utf-8"), delimiter=sep) if r]


def truth(ann, s):
    import pretty_midi
    base = Path(ann) / "01_annotations_preprocessed"
    path = str(base / f"MIDI_aligned/RWC-P/{s}.mid")
    notes = []
    # 노래 트랙은 실제 노래보다 옥타브 높게 적혀 있어 자료가 준 만큼 내린다(내리면 가운데 음이 62~67로 노래 음역에 든다)
    move = {r[2]: int(r[3] or 0) for r in rows(base / "MIDI_aligned/metadata_mapping_vocals.csv")[1:] if r[0] == s and r[2]}
    for ins in pretty_midi.PrettyMIDI(path).instruments:
        g, up = ins.program, move.get(ins.name, 0)
        t = ("drums" if ins.is_drum else "lead-vocal" if "MELO" in ins.name.upper() else "bass" if 32 <= g < 40 else "guitar" if 24 <= g < 32
             else "piano" if g < 24 else "synth")
        notes += [{"t": t, "s": n.start, "e": n.end, "p": n.pitch - up, "v": n.velocity / 127} for n in ins.notes if n.end > n.start]
    return sorted(notes, key=lambda n: n["s"])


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


def make(wav: Path, out: Path, name2: str):
    from tracktool import notes_ai, score, sing
    from tracktool.separate import separate
    work = out / "_work"
    t = time.time()
    stems = {k: str(v) for k, v in separate(wav, work / "stems", careful=False)[0].items()}
    cut, on, quiet = time.time() - t, notes_ai.ready, sing.off
    assert on(), "MuScriptor를 쓸 수 없습니다"
    for name, ready in (("전", lambda: False), (name2, on)):
        if (out / f"{name}.json").exists():
            continue
        notes_ai.ready, t = ready, time.time()
        sing.off = (lambda: True) if name == "전" else quiet  # "전"은 노래 모델도 없던 때
        s = score.build_score(stems, work)
        took = time.time() - t
        assert "sung_by" not in s, s["sung_by"]
        keep = {k: s[k] for k in ("seconds", "notes", "notes_by", "tracks")} | {"took": took}
        (out / f"{name}.json").write_text(json.dumps(keep, ensure_ascii=False), encoding="utf-8")
        print(out.name, name, s["notes_by"], f"{len(s['notes'])}음, {took:.0f}초", flush=True)
    notes_ai.ready, sing.off = on, quiet
    shutil.rmtree(work, ignore_errors=True)
    print(out.name, f"나누기 {cut:.0f}초", flush=True)


def main():
    wavs, ann, root, n = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 10
    name2 = sys.argv[5] if len(sys.argv) > 5 else "뒤"
    also = [] if name2 == "뒤" else ["뒤"]
    table = {k: [] for k in SETS}
    for s in songs(n):
        out = root / s
        out.mkdir(parents=True, exist_ok=True)
        if not (out / f"{name2}.json").exists():
            make(wavs / f"{s}.wav", out, name2)
        true, got = truth(ann, s), {k: json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in ("전", name2, *also)}
        for name, pick in SETS.items():
            real, row = [x for x in true if pick(x["t"])], []
            for k in ("전", name2, *also):
                mine = [x for x in got[k]["notes"] if pick(x["t"])]
                h = hit(mine, real)
                # 늦음: 높이가 같고 0.15초 안에 있는 가장 가까운 정답과의 차이
                late = [min((x["s"] - y["s"] for y in real if y["p"] == x["p"] and abs(x["s"] - y["s"]) < .15), key=abs, default=None) for x in mine]
                late = [x for x in late if x is not None]
                row += [f1(h, len(real)), h.sum() / max(len(h), 1), h.sum() / max(len(real), 1), np.median(late) if late else np.nan]
            table[name].append(row)
    rng = np.random.default_rng(0)
    for name, rows in table.items():
        r = 100 * np.array(rows)
        d = r[:, 4] - r[:, 0]
        lo, hi = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
        m = np.nanmean(r, 0)
        print(f"[{name}] {len(r)}곡. F1 {m[0]:.1f} → {m[4]:.1f} ({d.mean():+.1f} [95% {lo:+.1f} ~ {hi:+.1f}], 나빠진 곡 {(d < -.5).sum()}, 가장 나쁜 곡 {d.min():+.1f}) "
              f"맞은 비율 {m[1]:.1f} → {m[5]:.1f}, 찾은 비율 {m[2]:.1f} → {m[6]:.1f}, 늦음 {10 * m[3]:+.0f} → {10 * m[7]:+.0f}ms" + (f" | 뒤 {m[8]:.1f}, 차이 {(r[:, 4] - r[:, 8]).mean():+.1f} [곡마다 {(r[:, 4] - r[:, 8]).min():+.1f} ~ {(r[:, 4] - r[:, 8]).max():+.1f}]" if also else ""))


if __name__ == "__main__":
    main()
