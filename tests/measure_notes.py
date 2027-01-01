"""음표 찾기 모델을 같은 소리로 견준다: 지금 앱(Basic Pitch + attack.py)과 MuScriptor. 악기 하나씩의 깨끗한 소리로 잰다.
차례대로 실행한다. 정답이 든 items.json과 잘라 둔 소리는 작업폴더에만 두고 저장소에 올리지 않는다.
  python measure_notes.py list  작업폴더 <GuitarSet annotation> <GuitarSet audio_mono-mic> <babyslakh_16k>   (앱의 파이썬)
  python measure_notes.py voice 작업폴더 <vocadito 폴더>   (노래를 목록에 더한다. 사람 둘이 적은 정답 가운데 A1로 잰다) (앱의 파이썬)
  python measure_notes.py app   작업폴더                                                                    (앱의 파이썬)
  python measure_notes.py mus   작업폴더 <모델 safetensors 경로 또는 large> [float16|float32]               (MuScriptor 파이썬, 그래픽카드)
  python measure_notes.py score 작업폴더                                                                    (앱의 파이썬)
  python measure_notes.py told  작업폴더 <모델 safetensors 경로> [float16|float32]  (악기 이름을 알려 주고 다시 돌림. 앱은 트랙의 악기를 아니 쓸 수 있다)
  python measure_notes.py mix   작업폴더                                          (둘을 합치는 방법들을 견줌. 고르는 값은 재는 곡을 뺀 나머지로 정한다)
list와 voice 끝에 '확인'을 붙이면 고르는 데 쓰지 않은 다음 곡들(GuitarSet 21~40번째, BabySlakh 뒤 10곡, vocadito 뒤 20곡)로 만든다.
확인용은 방법(RULE)을 정한 뒤 새 작업폴더에서 한 번만 쓴다.
고르는 법: GuitarSet은 이름의 SHA-256 순서로 앞 20곡(각 처음 30초), BabySlakh는 앞 10곡에서 처음 60초에 음이 많은 악기 셋(드럼 제외).
MuScriptor는 악기를 알려 주지 않고 돌린다. 공식 설명대로 모든 음이 똑같이 늦을 수 있어(약 25ms까지) 원래 값과, 정답을 쓰지 않고는
알 수 없는 '늦음을 뺀 값'을 따로 적는다. 뒤의 값은 참고일 뿐이다."""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
LATE = sys.argv[-1] == "확인"
first = lambda names, k: sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())[k * LATE:k * (1 + LATE)]  # noqa: E731
# 고르는 곡 70개로 정한 규칙(2027-01-01). 적지 않은 악기는 '둘 이상 들음(M)'을 쓴다.
RULE = {"Bass": "M 시작+앱 끝", "Brass": "M악기", "Strings": "M악기", "Synth Pad": "M악기"}


def items(work: Path):
    return json.loads((work / "items.json").read_text(encoding="utf-8"))


def make_list(work: Path, jams: Path, mic: Path, slakh: Path):
    import librosa
    import pretty_midi
    import soundfile as sf
    work.mkdir(parents=True, exist_ok=True)
    out = []

    def add(name, group, path, notes, seconds):
        y, sr = librosa.load(str(path), sr=None, mono=True, duration=seconds)
        sf.write(work / f"{name}.wav", y, sr)
        notes = sorted([a, min(b, seconds), p] for a, b, p in notes if a < min(seconds, len(y) / sr) - .1 and b - a > .02)
        out.append({"name": name, "group": group, "notes": notes})

    for n in first([p.stem for p in jams.rglob("*.jams")], 20):
        data = json.loads(next(jams.rglob(f"{n}.jams")).read_text(encoding="utf-8"))
        notes = [[d["time"], d["time"] + d["duration"], d["value"]] for a in data["annotations"] if a["namespace"] == "note_midi" for d in a["data"]]
        add(f"G_{n}", "녹음 기타", next(mic.rglob(f"{n}_mic.wav")), notes, 30.)
    for n in first([p.name for p in slakh.iterdir() if p.is_dir() and p.name.startswith("Track")], 10):
        d, stems, now = slakh / n, {}, None
        for line in (d / "metadata.yaml").read_text(encoding="utf-8").splitlines():
            if m := re.match(r"\s+(S\d+):\s*$", line):
                now = stems.setdefault(m[1], {})
            elif now is not None and (m := re.match(r"\s+(\w+):\s*(.+?)\s*$", line)):
                now[m[1]] = m[2].strip("'\"")
        got = []
        for s, meta in stems.items():
            wav, mid = d / "stems" / f"{s}.wav", d / "MIDI" / f"{s}.mid"
            if meta.get("is_drum") == "true" or not wav.exists() or not mid.exists():
                continue
            notes = [[x.start, x.end, x.pitch] for i in pretty_midi.PrettyMIDI(str(mid)).instruments for x in i.notes]
            got.append((sum(a < 60 for a, *_ in notes), s, meta.get("inst_class", "?"), wav, notes))
        for c, s, kind, wav, notes in sorted(got, key=lambda g: (-g[0], g[1]))[:3]:
            if c >= 10:
                add(f"S_{n}_{s}", f"만든 소리 {kind}", wav, notes, 60.)
    (work / "items.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(len(out), "개", {g: sum(x["group"] == g for x in out) for g in sorted({x["group"] for x in out})}, "정답 음", sum(len(x["notes"]) for x in out))


def add_voice(work: Path, voc: Path):
    import csv

    import soundfile as sf
    out = [x for x in items(work) if x["group"] != "녹음 노래"]
    read = lambda i, a: [[float(c) for c in q] for q in csv.reader(open(next(voc.rglob(f"Notes/vocadito_{i}_notesA{a}.csv")), encoding="utf-8")) if q]  # noqa: E731
    midi = lambda rows: sorted([a, a + d, 69 + 12 * float(np.log2(hz / 440))] for a, hz, d in rows)  # noqa: E731
    for n in first([f"vocadito_{i}" for i in range(1, 41)], 20):
        i = n.split("_")[1]
        y, sr = sf.read(str(next(voc.rglob(f"Audio/{n}.wav"))), always_2d=True)
        sf.write(work / f"V_{n}.wav", y.mean(1), sr)
        out.append({"name": f"V_{n}", "group": "녹음 노래", "notes": midi(read(i, 1)), "other": midi(read(i, 2))})
    (work / "items.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(len(out), "개. 사람끼리 시작 F1", round(100 * np.mean([f1(x["notes"], x["other"])[2] for x in out if "other" in x]), 1))


def run_app(work: Path):
    import librosa
    from basic_pitch.inference import predict
    from tracktool import attack
    from tracktool.notes import _model
    from tracktool.score import SURE
    from tracktool import score as sc
    save = work / "app.json"
    model, out, t0 = _model(), json.loads(save.read_text(encoding="utf-8")) if save.exists() else {}, time.time()
    for x in items(work):
        if x["name"] in out:
            continue
        path = work / f"{x['name']}.wav"
        heard, _, ev = predict(str(path), model, **SURE)
        y = librosa.load(str(path), sr=attack.SR, mono=True)[0]
        if x["group"] == "녹음 노래":  # 앱은 보컬 트랙에 attack.py를 쓰지 않고 score.py의 예전 방법을 쓴다
            spec = np.abs(librosa.stft(y, n_fft=sc.NFFT, hop_length=sc.HOP)) ** 2
            level = lambda a, b: np.sqrt(np.mean(y[int(a * attack.SR):max(int(b * attack.SR), int(a * attack.SR) + 1)] ** 2 + 1e-12))  # noqa: E731, B023
            ns = [{"t": "vocals", "s": float(e[0]), "e": float(e[1]), "p": int(e[2]), "v": float(e[3])} for e in ev if level(e[0], e[1]) > sc.AUDIBLE]
            ns = sc.drop_ghosts(ns, lambda n: sc._rise(spec, n["p"], n["s"], attack.SR))  # noqa: B023
            out[x["name"]] = {"앱": [[n["s"], n["e"], n["p"]] for n in ns], "Basic Pitch만": [[float(e[0]), float(e[1]), int(e[2])] for e in ev]}
            continue
        key = "bass" if "Bass" in x["group"] else "guitar"  # 앱은 베이스 트랙만 다르게 다룬다
        got = attack.find_notes({key: attack.Track(y, heard["note"], heard["onset"])})[key]
        out[x["name"]] = {"앱": [[s, e, p] for s, e, p, _ in got], "Basic Pitch만": [[float(e[0]), float(e[1]), int(e[2])] for e in ev]}
    save.write_text(json.dumps(out), encoding="utf-8")
    print("앱", len(out), "개", round(time.time() - t0), "초")


def run_mus(work: Path, weights: str, dtype: str = "float32"):
    import torch
    from muscriptor.events import NoteEndEvent
    from muscriptor.transcription_model import TranscriptionModel
    model = TranscriptionModel.load_model(weights, device="cuda", dtype=dtype)
    save = work / "mus.json"
    out = json.loads(save.read_text(encoding="utf-8")) if save.exists() else {}
    for x in items(work):
        if x["name"] in out:
            continue
        t0 = time.time()
        got = [[e.start_event.start_time, e.end_time, e.start_event.pitch, e.start_event.instrument]
               for e in model.transcribe(work / f"{x['name']}.wav") if isinstance(e, NoteEndEvent)]
        out[x["name"]] = {"MuScriptor": [g[:3] for g in got if g[3] != "drums"], "악기": sorted({g[3] for g in got})}
        save.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(x["name"], len(got), "음", round(time.time() - t0, 1), "초, 최대 VRAM", round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB", flush=True)


TOLD = {"녹음 기타": ["acoustic_guitar"], "녹음 노래": ["voice"], "Bass": ["acoustic_bass", "electric_bass"], "Piano": ["acoustic_piano", "electric_piano"],
        "Guitar": ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"], "Synth Pad": ["synth_pad"], "Chromatic": ["chromatic_percussion"],
        "Brass": ["trumpet", "trombone", "tuba", "french_horn", "brass_section"], "Strings": ["violin", "viola", "cello", "contrabass", "string_ensemble", "synth_strings"]}


def run_told(work: Path, weights: str, dtype: str = "float32"):
    import torch
    from muscriptor.events import NoteEndEvent
    from muscriptor.transcription_model import TranscriptionModel
    model = TranscriptionModel.load_model(weights, device="cuda", dtype=dtype)
    save = work / "told.json"
    out = json.loads(save.read_text(encoding="utf-8")) if save.exists() else {}
    for x in items(work):
        who = next((v for k, v in TOLD.items() if k in x["group"]), None)
        if x["name"] in out or not who:
            continue
        got = [[e.start_event.start_time, e.end_time, e.start_event.pitch]
               for e in model.transcribe(work / f"{x['name']}.wav", instruments=who) if isinstance(e, NoteEndEvent)]
        out[x["name"]] = {"MuScriptor(악기 알려 줌)": got}
        save.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(x["name"], len(got), "음", round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB", flush=True)


def pair(a, b, near=.05):
    """a의 음마다 b에서 음높이가 같고 시작이 near초 안인 가장 가까운 음의 번호(없으면 None). b의 음은 한 번만 쓴다."""
    used, out = set(), []
    for s, _, p in a:
        c = [(abs(y[0] - s), i) for i, y in enumerate(b) if y[2] == p and abs(y[0] - s) <= near and i not in used]
        out.append(min(c)[1] if c else None)
        used.add(out[-1])
    return out


def together(notes):
    """소리가 나는 동안 함께 울리는 음의 평균 개수. 반주인지 한 음씩인지 가른다."""
    if not notes:
        return 0.
    t = np.arange(0, max(n[1] for n in notes), .02)
    c = sum(((t >= a) & (t < b)).astype(int) for a, b, _ in notes)
    return float(c[c > 0].mean()) if (c > 0).any() else 0.


def mix(work: Path):
    todo, out = items(work), {}
    for f in ("app.json", "mus.json", "told.json"):
        if (work / f).exists():
            for n, r in json.loads((work / f).read_text(encoding="utf-8")).items():
                out.setdefault(n, {}).update(r)
    todo = [x for x in todo if "MuScriptor" in out.get(x["name"], {})]
    table, many = {}, {}
    for x in todo:
        n, o = x["name"], out[x["name"]]
        true = x["notes"]
        if "Bass" in x["group"]:  # BabySlakh의 베이스 정답은 소리보다 한 옥타브 높게 적혀 있다(두 모델이 모두 그렇게 들었다)
            true = [[a, b, p - 12] for a, b, p in true]
        app, bp, r = o["앱"], o["Basic Pitch만"], {}
        many[n] = together(bp)
        r["앱"] = app
        for tag, m in (("M", o["MuScriptor"]), ("M악기", o.get("MuScriptor(악기 알려 줌)"))):
            if m is None:
                continue
            m = [[a, b, p] for a, b, p in m]
            to = pair(m, app)
            back = set(to)
            r[tag] = m
            r[f"{tag} 시작+앱 끝"] = [[a, max(app[i][1], a + .03) if i is not None else b, p] for (a, b, p), i in zip(m, to)]
            r[f"{tag}∩앱"] = [app[i] for i in to if i is not None]
            r[f"{tag}∪앱"] = r[f"{tag} 시작+앱 끝"] + [y for i, y in enumerate(app) if i not in back]
            # 셋 가운데 둘 이상이 들은 음: 앱이 버린 Basic Pitch 음을 MuScriptor가 함께 들었으면 살린다
            sure = [bp[i] if i is not None else None for i in pair(m, bp)]
            r[f"둘 이상 들음({tag})"] = [y for y in sure if y] + [app[i] for i, k in enumerate(pair(app, [y for y in sure if y])) if k is None]
        rule = next((v for k, v in RULE.items() if k in x["group"]), "둘 이상 들음(M)")
        if rule in r:
            r["정한 규칙"] = r[rule]
        table[n] = {k: (f1(true, v)[2], f1(true, v, True)[2]) for k, v in r.items()}
    names = list(dict.fromkeys(k for t in table.values() for k in t))
    group = {x["name"]: x["group"] for x in todo}
    for g in sorted(set(group.values())):
        on = [n for n in table if group[n] == g]
        print(f"\n[{g}] {len(on)}개. 시작 F1 / 시작과 끝 F1 / 앱과의 차이 [95%]")
        for m in names:
            if all(m in table[n] for n in on):
                a = 100 * np.array([table[n][m] for n in on])
                d = a[:, 0] - 100 * np.array([table[n]["앱"][0] for n in on])
                lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
                print(f"  {m:20s} {a[:, 0].mean():5.1f} {a[:, 1].mean():5.1f}  {d.mean():+5.1f} [{lo:+.1f} ~ {hi:+.1f}] 진 곡 {(d < -.5).sum()}")
        best = [100 * table[n][max((m for m in names if all(m in table[k] for k in on)), key=lambda m: np.mean([table[k][m][0] for k in on if k != n]))][0] for n in on] if len(on) > 3 else None  # noqa: B023
        if best:
            print(f"  이 악기에서 방법 고르기(한 곡 빼고) {np.mean(best):5.1f}")
        if g == "녹음 기타":
            cuts = [0, 1.2, 1.4, 1.6, 1.8, 2, 2.3, 2.6, 3, 99]
            for m in names[1:]:
                if not all(m in table[n] for n in on):
                    continue
                val = lambda n, c: table[n][m if many[n] >= c else "앱"][0]  # noqa: E731, B023
                got = [val(n, max(cuts, key=lambda c: np.mean([val(k, c) for k in on if k != n]))) for n in on]  # noqa: B023
                print(f"  함께 울리는 음이 많으면 {m}, 적으면 앱: {100 * np.mean(got):5.1f}")
    print("\n점수가 낮은 묶음의 까닭 찾기: 정답을 통째로 옮겼을 때 Basic Pitch 점수가 가장 높은 자리(고르는 데 쓰지 않는다)")
    for x in todo:
        if table[x["name"]]["앱"][0] < .3 or "Strings" in x["group"] or "Pad" in x["group"]:
            bp = out[x["name"]]["Basic Pitch만"]
            c = max(((f1([[a + t + 1, b + t + 1, p + k] for a, b, p in x["notes"]], [[a + 1, b + 1, p] for a, b, p in bp])[2], round(float(t), 2), k) for t in np.arange(-.1, .51, .05) for k in (-24, -12, 0, 12)), key=lambda c: c[0])
            print(f"  {x['name']} {x['group']}: 지금 {100 * f1(x['notes'], bp)[2]:.0f}, 가장 높은 곳 {100 * c[0]:.0f} (시간 {c[1]:+.2f}초, 음높이 {c[2]:+d}), 정답 {len(x['notes'])}음, 찾은 것 {len(bp)}음")


def f1(true, got, ends=False):
    from mir_eval.transcription import precision_recall_f1_overlap
    if not true or not got:
        return 0., 0., 0.
    hz = lambda ns: 440 * 2 ** ((np.array([n[2] for n in ns], float) - 69) / 12)  # noqa: E731
    span = lambda ns: np.array([[a, max(b, a + .01)] for a, b, *_ in ns], float)  # noqa: E731
    return precision_recall_f1_overlap(span(true), hz(true), span(got), hz(got), onset_tolerance=.05, offset_ratio=.2 if ends else None)[:3]


def lag(true, got):
    """정답과 음높이가 같고 0.1초 안에 있는 음의 늦음(초) 가운데값"""
    d = [min((g[0] - t[0] for g in got if abs(g[2] - t[2]) < .6), key=abs, default=9) for t in true]
    d = [x for x in d if abs(x) < .1]
    return float(np.median(d)) if d else 0.


def score(work: Path):
    todo = items(work)
    out = {}
    for f in ("app.json", "mus.json"):
        for n, r in json.loads((work / f).read_text(encoding="utf-8")).items():
            out.setdefault(n, {}).update(r)
    todo = [x for x in todo if "앱" in out.get(x["name"], {}) and "MuScriptor" in out[x["name"]]]
    names, table = ("앱", "Basic Pitch만", "MuScriptor"), {}
    shift = float(np.median([lag(x["notes"], out[x["name"]]["MuScriptor"]) for x in todo]))
    print(f"MuScriptor 늦음의 가운데값 {1000 * shift:+.0f}ms")
    for x in todo:
        r = {m: out[x["name"]][m] for m in names}
        r["MuScriptor(늦음 뺌, 참고)"] = [[a - shift, b - shift, p] for a, b, p in r["MuScriptor"]]
        table[x["name"]] = {m: [*f1(x["notes"], g), f1(x["notes"], g, True)[2]] for m, g in r.items()}
    for g in ["모두", *sorted({x["group"] for x in todo})]:
        on = [x["name"] for x in todo if g in ("모두", x["group"])]
        print(f"\n[{g}] {len(on)}개. 맞은 비율 / 찾은 비율 / 시작 F1(50ms) / 시작과 끝 F1")
        for m in table[on[0]]:
            print(f"  {m:24s}", (100 * np.mean([table[n][m] for n in on], 0)).round(1))
        d = 100 * np.array([table[n]["MuScriptor"][2] - table[n]["앱"][2] for n in on])
        lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
        print(f"  시작 F1 차이(MuScriptor - 앱) {d.mean():+.1f} [95% {lo:+.1f} ~ {hi:+.1f}] 진 곡 {(d < 0).sum()} 가장 나쁜 곡 {d.min():+.1f}")


if __name__ == "__main__":
    what, work, *rest = sys.argv[1:]
    {"list": lambda: make_list(Path(work), *map(Path, rest[:3])), "voice": lambda: add_voice(Path(work), Path(rest[0])), "app": lambda: run_app(Path(work)),
     "mus": lambda: run_mus(Path(work), *rest), "told": lambda: run_told(Path(work), *rest), "mix": lambda: mix(Path(work)), "score": lambda: score(Path(work))}[what]()
