"""음표 찾기 모델을 같은 소리로 견준다: 지금 앱(Basic Pitch + attack.py)과 MuScriptor. 악기 하나씩의 깨끗한 소리로 잰다.
차례대로 실행한다. 정답이 든 items.json과 잘라 둔 소리는 작업폴더에만 두고 저장소에 올리지 않는다.
  python measure_notes.py list  작업폴더 <GuitarSet annotation> <GuitarSet audio_mono-mic> <babyslakh_16k>   (앱의 파이썬)
  python measure_notes.py app   작업폴더                                                                    (앱의 파이썬)
  python measure_notes.py mus   작업폴더 <모델 safetensors 경로 또는 large> [float16|float32]               (MuScriptor 파이썬, 그래픽카드)
  python measure_notes.py score 작업폴더                                                                    (앱의 파이썬)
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
first = lambda names, k: sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())[:k]  # noqa: E731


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


def run_app(work: Path):
    import librosa
    from basic_pitch.inference import predict
    from tracktool import attack
    from tracktool.notes import _model
    from tracktool.score import SURE
    model, out, t0 = _model(), {}, time.time()
    for x in items(work):
        path = work / f"{x['name']}.wav"
        heard, _, ev = predict(str(path), model, **SURE)
        y = librosa.load(str(path), sr=attack.SR, mono=True)[0]
        key = "bass" if "Bass" in x["group"] else "guitar"  # 앱은 베이스 트랙만 다르게 다룬다
        got = attack.find_notes({key: attack.Track(y, heard["note"], heard["onset"])})[key]
        out[x["name"]] = {"앱": [[s, e, p] for s, e, p, _ in got], "Basic Pitch만": [[float(e[0]), float(e[1]), int(e[2])] for e in ev]}
    (work / "app.json").write_text(json.dumps(out), encoding="utf-8")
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
    {"list": lambda: make_list(Path(work), *map(Path, rest)), "app": lambda: run_app(Path(work)),
     "mus": lambda: run_mus(Path(work), *rest), "score": lambda: score(Path(work))}[what]()
