"""실제 팝송(RWC 팝 고르기 앞 10곡, 곡마다 한가운데 60초)에서 '나누기 + 음표 찾기'를 끝까지 이어 잰다. 방법을 고르는 곡이다(확인 50곡은 열지 않는다).
차례대로. 소리·정답·결과는 작업폴더에만 두고 저장소에 올리지 않는다.
  python measure_song.py cut   작업폴더 <RWC wav 폴더> [곡 수]                 → true/확인_<곡>.npz (mix만)
  그다음 measure_resplit.py first·split·mega 를 true→first, first→small, first→mega 로 돌린다
  python measure_song.py merge 작업폴더                                       → tracks/<곡>_{d,v,b,o,mix}.wav, 큰 모델만 쓴 tracks1/
  python measure_song.py app   작업폴더                                       (앱의 파이썬) 트랙마다 앱의 방법과 Basic Pitch
  python measure_song.py mus   작업폴더 <모델> [dtype]                         (MuScriptor 파이썬) 섞인 곡 그대로, 베이스, 나머지
  python measure_song.py score 작업폴더 <rwc-annotations> <앱 결과 폴더(rwc_out)> <measure_rwc.py가 든 tests 폴더>
점수: 음높이가 같고 시작이 50ms 안이면 맞음, 악기는 가리지 않음, 드럼 뺌(measure_rwc.py와 같음).
정답에는 여러 악기가 함께 친 같은 음이 따로 적혀 있다. 하나로 셀 때(높이가 같고 시작이 50ms 안)와 그대로 셀 때를 모두 적는다."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SR, LONG = 44100, 60


def songs(n):  # measure_rwc.py와 같은 차례
    return sorted((f"RWC_P{i:03d}" for i in range(1, 101)), key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:min(n, 50)]


def cut(work, wavs, n="10"):
    import soundfile as sf
    (work / "true").mkdir(parents=True, exist_ok=True)
    at = {}
    for s in songs(int(n)):
        f = Path(wavs) / f"{s}.wav"
        i = sf.info(f)
        assert i.samplerate == SR, (s, i.samplerate)
        a = max(i.frames // 2 - LONG * SR // 2, 0)
        x = sf.read(f, start=a, frames=LONG * SR, dtype="float32", always_2d=True)[0].T
        x = np.repeat(x, 2, 0) if len(x) == 1 else x[:2]
        np.savez(work / "true" / f"확인_{s}.npz", mix=x)
        at[s] = a / SR
    (work / "at.json").write_text(json.dumps(at))
    print(at)


def merge(work):
    import soundfile as sf
    from measure_resplit import KEYS, PAIRS, common, move
    for d in ("tracks", "tracks1"):
        (work / d).mkdir(exist_ok=True)
    for s in json.loads((work / "at.json").read_text()):
        one, A, B = (np.load(work / d / f"확인_{s}.npz") for d in ("first", "small", "mega"))
        one = {k: one[k] for k in KEYS}
        P = {q: A["".join(q)] if "d" in q else common(A["".join(q)], B["".join(q)]) for q in PAIRS}
        mix = np.load(work / "true" / f"확인_{s}.npz")["mix"]
        for d, y in (("tracks1", one), ("tracks", move(one, P, dict.fromkeys(PAIRS, 1)))):
            for k in KEYS:
                sf.write(work / d / f"{s}_{k}.wav", y[k].T, SR, subtype="FLOAT")
        sf.write(work / "tracks" / f"{s}_mix.wav", mix.T, SR, subtype="FLOAT")
        print(s, flush=True)


def app(work):
    import librosa
    from basic_pitch.inference import predict
    from tracktool import attack
    from tracktool import score as sc
    from tracktool.notes import _model
    model, save = _model(), work / "app.json"
    out = json.loads(save.read_text()) if save.exists() else {}
    for d in ("tracks", "tracks1"):
        for s in json.loads((work / "at.json").read_text()):
            if f"{d}/{s}" in out:
                continue
            got, full = {}, {}
            for k in "vbo":
                f = work / d / f"{s}_{k}.wav"
                y = librosa.load(str(f), sr=attack.SR, mono=True)[0]
                if np.abs(y).max() < 1e-3:
                    got[k] = {"bp": [], "app": []}
                    continue
                heard, _, ev = predict(str(f), model, **sc.SURE)
                loud = lambda a, b: np.sqrt(np.mean(y[int(a * attack.SR):max(int(b * attack.SR), int(a * attack.SR) + 1)] ** 2 + 1e-12))  # noqa: E731, B023
                ev = [e for e in ev if loud(e[0], e[1]) > sc.AUDIBLE]
                got[k] = {"bp": [[float(e[0]), float(e[1]), int(e[2])] for e in ev]}
                if k == "v":
                    spec = np.abs(librosa.stft(y, n_fft=sc.NFFT, hop_length=sc.HOP)) ** 2
                    ns = [{"t": "vocals", "s": float(e[0]), "e": float(e[1]), "p": int(e[2]), "v": float(e[3])} for e in ev]
                    got[k]["app"] = [[n["s"], n["e"], n["p"]] for n in sc.drop_ghosts(ns, lambda n: sc._rise(spec, n["p"], n["s"], attack.SR))]  # noqa: B023
                else:
                    full["bass" if k == "b" else "other"] = attack.Track(y, heard["note"], heard["onset"])
            for name, ns in attack.find_notes(full).items():
                got[name[0]]["app"] = [[float(a), float(b), int(p)] for a, b, p, _ in ns]
            out[f"{d}/{s}"] = got
            save.write_text(json.dumps(out))
            print(d, s, {k: len(v["app"]) for k, v in got.items()}, flush=True)


def mus(work, weights, dtype="float32"):
    from muscriptor.events import NoteEndEvent
    from muscriptor.transcription_model import TranscriptionModel
    model, save = TranscriptionModel.load_model(weights, device="cuda", dtype=dtype), work / "mus.json"
    out = json.loads(save.read_text()) if save.exists() else {}
    for s in json.loads((work / "at.json").read_text()):
        for k in ("mix", "b", "o"):
            if f"{s}/{k}" in out:
                continue
            t = time.time()
            out[f"{s}/{k}"] = [[e.start_event.start_time, e.end_time, e.start_event.pitch, e.start_event.instrument]
                               for e in model.transcribe(work / "tracks" / f"{s}_{k}.wav") if isinstance(e, NoteEndEvent) and e.start_event.instrument != "drums"]
            save.write_text(json.dumps(out))
            print(s, k, len(out[f"{s}/{k}"]), "음", round(time.time() - t), "초", flush=True)


def once(notes):
    """높이가 같고 시작이 50ms 안인 음은 하나로"""
    out, last = [], {}
    for n in sorted(notes):
        if n[2] in last and n[0] - last[n[2]] <= .05:
            continue
        last[n[2]] = n[0]
        out.append(n)
    return out


def score(work, ann, app_dir, tools):
    sys.path.insert(0, tools)
    from measure_notes import f1, pair
    from measure_rwc import truth
    at, A, M = (json.loads((work / f).read_text()) for f in ("at.json", "app.json", "mus.json"))

    def both(a, b):  # 앱·Basic Pitch·MuScriptor 가운데 둘 이상이 들은 음
        y = [b["bp"][i] for i in pair(a, b["bp"]) if i is not None]
        return y + [b["app"][i] for i, k in enumerate(pair(b["app"], y)) if k is None]

    def starts(a, b):  # MuScriptor의 시작, 앱의 끝
        return [[s, max(b[i][1], s + .03) if i is not None else e, p] for (s, e, p), i in zip(a, pair(a, b))]

    rows, part = {}, {}
    for s, t0 in at.items():
        inside = lambda ns: [[a - t0, b - t0, p] for a, b, p in ns if t0 + .1 <= a < t0 + LONG - .1]  # noqa: E731, B023
        clip = lambda ns: [list(n[:3]) for n in ns if .1 <= n[0] < LONG - .1]  # noqa: E731
        T = [n for n in truth(ann, s)["notes"] if n["t"] != "drums"]
        true = {g: inside([(n["s"], n["e"], n["p"]) for n in T if g == "모두" or n["t"] == g]) for g in ("모두", *sorted({n["t"] for n in T}))}
        now = json.loads((Path(app_dir) / s / "score.json").read_text(encoding="utf-8"))["notes"]
        new, old = A[f"tracks/{s}"], A[f"tracks1/{s}"]
        m = {k: [n[:3] for n in M[f"{s}/{k}"]] for k in ("mix", "b", "o")}
        rule = new["v"]["app"] + starts(m["b"], new["b"]["app"]) + both(m["o"], new["o"])
        ways = {"지금 앱(빠르게)": inside([(n["s"], n["e"], n["p"]) for n in now if n["t"] not in ("drums", "percussion")]),
                "큰 모델 + 앱의 음표": sum((old[k]["app"] for k in "vbo"), []), "새 분리 + 앱의 음표": sum((new[k]["app"] for k in "vbo"), []),
                "새 분리 + Basic Pitch": sum((new[k]["bp"] for k in "vbo"), []), "새 분리 + 정한 규칙": rule,
                "새 분리 + MuScriptor(노래는 앱)": new["v"]["app"] + m["b"] + m["o"], "MuScriptor, 나누지 않은 곡": m["mix"],
                "나누지 않은 곡 + 새 분리의 MuScriptor": once(m["mix"] + m["b"] + m["o"]), "나누지 않은 곡 MuScriptor + 정한 규칙": once(m["mix"] + rule)}
        votes = [m["mix"], m["b"] + m["o"], new["v"]["app"] + new["b"]["app"] + new["o"]["app"], new["v"]["bp"] + new["b"]["bp"] + new["o"]["bp"]]
        every = once(sum(votes, []))
        count = sum(np.array([i is not None for i in pair(every, v)], int) for v in votes)
        ways["네 가지 듣기 가운데 둘 이상"] = [n for n, c in zip(every, count) if c >= 2]
        for w, ns in ways.items():
            ns = clip(ns)
            rows.setdefault(w, []).append([*f1(true["모두"], ns), *f1(once(true["모두"]), once(ns))])
            for g in true:
                if g != "모두" and true[g]:  # 악기마다 찾은 비율(어느 악기로 냈는지는 보지 않는다)
                    part.setdefault(g, {}).setdefault(w, []).append(f1(true[g], ns)[1])
    base = np.array(rows["지금 앱(빠르게)"])[:, 5]
    pick = np.random.default_rng(0).integers(0, len(base), (4000, len(base)))
    print(len(base), "곡. 맞은 비율 / 찾은 비율 / F1 (정답 그대로) | (같은 음은 하나로) | 앱과의 F1 차이 [95%]")
    for w, r in rows.items():
        r = 100 * np.array(r)
        d = r[:, 5] - 100 * base
        lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5])
        print(f"{w:28s}", r[:, :3].mean(0).round(1), "|", r[:, 3:].mean(0).round(1), f"| {d.mean():+.1f} [{lo:+.1f} ~ {hi:+.1f}] 진 곡 {(d < 0).sum()}")
    print("\n악기마다 찾은 비율")
    for g, t in part.items():
        print(f"{g} ({len(next(iter(t.values())))}곡)", {w: round(100 * float(np.mean(v)), 1) for w, v in t.items()})
    for i, s in enumerate(at):
        print(s, {w: round(100 * r[i][5], 1) for w, r in rows.items()})


if __name__ == "__main__":
    what, work, *rest = sys.argv[1:]
    {"cut": cut, "merge": merge, "app": app, "mus": mus, "score": score}[what](Path(work), *rest)
