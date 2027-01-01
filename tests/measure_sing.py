"""노래 음표 모델(tracktool/sing.py)을 사람이 적은 정답과 견준다. python tests/measure_sing.py <작업폴더> [모델 폴더]
들은 답은 작업폴더의 sing.json에 남는다. 모델 폴더 대신 "점수"라고 주면 듣지 않고 그 답으로 점수만 낸다.

작업폴더: items.json([{name, notes: [[시작, 끝, 음]], other: 다른 사람이 적은 것}]), <name>.wav, 있으면 app.json(예전 방법의 답).
measure_notes.py의 list와 app이 만드는 것과 같다. 정답 자료는 vocadito(Zenodo 5578807, CC BY 4.0), 음원은 저장소에 올리지 않는다.
F1은 음이 0.5반음 안, 시작이 50ms 안(끝까지: 끝이 길이의 20%나 50ms 안). 곡 4개씩 나란히 돌린다."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def f1(true, got, **more):
    import mir_eval
    if not len(got):
        return 0.
    t, g = (np.array([x[:3] for x in z], float) for z in (true, got))
    hz = lambda p: 440 * 2 ** ((p - 69) / 12)  # noqa: E731
    at = lambda z: np.column_stack([z[:, 0], np.maximum(z[:, 1], z[:, 0] + .02)]) + 1  # noqa: E731
    return 100 * mir_eval.transcription.precision_recall_f1_overlap(at(t), hz(t[:, 2]), at(g), hz(g[:, 2]), **({"offset_ratio": None} | more))[2]


def offset(pitches) -> float:
    """노래 전체가 피아노 음에서 얼마나 높거나 낮은지(반음, -0.5~0.5)"""
    return float(np.angle(np.exp(2j * np.pi * np.asarray(pitches, float)).mean()) / 2 / np.pi) if len(pitches) else 0.


def hear(job):
    wavs, models = job
    import librosa
    import torch

    from tracktool import sing
    torch.set_num_threads(1)
    model, out = sing._load(models), {}
    for w in wavs:
        out[Path(w).stem] = sing.hear(model, librosa.load(w, sr=sing.SR, mono=True)[0])
    return out


def main():
    work, models = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None
    items = json.loads((work / "items.json").read_text(encoding="utf-8"))
    wavs = [str(work / f"{x['name']}.wav") for x in items]
    got, keep = {}, work / "sing.json"
    if models == "점수":
        got = json.loads(keep.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor(4) as pool:
            for part in pool.map(hear, [(wavs[i::4], models) for i in range(4)]):
                got |= part
        keep.write_text(json.dumps(got), encoding="utf-8")
    app = json.loads((work / "app.json").read_text(encoding="utf-8")) if (work / "app.json").exists() else {}

    def moved(ns):  # 부른 음정의 치우침을 뺀 반음. 정답도 같은 만큼 옮겨야 견줄 수 있으므로 되돌려 놓고 잰다
        d = offset([n[2] for n in ns])
        return [(s, e, round(p - d) + d) for s, e, p in ns]
    ways = {"예전 앱": lambda x: app[x["name"]]["앱"]} if app else {}
    ways |= {"노래 모델": lambda x: got[x["name"]], "노래 모델, 가까운 반음(앱)": lambda x: [(s, e, round(p)) for s, e, p in got[x["name"]]],
             "노래 모델, 치우침을 맞춘 반음": lambda x: moved(got[x["name"]])}
    if all(x.get("other") for x in items):
        ways["다른 사람"] = lambda x: x["other"]
    for name, way in ways.items():
        a = np.array([(f1(x["notes"], way(x)), f1(x["notes"], way(x), offset_ratio=.2)) for x in items])
        print(f"{name}: 시작 {a[:, 0].mean():.1f}, 끝까지 {a[:, 1].mean():.1f} ({len(items)}곡)", flush=True)


if __name__ == "__main__":
    main()
