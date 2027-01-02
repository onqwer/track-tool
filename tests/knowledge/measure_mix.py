"""전문가가 믹스한 곡의 범위를 재어 assets/mix.json을 만든다: python tests/knowledge/measure_mix.py <musdb18hq 폴더> [결과 파일]

MUSDB18-HQ의 학습용 100곡만 쓴다(시험용 50곡은 test_mix에서 맞는지 볼 때만). 소리는 저장하지 않고 백분위만 적는다."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def one(folder: str) -> dict:
    import soundfile as sf
    from tracktool.mix_ai import PARTS, measure
    parts = {}
    for k in PARTS:
        x, sr = sf.read(f"{folder}/{k}.wav", dtype="float32", always_2d=True)
        parts[k] = x.T
    return measure(parts, sr)


PCT = (5, 10, 25, 50, 75, 90, 95)


if __name__ == "__main__":
    t = time.time()
    songs = sorted(str(p) for p in (Path(sys.argv[1]) / "train").iterdir() if p.is_dir())
    with ProcessPoolExecutor(5) as ex:
        got = list(ex.map(one, songs))
    keys = sorted({k for g in got for k in g})
    usual = {k: [round(float(v), 2) for v in np.percentile([g[k] for g in got if k in g], PCT)] for k in keys}
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "tracktool" / "assets" / "mix.json"
    out.write_text(json.dumps({"from": f"MUSDB18-HQ train {len(got)}", "usual": usual}, indent=1), encoding="utf-8")
    print(len(got), "곡", round(time.time() - t), "초")
    for k, v in usual.items():
        print(k, v)
