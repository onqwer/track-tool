"""SheetSage2로 박·화음·조·구간을 찾아 곡마다 폴더에 쓴다. 쓰는 법: python tests/knowledge/listen.py <wav 폴더> <나갈 폴더> <곡 이름...>
필요한 것: torch 2.8, torchaudio 2.8, transformers 4.45.2, scipy, mir_eval, pretty_midi (모델 카드의 requirements.txt).
곡 전체를 한 번에 들려주면 중간부터 박의 시각이 밀린다. 40초씩 듣고 30초씩 옮기며, 겹친 곳은 창의 가운데 쪽 답을 쓴다.
설정마다 한 곡(RWC_P098)의 박 점수: 곡 전체 37%, 60초씩 86%, 40초씩 97%, 40초씩이되 뒤를 채우지 않으면 78%."""
import sys
import tempfile
import time
from pathlib import Path

import torch
import torchaudio
from transformers import AutoModel

SR, LONG, STEP, EDGE = 24000, 40, 30, 5
FILL = 120.0  # 뒤를 조용하게 채워 이 길이로 들려준다
ASK = ["timestamp", "downbeat_meter", "key", "chord_full"]


def rows(p):
    return [x.split("\t") for x in p.read_text(encoding="utf-8").splitlines() if x]


def listen(model, wav, out):
    y, sr = torchaudio.load(str(wav))
    y = torchaudio.functional.resample(y.mean(0), sr, SR).numpy()
    end, start = len(y) / SR, 0
    points, spans = {"beat": [], "downbeat": []}, {"chord": [], "key": []}
    while True:
        stop = min(start + LONG, end)
        lo, hi = start + EDGE if start else 0.0, end if stop >= end else stop - EDGE
        with tempfile.TemporaryDirectory() as d:
            model.transcribe(y[int(start * SR):int(stop * SR)], sampling_rate=SR, output_dir=d, dtype="bf16", prompts=ASK,
                             overlap_seconds=0, lookahead_seconds=0)
            for k, v in points.items():
                v += [[f"{float(r[0]) + start:.3f}", *r[1:]] for r in rows(Path(d) / f"{k}.lab") if lo <= float(r[0]) + start < hi]
            for k, v in spans.items():
                v += [[f"{max(float(r[0]) + start, lo):.3f}", f"{min(float(r[1]) + start, hi):.3f}", r[2]] for r in rows(Path(d) / f"{k}.lab")
                      if float(r[1]) + start > lo and float(r[0]) + start < hi]
        if stop >= end:
            break
        start += STEP
    out.mkdir(parents=True, exist_ok=True)
    for k, v in {**points, **spans}.items():
        (out / f"{k}.lab").write_text("".join("\t".join(r) + "\n" for r in v), encoding="utf-8")


if __name__ == "__main__":
    m = AutoModel.from_pretrained("m-a-p/SheetSage2", trust_remote_code=True).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    m.hparams.input_audio_length = m.config.input_audio_length = FILL
    for s in sys.argv[3:]:
        t = time.time()
        listen(m, Path(sys.argv[1]) / f"{s}.wav", Path(sys.argv[2]) / s)
        print(s, round(time.time() - t), "초", flush=True)
