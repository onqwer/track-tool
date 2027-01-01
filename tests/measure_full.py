"""정답 트랙이 있는 곡 전체를 앱과 똑같이 나눠 품질·시간·메모리를 잰다. 합격/불합격 테스트가 아니라 재는 도구.

자료: MUSDB18-HQ(비상업·교육용, 저장소에 올리지 않는다). 곡 폴더에 mixture·drums·bass·other·vocals.wav가 있다.
   python tests/measure_full.py 자료/test 결과폴더 --songs 4 18 26 44 [--ways best careful]
곡 번호는 이름순으로 0부터. 결과폴더/result.jsonl에 한 줄씩 더하고, 이미 잰 것은 건너뛴다. 나눈 소리는 결과폴더/번호_방법에 남는다.
점수는 저장된 최종 트랙을 같은 갈래끼리 더해 잰 곡 전체 SDR(dB)."""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_real import NAMES, PARTS, sdr  # noqa: E402
from tracktool.audio_io import load_audio  # noqa: E402

FILES = {"d": "drums", "b": "bass", "o": "other", "v": "vocals"}


def watch_memory(stop, peak):
    """이 프로그램이 쓴 PC 메모리의 최댓값(GB)"""
    try:
        import psutil
    except ImportError:
        return
    p = psutil.Process()
    while not stop.wait(1):
        peak[0] = max(peak[0], p.memory_info().rss / 1e9)


def one(song: Path, out: Path, way: str) -> dict:
    import torch
    from tracktool.separate import separate
    stop, peak = threading.Event(), [0.0]
    threading.Thread(target=watch_memory, args=(stop, peak), daemon=True).start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    began, last = time.time(), [0.0]

    def say(f, msg):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            print(f"  {f * 100:5.1f}% {msg}", flush=True)
    final, _, stats = separate(song / "mixture.wav", out, careful=False if way == "fast" else None, best=way == "best", progress=say)
    took = time.time() - began
    stop.set()
    mix = load_audio(song / "mixture.wav")[0]
    got = {k: np.zeros_like(mix) for k in FILES}
    for k, p in final.items():
        got[next((g for g, names in PARTS.items() if k in names), "o")] += load_audio(p)[0]
    row = {"song": song.name, "way": way, "sec": round(mix.shape[1] / 44100, 1), "took": round(took),
           "gpu": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None, "ram": round(peak[0], 1),
           "sum_error": float(np.abs(sum(got.values()) - mix).max()), "tracks": list(final)}
    for k, name in FILES.items():
        true = load_audio(song / f"{name}.wav")[0]
        row[k] = round(sdr(true, got[k][:, :true.shape[1]]), 2)
    return row


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--songs", type=int, nargs="+", required=True)
    a.add_argument("--ways", nargs="+", default=["best", "careful"], choices=["best", "careful", "fast"])
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "result.jsonl"
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    songs = sorted(p for p in a.data.iterdir() if p.is_dir())
    for i in a.songs:
        for way in a.ways:
            if any(r["i"] == i and r["way"] == way for r in rows):
                continue
            print(i, songs[i].name, way, flush=True)
            row = {"i": i, **one(songs[i], a.out / f"{i:02d}_{way}", way)}
            rows.append(row)
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(" ", json.dumps(row, ensure_ascii=False), flush=True)
    for way in a.ways:
        mine = [r for r in rows if r["way"] == way]
        if mine:
            print(way, len(mine), "곡 평균", {NAMES[k]: round(float(np.mean([r[k] for r in mine])), 2) for k in FILES})


if __name__ == "__main__":
    main()
