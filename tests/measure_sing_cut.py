"""노래 음표 모델(tracktool/sing.py)을 앱이 나눈 트랙에서 잰다. measure_sing.py는 반주 없이 부른 노래라 이것으로 채운다.
python tests/measure_sing_cut.py <RWC wav 폴더> <rwc-annotations 폴더> <나갈 폴더> <모델 폴더> [곡 수]

RWC 팝의 고르기 곡을 "빠르게"로 한 번 나누고, 같은 트랙으로 노트를 두 번 만든다(노래 모델 끔/켬). MuScriptor는 노래를 듣지 않으므로 둘 다 끈다.
방법은 vocadito에서 이미 정해졌고 여기서는 고르지 않는다. 합격 기준(결과를 보기 전에 적음, 2027-01-02):
  ① 노래의 시작 F1(높이가 같고 50ms 안) 차이의 95% 아래끝이 0보다 크다 ② 노래가 아닌 트랙의 노트는 하나도 바뀌지 않는다.
정답은 사람이 확인한 MIDI의 멜로디 한 줄이다. 코러스는 정답에 없어 두 방법 모두 '틀림'으로 센다. 확인 50곡은 쓰지 않는다.
이미 한 곡은 건너뛴다. 나눈 소리는 지운다. 음원과 결과는 저장소에 올리지 않는다."""
import functools
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from measure_ear import f1, hit, songs, truth  # noqa: E402

WAYS = ("예전", "노래 모델")


def make(wav: Path, out: Path, models: str) -> None:
    from tracktool import notes_ai, score, sing
    from tracktool.separate import separate
    work, t = out / "_work", time.time()
    shutil.rmtree(work, ignore_errors=True)
    stems = {k: str(v) for k, v in separate(wav, work / "stems", careful=False)[0].items()}
    keep: dict = {"cut": time.time() - t, "tracks": list(stems)}
    notes_ai.ready, listen, quiet = (lambda: False), sing.listen, sing.off
    for way in WAYS:
        sing.off = (lambda: True) if way == WAYS[0] else quiet
        sing.listen = functools.partial(listen, model_dir=models)
        t = time.time()
        s = score.build_score(stems, work)
        assert "sung_by" not in s and (way == WAYS[0]) == ("sung" not in s), s.get("sung_by")
        keep[way] = {"notes": s["notes"], "took": time.time() - t}
    sing.off, sing.listen = quiet, listen
    shutil.rmtree(work, ignore_errors=True)
    tmp = out / "both.tmp"
    tmp.write_text(json.dumps(keep, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out / "both.json")
    print(out.name, keep["tracks"], {w: f"{len(keep[w]['notes'])}음 {keep[w]['took']:.0f}초" for w in WAYS}, flush=True)


def main() -> None:
    wavs, ann, root, models = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    rows, same = [], True
    for s in songs(int(sys.argv[5]) if len(sys.argv) > 5 else 20):
        out = root / s
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "both.json").exists():
            make(wavs / f"{s}.wav", out, models)
        got = json.loads((out / "both.json").read_text(encoding="utf-8"))
        real = [x for x in truth(ann, s) if "vocal" in x["t"]]
        other = [[n for n in got[w]["notes"] if "vocal" not in n["t"]] for w in WAYS]
        same &= other[0] == other[1]
        row = []
        for w in WAYS:
            mine = [n for n in got[w]["notes"] if "vocal" in n["t"]]
            h, wide = hit(mine, real), hit(mine, real, .1)
            row += [f1(h, len(real)), h.sum() / max(len(h), 1), h.sum() / max(len(real), 1), f1(wide, len(real))]
        rows.append(row)
        print(f"{s} 정답 {len(real)}음  F1 {100 * row[0]:.1f} → {100 * row[4]:.1f}  (100ms {100 * row[3]:.1f} → {100 * row[7]:.1f})", flush=True)
    r = 100 * np.array(rows)
    d, m = r[:, 4:] - r[:, :4], r.mean(0)
    pick = np.random.default_rng(0).integers(0, len(d), (4000, len(d)))
    for j, name in enumerate(("시작 F1 50ms", "맞은 비율", "찾은 비율", "시작 F1 100ms")):
        lo, hi = np.percentile(d[pick, j].mean(1), [2.5, 97.5])
        print(f"{name}: {m[j]:.1f} → {m[j + 4]:.1f} ({d[:, j].mean():+.1f} [95% {lo:+.1f} ~ {hi:+.1f}], 나빠진 곡 {(d[:, j] < -.5).sum()}, 가장 나쁜 곡 {d[:, j].min():+.1f})")
    low = np.percentile(d[pick, 0].mean(1), 2.5)
    print(len(r), "곡, 다른 트랙의 노트", "그대로" if same else "바뀜", "→", "합격" if same and low > 0 else "불합격")


if __name__ == "__main__":
    main()
