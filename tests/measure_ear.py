"""노트 만들기에 두 번째 귀(notes_ai.py)를 넣기 전과 뒤를, 정답 있는 실제 노래(RWC 팝의 고르기 곡)를 앱으로 나눈 트랙에서 견준다.
python tests/measure_ear.py <RWC wav 폴더> <rwc-annotations 폴더> <나갈 폴더> [곡 수]
measure_rwc.py(클라우드 측정 도구)가 같은 폴더에 있어야 한다. 곡마다 한 번만 나누고(빠르게) 같은 트랙으로 노트를 두 번 만든다.
이미 만든 곡은 건너뛰고, 점수는 늘 다시 낸다. 나눈 소리는 지운다. 음원과 결과는 저장소에 올리지 않는다."""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_rwc import f1, hit, songs, truth  # noqa: E402

NOT = {"drums", "kick", "snare", "hh", "toms", "percussion"}
SETS = {"드럼 빼고 모두": lambda t: t not in NOT, "노래 빼고": lambda t: t not in NOT and "vocal" not in t, "베이스": lambda t: t.startswith("bass"),
        "노래": lambda t: "vocal" in t}


def make(wav: Path, out: Path):
    from tracktool import notes_ai, score
    from tracktool.separate import separate
    work = out / "_work"
    t = time.time()
    stems = {k: str(v) for k, v in separate(wav, work / "stems", careful=False)[0].items()}
    cut, on = time.time() - t, notes_ai.ready
    assert on(), "MuScriptor를 쓸 수 없습니다"
    for name, ready in (("전", lambda: False), ("뒤", on)):
        notes_ai.ready, t = ready, time.time()
        s = score.build_score(stems, work)
        took = time.time() - t
        keep = {k: s[k] for k in ("seconds", "notes", "notes_by", "tracks")} | {"took": took}
        (out / f"{name}.json").write_text(json.dumps(keep, ensure_ascii=False), encoding="utf-8")
        print(out.name, name, s["notes_by"], f"{len(s['notes'])}음, {took:.0f}초", flush=True)
    notes_ai.ready = on
    shutil.rmtree(work, ignore_errors=True)
    print(out.name, f"나누기 {cut:.0f}초", flush=True)


def main():
    wavs, ann, root, n = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 10
    table = {k: [] for k in SETS}
    for s in songs(n):
        out = root / s
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "뒤.json").exists():
            make(wavs / f"{s}.wav", out)
        true, got = truth(ann, s)["notes"], {k: json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in ("전", "뒤")}
        for name, pick in SETS.items():
            real, row = [x for x in true if pick(x["t"])], []
            for k in ("전", "뒤"):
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
              f"맞은 비율 {m[1]:.1f} → {m[5]:.1f}, 찾은 비율 {m[2]:.1f} → {m[6]:.1f}, 늦음 {10 * m[3]:+.0f} → {10 * m[7]:+.0f}ms")


if __name__ == "__main__":
    main()
