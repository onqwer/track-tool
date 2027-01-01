"""곡마다 드럼 트랙이 왜 따로 남았는지, 왜 빠졌는지 찍는다(N7). 앱이 나눈 작업 폴더의 stems/raw를 읽기만 한다.

    python tests/why_stems.py output                  # output 안의 작업 모두
    python tests/why_stems.py output/곡1 output/곡2    # 작업 몇 개
    python tests/why_stems.py output --no-adtof       # 타점 모델 없이(예전 규칙의 판단만)

한 줄에 곡 하나: 드럼의 몫(원곡 에너지 대비), 들리는 시간, 타점이 든 칸의 비율, 걸린 조건, 예전 규칙과 새 규칙의 판단.
걸린 조건은 예전 규칙에서 드럼을 빼게 한 것을 모두 적는다:
  목록     몫이 0.2%(MIN_LISTED) 미만이라 raw에도 남지 않음
  시간     들리는 시간이 5%(MIN_ACTIVE) 미만 ('들린다' = 그 순간 원곡보다 20dB 이내로 크고 -50dBFS 이상)
  에너지   몫이 1%(MIN_GAIN) 미만
  겹침     이미 고른 트랙과 겹쳐 뺄 때 줄어드는 몫이 1% 미만 (어느 트랙과인지 적음)
  한도     트랙 수 한도(MAX_AUTO)에 닿음
드럼 세부(킥·스네어·하이햇·탐)가 따로 남았으면 그것도 적는다. 같은 줄이 --tsv면 탭으로 나뉘어 나온다."""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import plan as PL  # noqa: E402
from tracktool.separate import HITS_DIR, drum_hit_share  # noqa: E402


def measure(raw_dir: Path):
    """plan.load_stats가 다시 계산하는 것과 같은 값 → (이름들, gram, 원곡 에너지, 트랙 구간 음량, 원곡 구간 음량, 길이, sr)"""
    names = sorted(p.stem for p in raw_dir.glob("*.flac"))
    files = [sf.SoundFile(str(p)) for p in (raw_dir / PL.MIX_FILE, *(raw_dir / f"{k}.flac" for k in names))]
    try:
        sr, n = files[0].samplerate, files[0].frames
        frame = int(sr * PL.FRAME_SEC)
        gram, rms = np.zeros((len(files),) * 2), []
        for s in range(0, n, frame * 100):
            size = min(frame * 100, -(-(n - s) // frame) * frame)
            x = np.stack([f.read(size, dtype="float32", always_2d=True, fill_value=0) for f in files])
            x[1:] /= PL.RAW_GAIN
            flat = x.reshape(len(files), -1).astype(np.float64)
            gram += flat @ flat.T
            rms.append(np.sqrt((flat.reshape(len(files), -1, frame * x.shape[2]) ** 2).mean(-1)))
    finally:
        for f in files:
            f.close()
    frames = np.concatenate(rms, 1)
    return names, gram[1:, 1:], gram[1:, 0], gram[0, 0], frames[1:], frames[0], n, sr


def blocked(names, gram, dot, energy, frames, mix_frames, kept_names) -> list[str]:
    """예전 규칙에서 드럼을 빼게 한 조건들"""
    if "drums" not in names:
        return ["목록"]
    d, own = names.index("drums"), np.diag(gram)
    active = ((frames > mix_frames * 0.1) & (frames > 10 ** (-50 / 20))).mean(1)
    kept = [names.index(k) for k in kept_names if k in names and k != "drums"]
    out = []
    if active[d] < PL.MIN_ACTIVE:
        out.append("시간")
    if own[d] < PL.MIN_GAIN * energy:
        out.append("에너지")
    gain = 2 * (dot[d] - gram[d, kept].sum()) - own[d]
    if own[d] >= PL.MIN_GAIN * energy and gain < PL.MIN_GAIN * energy and kept:
        over = max(kept, key=lambda j: gram[d, j])
        out.append(f"겹침({names[over]})")
    if len(kept) >= PL.MAX_AUTO:
        out.append("한도")
    return out


def one(job: Path, adtof: bool) -> dict | None:
    raw = job / "stems" / "raw"
    if not (raw / PL.MIX_FILE).is_file():
        return None
    names, gram, dot, energy, frames, mix_frames, n, sr = measure(raw)
    if not names:
        return None
    old = PL.choose_stems(names, gram, dot, energy, frames, mix_frames, n, PL._exact(raw), drums_rule=False)
    kept_old = [s.name for s in old if s.keep]
    row = {"곡": job.name, "몫%": "-", "시간%": "-", "타점%": "-", "걸린 조건": "", "예전": "drums" in kept_old, "새": None,
           "세부": ",".join(k for k in kept_old if PL.PARENT.get(k) == "drums")}
    if "drums" in names:
        d = names.index("drums")
        active = ((frames > mix_frames * 0.1) & (frames > 10 ** (-50 / 20))).mean(1)
        row["몫%"], row["시간%"] = f"{gram[d, d] / energy * 100:.2f}", f"{active[d] * 100:.1f}"
        if adtof:
            x = sf.read(str(raw / "drums.flac"), dtype="float32", always_2d=True)[0].mean(1) / PL.RAW_GAIN
            hits = drum_hit_share(x, sr)
            row["타점%"] = "-" if hits is None else f"{hits * 100:.1f}"
        # separate와 같은 차례: 먼저 타점 없이 고르고, 드럼이 빠졌을 때만 타점을 보고 다시 고른다
        new = PL.choose_stems(names, gram, dot, energy, frames, mix_frames, n, PL._exact(raw))
        if adtof and hits is not None and not any(s.name == "drums" and s.keep for s in new):
            new = PL.choose_stems(names, gram, dot, energy, frames, mix_frames, n, PL._exact(raw), hits=hits)
        row["새"] = any(s.name == "drums" and s.keep for s in new)
    else:
        row["새"] = False
        if (raw / HITS_DIR).is_dir():
            row["세부"] += (" " if row["세부"] else "") + "hits:" + ",".join(p.stem for p in (raw / HITS_DIR).glob("*.flac"))
    if not row["예전"]:
        row["걸린 조건"] = " ".join(blocked(names, gram, dot, energy, frames, mix_frames, kept_old))
    return row


def jobs(paths) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if (p / "stems" / "raw").is_dir():
            out.append(p)
        else:
            out += sorted(q for q in p.iterdir() if (q / "stems" / "raw").is_dir())
    return out


def main(argv=None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--no-adtof", action="store_true")
    ap.add_argument("--tsv", action="store_true")
    a = ap.parse_args(argv)
    rows = [r for r in (one(j, not a.no_adtof) for j in jobs(a.paths)) if r]
    keys = ["곡", "몫%", "시간%", "타점%", "걸린 조건", "예전", "새", "세부"]
    yes = lambda v: "둠" if v is True else "뺌" if v is False else "-"  # noqa: E731
    for r in rows:
        cells = [yes(r[k]) if k in ("예전", "새") else str(r[k]) for k in keys]
        print("\t".join(cells) if a.tsv else " | ".join(cells))
    changed = [r["곡"] for r in rows if r["예전"] != r["새"]]
    print(f"{len(rows)}곡, 드럼을 둔 곡: 예전 {sum(r['예전'] for r in rows)}, 새 {sum(bool(r['새']) for r in rows)}. 판단이 바뀐 곡: {', '.join(changed) or '없음'}")
    return rows


if __name__ == "__main__":
    main()
