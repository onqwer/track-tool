"""실제 녹음(정답 트랙이 있는 공개 자료)으로 분리 품질을 잰다. 합격/불합격 테스트가 아니라 재는 도구.

자료: SiSEC18-MUS 7초 묶음(https://zenodo.org/records/3270814, MUSDB18-7-STEMS.zip, 147MB). 저장소에 올리지 않는다.
   python tests/measure_real.py cache 자료/test 저장폴더 [--part 짝|홀]   # 모델 출력을 저장한다(곡마다 60MB쯤, 그래픽카드 없으면 오래 걸림)
   python tests/measure_real.py score 저장폴더 [--part 짝] [--method 내방법.py] [--json 결과.jsonl]

짝수 번째 곡으로 방법을 정하고, 홀수 번째 곡은 다 정한 뒤 한 번만 본다.
--method 파일에는 raw(tracks, mix) → tracks 를 둔다. 모델 출력 {이름: (2, 샘플)}을 받아 고친 것을 돌려준다.
파일을 불러올 때 tracktool.restore 등의 함수를 바꿔치기해도 된다. 방법이 있으면 지금 방식과의 차이를 함께 보여 준다.

점수는 앱의 보정까지 거친 최종 트랙으로 잰 SDR(dB). 갈라진 트랙은 정답과 같은 갈래끼리 더해서 잰다."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import plan as PL  # noqa: E402
from tracktool.clean import clean_tracks  # noqa: E402
from tracktool.restore import give_back  # noqa: E402

SR = 44100
PARTS = {"d": {"drums", "percussion", *PL.CHILDREN["drums"], *PL.CHILDREN["percussion"]},
         "v": {"vocals", "lead-vocal", "back-vocal"}, "b": {"bass", "double-bass"}}
NAMES = {"d": "드럼", "v": "보컬", "b": "베이스", "o": "나머지"}


def sdr(true, est) -> float:
    return float(10 * np.log10((true ** 2).sum() / (((true - est) ** 2).sum() + 1e-9) + 1e-9))


def stems_of(path: Path) -> dict[str, np.ndarray]:
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    got = {}
    for k, i in (("d", 1), ("b", 2), ("o", 3), ("v", 4)):
        raw = subprocess.run([exe, "-v", "error", "-i", str(path), "-map", f"0:a:{i}", "-ar", str(SR), "-ac", "2", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        got[k] = np.frombuffer(raw, "<f4").reshape(-1, 2).T
    n = min(x.shape[1] for x in got.values())
    return {k: x[:, :n].copy() for k, x in got.items()}


def cache(data: Path, out: Path, part: str | None):
    from tracktool import mega
    from tracktool.separate import BEATS, CUT, RENAME, SKIP, TUNED, VOICE, _steady, pick_device
    model = mega.load_mega(mega.cached_model(), pick_device("auto"))
    names = [RENAME.get(k, k) for k in model.names]
    out.mkdir(parents=True, exist_ok=True)

    def listen(x):
        y = np.zeros((len(names), 2, x.shape[1]), np.float32)
        for at, b in _steady(model, x):
            y[..., at:at + b.shape[-1]] = b
        return y

    for i, f in enumerate(sorted(data.glob("*.mp4"))):
        p = out / f"{i:02d}.npz"
        if p.exists() or part and (i % 2 == 1) != (part == "홀"):
            continue
        true = stems_of(f)
        mix = sum(true.values())
        n = mix.shape[1]
        long = np.concatenate([mix[:, ::-1], mix, mix[:, ::-1]], 1)  # 7초는 모델에 짧아서 앞뒤를 되비춰 늘린다
        one = listen(long)
        quiet = long - np.float32(CUT) * one[names.index("vocals")]
        two = listen(quiet)
        three = listen(quiet - np.float32(CUT) * sum(two[names.index(k)] for k in TUNED))
        got = {}
        for j, k in enumerate(names):
            y = (one if k in VOICE else three if k in BEATS else two)[j][:, n:2 * n]
            if k not in SKIP and np.sqrt((y ** 2).mean()) > 3e-4:
                got["R_" + k] = y
        np.savez(p, mix=mix, name=f.stem, **{"T_" + k: x for k, x in true.items()}, **got)
        print(i, f.stem, flush=True)


def finish(raw: dict[str, np.ndarray], mix: np.ndarray) -> dict[str, np.ndarray]:
    """앱이 분리 뒤에 하는 일(plan.apply_plan)을 파일 없이 그대로."""
    names, x = list(raw), np.stack(list(raw.values()))
    f = int(SR * PL.FRAME_SEC)
    rms = lambda y: np.sqrt((y.mean(1)[:, :y.shape[2] // f * f].reshape(len(y), -1, f) ** 2).mean(-1))  # noqa: E731
    flat, m = x.reshape(len(x), -1).astype(np.float64), mix.reshape(-1).astype(np.float64)
    stats = PL.choose_stems(names, flat @ flat.T, flat @ m, float(m @ m), rms(x), rms(mix[None])[0], mix.shape[1])
    keep = [s.name for s in stats if s.keep]
    parts = PL.folded(stats, keep)
    tracks, rest = {s.name: raw[s.name].copy() for s in stats if s.name in {*keep, *parts}}, mix.copy()
    PL._split_groups(tracks, rest)
    PL._grow(tracks, rest)
    for a in tracks.values():
        rest = rest - a
    if not tracks:
        return {PL.MERGE_TARGET: rest}
    family = {y for k in tracks for y in (k, PL.PARENT.get(k), *PL.CHILDREN.get(k, []), *PL.CHILDREN.get(PL.PARENT.get(k), []))}
    rest = give_back(tracks, rest, SR, {s.name: raw[s.name] for s in stats if s.keep and s.name not in family})
    tracks = clean_tracks({**tracks, PL.MERGE_TARGET: rest}, SR)
    PL.fold_drums(tracks, parts)
    return tracks


def points(tracks: dict, true: dict, mix) -> dict[str, float]:
    total = {p: sum((y for k, y in tracks.items() if k in s), np.zeros_like(mix)) for p, s in PARTS.items()}
    total["o"] = mix - sum(total.values())
    return {p: sdr(true[p], total[p]) for p in NAMES}


def score(folder: Path, part: str | None, method: str | None, save: str | None):
    rows = []
    files = [f for f in sorted(folder.glob("*.npz")) if not part or (int(f.stem) % 2 == 1) == (part == "홀")]
    songs = [np.load(f) for f in files]
    songs = [(int(f.stem), z) for f, z in zip(files, songs) if min(np.sqrt((z["T_" + k] ** 2).mean()) for k in "db") > 3e-3]
    load = lambda z: ({k[2:]: z[k] for k in z.files if k[:2] == "R_"}, z["mix"], {k: z["T_" + k] for k in NAMES})  # noqa: E731
    for i, z in songs:
        raw, mix, true = load(z)
        rows.append({"i": i, "name": str(z["name"]), "now": points(finish(raw, mix), true, mix)})
    if method:  # 지금 방식을 다 잰 뒤에 불러와야 바꿔치기가 섞이지 않는다
        spec = importlib.util.spec_from_file_location("method", method)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for row, (i, z) in zip(rows, songs):
            raw, mix, true = load(z)
            row["new"] = points(finish(mod.raw(raw, mix) if hasattr(mod, "raw") else raw, mix), true, mix)
    if save:
        Path(save).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    pick = np.random.default_rng(0).integers(0, len(rows), (4000, len(rows)))
    print(f"{len(rows)}곡")
    for p, ko in NAMES.items():
        a = np.array([r["now"][p] for r in rows])
        line = f"{ko:4s} 지금 평균 {a.mean():5.2f} 가운데 {np.median(a):5.2f} 5dB 아래 {(a < 5).sum()}곡"
        if method:
            d = np.array([r["new"][p] for r in rows]) - a
            lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5])
            line += f" | 차이 {d.mean():+.2f} [95% {lo:+.2f} ~ {hi:+.2f}] 나빠진 곡 {(d < -.1).sum()} 가장 나쁜 곡 {d.min():+.1f}"
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cache", "score"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--part", choices=["짝", "홀"])
    ap.add_argument("--method")
    ap.add_argument("--json")
    a = ap.parse_args()
    cache(a.folder, a.out, a.part) if a.what == "cache" else score(a.folder, a.part, a.method, a.json)
