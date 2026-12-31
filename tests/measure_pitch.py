"""실제 목소리로 음정 바꾸기 두 방식(지금 PSOLA, Rubber Band)을 견준다(PR #22 판정용). 합격/불합격 시험이 아니다.

python tests/measure_pitch.py 저장폴더 [--part 짝] [--code PR22폴더] [--jobs 4] [--json 결과.jsonl]
저장폴더: measure_real.py cache의 npz(정답 보컬 T_v만 쓴다). 고르게 이어지는 음을 찾아 앱처럼(tune_curve) 옮기고 잰다.
정답 소리는 없으므로 세 가지를 본다(모두 dB는 작을수록 좋음).
  음색  옮긴 소리의 배음 세기와, 원본 배음을 이은 윤곽을 새 높이에서 읽은 값의 차이. 높은 음은 윤곽 자체가 성글어 두 방식 모두 크게 나온다
  왕복  옮겼다가 되돌린 소리의 배음 세기와 원본의 차이(정답이 원본이라 확실하다. 대신 두 번 거친 값)
  높이  옮긴 높이의 오차(센트)
곡마다 평균을 낸 뒤 곡을 다시 뽑아 95% 범위를 낸다."""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 곡마다 프로세스를 나누므로 안에서는 하나씩
    os.environ.setdefault(_k, "1")
import numpy as np  # noqa: E402

SR = 44100
SHIFTS = (50, 100, -100, 300, -300)
BINS = ((0, 200), (200, 311), (311, 440), (440, 2000))


def notes_of(x, most=12):
    """0.3초 넘게 고르게 이어지는 음 [(시작 칸, 끝 칸, MIDI)] (5ms 칸). 큰 소리부터, 높이대가 고르게."""
    import librosa
    y = librosa.resample(x, orig_sr=SR, target_sr=22050)
    f, v, _ = librosa.pyin(y, fmin=80, fmax=1000, sr=22050, frame_length=1024, hop_length=220)
    m = np.where(v, 69 + 12 * np.log2(np.where(v, f, 440) / 440), np.nan)
    out, a = [], 0
    for i in range(1, len(m) + 1):
        if i == len(m) or np.isnan(m[i]) or np.isnan(m[i - 1]) or abs(m[i] - m[i - 1]) > .8 or abs(m[i] - np.nanmedian(m[a:i])) > 1.0:
            if (i - a) * 220 / 22050 >= .3 and not np.isnan(m[a]):
                s, e = a * 220 / 22050, (i - 1) * 220 / 22050
                w = x[int(s * SR):int(e * SR)]
                out.append((s, e, float(np.nanmedian(m[a:i])), float(np.sqrt((w ** 2).mean()))))
            a = i
    top = max((q[3] for q in out), default=0)
    out = sorted((q for q in out if q[3] > .1 * top), key=lambda q: -q[3])
    pick = []
    for lo, hi in BINS:
        pick += [q for q in out if lo <= 440 * 2 ** ((q[2] - 69) / 12) < hi][:most // 3]
    return pick


def harm(y, at, f0, top=5000):
    """at(샘플) 둘레 45ms에서 배음마다의 세기(dB)."""
    h = int(.0225 * SR)
    w = y[at - h:at + h] * np.hanning(2 * h)
    k = np.arange(1, max(int(top / f0), 1) + 1)
    t = np.arange(-h, h) / SR
    return k * f0, 20 * np.log10(np.abs(np.exp(-2j * np.pi * np.outer(k * f0, t)) @ w) + 1e-7)


def gap(a, b):
    """두 배음 세기의 차이. 전체 크기 차이는 빼고, 가장 큰 배음보다 45dB 넘게 작은 것은 보지 않는다."""
    m = b > b.max() - 45
    if m.sum() < 3:
        return np.nan
    d = a[m] - b[m]
    return float(np.abs(d - np.median(d)).mean())


def one(job):
    path, code = job
    sys.path.insert(0, code)
    from tracktool import flex as X
    from tracktool import pb
    os.environ.pop("TRACKTOOL_PITCH", None)
    z = np.load(path)
    x = z["T_v"].astype(np.float32)
    rows = []
    for s, e, p, _ in notes_of(x.mean(0)):
        lo, hi = max(int((s - .2) * SR), 0), min(int((e + .2) * SR), x.shape[1])
        y = x[:, lo:hi]
        a, b = int((s - lo / SR) / X.STEP), int((e - lo / SR) / X.STEP)
        f, like = X.pitch_curve(y.mean(0), SR, lambda t: p if a <= t / X.STEP < b else None)  # noqa: B023
        good = [i for i in range(a + 10, b - 10, 4) if i < len(f) and like[i] > .8 and int(.03 * SR) < i * X.STEP * SR < y.shape[1] - int(.03 * SR)]
        if len(good) < 5:
            continue
        base = float(np.median(f[good]))
        for c in SHIFTS:
            cur = X.tune_curve(f, like, [{"s": a, "e": b, "p": p, "fit": False, "by": float(c)}], 0)
            r = 2 ** (cur / 1200)
            back = 1 / r
            for name in ("psola", "rb"):
                go = (lambda q, rr, ff: X.shift_pitch(q, SR, rr, ff, like)) if name == "psola" else (lambda q, rr, ff: pb.shift_pitch(q, SR, rr))  # noqa: B023
                u = go(y, r, f)
                w = go(u, back, f * r)
                mu, mw, mx = u.mean(0), w.mean(0), y.mean(0)
                g, _ = X.pitch_curve(mu, SR, lambda t: p + c / 100 if a <= t / X.STEP < b else None)  # noqa: B023
                tone, trip, off = [], [], []
                for i in good:
                    at = int(i * X.STEP * SR)
                    fx, lx = harm(mx, at, f[i])
                    fu, lu = harm(mu, at, f[i] * r[i])
                    ok = fu <= fx[-1]
                    if ok.sum() >= 3:
                        tone.append(gap(lu[ok], np.interp(fu[ok], fx, lx)))
                    trip.append(gap(harm(mw, at, f[i])[1], lx))
                    if g[i] > 0:
                        off.append(abs(1200 * np.log2(g[i] / (f[i] * r[i]))))
                rows.append({"song": Path(path).stem, "f0": base, "c": c, "how": name, "tone": float(np.nanmean(tone)) if tone else np.nan,
                             "trip": float(np.nanmean(trip)), "cents": float(np.median(off)) if off else np.nan})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--part", choices=["짝", "홀"])
    ap.add_argument("--code", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json")
    a = ap.parse_args()
    files = [str(f) for f in sorted(a.folder.glob("*.npz")) if not a.part or (int(f.stem) % 2 == 1) == (a.part == "홀")]
    files = [f for f in files if np.sqrt((np.load(f)["T_v"] ** 2).mean()) > 3e-3]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for part in pool.map(one, [(f, a.code) for f in files]) for r in part]
    if a.json:
        Path(a.json).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    print(f"보컬이 있는 {len(files)}곡, 음 {len(rows) // 2 // len(SHIFTS)}개. 값은 곡 평균의 평균, 차이는 Rubber Band - PSOLA(음수면 Rubber Band가 나음)")
    rng = np.random.default_rng(0)
    for lo, hi in BINS:
        for cs in ((50,), (100, -100), (300, -300)):
            sel = [r for r in rows if lo <= r["f0"] < hi and r["c"] in cs]
            songs = sorted({r["song"] for r in sel})
            if not songs:
                continue
            cells = []
            for key, ko in (("tone", "음색"), ("trip", "왕복"), ("cents", "높이")):
                v = np.array([[np.nanmean([r[key] for r in sel if r["song"] == s and r["how"] == h] or [np.nan]) for h in ("psola", "rb")] for s in songs])
                v = v[~np.isnan(v).any(1)]
                if not len(v):
                    continue
                d = v[:, 1] - v[:, 0]
                q = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
                cells.append(f"{ko} {v[:, 0].mean():.2f} -> {v[:, 1].mean():.2f} ({d.mean():+.2f} [{q[0]:+.2f}~{q[1]:+.2f}], 나빠진 곡 {(d > 0).sum()}/{len(d)})")
            print(f"{lo}~{hi}Hz {'/'.join(f'{c:+d}' for c in cs)}센트, {len(songs)}곡 {len(sel) // 2 // len(cs)}음: " + " | ".join(cells))


if __name__ == "__main__":
    main()
