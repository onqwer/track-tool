"""E9: 400Hz 아래 베이스·나머지 가르기를 실제 녹음으로 잰다. measure_real.py cache 의 저장폴더를 그대로 쓴다.

1) 추적(정답 사용, 숫자만):  python tests/measure_lowend.py 저장폴더 --part 짝
   - 최종 베이스 트랙에서 찾은 음높이의 배음 자리(h>0.5)에 정답 베이스 에너지와 정답 나머지 에너지가 각각 몇 % 드는지.
     둘의 차이가 작으면 배음이라는 근거로는 가를 수 없다(먼저 이것부터 본다, E8의 '정답 없이 가려낼 수 있는지').
   - 지금 새는 양: 400Hz 아래 최종 베이스 오차와 나머지 오차(정답 에너지 대비 %), 150Hz 아래 / 150~400Hz.
   - 한계: 400Hz 아래 몫을 정답 몫으로 바꾸면 베이스·나머지가 몇 dB 오르는지(같은 '몫 바꾸기' 식, 위상은 그대로).
   - 방법(정답 없이): split의 세기 0.5 / 1 / 2, 모델 몫 믿음 1 / 0.8, 위 끝 150 / 400Hz일 때 베이스·나머지·다른 트랙의 차이.
2) 최종 점수로 견주기(measure_real과 같은 표):
   LOWEND_STRENGTH=1 LOWEND_TOP=400 LOWEND_TRUST=1 python tests/measure_real.py score 저장폴더 --part 짝 --method tests/measure_lowend.py
   방법을 정한 뒤 홀수 곡에서 한 번만: --part 홀
   (이 파일을 --method로 부르면 plan.fold_drums 뒤에 lowend.split을 붙인다. 앱의 마지막 단계 바로 뒤다.)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import lowend as L  # noqa: E402
from tracktool import plan as PL  # noqa: E402

SR = 44100
MEASURE = Path(__file__).resolve().parent / "measure_real.py"
GRID = [(s, t) for t in (1.0, 0.8) for s in (0.5, 1.0, 2.0)]   # (세기, 믿음)

if __name__ == "method":  # measure_real.py --method 로 불렸다
    _fold = PL.fold_drums
    S, TOP = float(os.environ.get("LOWEND_STRENGTH", "1")), float(os.environ.get("LOWEND_TOP", "400"))
    TRUST = float(os.environ.get("LOWEND_TRUST", "1"))

    def _fold_then_split(tracks, parts):
        _fold(tracks, parts)
        new = L.split(tracks, SR, S, TOP, TRUST)
        tracks.clear()
        tracks.update(new)
    PL.fold_drums = _fold_then_split


def _measure():
    m = importlib.util.spec_from_file_location("measure_real", MEASURE)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    return mod


def oracle(tracks: dict, tb: np.ndarray, to: np.ndarray, top: float) -> dict:
    """400Hz 아래 몫을 정답 몫 |Tb|²/(|Tb|²+|To|²)으로 바꾼 트랙(split과 같은 식)."""
    bass = [k for k in tracks if k in L.BASS]
    other = [k for k in tracks if k not in L.NOT_OTHER]
    if not bass or not other:
        return dict(tracks)
    n = tb.shape[1]
    B, O = sum(L._stft(tracks[k]) for k in bass), sum(L._stft(tracks[k]) for k in other)
    f = np.fft.rfftfreq(L.N_FFT, 1 / SR)
    lo = f < top
    b, o = B[:, lo], O[:, lo]
    r = np.abs(b) ** 2 / (np.abs(b) ** 2 + np.abs(o) ** 2 + 1e-12)
    pb, po = np.abs(L._stft(tb)[:, lo]) ** 2, np.abs(L._stft(to)[:, lo]) ** 2
    w = pb / (pb + po + 1e-12)
    D = np.zeros_like(B)
    D[:, lo] = (w - r) * (b + o)
    d = L._istft(D, n).astype(tb.dtype)
    out = dict(tracks)
    out[bass[0]] = tracks[bass[0]] + d
    out[other[0]] = tracks[other[0]] - d
    return out


def analyse(z, MR) -> dict:
    raw = {k[2:]: z[k] for k in z.files if k[:2] == "R_"}
    mix, true = z["mix"], {k: z["T_" + k] for k in MR.NAMES}
    tracks = MR.finish(raw, mix)
    now = MR.points(tracks, true, mix)
    row = {}
    f = np.fft.rfftfreq(L.N_FFT, 1 / SR)
    lo = f < L.TOP
    bass = [k for k in tracks if k in L.BASS]
    if not bass:
        return {}
    Yb = sum(L._stft(tracks[k]) for k in bass)
    Tb, To = L._stft(true["b"]), L._stft(true["o"])
    Yo = L._stft(mix - sum(sum((y for k, y in tracks.items() if k in s), np.zeros_like(mix)) for s in MR.PARTS.values()))
    f0 = L.pitch(np.abs(Yb).mean(0)[lo], f[lo])
    h = L.harmonic(f0, f[lo])[None]
    for name, band in (("<150", f[lo] < 150), ("150-400", f[lo] >= 150)):
        m = band[None, :, None]
        eb, eo = (np.abs(Tb[:, lo]) ** 2 * m), (np.abs(To[:, lo]) ** 2 * m)
        row[f"b_in{name}"] = 100 * (eb * (h > .5)).sum() / (eb.sum() + 1e-12)
        row[f"o_in{name}"] = 100 * (eo * (h > .5)).sum() / (eo.sum() + 1e-12)
        row[f"b_err{name}"] = 100 * (np.abs(Yb[:, lo] - Tb[:, lo]) ** 2 * m).sum() / (np.abs(Tb) ** 2).sum()
        row[f"o_err{name}"] = 100 * (np.abs(Yo[:, lo] - To[:, lo]) ** 2 * m).sum() / (np.abs(To) ** 2).sum()
    voiced = (f0 > 0).mean()
    row["voiced"] = 100 * voiced
    for top in (150, 400):
        got = MR.points(oracle(tracks, true["b"], true["o"], top), true, mix)
        row[f"orc{top}_b"], row[f"orc{top}_o"] = got["b"] - now["b"], got["o"] - now["o"]
        for s, tr in GRID:
            got = MR.points(L.split(tracks, SR, s, top, tr), true, mix)
            for p in MR.NAMES:
                row[f"s{s}t{tr}_{top}_{p}"] = got[p] - now[p]
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--part", choices=["짝", "홀"])
    ap.add_argument("--song", type=int)
    a = ap.parse_args(argv)
    MR = _measure()
    rows = []
    for f in sorted(a.folder.glob("*.npz")):
        i = int(f.stem)
        if a.part and (i % 2 == 1) != (a.part == "홀") or a.song is not None and i != a.song:
            continue
        z = np.load(f)
        if min(np.sqrt((z["T_" + k] ** 2).mean()) for k in "db") <= 3e-3:  # measure_real.score와 같은 거르기
            continue
        r = analyse(z, MR)
        if r:
            rows.append(r)
            print(i, flush=True, file=sys.stderr)
    if not rows:
        print("잴 곡이 없어요")
        return
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    pick = np.random.default_rng(0).integers(0, len(rows), (4000, len(rows)))
    ci = lambda k: np.percentile(np.array([r[k] for r in rows])[pick].mean(1), [2.5, 97.5])  # noqa: E731
    print(f"{len(rows)}곡, 베이스 음높이를 찾은 프레임 {m['voiced']:.0f}%")
    print("배음 자리(h>0.5)에 드는 에너지 %  — 베이스와 나머지의 차이가 클수록 가를 수 있다")
    for b in ("<150", "150-400"):
        print(f"  {b:8s} 정답 베이스 {m['b_in' + b]:5.1f}  정답 나머지 {m['o_in' + b]:5.1f}")
    print("지금 오차(정답 에너지 대비 %)")
    for b in ("<150", "150-400"):
        print(f"  {b:8s} 베이스 {m['b_err' + b]:5.2f}  나머지 {m['o_err' + b]:5.2f}")
    print("한계: 몫을 정답 몫으로 바꾸면(dB)")
    for top in (150, 400):
        print(f"  ~{top}Hz  베이스 {m[f'orc{top}_b']:+.2f}  나머지 {m[f'orc{top}_o']:+.2f}")
    print("방법(정답 없이, dB 차이, [95%]):")
    for top in (150, 400):
        for s, tr in GRID:
            cells = []
            for p, ko in MR.NAMES.items():
                k = f"s{s}t{tr}_{top}_{p}"
                lo, hi = ci(k)
                cells.append(f"{ko} {m[k]:+.2f} [{lo:+.2f}~{hi:+.2f}]")
            print(f"  ~{top}Hz 세기 {s} 믿음 {tr}: " + ", ".join(cells))


if __name__ == "__main__":
    main()
