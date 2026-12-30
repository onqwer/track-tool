"""'나머지 악기' 오차 가운데 어느 정답과도 맞지 않는 찌꺼기(E1에서 13.2%)의 정체를 가른다 (클라우드 E8). 숫자만 찍는 추적 도구.

measure_real.py cache 가 만든 저장폴더(곡마다 NN.npz: mix, T_d/T_v/T_b/T_o, R_<모델 출력>)를 그대로 읽는다.
   python tests/trace_residue.py 저장폴더 --part 짝 [--song 4] [--songs] [--json 결과.jsonl]

재는 대상: 앱과 같은 처리(measure_real.finish)를 거친 최종 트랙에서 나머지 = 원곡 - (드럼+보컬+베이스). measure_real.score와 같다.
STFT(2048, 홉 512)의 칸(채널·주파수·프레임)마다 본다. 모든 값은 그 곡 정답 나머지 에너지 대비 %, 곡 평균.

1) 찌꺼기 (E1과 같은 정의): 음역 6개마다 최종 나머지 Y를 정답 넷으로 최소제곱 회귀  Y ≈ Σ a_p·T_p + R.  R이 찌꺼기.
   칸마다  |R|² = (|Y|-|P|)² + 2|Y||P|(1-cos Δφ)   (P = Σ a_p·T_p, 회귀로 설명된 부분)
   → '크기' = 회귀 몫과 크기가 다름,  '위상' = 크기는 맞는데 위상이 다름.  두 항의 합이 정확히 |R|².
2) 오차 전체 E = Y - T_o 도 같은 식으로  |E|² = (|Y|-|T_o|)² + 2|Y||T_o|(1-cos Δφ)  로 가른다.
3) 회귀를 잘게 할수록 찌꺼기가 얼마나 줄어드는지: 6음역·곡 전체(E1) → 주파수 칸마다·곡 전체 → 주파수 칸마다·0.5초마다.
   잘게 했을 때 크게 줄면 그 몫은 '시간·주파수에 따라 바뀌는 몫(마스크)'이라 정답 섞음으로 설명되는 소리이고,
   그래도 남는 것이 진짜 정답에 없는 소리(위상 깨짐, 만들어진 소리)다.
4) 칸의 갈래: 음역 6개 / 세기(원곡 칸 세기, 곡의 가장 센 칸 대비 dB) / 겹친 정도
   (정답 넷 가운데 그 칸에서 가장 센 것의 1/10 넘는 에너지를 가진 수: 1=혼자 … 4=모두, 0=조용한 칸(-60dB 아래)).
   겹친 칸에는 '나머지가 그 칸 에너지의 몇 %인가'로도 나눈다.
5) 이론상 한계: 최종 나머지의 STFT에서 위상만 정답 나머지 위상으로 바꾸면(크기는 그대로), 크기만 정답으로 바꾸면(위상은 그대로),
   원곡 위상을 쓰면 SDR이 몇 dB 오르는지. 되돌린 뒤 시간 영역에서 잰다. 겹친 칸(2개 이상)에서만 바꾼 값도.
한계: 칸 단위의 크기/위상 가르기는 STFT 위에서의 근사다(STFT를 바꾼 뒤 되돌리면 칸 값이 조금 달라진다). 5)는 되돌린 뒤 재서 정확하다."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SR = 44100
N_FFT, HOP = 2048, 512
BANDS = ((0, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 6000), (6000, 22051))
LEVELS = ((-20, 1), (-40, -20), (-60, -40), (-999, -60))   # 원곡 칸 세기, 곡의 가장 센 칸 대비 dB
OV = (0, 1, 2, 3, 4)
SHARE = ((0.0, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.01))  # 겹친 칸에서 나머지가 차지하는 에너지 몫
PARTS = ("d", "v", "b", "o")
BLOCK_SEC = 0.5
MEASURE = Path(__file__).resolve().parent / "measure_real.py"


def load_measure():
    m = importlib.util.spec_from_file_location("measure_real", MEASURE)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    return mod


def spec(x):
    from scipy.signal import stft
    return stft(x.astype(np.float32), nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="zeros", padded=True)[2].astype(np.complex128)


def back(Y, n):
    from scipy.signal import istft
    y = istft(Y, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=True)[1][:, :n]
    return np.pad(y, ((0, 0), (0, n - y.shape[1]))) if y.shape[1] < n else y


def sdr(t, e) -> float:
    return float(10 * np.log10((t ** 2).sum() / (((t - e) ** 2).sum() + 1e-12) + 1e-12))


def fit(S, Y, groups):
    """S (4, 채널, 주파수, 프레임), Y 같은 꼴. groups: 칸마다 묶음 번호 (채널, 주파수, 프레임) 정수.
    묶음마다 복소 이득 4개를 최소제곱으로 구해 P = Σ a_p S_p 를 돌려준다."""
    g = groups.ravel()
    A = S.reshape(4, -1).T              # (칸, 4)
    y = Y.ravel()
    n = int(g.max()) + 1
    G = np.zeros((n, 4, 4), complex)
    b = np.zeros((n, 4), complex)
    outer = A.conj()[:, :, None] * A[:, None, :]
    for i in range(4):
        b[:, i] = np.bincount(g, (A[:, i].conj() * y).real, n) + 1j * np.bincount(g, (A[:, i].conj() * y).imag, n)
        for j in range(4):
            G[:, i, j] = np.bincount(g, outer[:, i, j].real, n) + 1j * np.bincount(g, outer[:, i, j].imag, n)
    a = np.einsum("nij,nj->ni", np.linalg.pinv(G, rcond=1e-10, hermitian=True), b)
    return np.einsum("kp,pk->k", a[g], A.T).reshape(Y.shape)


def split(Y, Ref):
    """칸마다 |Y-Ref|² = 크기항 + 위상항."""
    mag = (np.abs(Y) - np.abs(Ref)) ** 2
    return mag, np.abs(Y - Ref) ** 2 - mag


def analyse(z, MR) -> dict:
    raw = {k[2:]: z[k] for k in z.files if k[:2] == "R_"}
    mix = z["mix"].astype(np.float64)
    true = {p: z["T_" + p].astype(np.float64) for p in PARTS}
    n = mix.shape[1]
    tracks = MR.finish(raw, z["mix"])
    tot = {p: sum((y.astype(np.float64) for k, y in tracks.items() if k in MR.PARTS[p]), np.zeros_like(mix)) for p in "dvb"}
    est = mix - sum(tot.values())                                   # 최종 나머지 (measure_real.points와 같다)
    S = np.stack([spec(true[p]) for p in PARTS])                   # (4, 2, F, T)
    Y, M = spec(est), spec(mix)
    To = S[3]
    norm = float((np.abs(To) ** 2).sum()) + 1e-12
    C, F, T = Y.shape
    f = np.arange(F) * SR / N_FFT
    band = np.zeros(F, int)
    for i, (lo, hi) in enumerate(BANDS):
        band[(f >= lo) & (f < hi)] = i
    bandc = np.broadcast_to(band[None, :, None], Y.shape)
    binc = np.broadcast_to(np.arange(F)[None, :, None], Y.shape)
    blk = max(1, int(round(BLOCK_SEC * SR / HOP)))
    blockc = binc * (T // blk + 1) + np.broadcast_to((np.arange(T) // blk)[None, None, :], Y.shape)
    # 1) 찌꺼기: E1과 같은 해상도, 그리고 더 잘게
    P6 = fit(S, Y, bandc)
    R6 = Y - P6
    Pbin, Pblk = fit(S, Y, binc), fit(S, Y, blockc)
    rmag, rph = split(Y, P6)
    emag, eph = split(Y, To)
    # 4) 칸의 갈래
    pw = np.abs(S) ** 2
    lvl = 10 * np.log10(np.abs(M) ** 2 + 1e-20) - 10 * np.log10(float((np.abs(M) ** 2).max()) + 1e-20)
    big = pw.max(0)
    ov = (pw > 0.1 * big[None]).sum(0)
    ov[lvl < -60] = 0
    share = pw[3] / (pw.sum(0) + 1e-20)
    cats = {"band": [bandc == i for i in range(len(BANDS))],
            "level": [(lvl >= lo) & (lvl < hi) for lo, hi in LEVELS],
            "overlap": [ov == k for k in OV],
            "share": [(ov >= 2) & (share >= lo) & (share < hi) for lo, hi in SHARE]}
    vals = {"cells": np.ones(Y.shape), "o": pw[3], "err": np.abs(Y - To) ** 2, "err_mag": emag, "err_ph": eph,
            "res": np.abs(R6) ** 2, "res_mag": rmag, "res_ph": rph,
            "res_bin": np.abs(Y - Pbin) ** 2, "res_blk": np.abs(Y - Pblk) ** 2}
    out = {"name": str(z["name"]), "sdr_o": sdr(true["o"], est)}
    for c, masks in cats.items():
        out[c] = {v: [float(arr[m].sum()) / (Y.size if v == "cells" else norm) for m in masks] for v, arr in vals.items()}
    out["total"] = {v: float(arr.sum()) / (Y.size if v == "cells" else norm) for v, arr in vals.items()}
    # 5) 이론상 한계 (되돌린 뒤 시간 영역에서)
    unit = lambda X: X / np.maximum(np.abs(X), 1e-20)  # noqa: E731
    ovm = ov >= 2
    tries = {"그대로(되돌림 확인)": Y,
             "위상만 정답": np.abs(Y) * unit(To),
             "크기만 정답": np.abs(To) * unit(Y),
             "원곡 위상": np.abs(Y) * unit(M),
             "위상만 정답, 겹친 칸만": np.where(ovm, np.abs(Y) * unit(To), Y),
             "크기만 정답, 겹친 칸만": np.where(ovm, np.abs(To) * unit(Y), Y),
             "위상만 정답, 혼자인 칸만": np.where(ov == 1, np.abs(Y) * unit(To), Y),
             "크기만 정답, 혼자인 칸만": np.where(ov == 1, np.abs(To) * unit(Y), Y)}
    out["ceil"] = {k: sdr(true["o"], back(X, n)) - out["sdr_o"] for k, X in tries.items()}
    return out


def songs(folder: Path, part: str | None):
    files = [f for f in sorted(folder.glob("*.npz")) if not part or (int(f.stem) % 2 == 1) == (part == "홀")]
    for f in files:
        z = np.load(f)
        if min(np.sqrt((z["T_" + k] ** 2).mean()) for k in "db") > 3e-3:  # measure_real.score와 같은 거르기
            yield int(f.stem), z


COLS = (("cells", "칸%"), ("o", "나머지"), ("err", "오차"), ("err_mag", "오차크기"), ("err_ph", "오차위상"),
        ("res", "찌꺼기"), ("res_mag", "찌꺼크기"), ("res_ph", "찌꺼위상"), ("res_bin", "칸별회귀"), ("res_blk", "0.5초회귀"))
LABEL = {"band": [f"{lo}-{min(hi, 22050)}Hz" for lo, hi in BANDS],
         "level": ["-20dB 위", "-20~-40", "-40~-60", "-60dB 아래"],
         "overlap": ["조용(0)", "혼자(1)", "둘(2)", "셋(3)", "넷(4)"],
         "share": [f"나머지{int(lo * 100)}-{min(int(hi * 100), 100)}%" for lo, hi in SHARE]}
TITLE = {"band": "음역별", "level": "세기별 (원곡 칸, 곡 최대 대비)", "overlap": "겹친 정도별 (정답 중 가장 센 것의 1/10 넘는 수)",
         "share": "겹친 칸(2개 이상)을 나머지 몫으로"}


def table(rows, key) -> list[str]:
    L = [f"-- {TITLE[key]}", f"  {'':14s}" + "".join(f"{h:>9s}" for _, h in COLS)]
    for i, lab in enumerate(LABEL[key]):
        L.append(f"  {lab:14s}" + "".join(f"{100 * np.mean([r[key][v][i] for r in rows]):9.1f}" for v, _ in COLS))
    return L


def report(rows, show_songs) -> str:
    L = []
    if show_songs:
        L.append("곡   나머지SDR  찌꺼기%  찌꺼크기  찌꺼위상  칸별회귀  0.5초회귀 | 위상만정답  크기만정답  원곡위상 (dB 오름)")
        for r in rows:
            t, c = r["total"], r["ceil"]
            L.append(f"{r['i']:02d} {r['sdr_o']:9.2f} {100 * t['res']:8.1f} {100 * t['res_mag']:9.1f} {100 * t['res_ph']:9.1f} "
                     f"{100 * t['res_bin']:9.1f} {100 * t['res_blk']:10.1f} | {c['위상만 정답']:+10.2f} {c['크기만 정답']:+11.2f} {c['원곡 위상']:+9.2f}")
    m = lambda v: 100 * np.mean([r["total"][v] for r in rows])  # noqa: E731
    sd = np.array([r["sdr_o"] for r in rows])
    L += [f"\n# {len(rows)}곡 평균 (값은 정답 나머지 에너지 대비 %)",
          f"나머지 SDR 평균 {sd.mean():.2f} (PC 짝수 25곡 0.20.0 값 6.24와 견줄 것)",
          f"오차 전체 {m('err'):.1f}% = 크기 {m('err_mag'):.1f} + 위상 {m('err_ph'):.1f}",
          f"찌꺼기(E1 정의, 6음역 회귀) {m('res'):.1f}% = 크기 {m('res_mag'):.1f} + 위상 {m('res_ph'):.1f}  (E1 값 13.2와 견줄 것)",
          f"회귀를 잘게: 주파수 칸마다 {m('res_bin'):.1f}%, 주파수 칸·{BLOCK_SEC}초마다 {m('res_blk'):.1f}%"]
    ov = {k: 100 * np.mean([r["overlap"]["res"][i] for r in rows]) for i, k in enumerate(OV)}
    L.append(f"찌꺼기를 칸으로: 겹친 칸(2~4) {ov[2] + ov[3] + ov[4]:.1f} + 혼자인 칸 {ov[1]:.1f} + 조용한 칸 {ov[0]:.1f}")
    for k in ("band", "level", "overlap", "share"):
        L += table(rows, k)
    L.append("-- 이론상 한계: 최종 나머지 STFT를 바꾸고 되돌려 잰 SDR 오름 (dB, 곡 평균 [가장 작은 ~ 가장 큰])")
    for k in rows[0]["ceil"]:
        v = np.array([r["ceil"][k] for r in rows])
        L.append(f"  {k:24s} {v.mean():+7.2f}  [{v.min():+.2f} ~ {v.max():+.2f}]")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--part", choices=["짝", "홀"])
    ap.add_argument("--song", type=int, action="append", help="이 번호의 곡만 (여러 번 줄 수 있음)")
    ap.add_argument("--songs", action="store_true", help="곡마다 한 줄씩도 찍는다")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    MR = load_measure()
    rows = []
    for i, z in songs(a.folder, a.part):
        if a.song and i not in a.song:
            continue
        r = analyse(z, MR)
        r["i"] = i
        rows.append(r)
        print(f"{i:02d} {r['name']} 나머지 SDR {r['sdr_o']:.2f} 찌꺼기 {100 * r['total']['res']:.1f}%", file=sys.stderr, flush=True)
    if not rows:
        sys.exit("잴 곡이 없습니다 (저장폴더와 --part를 확인)")
    if a.json:
        Path(a.json).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(report(rows, a.songs))


if __name__ == "__main__":
    main()
