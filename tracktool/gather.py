"""정답의 '나머지 악기'(기타·건반·신스 등, MUSDB의 other)가 어디로 갔는지 곡·음역마다 추적한다 (클라우드 E1).

tests/measure_real.py cache 가 만든 저장폴더(곡마다 NN.npz: mix, T_d/T_v/T_b/T_o, R_<모델 출력>)를 그대로 읽는다.
   python -m tracktool.gather 저장폴더 [--part 짝|홀] [--song 4] [--top 6] [--json 결과.jsonl]
   python tests/measure_real.py score 저장폴더 --part 짝 --method tracktool/gather.py   # 되찾기 후보(아래 raw)를 잰다

재는 법 (BSS-eval의 사영을 음역별로 한 것):
  음역마다, 어떤 트랙 Y의 STFT를 네 정답 트랙 T_d·T_v·T_b·T_o의 STFT로 최소제곱 회귀한다.
  Y ≈ a_d·T_d + a_v·T_v + a_b·T_b + a_o·T_o + e   (a는 음역 하나에 복소수 하나, e는 정답 어느 것과도 맞지 않는 찌꺼기)
  a_o 는 "정답 나머지 악기의 그 음역 진폭 가운데 Y에 들어간 몫"이다. 회귀는 Y에 대해 선형이라
  합이 원곡이 되는 트랙 묶음(최종 드럼·보컬·베이스·나머지)의 a_o 를 더하면 정확히 1이 된다.
  최종 나머지 트랙의 오차는  (a_oo-1)·T_o  +  Σ a_os·T_s  +  e  로 갈라
  '나머지가 다른 트랙으로 빠짐', '다른 악기가 나머지로 새어 듦', '찌꺼기'의 에너지를 견준다.
한계: 음역 안에서 시간에 따라 바뀌는 마스크를 평균 하나로 본다. 정답끼리 겹치는 항(교차항)은 따로 세지 않는다."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SR = 44100
N_FFT, HOP = 2048, 512
BANDS = ((0, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 6000), (6000, 22050))
PARTS = ("d", "v", "b", "o")
KO = {"d": "드럼", "v": "보컬", "b": "베이스", "o": "나머지"}
MEASURE = Path(__file__).resolve().parents[1] / "tests" / "measure_real.py"


def spec(x: np.ndarray) -> np.ndarray:
    """(2, 샘플) → (2, 주파수, 프레임) complex64."""
    from scipy.signal import stft
    return stft(x.astype(np.float32), nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="zeros", padded=True)[2].astype(np.complex64)


def spec_energy(x: np.ndarray, rows) -> np.ndarray:
    X = spec(x)
    return np.array([float((np.abs(X[:, r]) ** 2).sum()) for r in rows])


def band_rows(n_bins: int) -> list[np.ndarray]:
    f = np.arange(n_bins) * SR / N_FFT
    return [(f >= lo) & (f < hi) for lo, hi in BANDS]


class Projector:
    """정답 네 트랙으로 음역마다 회귀하는 계산. 정답 쪽 행렬은 한 번만 만든다."""

    def __init__(self, true: dict[str, np.ndarray]):
        self.S = {p: spec(true[p]) for p in PARTS}
        self.rows = band_rows(self.S["o"].shape[1])
        self.E = np.array([[float((np.abs(self.S[p][:, r]) ** 2).sum()) for p in PARTS] for r in self.rows])  # (음역, 4)
        self.G = []
        for r in self.rows:
            A = np.stack([self.S[p][:, r].ravel() for p in PARTS], 1).astype(np.complex128)
            self.G.append((A, np.linalg.pinv(A.conj().T @ A)))

    def gains(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """y (2, 샘플) → a (음역, 4) 복소, 찌꺼기 에너지 (음역,)."""
        Y = spec(y)
        a, art = [], []
        for r, (A, Gi) in zip(self.rows, self.G):
            v = Y[:, r].ravel().astype(np.complex128)
            g = Gi @ (A.conj().T @ v)
            a.append(g)
            art.append(float((np.abs(v - A @ g) ** 2).sum()))
        return np.array(a), np.array(art)


def load_measure():
    m = importlib.util.spec_from_file_location("measure_real", MEASURE)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    return mod


def part_of(name: str, MR) -> str:
    return next((p for p, s in MR.PARTS.items() if name in s), "o")


def top_level(names) -> list[str]:
    """부모가 같이 나온 세부 트랙(kick, lead-vocal, synth...)을 뺀 것. 서로 거의 겹치지 않는 묶음."""
    from tracktool.plan import PARENT
    have = set(names)
    return [k for k in names if PARENT.get(k) not in have]


def analyse(z, MR, finish=None) -> dict:
    """곡 하나. finish: raw, mix → 최종 트랙 dict (기본은 measure_real.finish, 곧 앱과 같은 처리)."""
    raw = {k[2:]: z[k] for k in z.files if k[:2] == "R_"}
    mix = z["mix"]
    true = {p: z["T_" + p] for p in PARTS}
    pj = Projector(true)
    E = pj.E
    out = {"name": str(z["name"]), "bands": [f"{lo}-{hi}" for lo, hi in BANDS],
           "o_energy": (E[:, 3] / max(E[:, 3].sum(), 1e-12)).tolist()}
    # 1) 모델 출력(raw) 하나하나에 정답 나머지의 몇 %가 들어갔나
    tops = set(top_level(raw))
    rawshare, topsum = {}, np.zeros(len(BANDS), complex)
    for k, y in raw.items():
        a, _ = pj.gains(y)
        rawshare[k] = a[:, 3].real.tolist()
        if k in tops:
            topsum = topsum + a[:, 3]
    out["raw"] = rawshare
    out["raw_part"] = {p: np.sum([rawshare[k] for k in tops if part_of(k, MR) == p] or [np.zeros(len(BANDS))], 0).tolist()
                       for p in PARTS}
    out["raw_none"] = (1 - topsum.real).tolist()  # 어느 모델 출력에도 없는 몫 (원곡 - 출력 합 쪽에 남음)
    # 원곡 - 묶음 출력 합(지금은 모두 '나머지'로 간다)의 주인: 정답 넷 각각의 몫(진폭 비율)과 그 크기
    gap = mix - sum(raw[k] for k in tops) if tops else mix
    ga, gart = pj.gains(gap)
    own = np.abs(ga) ** 2 * E
    own = np.concatenate([own, gart[:, None]], 1) / np.maximum(own.sum(1) + gart, 1e-12)[:, None]
    out["gap_owner"] = {p: own[:, i].tolist() for i, p in enumerate([*PARTS, "x"])}  # 에너지 몫, x = 찌꺼기
    out["gap_energy"] = (np.abs(spec_energy(gap, pj.rows)) / np.maximum(E.sum(1), 1e-12)).tolist()  # 원곡 그 음역 대비
    # 2) 앱 처리 뒤 최종 트랙
    tracks = (finish or MR.finish)(raw, mix)
    total = {p: sum((y for k, y in tracks.items() if k in MR.PARTS.get(p, ())), np.zeros_like(mix)) for p in "dvb"}
    total["o"] = mix - sum(total.values())
    fin, art = {}, {}
    for p in PARTS:
        a, e = pj.gains(total[p])
        fin[p], art[p] = a, e
    out["final"] = {p: fin[p][:, 3].real.tolist() for p in PARTS}           # 정답 나머지가 간 곳 (합 = 1)
    out["final_tracks"] = {}
    for k, y in tracks.items():
        if part_of(k, MR) == "o":
            out["final_tracks"][k] = pj.gains(y)[0][:, 3].real.tolist()
    # 3) 최종 나머지 트랙 오차의 갈래 (음역마다 에너지, 곡 전체 나머지 에너지 대비)
    a = fin["o"]
    norm = max(E[:, 3].sum(), 1e-12)
    lost = np.abs(1 - a[:, 3]) ** 2 * E[:, 3]
    away = np.stack([np.abs(fin[p][:, 3]) ** 2 for p in "dvb"], 1)
    w = away / np.maximum(away.sum(1, keepdims=True), 1e-12)
    cause = {f"나머지→{KO[p]}": (lost * w[:, i] / norm).tolist() for i, p in enumerate("dvb")}
    for i, p in enumerate("dvb"):
        cause[f"{KO[p]}→나머지"] = (np.abs(a[:, i]) ** 2 * E[:, i] / norm).tolist()
    cause["찌꺼기"] = (art["o"] / norm).tolist()
    out["cause"] = cause
    err = float(((true["o"] - total["o"]) ** 2).sum())
    out["sdr_o"] = float(10 * np.log10(float((true["o"] ** 2).sum()) / (err + 1e-9) + 1e-9))
    out["sdr_o_from_causes"] = float(10 * np.log10(1 / (sum(np.sum(v) for v in cause.values()) + 1e-12)))
    return out


def songs(folder: Path, part: str | None):
    files = [f for f in sorted(folder.glob("*.npz")) if not part or (int(f.stem) % 2 == 1) == (part == "홀")]
    for f in files:
        z = np.load(f)
        if min(np.sqrt((z["T_" + k] ** 2).mean()) for k in "db") > 3e-3:  # measure_real.score와 같은 거르기
            yield int(f.stem), z


def pct(v) -> str:
    return " ".join(f"{100 * x:5.0f}" for x in v)


def pct1(v) -> str:
    return " ".join(f"{100 * x:5.1f}" for x in v)


def report(rows: list[dict], top: int, show_songs: bool = True) -> str:
    L, head = [], "음역 아래끝(Hz) " + " ".join(f"{lo:5d}" for lo, _ in BANDS)
    if show_songs:
        for r in rows:
            L += [f"\n## {r['i']:02d} {r['name']}  나머지 SDR {r['sdr_o']:.2f} (갈래 합으로 {r['sdr_o_from_causes']:.2f})", head,
                  f"나머지 에너지 %  {pct(r['o_energy'])}", "-- 최종 트랙에 간 몫 % (합 100)"]
            L += [f"  {KO[p]:6s}        {pct(r['final'][p])}" for p in PARTS]
            L.append(f"-- 모델 출력에 간 몫 % (큰 {top}개, 세부 트랙은 묶음과 겹침)")
            big = sorted(r["raw"], key=lambda k: -abs(np.dot(r["raw"][k], r["o_energy"])))[:top]
            L += [f"  {k[:14]:14s}{pct(r['raw'][k])}" for k in big]
            L.append(f"  {'(어디에도 없음)':12s}{pct(r['raw_none'])}")
            L.append("-- 최종 나머지 오차의 갈래 (나머지 전체 에너지 대비 %)")
            L += [f"  {c:12s}  {pct1(v)}" for c, v in sorted(r["cause"].items(), key=lambda kv: -sum(kv[1]))]
    n = len(rows)
    L += [f"\n# {n}곡 평균", head]
    L.append(f"나머지 에너지 %  {pct(np.mean([r['o_energy'] for r in rows], 0))}")
    L.append("-- 최종 트랙에 간 몫 % (곡 평균)")
    L += [f"  {KO[p]:6s}        {pct(np.mean([r['final'][p] for r in rows], 0))}" for p in PARTS]
    L.append("-- 모델 출력 묶음에 간 몫 % (세부 트랙 뺀 묶음끼리)")
    L += [f"  {KO[p]:6s}계열    {pct(np.mean([r['raw_part'][p] for r in rows], 0))}" for p in PARTS]
    L.append(f"  (어디에도 없음){pct(np.mean([r['raw_none'] for r in rows], 0))}")
    L.append("-- 원곡 - 묶음 출력 합(지금은 모두 나머지로 감): 크기(원곡 대비 %)와 주인(에너지 몫 %)")
    L.append(f"  크기          {pct1(np.mean([r['gap_energy'] for r in rows], 0))}")
    L += [f"  {KO.get(p, '찌꺼기'):6s}주인    {pct(np.mean([r['gap_owner'][p] for r in rows], 0))}" for p in [*PARTS, "x"]]
    causes = {c: np.mean([r["cause"][c] for r in rows], 0) for c in rows[0]["cause"]}
    L.append("-- 잃은 양이 큰 순서 (최종 나머지 오차, 나머지 에너지 대비 %, 음역별 / 합)")
    for c, v in sorted(causes.items(), key=lambda kv: -kv[1].sum()):
        L.append(f"  {c:12s}  {pct1(v)} | {100 * v.sum():5.1f}")
    s = np.array([r["sdr_o"] for r in rows])
    L.append(f"나머지 SDR 평균 {s.mean():.2f} (PC의 짝수 25곡 값 6.58과 견줄 것)")
    return "\n".join(L)


# ---- 되찾기 후보: measure_real.py score --method tracktool/gather.py 로 잰다 ----
POWER = 1.0      # 빈 몫을 나누는 비율의 지수. 1 = 파워 비율
MAX_RATIO = 4.0  # 세부 트랙을 묶음의 바뀐 비율만큼 키울 때의 한도


def raw(tracks: dict[str, np.ndarray], mix: np.ndarray) -> dict[str, np.ndarray]:
    """되찾기 후보: 모델 출력의 합과 원곡의 차이(지금은 모두 '나머지'로 떨어진다)만 묶음 출력끼리 파워 비율로 나눠 준다.
    Open-Unmix·Demucs v2의 위너 후처리와 같은 생각이지만 출력 자체는 그대로 두고 빈 몫만 나눈다
    (출력 전체를 위너로 다시 나누는 방식은 합성 자료에서 모든 트랙을 크게 망쳐서 고르지 않았다. 합성 자료라 근거는 약하다).
    세부 트랙(kick, lead-vocal, synth...)은 부모 묶음이 바뀐 비율(크기)만큼 같이 바꾼다. 효과는 PC가 실제 곡으로 잰다."""
    from scipy.signal import istft
    from tracktool.plan import PARENT
    names = list(tracks)
    tops = top_level(names)
    n = mix.shape[1]
    S = {k: spec(tracks[k]) for k in tops}
    gap = spec(mix) - sum(S.values())
    P = {k: np.abs(v) ** (2 * POWER) for k, v in S.items()}
    tot = sum(P.values()) + 1e-10
    new = {k: S[k] + P[k] / tot * gap for k in tops}
    out = {}
    back = lambda Y: istft(Y, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=True)[1][:, :n].astype(np.float32)  # noqa: E731
    for k in names:
        if k in new:
            Y = new[k]
        else:
            p = k
            while p not in S and p in PARENT:
                p = PARENT[p]
            if p not in S:
                out[k] = tracks[k]
                continue
            ratio = np.minimum(np.abs(new[p]) / (np.abs(S[p]) + 1e-8), MAX_RATIO)
            Y = spec(tracks[k]) * ratio
        y = back(Y)
        if y.shape[1] < n:
            y = np.pad(y, ((0, 0), (0, n - y.shape[1])))
        out[k] = y
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--part", choices=["짝", "홀"])
    ap.add_argument("--song", type=int, action="append", help="이 번호의 곡만 (여러 번 줄 수 있음)")
    ap.add_argument("--top", type=int, default=6, help="곡마다 보여 줄 모델 출력 수")
    ap.add_argument("--quiet", action="store_true", help="곡마다의 표를 빼고 평균만")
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
        print(f"{i:02d} {r['name']} 나머지 SDR {r['sdr_o']:.2f}", file=sys.stderr, flush=True)
    if not rows:
        sys.exit("잴 곡이 없습니다 (저장폴더와 --part를 확인)")
    if a.json:
        Path(a.json).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(report(rows, a.top, not a.quiet))


if __name__ == "__main__":
    main()
