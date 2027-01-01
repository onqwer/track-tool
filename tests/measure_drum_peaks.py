"""드럼 타점 모델(ADTOF)의 값에서 타점을 고르는 방법만 견준다. 모델은 그대로다.

까닭(MDB 고르기 12곡, 앱이 나눈 드럼 트랙): 놓친 스네어의 절반은 모델의 값이 문턱(0.24)보다 훨씬 높은 0.53이었다. 원본의 고르는 방법은
앞 0.1초의 평균을 빼는데, 빠르게 이어 치면 평균이 높아져 떨어진다.
새 방법(잠금, 2027-01-02): 평균을 빼지 않고 문턱만 쓴다. 킥 0.30, 스네어 0.30, 하이햇 0.35, 심벌 0.50. 탐은 원본 그대로 둔다
  (한 곡씩 빼고 문턱을 정하면 탐은 47.1 → 42.6으로 나빠졌다). 고르기 12곡: 50ms 전체 F1 89.1 → 91.0, 한 곡씩 빼고 정하면 90.3.
확인(한 번만): ① BabySlakh calib 10곡을 앱이 나눈 드럼 트랙(합성 연주, 드럼에는 쓴 적 없음) ② MDB 나머지 11곡(실제 녹음. ADTOF를 넣을지 정할 때
  한 번 쓴 곡이라 참고로 함께 본다)
시각(따로 판정, 같은 날 확인 자료를 보기 전에 잠금): 모델은 친 때보다 이르게 낸다. 시작을 샘플까지 아는 합성 드럼에서 잰 만큼만 늦춘다:
  킥 5ms, 스네어 9ms, 하이햇 9.5ms. 합성으로 재지 않은 탐과 심벌은 그대로 둔다. MDB 정답은 74%가 10ms 격자에 적혀 있어 값을 정하는 데 쓰지 않았다.
  합격: 새 고르기 위에 더했을 때 ①의 20ms 전체 F1 차이의 95% 아래끝이 0보다 크고, ②의 20ms 차이가 0보다 크며, ①②의 50ms 전체가 0.5점 넘게 떨어지지 않는다.
고르기 합격: ①의 전체 F1(50ms) 차이의 95% 아래끝이 0보다 크고, ②의 전체 차이가 0보다 크며, ①②의 어느 곡도 2점 넘게 나빠지지 않는다.

python measure_drum_peaks.py <MDB 정답 subclass> <MDB 나눈 소리> <BabySlakh> <BabySlakh 작업>"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "tracktool").is_dir() else HERE.parents[1] / "track-tool"
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ["TRACKTOOL_ADTOF_CPU"] = "1"
import measure_drums as M  # noqa: E402
from tracktool import adtof as A  # noqa: E402
from tracktool.audio_io import load_audio  # noqa: E402

GROUP = dict(zip(A.NAMES, ("kick", "snare", "toms", "hh", "cymbal")))
OLD = dict(zip(A.NAMES, (.22, .24, .32, .22, .30)))
NEW = {"kick": .30, "snare": .30, "hh": .35, "cymbal": .50}
LATE = {"kick": .005, "snare": .009, "hh": .0095}
GM = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 40: "snare", 42: "hh", 44: "hh", 46: "hh", **dict.fromkeys((41, 43, 45, 47, 48, 50), "toms"), **dict.fromkeys((49, 51, 52, 53, 55, 57, 59), "cymbal")}


def pick(act: np.ndarray, threshold: float, minus: bool) -> list[float]:
    """원본(A.peaks)과 같은 봉우리 고르기. minus면 앞 0.1초의 평균을 뺀다."""
    a = act.astype(np.float32)
    if minus:
        a = np.maximum(0, a - np.convolve(np.pad(a, (10, 1), mode="edge"), np.full(12, 1 / 12, np.float32), "valid"))
    wide = np.pad(a, (2, 1), mode="edge")
    top = np.stack([wide[k:k + len(a)] for k in range(4)]).max(0)
    groups: list[list[int]] = []
    for i in np.flatnonzero((a >= top) & (a >= threshold)):
        if groups and i - groups[-1][-1] <= 2:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    return [max(g, key=lambda j: a[j]) / 100 for g in groups]


def both(wav: Path) -> tuple[dict, dict]:
    x, sr = load_audio(wav)
    act = A.activations(x.mean(0), sr)
    old = {GROUP[k]: pick(act[:, i], OLD[k], True) for i, k in enumerate(A.NAMES)}
    return old, old | {GROUP[k]: pick(act[:, i], NEW[k], False) for i, k in enumerate(A.NAMES) if k in NEW}


def slakh(song: Path) -> dict:
    import pretty_midi
    out: dict = {}
    for f in sorted((song / "MIDI").glob("*.mid")):
        for ins in pretty_midi.PrettyMIDI(str(f)).instruments:
            for n in ins.notes if ins.is_drum else []:
                out.setdefault(GM.get(n.pitch, "other"), set()).add(round(n.start, 3))
    return {k: sorted(v) for k, v in out.items()}


def later(rows: dict) -> dict:
    """새 고르기 → 새 고르기 + 시각"""
    return {s: (t, new, {g: [x + LATE.get(g, 0) for x in v] for g, v in new.items()}) for s, (t, _, new) in rows.items()}


def report(name: str, rows: dict, at: float = .05) -> tuple[float, float, float]:
    """rows: {곡: (정답, 옛것, 새것)} → (전체 차이, 95% 아래끝, 가장 나쁜 곡). at은 차이를 재는 허용 폭(초)"""
    def total(j, songs, tol):
        c: dict = {}
        for s in songs:
            M.add(c, M.count({g: rows[s][j].get(g, []) for g in M.GROUPS}, rows[s][0], tol))
        return M.summary({tol: c})[tol]
    S = list(rows)
    for tol in M.TOLS:
        a, b = total(1, S, tol), total(2, S, tol)
        print(f"{name} {len(S)}곡 {tol * 1000:.0f}ms:", ", ".join(f"{g} {M.fmt(a[g]['F1'])}→{M.fmt(b[g]['F1'])}" for g in (*GROUP.values(), "all")))
    d = {s: 100 * ((total(2, [s], at)["all"]["F1"] or 0) - (total(1, [s], at)["all"]["F1"] or 0)) for s in S}
    rng, boot = np.random.default_rng(0), []
    for _ in range(1000):
        pick_ = [S[i] for i in rng.integers(0, len(S), len(S))]
        boot.append(100 * (total(2, pick_, at)["all"]["F1"] - total(1, pick_, at)["all"]["F1"]))
    mean, (lo, hi) = 100 * (total(2, S, at)["all"]["F1"] - total(1, S, at)["all"]["F1"]), np.percentile(boot, [2.5, 97.5])
    print(f"  전체 차이 {mean:+.1f} [95% {lo:+.1f} ~ {hi:+.1f}]  곡마다", {s[-12:]: round(v, 1) for s, v in d.items()}, flush=True)
    return mean, lo, min(d.values())


def main() -> None:
    truth, stems, data, jobs = sys.argv[1], *map(Path, sys.argv[2:5])
    real = {s: (M.read_truth(f)[0], *both(stems / s / "drums.wav")) for s, f in M.truth_files(truth).items() if (stems / s / "drums.wav").is_file()}
    made = {}
    for d in sorted(p.parent for p in jobs.glob("*/done.txt")):
        wav, true = d / "stems" / "drums.wav", slakh(data / d.name)
        if wav.is_file() and true:
            made[d.name] = (true, *both(wav))
        else:
            print("드럼 트랙이나 정답이 없어 뺌:", d.name)
    a, b = report("BabySlakh", made), report("MDB 나머지", real)
    print("합격" if a[1] > 0 and b[0] > 0 and min(a[2], b[2]) >= -2 else "불합격", "(고르기)")
    made, real = later(made), later(real)
    a, b = report("시각 BabySlakh", made, .02), report("시각 MDB 나머지", real, .02)
    wide = [report("시각(50ms) " + n, r)[0] for n, r in (("BabySlakh", made), ("MDB 나머지", real))]
    print("합격" if a[1] > 0 and b[0] > 0 and min(wide) >= -.5 else "불합격", "(시각)")


if __name__ == "__main__":
    main()
