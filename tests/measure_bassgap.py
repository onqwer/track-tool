"""'최고 품질'이 몇십 초 동안 베이스를 통째로 '나머지'로 잘못 부른 구간만 되돌리면 나아지는지 잰다. 앱 코드는 고치지 않는다.

까닭(고르기 6곡, MUSDB18-HQ test 4·12·18·26·34·44번, 곡 전체): 44번은 160~200초에 정답 베이스의 83~96%가 '나머지'로 갔다.
규칙(6곡으로 정하고 잠금, 2027-01-01): 1초마다
  베이스 트랙이 그 곡의 평소(-60dB를 넘는 초의 가운데값)보다 H=6dB 넘게 작고,
  '나머지'를 작은 모델(v1-Small, 겹침 2)로 다시 나눠 나온 베이스 조각이 베이스 트랙보다 G=6dB 넘게 크고, 평소보다 12dB 넘게 작지 않으면
  그 1초의 조각을 '나머지'에서 빼 베이스에 더한다(0.1초에 걸쳐 잇는다). 네 트랙의 합은 그대로다.
  고르기 6곡: 44번 베이스 +5.4·나머지 +3.1dB, 26번 베이스 -0.1dB, 다른 4곡은 바뀌지 않음. 18번은 베이스 자리에 다른 악기가 들어앉아 잡지 못한다.
확인(한 번만): test의 홀수 24곡 전체(23번은 남겨 둔 곡이라 뺀다). 이 곡들의 한가운데 20초는 다시 나누어 합치기를 확인할 때 봤다.
합격: ① 베이스와 나머지의 평균 차이가 둘 다 0보다 크고 95% 아래끝이 -0.05dB 이상 ② 어느 곡도 베이스나 나머지가 0.5dB 넘게 나빠지지 않음
  ③ 0.5dB 넘게 나아진 곡이 2곡 이상. ③만 모자라면 불합격이 아니라 '드물어서 모름'으로 적는다. 결과를 보고 규칙을 바꾸지 않는다.

python measure_bassgap.py cut   <MUSDB18-HQ test> <정답 폴더>
python measure_resplit.py first <stem-fission 소스> <가중치> <정답 폴더> <처음 폴더> 4 float16
python measure_bassgap.py small <stem-fission 소스> <가중치> <처음 폴더> <조각 폴더>
python measure_bassgap.py score <정답 폴더> <처음 폴더> <조각 폴더>"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
SR, DROP, OVER, NEAR = 44100, 6, 6, 12


def cut(data: str, out: str) -> None:
    import soundfile as sf
    Path(out).mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(sorted(p for p in Path(data).iterdir() if p.is_dir())):
        to = Path(out) / f"확인_{i:02d}.npz"
        if i % 2 == 0 or i == 23 or to.exists():
            continue
        t = {k: sf.read(d / f"{f}.wav", dtype="float32", always_2d=True)[0].T for k, f in (("d", "drums"), ("v", "vocals"), ("b", "bass"), ("o", "other"))}
        np.savez(to, mix=sum(t.values()), b=t["b"], o=t["o"])
        print(i, d.name, round(t["b"].shape[1] / SR), "초", flush=True)


def small(src: str, wdir: str, first: str, out: str) -> None:
    from measure_resplit import load_model
    model, torch = load_model(src, wdir, "v1-Small", 2, "float16")
    Path(out).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(first).glob("*.npz")):
        to, t = Path(out) / p.name, time.time()
        if to.exists():
            continue
        x = np.load(p)["o"].astype(np.float32)
        n, e = x.shape[1], 8 * SR
        y = model.separate(torch.from_numpy(np.concatenate([x[:, :e][:, ::-1], x, x[:, -e:][:, ::-1]], 1).copy()), SR)
        np.savez(to, ob=next(v for k, v in y.items() if k[0] == "b").numpy()[:, e:e + n].astype(np.float32))
        print(p.stem, round(time.time() - t, 1), "초", flush=True)


def level(x: np.ndarray) -> np.ndarray:
    """1초마다의 크기(dB)"""
    return np.array([10 * np.log10(float((x[:, i:i + SR] ** 2).mean()) + 1e-10) for i in range(0, x.shape[1], SR)])


def gap(bass: np.ndarray, piece: np.ndarray) -> tuple[np.ndarray, int]:
    """(베이스로 옮길 소리, 옮긴 초). bass: 베이스 트랙, piece: '나머지'에서 다시 나온 베이스"""
    from scipy.signal import fftconvolve
    b, p = level(bass), level(piece)
    if not (b > -60).any():
        return np.zeros_like(piece), 0
    usual = np.median(b[b > -60])
    on = (b < usual - DROP) & (p > b + OVER) & (p > usual - NEAR)
    ramp = np.hanning(4411)
    w = np.pad(np.repeat(on.astype(np.float32), SR)[:piece.shape[1]], 2205, mode="edge")
    return (piece * fftconvolve(w, ramp / ramp.sum(), "valid")).astype(np.float32) if on.any() else np.zeros_like(piece), int(on.sum())


def sdr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10((a ** 2).sum() / (((a - b) ** 2).sum() + 1e-9) + 1e-9))


def score(true_dir: str, first: str, pieces: str) -> None:
    rows = []
    for p in sorted(Path(pieces).glob("*.npz")):
        t, y, x = (np.load(Path(d) / p.name) for d in (true_dir, first, pieces))
        b, o, ob, tb, to = y["b"], y["o"], x["ob"], t["b"], t["o"]
        n = min(a.shape[1] for a in (b, o, ob, tb, to))
        b, o, ob, tb, to = (a[:, :n] for a in (b, o, ob, tb, to))
        add, sec = gap(b, ob)
        rows.append([sdr(tb, b), sdr(to, o), sdr(tb, b + add), sdr(to, o - add)])
        print(f"{p.stem} 옮긴 {sec}초  베이스 {rows[-1][0]:.1f} → {rows[-1][2]:.1f}  나머지 {rows[-1][1]:.1f} → {rows[-1][3]:.1f}", flush=True)
    r = np.array(rows)
    d = r[:, 2:] - r[:, :2]
    lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5], axis=0)
    for j, k in enumerate(("베이스", "나머지")):
        print(f"{k} {d[:, j].mean():+.2f} [95% {lo[j]:+.2f} ~ {hi[j]:+.2f}] 가장 나쁜 곡 {d[:, j].min():+.2f}")
    safe, better = (d.mean(0) > 0).all() and (lo >= -.05).all() and d.min() >= -.5, int((d.max(1) > .5).sum())
    print(len(d), "곡, 0.5dB 넘게 나아진 곡", better, "→", "합격" if safe and better >= 2 else "드물어서 모름" if d.min() >= -.5 and better < 2 else "불합격")


if __name__ == "__main__":
    {"cut": cut, "small": small, "score": score}[sys.argv[1]](*sys.argv[2:])
