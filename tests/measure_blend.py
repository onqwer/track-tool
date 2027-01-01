"""여러 분리 결과를 트랙·음역마다 다른 비율로 섞었을 때의 점수. 비율은 재는 곡을 뺀 나머지 곡으로만 정한다(한 곡 빼고 배우기).
python measure_blend.py 정답폴더 결과폴더1 결과폴더2 …
정답폴더: mix, d, v, b, o가 든 npz(또는 measure_real.py cache의 T_d …). 결과폴더: d, v, b, o가 든 npz. 이름이 같은 파일끼리 견준다.
python measure_blend.py app cache폴더 새폴더   # 앱의 최종 네 트랙을 결과폴더 꼴로 저장(지금 앱도 섞기 후보로 쓰려고)
비율은 음역 6칸마다 정답과의 차이를 가장 작게 하는 값(릿지)이다. 합은 원곡과 같게 남은 것을 넷에 고르게 나눈다."""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import istft, stft

KEYS, EDGES = "dvbo", (0, 150, 400, 1000, 3000, 8000, 23000)
sdr = lambda a, b: float(10 * np.log10((a ** 2).sum() / (((a - b) ** 2).sum() + 1e-9) + 1e-9))  # noqa: E731


def load(p):
    z = np.load(p)
    pre = "T_" if "T_d" in z.files else ""
    return {k: z[pre + k] for k in KEYS} | ({"mix": z["mix"]} if "mix" in z.files else {})


def spec(x):
    f, _, X = stft(x, 44100, nperseg=4096, noverlap=3072)
    return X, np.searchsorted(EDGES, f, side="right") - 1


def main(true_dir, *dirs):
    names = sorted(set.intersection(*[{p.name for p in Path(d).glob("*.npz")} for d in (true_dir, *dirs)]))
    songs, gram = [], {}
    for n in names:
        T, Y = load(Path(true_dir) / n), [load(Path(d) / n) for d in dirs]
        if min(np.sqrt((T[k] ** 2).mean()) for k in "db") <= 3e-3:
            continue
        songs.append((n, T, Y))
        for k in KEYS:
            X, band = spec(T[k])
            E = np.stack([spec(y[k])[0] for y in Y])
            for b in range(len(EDGES) - 1):
                e, t = E[:, :, band == b].reshape(len(Y), -1), X[:, band == b].reshape(-1)
                s = 1 / (np.abs(X) ** 2).sum()  # 곡마다 같은 무게(정답 에너지로 나눔)
                gram[n, k, b] = ((e.conj() @ e.T).real * s, (e.conj() @ t).real * s)
    rows = {f"{Path(d).name}": [] for d in dirs} | {"고른 평균": [], "음역별 섞기(한 곡 빼고)": []}
    for n, T, Y in songs:
        for d, y in zip(dirs, Y):
            rows[Path(d).name].append([sdr(T[k], y[k]) for k in KEYS])
        rows["고른 평균"].append([sdr(T[k], sum(y[k] for y in Y) / len(Y)) for k in KEYS])
        out = {}
        for k in KEYS:
            E = [spec(y[k]) for y in Y]
            Z = np.zeros_like(E[0][0])
            for b in range(len(EDGES) - 1):
                G = sum(gram[m, k, b][0] for m, *_ in songs if m != n)
                c = sum(gram[m, k, b][1] for m, *_ in songs if m != n)
                r = 1e-3 * np.trace(G) / len(G) + 1e-12
                w = np.linalg.solve(G + r * np.eye(len(G)), c + r / len(G))
                on = E[0][1] == b
                Z[:, on] = sum(a * e[0][:, on] for a, e in zip(w, E))
            out[k] = istft(Z, 44100, nperseg=4096, noverlap=3072)[1][:, :T[k].shape[1]]
        gap = sum(T[k] for k in KEYS) - sum(out.values())
        rows["음역별 섞기(한 곡 빼고)"].append([sdr(T[k], out[k] + gap / 4) for k in KEYS])
    pick = np.random.default_rng(0).integers(0, len(songs), (4000, len(songs)))
    base = np.array(rows[Path(dirs[0]).name])
    print(len(songs), "곡. 드럼 / 보컬 / 베이스 / 나머지 평균 SDR, 괄호는 첫 결과와의 차이 95% 범위")
    for name, r in rows.items():
        r = np.array(r)
        lo, hi = np.percentile((r - base)[pick].mean(1), [2.5, 97.5], axis=0)
        print(f"{name:24s}", "  ".join(f"{a:6.2f} ({x:+.2f}~{y:+.2f})" for a, x, y in zip(r.mean(0), lo, hi)))


def app(src, dst):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import measure_real as R
    Path(dst).mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(src).glob("*.npz")):
        z = np.load(f)
        got = R.finish({k[2:]: z[k] for k in z.files if k[:2] == "R_"}, z["mix"])
        out = {p: sum((y for k, y in got.items() if k in s), np.zeros_like(z["mix"])) for p, s in R.PARTS.items()}
        np.savez(Path(dst) / f.name, **out, o=z["mix"] - sum(out.values()))


if __name__ == "__main__":
    app(*sys.argv[2:]) if sys.argv[1] == "app" else main(*sys.argv[1:])
