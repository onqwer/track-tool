"""실제 트랙 하나를 라인마다 나눠 본다. 앱 파일은 건드리지 않는다.
python tests/try_lines.py <트랙 wav> <음표 csv: 첫 줄 이름, 앞 세 칸이 시작·끝·음높이> <나갈 폴더> [라인 수]"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from tracktool import lines  # noqa: E402
from tracktool.audio_io import load_audio, save_audio, to_stereo  # noqa: E402

if __name__ == "__main__":
    wav, out = sys.argv[1], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    with open(sys.argv[2], encoding="utf-8-sig") as f:
        N = np.array(sorted({(float(r[0]), float(r[1]), float(r[2])) for r in list(csv.reader(f))[1:]}))
    x, sr = load_audio(wav)
    x = to_stereo(x)
    F = lines.features(x, sr, N)
    Z = lines.affinity(N, F)
    g = lines.group(Z, int(sys.argv[4]) if len(sys.argv) > 4 else None)
    np.savez(out / "재료.npz", notes=N, Z=Z, g=g, **F)
    print(len(N), "음,", g.max() + 1, "라인")
    for j in range(g.max() + 1):
        m = g == j
        inside, outside = Z[np.ix_(m, m)], Z[np.ix_(m, ~m)]
        q = lambda v: "{:.2f} ({:.2f}~{:.2f})".format(*np.nanpercentile(v, [50, 10, 90]))  # noqa: E731
        when = np.histogram(N[m, 0], np.arange(0, N[:, 1].max() + 20, 20))[0]
        print(f"라인 {j + 1}: {m.sum()}음, 음높이 {q(N[m, 2])}, 길이 {q(N[m, 1] - N[m, 0])}, 오른쪽 몫 {q(F['pan'][m])}, 좌우 닮음 {q(F['wide'][m])}, 20초마다 음 수 {when.tolist()}, 안쪽 점수 {inside.mean():.1f}, 바깥 {outside.mean():.1f}")
    with open(out / "라인.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["시작", "끝", "음높이", "라인"])
        w.writerows([*map(float, n), int(j) + 1] for n, j in zip(N, g))
    import torch
    parts = lines.separate(x, sr, N, g, "cuda" if "cuda" in sys.argv and torch.cuda.is_available() else "cpu")
    print("더한 것과 원래의 차이(가장 큰 값)", float(np.abs(parts.sum(0) - x).max()))
    for j, y in enumerate(parts):
        save_audio(y, sr, out / f"라인-{j + 1}.wav", "float")
        print(f"라인 {j + 1} 크기 {10 * np.log10((y ** 2).mean() + 1e-12):.1f} dBFS")
