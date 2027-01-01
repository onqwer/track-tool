"""라인 나누기(tracktool/lines.py)를 정답 아는 신스 곡으로 잰다. 정답 음표를 주고 묶기만 재는 것이 기본이다.
python tests/measure_lines.py <곡 폴더> [틀린음표|소리]
'맞은 비율': 라인 이름을 가장 잘 맞게 짝지었을 때 제 라인에 든 음표의 몫(%).
견줄 것: 한 덩어리로 둠, 지금 앱의 '음 높낮이·길이로'(voices.py의 역할), 새 방법(수를 모름 / 수를 알려 줌).
'소리'는 나눈 소리를 정답 라인의 소리와 견준다: 가장 잘 맞게 짝지은 라인마다의 SDR(dB, 위아래 -10~40으로 자름)을 평균한다."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from tracktool import lines, voices  # noqa: E402


def right(true, got):
    ok = true >= 0
    M = np.array([[((true == a) & (got == b)).sum() for b in range(int(got.max()) + 1)] for a in range(int(true.max()) + 1)])
    i, j = linear_sum_assignment(-M)
    return 100 * M[i, j].sum() / ok.sum()


def sdr(true, got):
    e = (true ** 2).sum((1, 2))
    M = np.array([[10 * np.log10(e[i] / (((t - g) ** 2).sum() + 1e-9)) for g in got] for i, t in enumerate(true)])
    M = np.concatenate([np.clip(M, -10, 40), np.zeros((len(true), max(len(true) - len(got), 0)))], 1)  # 짝이 없는 라인은 0 dB(아무 소리도 안 낸 것)
    i, j = linear_sum_assignment(-M)
    return M[i, j].mean()


def sound(files):
    """지금 앱의 두 방법과 새 방법의 소리. 겹 수는 셋 모두 정답을 알려 주지 않으면 견줄 수 없어 '비슷한 소리끼리'에는 정답 수를 준다."""
    import tempfile

    from tracktool.audio_io import load_audio, save_audio
    from tracktool.layers import split_layers
    rows = []
    for f in files:
        z = np.load(f)
        N, x, k = z["notes"], z["mix"], len(z["kind"])
        true, t = np.array([z[f"line_{j}"] for j in range(k)]), N[:, 3].astype(int)
        with tempfile.TemporaryDirectory() as d:
            w = save_audio(x, 44100, Path(d) / "x.wav", "float")
            a = np.array([load_audio(q)[0] for q in split_layers(w, max(k, 2), d).values()])
        r = old(x, N)
        b = lines.separate(x, 44100, N, np.unique(r, return_inverse=True)[1])
        g = lines.group(lines.affinity(N[:, :3], lines.features(x, 44100, N[:, :3])))
        c, best = (lines.separate(x, 44100, N, q) for q in (g, t))
        rows.append([sdr(true, q) for q in (x[None], a, b, c, best)])
        print(f.stem, np.round(rows[-1], 1), "라인", k, "찾은 수", g.max() + 1, flush=True)
    print("평균 SDR: 안 나눔 {:.1f}, 비슷한 소리끼리 {:.1f}, 음 높낮이·길이로 {:.1f}, 새 방법 {:.1f}, 음표를 모두 바로 묶었다면 {:.1f}".format(*np.mean(rows, 0)))


def old(x, N):
    import torch
    X = torch.stft(torch.as_tensor(x), voices.NFFT, voices.HOP, window=torch.hann_window(voices.NFFT), return_complex=True)
    notes = [(a, b, int(p)) for a, b, p in N[:, :3]]
    with torch.inference_mode():
        loud = voices._fit(X, [(*n, 0) for n in notes], 1, 44100, 60)[1]
    return voices.recheck(notes, voices.assign_roles(notes, loud, .5), voices._look(X, notes, 44100), .5)


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    if sys.argv[2:] == ["소리"]:
        sound(files)
        sys.exit()
    rows = []
    for f in files:
        z = np.load(f)
        N = z["notes"]
        if len(sys.argv) > 2:
            from train_lines import spoil
            N = spoil(N, np.random.default_rng(int(f.stem)))
        t, k = N[:, 3].astype(int), len(z["kind"])
        Z = lines.affinity(N[:, :3], lines.features(z["mix"], 44100, N[:, :3]))
        g = lines.group(Z)
        rows.append((right(t, t * 0), right(t, old(z["mix"], N)), right(t, g), right(t, lines.group(Z, k)), int(g.max()) + 1 == k))
        print(f.stem, " ".join(z["kind"]), "| 한 덩어리 {:.0f}, 지금 앱 {:.0f}, 새 방법 {:.0f} (수를 알려 주면 {:.0f})".format(*rows[-1][:4]), f"| 라인 {k}, 찾은 수 {g.max() + 1}", flush=True)
    m = np.mean(rows, 0)
    print("평균: 한 덩어리 {:.1f}, 지금 앱 {:.1f}, 새 방법 {:.1f} (수를 알려 주면 {:.1f}), 수를 맞힌 곡 {:.0f}%".format(*m[:4], 100 * m[4]))
