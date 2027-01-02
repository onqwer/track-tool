"""섞인 소리 옮기기(separate.find_in)가 얼마나 되찾는지 악기 짝마다 잰다.

곡마다 폴더 하나에 악기별 소리를 둔다: <폴더>/<곡>/guitar.wav, piano.wav, synth.wav … (이름은 분리 모델의 묶음 이름, 노래는 vocals)
둘이 함께 소리 나는 24초를 골라, 찾을 악기를 5초씩 번갈아 다른 악기의 트랙에 섞고 앱의 코드로 되찾는다.
나아짐은 두 트랙이 제 소리와 다른 정도(dB)가 줄어든 크기다. '헛짚음'은 섞지 않은 트랙에서 옮긴 소리의 크기(없으면 -).

python tests/measure_move.py <폴더> [cuda|cpu] [짝 몇 개까지]"""
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import mega  # noqa: E402
from tracktool.audio_io import load_audio, save_audio, to_stereo  # noqa: E402
from tracktool.separate import find_in, pick_device  # noqa: E402

SEC = 24


def db(a: np.ndarray, b: np.ndarray) -> float:
    return 10 * float(np.log10((np.sum(a.astype(np.float64) ** 2) + 1e-9) / (np.sum(b.astype(np.float64) ** 2) + 1e-9)))


def busy(a: np.ndarray, b: np.ndarray, sr: int) -> int:
    """둘이 함께 가장 크게 소리 나는 SEC초의 시작."""
    n = min(a.shape[1], b.shape[1]) // sr
    e = [(x[:, :n * sr].reshape(2, n, sr) ** 2).mean((0, 2)) for x in (a, b)]
    return int(np.convolve(np.sqrt(np.minimum(*e)), np.ones(min(SEC, n)), "valid").argmax()) * sr


def main(folder: str, device: str = "auto", most: str = "1000") -> None:
    pairs = [(s, h, w) for s in sorted(Path(folder).iterdir()) if s.is_dir() for h, w in itertools.permutations(sorted(s.glob("*.wav")), 2)]
    model, rows = mega.load_mega(mega.cached_model(None), pick_device(device)), []
    with tempfile.TemporaryDirectory() as d:
        for song, h, w in pairs[:int(most)]:
            (a, sr), (b, rate) = load_audio(h), load_audio(w)
            a, b = to_stereo(a), to_stereo(b)
            assert sr == rate, (h, w)
            i = busy(a, b, sr)
            a, b = (x[:, i:i + SEC * sr] for x in (a, b))
            n = min(a.shape[1], b.shape[1])
            a, b, t = a[:, :n], b[:, :n], np.arange(n) / sr
            leak = b * np.clip(np.minimum(t % 10 - 5, 10 - t % 10) / 0.02, 0, 1).astype(np.float32)
            hear = lambda x: find_in(save_audio(x, sr, Path(d) / "x.wav", "float"), w.stem, device, model=model)  # noqa: E731, B023
            got, false = hear(a + leak), hear(a)
            x = got[0] if got else np.zeros_like(a)
            rows.append((h.stem, w.stem, db(leak, leak - x), 100 * float(np.sum(x * leak) / (np.sum(leak ** 2) + 1e-9)), db(false[0], a) if false else None))
            print(f"{song.name[:24]:24} {h.stem} 속 {w.stem}: 나아짐 {rows[-1][2]:.1f}dB, 되찾음 {rows[-1][3]:.0f}%, 헛짚음 {'-' if false is None else f'{rows[-1][4]:.0f}dB'}", flush=True)
    for w in sorted({r[1] for r in rows}):
        v = [r for r in rows if r[1] == w]
        print(f"찾는 악기 {w} {len(v)}짝: 가운데값 나아짐 {np.median([r[2] for r in v]):.1f}dB, 되찾음 {np.median([r[3] for r in v]):.0f}%, 나빠진 짝 {sum(r[2] < -.5 for r in v)}, 헛짚은 짝 {sum(r[4] is not None for r in v)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
