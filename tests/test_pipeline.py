"""분리→분석→편집→내보내기 전체 흐름 테스트.
   python tests/test_pipeline.py          # 모델 없는 HPSS + 학습 안 된 Demucs 시험 모델(다운로드 없음)
   python tests/test_pipeline.py --real   # 실제 htdemucs 모델(처음엔 약 80MB 다운로드)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.analyze import analyze, plot_spectrogram, plot_waveform  # noqa: E402
from tracktool.edit import EditOptions, Session, TrackSettings, export_all, mixdown  # noqa: E402
from tracktool.separate import separate  # noqa: E402


def make_song(path: Path, sr=44100, sec=12.0, bpm=120):
    """킥 드럼 + 베이스 + A단조 멜로디로 된 짧은 시험 음원."""
    t = np.arange(int(sr * sec)) / sr
    beat = 60 / bpm
    kick = np.zeros_like(t)
    for k in np.arange(0, sec, beat):
        i = int(k * sr)
        n = min(int(0.15 * sr), len(t) - i)
        tt = np.arange(n) / sr
        kick[i:i + n] += np.sin(2 * np.pi * (60 + 80 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 18)
    notes = [220.0, 261.63, 329.63, 392.0, 440.0, 392.0, 329.63, 261.63]  # A C E G A G E C
    mel = np.zeros_like(t)
    bass = 0.4 * np.sin(2 * np.pi * 55 * t)
    for j, f in enumerate(notes * 4):
        i0, i1 = int(j * beat / 2 * sr * 2), int((j + 1) * beat / 2 * sr * 2)
        if i0 >= len(t):
            break
        seg = t[i0:i1] - t[i0]
        mel[i0:i1] = 0.25 * np.sin(2 * np.pi * f * seg) * np.exp(-seg * 2)
    left = 0.6 * kick + bass + mel * 1.0
    right = 0.6 * kick + bass + mel * 0.6
    save_audio(np.stack([left, right]) * 0.5, sr, path, "wav")


def run(real=False):
    tmp = Path(tempfile.mkdtemp(prefix="tracktool_test_"))
    song = tmp / "song.wav"
    make_song(song)
    print("시험 음원:", song)

    model = None
    method = "htdemucs"
    if not real:
        from demucs.pretrained import get_model
        model = get_model("demucs_unittest")  # 학습 안 된 작은 시험 모델(코드 경로 검증용)
    t0 = __import__("time").time()
    stems = separate(song, tmp / "stems", method=method, model=model,
                     progress=lambda f, m: None)
    print(f"Demucs 분리 ({'실제 모델' if real else '시험 모델'}): {list(stems)} {__import__('time').time() - t0:.1f}초")
    a, sr = load_audio(stems[list(stems)[0]])
    assert a.shape[0] == 2 and sr == 44100

    hp = separate(song, tmp / "hpss", method="hpss")
    print("HPSS 분리:", list(hp))
    h, _ = load_audio(hp["harmonic"])
    p, _ = load_audio(hp["percussive"])
    o, _ = load_audio(song)
    err = np.max(np.abs(h + p - o))
    print(f"  화성+타악 합 vs 원본 최대 오차 {err:.4f}")

    r = analyze(song, "원본")
    print(r.to_markdown())
    assert r.bpm and 110 <= r.bpm <= 130 or 55 <= r.bpm <= 65 or 235 <= r.bpm <= 245, r.bpm
    plot_waveform(song, tmp / "wave.png", r.beat_times)
    plot_spectrogram(song, tmp / "spec.png")
    rp = analyze(hp["percussive"])
    print(f"타악 트랙 BPM {rp.bpm}, 키 {rp.key}")

    sess = Session(hp, {"harmonic": TrackSettings(gain_db=-6, pan=-0.5),
                        "percussive": TrackSettings(gain_db=3)})
    mix, sr = mixdown(sess, EditOptions(start_sec=2, end_sec=8, fade_in_sec=0.5, fade_out_sec=1))
    assert abs(mix.shape[1] / sr - 6.0) < 0.01
    assert abs(np.max(np.abs(mix)) - 10 ** (-1 / 20)) < 1e-3
    assert np.max(np.abs(mix[:, :10])) < 1e-2  # 페이드 인
    sess.settings["percussive"].solo = True
    solo, _ = mixdown(sess, EditOptions(normalize=False))
    pp, _ = load_audio(hp["percussive"])
    assert np.allclose(solo, pp * 10 ** (3 / 20), atol=1e-4)  # 솔로면 타악만
    sess.settings["percussive"].solo = False

    for fmt in ("wav", "flac", "mp3"):
        files = export_all(sess, tmp / f"export_{fmt}", EditOptions(semitones=-2, tempo=0.9, end_sec=6),
                           fmt=fmt)
        mixf = files["mix"]
        back, bsr = load_audio(mixf)
        print(f"내보내기 {fmt}: {sorted(p.name for p in files.values())}  길이 {back.shape[1] / bsr:.2f}초")
        assert 6.4 < back.shape[1] / bsr < 6.9  # 6초를 0.9배 속도 → 약 6.67초
    print("\n모든 테스트 통과. 결과 폴더:", tmp)
    return tmp


if __name__ == "__main__":
    run(real="--real" in sys.argv)
