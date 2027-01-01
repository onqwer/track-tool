"""N3: 트랙으로 고르지 않은 킥·스네어·하이햇·탐의 원자료를 지우지 않고 타점 찾기에 쓰는지(클라우드, 2027-01-01). python tests/test_drum_raw.py  (30초 안)

새 PC에서 MDB Drums 12곡을 재 보니 9곡에서 raw에 하이햇이 없었다. separate가 고르는 목록(choose_stems)에 없는 트랙의 파일을
지웠기 때문이다(하이햇은 소리가 작아 원곡의 0.2%에 못 미치기 쉽다). 고치기 전 코드에서는 test_kept_for_hits가 실패한다.
가짜 분리 모델(주파수 대역으로만 나눔)로 본다:
- 하이햇: 작지만 분명히 들림 → raw/hits/hh.flac에 남고, 타점을 찾음
- 스네어: 킥이 -26dB로 새어 든 소리뿐 → 남기는 하지만 드럼 트랙 안에서 들리지 않으니 타점을 지어내지 않음
- 탐: 거의 무음(-80dB) → 남기지 않음
- 고르는 목록, 최종 트랙과 그 합, 다시 열 때 읽는 raw 목록은 그대로"""
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import drums  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.separate import separate  # noqa: E402

os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 여기서는 예전 방법이 남긴 원자료를 쓰는지 본다. ADTOF는 test_adtof가 본다
HITS_DIR = "hits"  # separate.HITS_DIR (고치기 전 코드에서도 시험이 불러지게 여기 적는다)

SR, SEC = 44100, 8.0
KICKS = np.arange(0.25, SEC - 0.3, 0.5)
HATS = np.arange(0.125, SEC - 0.3, 0.25)


def song():
    t = np.arange(int(SR * SEC)) / SR
    x = 0.3 * np.sin(2 * np.pi * 55 * t)
    for k in KICKS:
        m = t >= k
        x[m] += 0.5 * np.sin(2 * np.pi * 900 * (t[m] - k)) * np.exp(-(t[m] - k) * 25)
    for h in HATS:
        m = t >= h
        x[m] += 0.06 * np.sin(2 * np.pi * 11000 * (t[m] - h)) * np.exp(-(t[m] - h) * 120)
    return np.stack([x, x]).astype("f4")


def band(x, lo, hi):
    hz = torch.fft.rfftfreq(x.shape[-1], 1 / SR)
    return torch.fft.irfft(torch.fft.rfft(x) * ((hz >= lo) & (hz < hi)), n=x.shape[-1])


class Fake:
    """bass·drums·kick·hh는 대역, snare는 킥이 -26dB로 새어 든 소리, toms는 거의 무음."""
    names = ["bass", "drums", "kick", "snare", "hh", "toms"]

    def separate_chunk(self, wav):
        kick, hh = band(wav, 600, 2000), band(wav, 7000, 23000)
        t = {"bass": band(wav, 0, 600), "drums": band(wav, 600, 23000), "kick": kick, "snare": kick * 0.05, "hh": hh, "toms": hh * 1e-4}
        return torch.stack([t[n] for n in self.names])


def run(d):
    src = save_audio(song(), SR, Path(d) / "song.wav", "float")
    return separate(src, Path(d) / "stems", model=Fake(), careful=False)


def test_kept_for_hits():
    with tempfile.TemporaryDirectory() as d:
        final, raw, stats = run(d)
        listed = {s.name for s in stats}
        folder = Path(d) / "stems" / "raw"
        assert "hh" not in listed, f"시험이 뜻이 있으려면 하이햇이 고르는 목록에서 빠져야 함 {sorted(listed)}"
        assert (folder / HITS_DIR / "hh.flac").is_file(), "하이햇 원자료가 지워짐"
        assert (folder / HITS_DIR / "snare.flac").is_file(), "새어 든 스네어도 남아야 시험이 타점 거르기를 본다"
        assert not (folder / "hh.flac").exists() and not (folder / HITS_DIR / "toms.flac").exists() and not (folder / "toms.flac").exists()
        assert "hh" not in raw and set(raw) <= listed, "고르는 목록이 바뀜"
        assert {f.stem for f in folder.glob("*.flac")} == set(raw), "다시 열 때 읽는 raw 목록이 바뀜(app.py)"
        o = song()
        err = float(np.abs(sum(load_audio(p)[0] for p in final.values()) - o).max())
        assert err < 1e-4, err
        notes = drums.hits_in(final)
        hh = sorted(n["s"] for n in notes if n["p"] == 42)
        hit = sum(any(abs(t - h) <= 0.05 for t in hh) for h in HATS)
        assert hit >= 0.9 * len(HATS) and len(hh) <= len(HATS) + 2, (hit, len(HATS), len(hh))
        assert not [n for n in notes if n["p"] == 38], "새어 든 소리뿐인 스네어에서 타점을 지어냄"
        assert not [n for n in notes if n["p"] == 45]
        size = sum(f.stat().st_size for f in (folder / HITS_DIR).glob("*.flac"))
        print(f"통과 test_kept_for_hits: 하이햇 {hit}/{len(HATS)} 찾음, 스네어·탐 0, 더 쓴 디스크 {size / 1e6:.2f}MB({SEC:.0f}초 곡)")


def test_rerun_clears():
    """같은 폴더에 다시 나누면 앞 곡의 원자료가 남지 않는다."""
    with tempfile.TemporaryDirectory() as d:
        run(d)
        stale = Path(d) / "stems" / "raw" / HITS_DIR / "old.flac"
        shutil.copy(Path(d) / "stems" / "raw" / HITS_DIR / "hh.flac", stale)
        run(d)
        assert not stale.exists()
    print("통과 test_rerun_clears: 다시 나누면 hits 폴더를 비우고 시작")


def test_old_jobs():
    """hits 폴더가 없는 예전 작업은 예전처럼 raw만 본다."""
    with tempfile.TemporaryDirectory() as d:
        final, _, _ = run(d)
        shutil.rmtree(Path(d) / "stems" / "raw" / HITS_DIR)
        assert "hh" not in drums._raw(final, "drums")
        assert not [n for n in drums.hits_in(final) if n["p"] == 42]
    print("통과 test_old_jobs: hits 폴더가 없으면 예전과 같음")


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
            except Exception:
                bad += 1
                print("실패", name)
                traceback.print_exc()
    print("모든 테스트 통과" if not bad else f"{bad}개 실패")
    sys.exit(1 if bad else 0)
