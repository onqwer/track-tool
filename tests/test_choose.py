"""갈라진 드럼 막기: 모델의 '드럼'에 킥이 일부만 들어 있어도 자동으로 나눈 드럼 트랙에는 킥이 다 들어야 한다.
클라우드 과제 E5(cloud/e5-choose)의 재현 곡을 바탕으로, 사용자가 킥을 직접 고른 경우를 더했다."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import plan as PL  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR, KIT = 44100, set(PL.CHILDREN["drums"])


def song(share: float):
    """share: 킥 가운데 모델의 '드럼'에 든 비율"""
    n, r = SR * 12, np.random.default_rng(3)
    t = np.arange(n) / SR
    st = lambda x, p=.5: np.stack([x * p * 2, x * (1 - p) * 2]).astype(np.float32)  # noqa: E731
    kick = st(.5 * np.sin(2 * np.pi * 55 * t) * np.exp(-(t % .5) / .12))
    snare = st(.3 * r.standard_normal(n) * np.exp(-((t + .5) % 1) / .08))
    cymbal = st(.25 * r.standard_normal(n) * np.exp(-(t % 1) / .4), .4)  # 모델의 드럼에만 있는 소리
    bass = st(.15 * np.sin(2 * np.pi * 82.4 * t) * (t % 2 < 1.6))
    voice = st(.1 * np.sin(2 * np.pi * 440 * t) * (np.sin(t * 1.3) > -.3))
    raw = {"drums": snare + cymbal + share * kick, "kick": .9 * kick, "snare": .9 * snare, "bass": bass, "vocals": voice}
    return raw, kick + snare + cymbal + bass + voice, kick


def stats_of(raw, mix):
    names, x, f = list(raw), np.stack(list(raw.values())), int(SR * PL.FRAME_SEC)
    rms = lambda y: np.sqrt((y.mean(1).reshape(len(y), -1, f) ** 2).mean(-1))  # noqa: E731
    flat, m = x.reshape(len(x), -1).astype(np.float64), mix.reshape(-1).astype(np.float64)
    return PL.choose_stems(names, flat @ flat.T, flat @ m, float(m @ m), rms(x), rms(mix[None])[0], mix.shape[1])


def test_fold():
    tmp = Path(tempfile.mkdtemp())
    try:
        raw, mix, kick = song(.3)
        stats = stats_of(raw, mix)
        by = {s.name: s for s in stats}
        assert by["drums"].keep and not by["kick"].keep and by["kick"].reason == PL.FOLDED, stats
        d = tmp / "stems" / "raw"
        files = {k: save_audio(a * PL.RAW_GAIN, SR, d / f"{k}.flac", "flac") for k, a in raw.items()}
        save_audio(mix, SR, d / PL.MIX_FILE, "float")
        PL.save_stats(stats, d)
        keep = [s.name for s in stats if s.keep]
        amount = lambda a: float((a * kick).sum() / (kick ** 2).sum())  # noqa: E731  트랙에 든 킥의 몫
        out = PL.apply_plan(files, keep, tmp / "stems")
        got = {k: load_audio(p)[0] for k, p in out.items()}
        assert not set(got) & KIT and .85 < amount(got["drums"]) < 1.15, (list(got), amount(got["drums"]))
        assert np.abs(sum(got.values()) - mix).max() < 1e-4  # 모두 더하면 원곡
        own = PL.apply_plan(files, [*keep, "kick"], tmp / "stems")  # 직접 고른 킥은 따로 둔다
        whole, got = got, {k: load_audio(p)[0] for k, p in own.items()}
        assert np.abs(got["drums"] + got["kick"] - whole["drums"]).max() < 1e-5  # 합치기는 보정이 끝난 뒤: 소리는 따로 둔 것의 합과 같다
        assert "kick" in got and amount(got["kick"]) > .6 and np.abs(sum(got.values()) - mix).max() < 1e-4
        old = [PL.StemStat(s.name, s.share, s.active, s.rms_dbfs, s.keep or s.name == "kick", "따로 둠") for s in stats]
        PL.save_stats(old, d)  # 갈라진 채 저장된 예전 작업
        assert PL.folded(PL.load_stats(files), keep) == ["kick"]
        PL.save_stats(stats, d)
        none = PL.apply_plan(files, ["bass", "vocals"], tmp / "stems")  # 드럼을 빼면 킥도 나머지로
        assert set(none) == {"bass", "vocals", "other"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_untouched():
    """드럼에 킥이 다 들어 있으면 예전과 똑같다."""
    raw, mix, _ = song(1.)
    stats = stats_of(raw, mix)
    assert not [s for s in stats if s.reason == PL.FOLDED] and PL.folded(stats, ["drums"]) == []


if __name__ == "__main__":
    for fn in (test_fold, test_untouched):
        fn()
        print("통과", fn.__name__)
    print("모든 테스트 통과")
