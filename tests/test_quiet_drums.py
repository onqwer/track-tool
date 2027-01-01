"""작은 드럼(N7): 드럼이 작다고 드럼 트랙을 만들지 않으면 그 곡의 타점이 하나도 나오지 않는다.
작아도 목록에 들고(0.2%) 곡의 5% 이상에서 타점이 들리면 따로 두고, 새어 든 소리만 있으면 두지 않는다. python tests/test_quiet_drums.py"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import adtof, plan as PL, separate  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR = 22050


def jazz(drum_amp=.03, leak=False, more=0):
    """피아노와 베이스가 크고 드럼은 0.25초마다 짧게 작게 친다. leak면 드럼 트랙에 피아노가 새어 든 소리만 있다.
    more: 따로 둘 만한 큰 트랙을 더 넣는다(트랙 수 한도 시험)."""
    n, r = SR * 12, np.random.default_rng(5)
    t = np.arange(n) / SR
    st = lambda x: np.stack([x, x]).astype(np.float32)  # noqa: E731
    piano = st(.3 * np.sin(2 * np.pi * 261.6 * t) * (1 + .3 * np.sin(t * 2)))
    bass = st(.2 * np.sin(2 * np.pi * 55 * t) * (t % 2 < 1.7))
    hits = st(drum_amp * r.standard_normal(n) * ((t % .25) < .04))
    raw = {"piano": piano, "bass": bass, "drums": .03 * piano if leak else hits}
    for i in range(more):
        raw[f"x{i}"] = st(.2 * np.sin(2 * np.pi * (300 + 37 * i) * t) * (np.sin(t * (1 + i * .1)) > 0))
    return raw, sum(v for k, v in raw.items() if k != "drums" or not leak)


def inputs(raw, mix):
    names, x, f = list(raw), np.stack(list(raw.values())), int(SR * PL.FRAME_SEC)
    rms = lambda y: np.sqrt((y.mean(1).reshape(len(y), -1, f) ** 2).mean(-1))  # noqa: E731
    flat, m = x.reshape(len(x), -1).astype(np.float64), mix.reshape(-1).astype(np.float64)
    return names, flat @ flat.T, flat @ m, float(m @ m), rms(x), rms(mix[None])[0], mix.shape[1]


def kept(args, **kw):
    return {s.name: s for s in PL.choose_stems(*args, **kw) if s.keep}


def test_setup_is_quiet():
    """시험 곡이 정말 '작은 드럼' 곡인지: 목록에는 들지만 들리는 시간 5% 미만, 몫 1% 미만이라 예전 규칙에서 빠진다"""
    args = inputs(*jazz())
    names, gram, _, energy, frames, mix_frames, _ = args
    d = names.index("drums")
    active = ((frames > mix_frames * .1) & (frames > 10 ** (-50 / 20))).mean(1)[d]
    share = gram[d, d] / energy
    assert active < PL.MIN_ACTIVE and PL.MIN_LISTED <= share < PL.MIN_GAIN, (active, share)
    assert "drums" not in kept(args, drums_rule=False)


def test_quiet_drums_kept_when_hits_heard():
    args = inputs(*jazz())
    got = kept(args, hits=.3)
    assert "drums" in got and "타점" in got["drums"].reason and {"piano", "bass"} <= set(got), got
    assert "drums" not in kept(args, hits=.02)    # 타점이 5%보다 적은 칸에서만 나오면 두지 않는다
    assert "drums" not in kept(args)               # 재지 못했으면 베이스와 같은 규칙: 들리는 시간이 모자라 그대로 뺀다


def test_leak_not_kept():
    """드럼이 없는 곡: 드럼 트랙에 새어 든 피아노만 있다. 타점 모델이 거의 아무것도 찾지 않으면 두지 않는다"""
    args = inputs(*jazz(leak=True))
    assert "drums" not in kept(args, hits=.01) and "drums" not in kept(args)


def test_track_limit_and_bass():
    """트랙 수 한도를 지키고, 드럼을 넣느라 베이스를 빼지 않는다"""
    args = inputs(*jazz(drum_amp=.08, more=PL.MAX_AUTO + 2))  # 큰 트랙이 많아 원곡이 커진 만큼 드럼도 목록에 들게
    got = kept(args, hits=.3)
    assert len(got) <= PL.MAX_AUTO and {"drums", "bass"} <= set(got), (len(got), sorted(got))


def test_sum_is_song():
    """드럼을 붙잡아 둔 구성도 모두 더하면 원곡이다"""
    tmp = Path(tempfile.mkdtemp())
    try:
        raw, mix = jazz()
        stats = PL.choose_stems(*inputs(raw, mix), hits=.3)
        d = tmp / "stems" / "raw"
        files = {k: save_audio(a * PL.RAW_GAIN, SR, d / f"{k}.flac", "flac") for k, a in raw.items()}
        save_audio(mix, SR, d / PL.MIX_FILE, "float")
        PL.save_stats(stats, d)
        out = PL.apply_plan(files, [s.name for s in stats if s.keep], tmp / "stems")
        got = {k: load_audio(p)[0] for k, p in out.items()}
        assert "drums" in got and np.abs(sum(got.values()) - mix).max() < 1e-4, list(got)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hit_share():
    """타점이 든 0.1초 칸의 비율. 같은 칸의 타점은 한 번만 센다. 모델을 쓰지 못하면 None"""
    real = adtof.hear
    try:
        adtof.hear = lambda x, sr: {"kick": [.05, .52, 1.01], "hh": [.07, .55], "snare": [], "toms": [], "cymbal": []}
        assert abs(separate.drum_hit_share(np.zeros(SR * 2, np.float32), SR) - 3 / 20) < 1e-9
        def off(x, sr):
            raise adtof.Unavailable("꺼 둠")
        adtof.hear = off
        assert separate.drum_hit_share(np.zeros(SR * 2, np.float32), SR) is None
    finally:
        adtof.hear = real


def test_trace_command():
    """tests/why_stems.py가 작업 폴더를 읽고 걸린 조건과 두 규칙의 판단을 낸다"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import why_stems
    tmp = Path(tempfile.mkdtemp())
    real = separate.drum_hit_share
    try:
        raw, mix = jazz()
        d = tmp / "곡" / "stems" / "raw"
        for k, a in raw.items():
            save_audio(a * PL.RAW_GAIN, SR, d / f"{k}.flac", "flac")
        save_audio(mix, SR, d / PL.MIX_FILE, "float")
        why_stems.drum_hit_share = lambda x, sr: .3
        rows = why_stems.main([str(tmp)])
        assert len(rows) == 1 and rows[0]["예전"] is False and rows[0]["새"] is True, rows
        assert "시간" in rows[0]["걸린 조건"] and "에너지" in rows[0]["걸린 조건"], rows
        rows = why_stems.main([str(tmp / "곡"), "--no-adtof"])
        assert rows[0]["새"] is False and rows[0]["타점%"] == "-", rows
    finally:
        why_stems.drum_hit_share = real
        shutil.rmtree(tmp, ignore_errors=True)


def test_real_model_on_leak():
    """진짜 타점 모델이 있으면: 드럼 없이 작게 새어 든 피아노·베이스에서는 타점이 든 칸이 5%에 못 미친다(합성 소리라 근거가 아니라 확인용)"""
    if os.environ.get("TRACKTOOL_BASIC_HITS"):
        print("건너뜀: 타점 모델 꺼짐")
        return
    raw, _ = jazz(leak=True)
    x = (raw["drums"] + .03 * raw["bass"]).mean(0)
    share = separate.drum_hit_share(x, SR)
    if share is None:
        print("건너뜀: 타점 모델 없음")
        return
    assert share < PL.MIN_ACTIVE, share


if __name__ == "__main__":
    for fn in (test_setup_is_quiet, test_quiet_drums_kept_when_hits_heard, test_leak_not_kept, test_track_limit_and_bass, test_sum_is_song,
               test_hit_share, test_trace_command, test_real_model_on_leak):
        fn()
        print("통과", fn.__name__)
    print("모든 테스트 통과")
