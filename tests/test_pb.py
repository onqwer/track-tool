"""Pedalboard 선택 경로(tracktool/pb.py, 클라우드 G2) 시험. python tests/test_pb.py   (pedalboard가 없으면 건너뜀)

1) VST3 악기 연주: 음표 → MIDI 메시지 순서·세기, 플러그인 부르는 모양, 길이 맞춤, 없는 파일의 안내. 진짜 VST3는 이 시험에 없다
   (플러그인 파일을 저장소에 넣지 않는다). 진짜 악기로 듣는 것은 PC에서: TRACKTOOL_VST=플러그인.vst3 python tests/test_pb.py
2) Rubber Band R3 음정: 길이 그대로, 1배인 곳은 그대로, 바꾼 높이가 맞는지, 11-2(목소리 음색)를 지금 방법(PSOLA)과 견주기.
   11-2 견주기는 합성 모음이라 근거가 아니라 참고다."""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracktool import pb  # noqa: E402

SR = 44100


class Fake:
    """VST3 악기 흉내: 받은 메시지를 적어 두고, 켜진 음마다 사인파를 낸다."""
    is_instrument = True

    def __init__(self):
        self.calls, self.resets = [], 0

    def reset(self):
        self.resets += 1

    def __call__(self, msgs, duration, sample_rate, num_channels):
        self.calls.append((list(msgs), duration, sample_rate, num_channels))
        n = int(duration * sample_rate)
        y, on = np.zeros(n, np.float32), {}
        for m, t in msgs:
            if m[0] & 0xF0 == 0x90:
                on[m[1]] = (t, m[2])
            elif m[1] in on:
                a, v = on.pop(m[1])
                i, j = int(a * sample_rate), min(int(t * sample_rate), n)
                y[i:j] += v / 127 * np.sin(2 * np.pi * 440 * 2 ** ((m[1] - 69) / 12) * np.arange(j - i) / sample_rate)
        return np.stack([y] * num_channels)


def test_messages():
    msgs = pb.note_messages([(1.0, 1.5, 60, .5), (0.5, 1.0, 62, 2.0), (2, 1, 64, .5), (0, 1, 200, .5)])
    assert [(m[0], m[1], t) for m, t in msgs] == [(0x90, 62, .5), (0x80, 62, 1.0), (0x90, 60, 1.0), (0x80, 60, 1.5)], msgs
    assert msgs[0][0][2] == 127 and msgs[2][0][2] == 64, "세기 0~1 → 1~127, 넘치면 자른다"
    print("통과 test_messages: 같은 때는 끄기 먼저, 끝이 시작보다 앞선 음·범위 밖 음은 뺌")


def test_render_fake():
    f = Fake()
    y = pb.render_vst([(0.1, 0.4, 69, 1.0), (3.5, 4.0, 60, .5)], 3.0, SR, f)
    msgs, dur, sr, ch = f.calls[0]
    assert y.shape == (2, 3 * SR) and y.dtype == np.float32 and dur == 3.0 + pb.TAIL and sr == SR and ch == 2 and f.resets == 1
    assert len(msgs) == 2, "곡 끝 뒤에 시작하는 음은 보내지 않는다"
    assert np.abs(y[:, int(.15 * SR):int(.35 * SR)]).max() > .9 and np.abs(y[:, -10:]).max() < 1e-3
    try:
        pb.render_vst([(0, 1, 60, 1)], 1, SR, "/없는/악기.vst3")
        raise AssertionError("없는 파일인데 지나감")
    except ValueError as e:
        assert "찾지 못했어요" in str(e)
    print("통과 test_render_fake: 길이 맞춤, 여운 시간, 끝 페이드, 없는 파일 안내")


def test_real_vst():
    path = os.environ.get("TRACKTOOL_VST")
    if not path:
        print("건너뜀 test_real_vst: TRACKTOOL_VST에 VST3 악기 경로를 주면 진짜로 연주해 본다")
        return
    y = pb.render_vst([(0.0, 0.5, 60, .8), (0.5, 1.0, 64, .8), (1.0, 2.0, 67, .8)], 2.5, SR, path)
    from tracktool.audio_io import save_audio
    save_audio(y, SR, Path(os.environ.get("TEMP", "/tmp")) / "tracktool_vst.wav")
    assert np.abs(y).max() > 1e-3, "소리가 나지 않음"
    print(f"통과 test_real_vst: 최고 {np.abs(y).max():.2f}, tracktool_vst.wav에 저장")


def test_shift_rules():
    import test_flex as T
    x = np.stack([T.vowel(np.full(SR, T.hz(57)))] * 2).astype(np.float32)
    steps = int(1 / pb.STEP) + 1
    same = pb.shift_pitch(x, SR, np.ones(steps))
    assert np.array_equal(same, x), "1배면 그대로"
    r = np.ones(steps)
    r[60:140] = 2 ** (50 / 1200)  # 0.3~0.7초만 50센트 위로
    y = pb.shift_pitch(x, SR, r)
    assert y.shape == x.shape and np.array_equal(y[:, :int(.25 * SR)], x[:, :int(.25 * SR)]) and np.array_equal(y[:, int(.75 * SR):], x[:, int(.75 * SR):])
    from tracktool import flex as X
    f, _ = X.pitch_curve(y[0], SR, lambda _: 57)
    mid = f[int(.4 / pb.STEP):int(.6 / pb.STEP)]
    c = 1200 * np.log2(np.median(mid[mid > 0]) / T.hz(57))
    assert abs(c - 50) < 5, c
    print(f"통과 test_shift_rules: 길이 그대로, 바꾼 구간 밖은 그대로, 가운데 높이 {c:+.1f}센트(목표 +50)")


def test_hybrid_choice():
    """TRACKTOOL_PITCH=hybrid: 높은 음을 100센트 옮기면 Rubber Band, 낮은 음이나 50센트 안이나 떨림 펴기는 PSOLA."""
    import test_flex as T
    from tracktool import flex as X
    old = os.environ.get("TRACKTOOL_PITCH")
    try:
        for p, c, wave, want in ((69, 100, False, "rb"), (52, 100, False, "psola"), (69, 30, False, "psola"), (69, 100, True, "psola")):
            x = np.stack([T.vowel(np.full(SR // 2, T.hz(p)))] * 2)
            f, like = X.pitch_curve(x[0], SR, lambda _: p)  # noqa: B023
            r = 2 ** ((c + (40 * np.sin(np.arange(len(f)) / 8) if wave else 0)) / 1200) * np.ones(len(f))
            os.environ.pop("TRACKTOOL_PITCH", None)
            ps = X.shift_pitch(x, SR, r, f, like)
            os.environ["TRACKTOOL_PITCH"] = "hybrid"
            hy = X.shift_pitch(x, SR, r, f, like)
            got = "psola" if np.array_equal(hy, ps) else "rb" if np.allclose(hy, pb.shift_pitch(x, SR, r), atol=1e-6) else "?"
            assert got == want, (p, c, wave, got)
    finally:
        os.environ.pop("TRACKTOOL_PITCH", None)
        if old is not None:
            os.environ["TRACKTOOL_PITCH"] = old
    print("통과 test_hybrid_choice: 높은 음·큰 이동만 Rubber Band")


def test_voice_vs_psola():
    """11-2 견주기: 정답 모음(같은 입 모양, 새 높이)과 배음 세기가 몇 dB 다른가. 높은 음과 큰 이동에서 Rubber Band가 나은지."""
    import test_flex as T
    from tracktool import flex as X

    def levels(y, f0):
        y = y[8000:36000]
        k = np.arange(1, int(4000 / f0) + 1)
        S = np.abs(np.fft.rfft(y * np.blackman(len(y)), 4 * len(y)))
        L = 20 * np.log10([S[int(q) - 16:int(q) + 18].max() + 1e-9 for q in k * f0 * 4 * len(y) / SR])
        return L - L.max()
    got = {"psola": {}, "rb": {}}
    for shape in ((700, 1220, 2600), (450, 800, 2830), (300, 2300, 3000)):
        for p in (45, 59, 67, 72):
            x = T.vowel(np.full(SR, T.hz(p)), shape)
            f, like = X.pitch_curve(x, SR, lambda _: p)  # noqa: B023
            for c in (35, -50, 100, -100, 300, -300):
                r = 2 ** (c / 1200)
                truth = levels(T.vowel(np.full(SR, T.hz(p) * r), shape), T.hz(p) * r)
                ratio = np.full(len(f), r)
                for k, y in (("psola", X.shift_pitch(np.stack([x, x]), SR, ratio, f, like)[0]), ("rb", pb.shift_pitch(np.stack([x, x]), SR, ratio)[0])):
                    got[k].setdefault((p >= 67, abs(c) >= 100), []).append(float(np.mean(np.abs(levels(y, T.hz(p) * r) - truth))))
    for k, d in got.items():
        print(f"  {k:5s} " + "  ".join(f"{'높은 음' if hi else '낮은 음'}·{'100센트+' if big else '50센트 안'} 가운데 {np.median(v):.1f}dB 최대 {np.max(v):.1f}"
                                       for (hi, big), v in sorted(d.items())))
    hi = lambda k: np.median(got[k][(True, True)] + got[k][(True, False)])  # noqa: E731
    assert hi("rb") < hi("psola"), (hi("rb"), hi("psola"))
    print(f"통과 test_voice_vs_psola: 높은 음(MIDI 67·72)에서 배음 세기 차 가운데 Rubber Band {hi('rb'):.1f}dB < PSOLA {hi('psola'):.1f}dB (합성, 참고)")


if __name__ == "__main__":
    if not pb.available():
        print("건너뜀: pedalboard가 없어요 (pip install pedalboard)")
        sys.exit(0)
    t, bad = time.time(), 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn()
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            bad += 1
    print(f"{time.time() - t:.1f}초, " + ("모두 통과" if not bad else f"{bad}개 실패"))
    sys.exit(bool(bad))
