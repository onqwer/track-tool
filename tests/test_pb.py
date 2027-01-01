"""Pedalboard VST3 악기 연주(tracktool/pb.py, 클라우드 G2와 docs/CLOUD_PR22.md 판정) 시험. python tests/test_pb.py  (10초 안)

가짜 악기(tests/fake_vst.py)로 본다: MIDI 메시지 순서·세기, 길이 맞춤, 윈도우 묶음 폴더 경로, 다른 스레드에서 처음 부르기,
앞 연주의 설정이 남지 않는지, 악기가 죽거나 멈출 때. 진짜 악기는 PC에서:
TRACKTOOL_VST=플러그인.vst3 python tests/test_pb.py  (잰 값은 tests/measure_vst.py)"""
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracktool import pb  # noqa: E402
import fake_vst  # noqa: E402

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
    if not path or not pb.available():
        print("건너뜀 test_real_vst: TRACKTOOL_VST에 VST3 악기 경로를 주면 진짜로 연주해 본다")
        return
    y = pb.render_vst([(0.0, 0.5, 60, .8), (0.5, 1.0, 64, .8), (1.0, 2.0, 67, .8)], 2.5, SR, path)
    pb.close()
    from tracktool.audio_io import save_audio
    save_audio(y, SR, Path(os.environ.get("TEMP", "/tmp")) / "tracktool_vst.wav")
    assert np.abs(y).max() > 1e-3, "소리가 나지 않음"
    print(f"통과 test_real_vst: 최고 {np.abs(y).max():.2f}, tracktool_vst.wav에 저장")


def _bundle(root, name="Surge XT"):
    inner = Path(root) / f"{name}.vst3" / "Contents" / "x86_64-win"
    inner.mkdir(parents=True)
    (inner / f"{name}.vst3").write_bytes(b"")
    return Path(root) / f"{name}.vst3", inner / f"{name}.vst3"


def test_resolve():
    with tempfile.TemporaryDirectory() as d:
        bundle, inner = _bundle(d)
        assert pb.resolve(bundle) == inner, "윈도우 묶음 폴더는 안의 파일로"
        mac = Path(d) / "Mac.vst3" / "Contents" / "MacOS"
        mac.mkdir(parents=True)
        assert pb.resolve(mac.parents[1]) == mac.parents[1], "맥 묶음 폴더는 그대로"
        assert pb.resolve(inner) == inner, "파일은 그대로"
        try:
            pb.resolve(Path(d) / "없음.vst3")
            raise AssertionError("없는 경로인데 지나감")
        except ValueError as e:
            assert "찾지 못했어요" in str(e)
    print("통과 test_resolve: 윈도우 묶음 폴더 → Contents/x86_64-win/*.vst3")


def test_thread_and_params():
    """다른 스레드에서 처음 불러도 된다(따로 띄운 프로세스의 주 스레드). 앞 연주의 gain이 다음 연주에 남지 않는다."""
    try:
        threading_fail = []
        t = threading.Thread(target=lambda: threading_fail.append(_try(lambda: fake_vst.load("x"))))
        t.start()
        t.join()
        assert threading_fail == ["main thread"], "가짜 악기도 다른 스레드에서 부르면 실패해야 시험이 뜻이 있다"
        with tempfile.TemporaryDirectory() as d:
            bundle, _ = _bundle(d)
            got = {}

            def work():
                notes = [(0.1, 0.5, 69, 1.0)]
                got["a"] = pb.render_vst(notes, 1.0, SR, bundle, params={"gain": 0.25}, loader="fake_vst:load")
                got["b"] = pb.render_vst(notes, 1.0, SR, bundle, loader="fake_vst:load")
            t = threading.Thread(target=work)
            t.start()
            t.join(60)
            a, b = np.abs(got["a"]).max(), np.abs(got["b"]).max()
            assert got["a"].shape == (2, SR) and abs(a - 0.25) < 0.02 and abs(b - 1.0) < 0.02, (a, b)
    finally:
        pb.close()
    print(f"통과 test_thread_and_params: 다른 스레드에서 연주, gain 0.25 → 다음 연주는 처음 값 1.0 ({a:.2f}, {b:.2f})")


def test_same_params_again():
    """같은 params로 세 번 연달아 연주해도 크기가 같고, 그 뒤 params 없는 연주는 처음 값이다(새 PC: 한 번 걸러 먹지 않았음)."""
    try:
        with tempfile.TemporaryDirectory() as d:
            bundle, _ = _bundle(d)
            notes = [(0.1, 0.5, 69, 1.0)]
            got = [np.abs(pb.render_vst(notes, 1.0, SR, bundle, params={"gain": 0.25}, loader="fake_vst:load")).max() for _ in range(3)]
            last = np.abs(pb.render_vst(notes, 1.0, SR, bundle, loader="fake_vst:load")).max()
    finally:
        pb.close()
    assert all(abs(g - 0.25) < 0.02 for g in got) and abs(last - 1.0) < 0.02, (got, last)
    print(f"통과 test_same_params_again: gain 0.25 세 번 {' '.join(f'{g:.2f}' for g in got)}, 다음 기본 연주 {last:.2f}")


def test_after_bad_params():
    """params를 넣다가 오류가 난 연주 바로 다음에도 설정이 먹는다(새 PC: 오류 전에 들어간 볼륨이 남아 다음 연주에서 한 번 안 먹었음)."""
    try:
        with tempfile.TemporaryDirectory() as d:
            bundle, _ = _bundle(d)
            play = lambda p: np.abs(pb.render_vst([(0.1, 0.5, 69, 1.0)], 1.0, SR, bundle, params=p, loader="fake_vst:load")).max()  # noqa: E731
            first = play(None)
            try:
                play({"gain": 0.25, "octave": 99})
            except Exception as e:  # noqa: BLE001
                assert "range" in str(e), e
            else:
                raise AssertionError("범위 밖인데 지나감")
            got, last = play({"gain": 0.25}), play(None)
    finally:
        pb.close()
    assert abs(first - 1.0) < 0.02 and abs(got - 0.25) < 0.02 and abs(last - 1.0) < 0.02, (first, got, last)
    print(f"통과 test_after_bad_params: 오류 뒤 gain 0.25 → {got:.2f}, 다음 기본 연주 {last:.2f}")


def test_velocity_through_host():
    """세기가 따로 띄운 프로세스를 거쳐 악기까지 그대로 가는지(새 PC의 Surge XT는 세기 0.2·0.5·0.9가 모두 -23dB였다)."""
    try:
        with tempfile.TemporaryDirectory() as d:
            bundle, _ = _bundle(d)
            got = [np.abs(pb.render_vst([(0.1, 0.5, 69, v)], 1.0, SR, bundle, loader="fake_vst:load")).max() for v in (0.2, 0.5, 0.9)]
    finally:
        pb.close()
    want = [round(v * 127) / 127 for v in (0.2, 0.5, 0.9)]
    assert all(abs(g - w) < 0.01 for g, w in zip(got, want)), (got, want)
    print(f"통과 test_velocity_through_host: 세기 0.2·0.5·0.9 → 크기 {' '.join(f'{g:.2f}' for g in got)} (MIDI 세기 그대로)")


def _try(f):
    try:
        f()
        return "ok"
    except RuntimeError as e:
        return "main thread" if "main thread" in str(e) else str(e)


def test_crash_and_wait():
    """악기가 죽거나 답하지 않으면 안내 글로 실패하고, 앱 쪽은 살아서 다음 연주를 한다."""
    try:
        with tempfile.TemporaryDirectory() as d:
            crash, _ = _bundle(d, "crash")
            slow, _ = _bundle(d, "slow")
            good, _ = _bundle(d, "good")
            notes = [(0.1, 0.5, 69, 1.0)]
            for path, wait, word in ((crash, None, "멈췄어요"), (slow, 2.0, "답하지 않아")):
                t0 = time.time()
                try:
                    pb.render_vst(notes, 1.0, SR, path, loader="fake_vst:load", wait=wait)
                    raise AssertionError("실패해야 하는데 지나감")
                except ValueError as e:
                    assert word in str(e), e
                assert time.time() - t0 < 20
            y = pb.render_vst(notes, 1.0, SR, good, loader="fake_vst:load")
            assert np.abs(y).max() > 0.9
    finally:
        pb.close()
    print("통과 test_crash_and_wait: 죽은 악기·답 없는 악기는 안내 글, 다음 연주는 새 프로세스에서")


if __name__ == "__main__":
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
