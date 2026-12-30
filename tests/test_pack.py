"""쓰지 않는 작업 줄이기(pack.py): 소리·고친 시각·되돌리기가 그대로인지, 도중에 멈춰도 잃지 않는지."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import pack, score as Z  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR, N = 44100, 44100 * 8
TMP = Path(tempfile.mkdtemp())


def job(name):
    d, r = TMP / name, np.random.default_rng(1)
    t = np.arange(N) / SR
    x = {"bass": .4 * np.sin(2 * np.pi * 110 * t) * (t % 1 < .8), "drums": 1.7 * r.standard_normal(N) * np.exp(-(t % .5) * 30) * .4,
         "synth": .2 * np.sin(2 * np.pi * 440 * t) * (t % 2 < 1.5)}
    x["drums"][5000] = 1.9  # 1을 넘는 값
    st = {k: str(save_audio(np.stack([v, v * .7]), SR, d / "stems" / f"{k}.wav", "float")) for k, v in x.items()}
    save_audio(np.stack([sum(x.values())] * 2), SR, d / "stems" / "raw" / "_mix.wav", "float")
    save_audio(np.stack([x["bass"]] * 2), SR, d / "export" / "내보낸 곡.wav", "float")
    return d, st


def shot(d):
    return {p.relative_to(d).as_posix(): (load_audio(p)[0], p.stat().st_mtime_ns) for p in d.rglob("*") if p.suffix in (".wav", ".now")}


def same(a, b):
    assert set(a) == set(b), set(a) ^ set(b)
    for k in a:
        top = max(np.abs(a[k][0]).max(), 1)
        assert np.abs(a[k][0] - b[k][0]).max() <= 1e-6 * top and a[k][1] == b[k][1], k


def test_round_trip():
    d, st = job("a")
    Z.build_score(st, d)
    ids = [i for i, n in enumerate(Z.load_score(st, d)["notes"]) if n["t"] == "bass"][:2]
    assert ids
    Z.change_notes(st, d, ids, up=2)
    was, when = shot(d), d.stat().st_mtime_ns
    size = lambda: sum(p.stat().st_size for p in d.rglob("*") if p.is_file())  # noqa: E731
    big = size()
    saved = pack.pack(d, 0)
    assert saved > 0 and big - size() > .95 * saved and pack.is_packed(d) and d.stat().st_mtime_ns == when
    assert not list((d / "stems").glob("*.wav")) and (d / "export" / "내보낸 곡.wav").is_file()
    assert pack.pack(d, 0) == 0  # 두 번 줄이지 않는다
    pack.wake(d)
    same(was, shot(d))
    assert not list(d.rglob("*.wav.flac")) and d.stat().st_mtime_ns == when
    assert Z.load_score(st, d) and Z.can_undo(st, d) == "note"  # 음표와 되돌리기가 살아 있다
    Z.undo(st, d)
    pack.pack(d, 0)
    pack.wake(d)
    assert Z.can_redo(st, d) == "note"
    one = shot(d)
    for _ in range(5):  # 되풀이해도 나빠지지 않는다
        pack.pack(d, 0)
        pack.wake(d)
    same(one, shot(d))


def test_idle_and_broken():
    d, st = job("b")
    pack.wake(d)
    assert pack.pack(d) == 0 and not pack.is_packed(d)  # 방금 쓴 작업은 두어야 한다
    was, real = shot(d), pack._press
    calls = []

    def fail(p):
        if d in p.parents:
            calls.append(p)
        if len(calls) == 3:
            raise OSError("디스크 가득")
        return real(p)
    pack._press = fail
    try:
        assert pack.pack_idle(TMP, 0) > 0 and len(calls) >= 3  # 하나가 안 돼도 다른 작업은 줄인다
    finally:
        pack._press = real
    same(was, shot(d))  # 도중에 실패하면 원래대로
    assert not list(d.rglob("*.flac")) and not pack.is_packed(d)
    pack.pack(d, 0)
    listed = (d / "stems" / pack.LIST).read_text(encoding="utf-8")
    pack.wake(d)
    shutil.copy2(d / "stems" / "bass.wav", TMP / "keep.wav")
    pack.pack(d, 0)
    shutil.copy2(TMP / "keep.wav", d / "stems" / "bass.wav")  # WAV를 지우다 꺼진 상태
    assert json.loads(listed)
    pack.wake(d)
    same(was, shot(d))


def test_app():
    os.environ["TRACKTOOL_OUTPUT"] = str(TMP)
    from tracktool import app
    app.OUTPUT_ROOT = TMP
    d, st = job("c")
    pack.pack(d, 0)
    assert "c" in app.recent_jobs()
    state = {"dir": str(d), "stems": dict(st), "source": None}
    app.do_score(state)  # 예전 화면에서 바로 눌러도 풀린다
    assert not pack.is_packed(d) and Path(st["bass"]).is_file()
    pack.pack(d, 0)
    app.do_show_score(state)
    assert not pack.is_packed(d)
    pack.pack(d, 0)
    out = app.do_reopen("c")
    got = next(x for x in out if isinstance(x, dict) and x.get("stems"))
    assert set(got["stems"]) == set(st) and not pack.is_packed(d)
    from tracktool import cli
    pack.pack(d, 0)
    assert cli.main(["mix", str(d / "stems"), "-o", str(TMP / "cli.wav")]) == 0  # 명령줄에서도 풀어서 읽는다
    assert not pack.is_packed(d) and (TMP / "cli.wav").is_file()


if __name__ == "__main__":
    try:
        for fn in (test_round_trip, test_idle_and_broken, test_app):
            fn()
            print("통과", fn.__name__)
        print("모든 테스트 통과")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
