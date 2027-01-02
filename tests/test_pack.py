"""쓰지 않는 작업 줄이기(pack.py): 소리·고친 시각·되돌리기가 그대로인지, 도중에 멈춰도 잃지 않는지."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"  # 화음 모델은 test_chord_ai가 본다

os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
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


def test_raw_deleted():
    """줄여 둔 작업에서 stems/raw를 지워도(README가 지워도 된다고 안내) 열린다. 트랙이 없어진 것은 그냥 넘기지 않는다"""
    d, _ = job("raw")
    was = {k: v for k, v in shot(d).items() if "/raw/" not in k}
    assert pack.pack(d, 0) > 0
    shutil.rmtree(d / "stems" / "raw")
    pack.wake(d)
    same(was, shot(d))
    assert not pack.is_packed(d)
    pack.pack(d, 0)
    (d / "stems" / "bass.wav.flac").unlink()
    try:
        pack.wake(d)
    except Exception:  # noqa: BLE001
        return
    raise AssertionError("트랙이 없어졌는데 알리지 않음")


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


RACE = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tracktool import pack
d, end = Path(sys.argv[2]), time.time() + 12
n = 0
while time.time() < end:
    if sys.argv[3] == "both":
        n += pack.pack(d, 0) > 0
        pack.wake(d)
        assert all(p.is_file() for p in ((d / "stems" / f"{k}.wav") for k in ("bass", "drums", "synth"))) or pack.is_packed(d)
    else:
        n += pack.pack(d, 0) > 0
print(n)
"""


def test_processes():
    """진짜 프로세스 셋이 같은 작업을 12초 동안 줄이고 풀어도 소리를 잃지 않는다."""
    d, _ = job("race")
    was, root = shot(d), str(Path(__file__).resolve().parents[1])
    ps = [subprocess.Popen([sys.executable, "-c", RACE, root, str(d), how], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for how in ("both", "both", "pack")]
    done = [(p.communicate(timeout=60), p.returncode) for p in ps]
    assert all(code == 0 for _, code in done), done
    assert sum(int(o) for (o, _), _ in done) >= 3, done  # 실제로 여러 번 줄였다
    pack.wake(d)
    same(was, shot(d))
    assert not list(d.rglob("*.flac")) and not list(d.rglob("*.tmp"))
    p = subprocess.Popen([sys.executable, "-c", f"import sys,time;sys.path.insert(0,{root!r});from tracktool import pack\nwith pack._lock({str(d)!r}):\n print('잡음',flush=True);time.sleep(60)"], stdout=subprocess.PIPE)
    p.stdout.readline()
    p.kill()  # 잠근 채 죽어도 다음이 막히지 않는다
    p.wait()
    at = time.time()
    pack.wake(d)
    assert time.time() - at < 5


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
