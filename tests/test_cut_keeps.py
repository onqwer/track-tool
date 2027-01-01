"""고친 곡의 트랙을 더 나누거나 조각을 합쳐도 고친 음표·박자·화음이 남는가. 고치지 않은 곡은 예전처럼 노트를 새로 만든다.

python tests/test_cut_keeps.py"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델은 test_adtof가 본다
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_split_plan import S, app, song  # noqa: E402  가짜 모델로 나눈 곡과 임시 작업 폴더를 함께 쓴다
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.player import score_rev  # noqa: E402


def _label(st, k):
    return app._label(k, app._names(st))


def _song(name, edit=True):
    """베이스 트랙에 낮은 음(왼쪽)과 높은 음(오른쪽)이 번갈아 나는 곡."""
    st, d = song(name)
    sr, x = 44100, np.zeros((2, 44100 * 16), np.float32)
    notes = []
    for i in range(16):
        p = 40 if i % 2 == 0 else 64
        t = np.arange(int(sr * .8)) / sr
        y = sum(np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * h * t) / h for h in (1, 2, 3)) * .2 * np.minimum(1, (0.8 - t) * 20)
        x[:, i * sr:i * sr + len(t)] += (y * np.array([[1], [.1]] if p == 40 else [[.1], [1]])).astype("f4")
        notes.append({"t": "bass", "s": float(i), "e": i + .8, "p": p, "v": .7})
    save_audio(x, sr, st["stems"]["bass"], "float")
    S._save({"notes": notes + [{"t": "vocals", "s": 1, "e": 2, "p": 69, "v": .5}], "maybe": [], "peaks": {}, "seconds": 16, "beats": [i * .5 for i in range(32)],
             "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"]), "hits": 1}, st["stems"], d)
    if edit:
        app.do_note_cmd(st, json.dumps({"op": "chord", "dir": d.name, "rev": score_rev(d), "s": 0, "e": 4, "name": "F#m7b5"}))
        app.do_note_cmd(st, json.dumps({"op": "beats", "dir": d.name, "rev": score_rev(d), "how": "double"}))
    return st, d, x


def _rest(s):
    """나누기와 상관없어야 하는 것: 화음, 박자, 다른 트랙의 음표."""
    return s["chords"], s["beats"], [n for n in s["notes"] if not n["t"].startswith("bass")]


def test_cut_and_join():
    st, d, x = _song("keeps")
    was = S.load_score(st["stems"], d)
    app.do_cut(st, _label(st, "bass"), app.CUT_WAYS[0], 2)
    s = S.load_score(st["stems"], d)
    bits = [k for k in st["stems"] if k.startswith("bass-")]
    assert s and len(bits) == 2 and "bass" not in st["stems"] and _rest(s) == _rest(was)
    assert np.abs(sum(load_audio(st["stems"][k])[0] for k in bits) - x).max() < 1e-4
    # 음표는 하나도 잃지 않고, 저마다 그 음이 실제로 크게 나는 조각에 있다
    mine = [n for n in s["notes"] if n["t"] in bits]
    assert [(n["s"], n["p"]) for n in mine] == [(n["s"], n["p"]) for n in was["notes"] if n["t"] == "bass"]
    loud = {k: load_audio(st["stems"][k])[0] for k in bits}
    for n in mine:
        a, b = int(n["s"] * 44100), int(n["e"] * 44100)
        assert n["t"] == max(bits, key=lambda k: float((loud[k][:, a:b] ** 2).sum())), n
    assert len({n["t"] for n in mine}) == 2  # 가짜로 한쪽에 몰아 통과한 것이 아니다
    # 되돌리면 처음 그대로, 다시 나누고 합쳐도 편집이 남는다
    S.undo(st["stems"], d)
    assert "bass" in st["stems"] and np.array_equal(load_audio(st["stems"]["bass"])[0], x) and S.load_score(st["stems"], d)["notes"] == was["notes"]
    app.do_cut(st, _label(st, "bass"), app.CUT_WAYS[0], 2)
    bits = [k for k in st["stems"] if k.startswith("bass-")]
    at = list(st["stems"]).index(bits[0])
    app.do_join(st, _label(st, bits[0]))
    s = S.load_score(st["stems"], d)
    assert list(st["stems"])[at] == "bass" and not any(k.startswith("bass-") for k in st["stems"]) and s["notes"] == was["notes"] and _rest(s) == _rest(was)
    assert np.abs(load_audio(st["stems"]["bass"])[0] - x).max() < 1e-4
    app.do_cut(st, _label(st, "bass"), app.CUT_WAYS[0], 2)  # 같은 이름을 또 써도 거꾸로 하나씩 돌아온다
    S.undo(st["stems"], d)
    assert "bass" in st["stems"]
    S.undo(st["stems"], d)
    assert sorted(k for k in st["stems"] if k.startswith("bass-")) == sorted(bits)
    assert np.abs(sum(load_audio(st["stems"][k])[0] for k in bits) - x).max() < 1e-4
    S.undo(st["stems"], d)
    assert np.array_equal(load_audio(st["stems"]["bass"])[0], x) and S.load_score(st["stems"], d)["chords"] == was["chords"]


def test_other_kinds():
    """드럼과 음높이 악기가 섞인 조각: 음표는 드럼 조각에 가지 않는다. 드럼 트랙의 타점은 친 순간 큰 조각으로 간다."""
    st, d, x = _song("kinds")
    f = lambda n, a: str(save_audio(a, 44100, d / f"{n}.wav", "float"))  # noqa: E731
    score = S.load_score(st["stems"], d)
    got = S.owners(score, "bass", {"bass-ai-drums": f("bass-ai-drums", x * .9), "bass-ai-rest": f("bass-ai-rest", x * .1)})
    assert set(got) == {1} and len(got) == 16
    y = np.zeros((2, 44100 * 4), np.float32)
    a, b = y.copy(), y.copy()
    a[:, 44100:44100 + 2000], b[:, 88200:88200 + 2000] = .5, .5
    score = {"notes": [{"t": "drums", "s": 1.0, "e": 1.1, "p": 36, "v": 1}, {"t": "drums", "s": 2.0, "e": 2.1, "p": 38, "v": 1}]}
    assert S.owners(score, "drums", {"drums-1": f("drums-1", a), "drums-2": f("drums-2", b)}) == [0, 1]
    assert S.owners({"notes": []}, "drums", {"drums-1": d / "drums-1.wav"}) == []


def test_drums_found_inside():
    """AI가 트랙 안에서 킥을 꺼낸 경우를 앱 명령으로 끝까지: 음표는 남은 소리 쪽에, 킥 조각에는 타점을 새로 찾는다. 볼륨은 이어진다."""
    st, d, x = _song("inside")
    t = np.arange(8000) / 44100
    hit = np.zeros_like(x)
    for i in range(16):
        hit[:, i * 44100 + 22050:i * 44100 + 30050] += (.6 * np.sin(2 * np.pi * 55 * t) * np.exp(-25 * t)).astype("f4")
    app.session.put(d, {k: v | ({"gain": -6.0} if k == "bass" else {}) for k, v in app.session.values(d, st["stems"]).items()})
    was, real = S.load_score(st["stems"], d), app.reseparate
    app.reseparate = lambda src, out, *a, **k: {n: save_audio(y, 44100, Path(out) / f"{n}.wav", "float") for n, y in (("bass-ai-kick", hit), ("bass-ai-rest", x - hit))}
    try:
        app.do_cut(st, _label(st, "bass"), app.CUT_WAYS[3])
    finally:
        app.reseparate = real
    s = S.load_score(st["stems"], d)
    assert _rest(s) == _rest(was) and [n["p"] for n in s["notes"] if n["t"] == "bass-ai-rest"] == [n["p"] for n in was["notes"] if n["t"] == "bass"]
    hits = [n["s"] for n in s["notes"] if n["t"] == "bass-ai-kick"]
    found = sum(any(abs(h - i - .5) < .05 for h in hits) for i in range(16))
    assert found >= 14 and len(hits) <= 20, hits
    v = app.session.values(d, st["stems"])
    assert v["bass-ai-rest"]["gain"] == v["bass-ai-kick"]["gain"] == -6.0
    S.undo(st["stems"], d)
    assert S.load_score(st["stems"], d)["notes"] == was["notes"] and app.session.values(d, st["stems"])["bass"]["gain"] == -6.0


def test_failure_leaves_song_alone():
    """마지막 저장에서 멈춰도 트랙·노트·폴더가 처음 그대로이고, 다시 하면 된다. 나누기와 합치기 모두."""
    st, d, x = _song("fails")
    look = lambda: (dict(st["stems"]), (d / S.FILE).read_bytes(), sorted((p.name, p.stat().st_size) for p in (d / "stems").glob("*.*")), sorted(p.name for p in d.iterdir()))  # noqa: E731

    def breaks(work):
        was, real = look(), S.swap_files

        def stop(pairs):
            raise OSError("잠긴 파일")
        S.swap_files = stop
        try:
            work()
            raise AssertionError("멈춰야 함")
        except (OSError, app.gr.Error) as e:
            assert "잠긴" in str(e), e
        finally:
            S.swap_files = real
        assert look() == was
        work()
    breaks(lambda: app.do_cut(st, _label(st, "bass"), app.CUT_WAYS[0], 2))
    bit = next(k for k in st["stems"] if k.startswith("bass-"))
    breaks(lambda: app.do_join(st, _label(st, bit)))
    assert np.abs(load_audio(st["stems"]["bass"])[0] - x).max() < 1e-4


def test_untouched_song_is_as_before():
    st, d, x = _song("plain", edit=False)
    app.do_cut(st, _label(st, "bass"), app.CUT_WAYS[0], 2)
    assert S.load_score(st["stems"], d) is None  # 새로 분석한다
    app.do_join(st, _label(st, next(k for k in st["stems"] if k.startswith("bass-"))))
    assert np.abs(load_audio(st["stems"]["bass"])[0] - x).max() < 1e-4


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
