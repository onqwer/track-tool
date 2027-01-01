"""선율(악기)별로 나누기(lines.py) 테스트. 모델을 받지 않고 합성 곡으로 돈다. python tests/test_lines.py"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp(prefix="tracktool_lines_"))
atexit.register(shutil.rmtree, TMP, True)
os.environ.setdefault("TRACKTOOL_OUTPUT", str(TMP))
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import make_lines as M  # noqa: E402
from tracktool import app, lines, score as S  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR = 44100
app.unload_model = lambda: None


def tune():
    """겹쳐 울리는 두 악기: 왼쪽의 짧은 뜯는 소리(반 박마다)와 가운데의 긴 선율. → (소리 둘, 음표 [(시작, 끝, 음, 악기)])"""
    base = dict(detune=0., width=.3, fm=(1, 1), vib=0., wet=0, gain=1, wide=False, env=1.)
    a = base | dict(wave="saw", cut=3000., attack=.003, decay=.12, release=.04, pan=-.6)
    b = base | dict(wave="square", cut=1200., attack=.05, decay=5., release=.1, pan=0.)
    rng, y, notes = np.random.default_rng(3), np.zeros((2, 2, SR * 11)), []
    line = [(i * .25 + .5, .22, [72, 76, 79, 76][i % 4], 0) for i in range(38)] + [(i * 1. + .5, .95, [60, 62, 65, 64, 60][i % 5], 1) for i in range(10)]
    for s, n, p, j in line:
        v = (a, b)[j]
        x = M.tone(v, p, n, rng) * (.2 if j else .3)
        g = (v["pan"] + 1) * np.pi / 4
        i = int(s * SR)
        x = (x * np.array([[np.cos(g)], [np.sin(g)]]))[:, :y.shape[2] - i]
        y[j, :, i:i + x.shape[1]] += x
        notes.append((s, s + n, p, j))
    return y.astype("f4"), sorted(notes)


def song(name, scored=True):
    y, notes = tune()
    d = app.OUTPUT_ROOT / name
    stems = {k: str(save_audio(v, SR, d / "stems" / f"{k}.wav", "float")) for k, v in {"synth": y.sum(0), "bass": y[1] * .1}.items()}
    if scored:
        rows = [{"t": "synth", "s": round(s, 3), "e": round(e, 3), "p": p, "v": .8} for s, e, p, _ in notes] + [{"t": "bass", "s": 1., "e": 2., "p": 40, "v": .8}]
        S._save({"notes": rows, "maybe": [{"t": "synth", "s": 1.5, "e": 1.7, "p": 73, "v": .2}], "peaks": {k: [1] for k in stems}, "seconds": 11, "beats": [i * .5 for i in range(23)],
                 "bar": 0, "chords": [], "easy": [], "tracks": list(stems), "hits": 1}, stems, d)
    return {"dir": str(d), "stems": stems}, y, notes


def test_group():
    """점수만 보고 묶는다: 수를 몰라도 찾고, 몇 음뿐인 묶음은 큰 라인에 넣는다."""
    t = np.array([0] * 20 + [1] * 15 + [2] * 10)
    Z = np.where(t[:, None] == t, 2., -3.) + np.random.default_rng(0).normal(0, .5, (45, 45))
    Z = (Z + Z.T) / 2
    assert (lines.group(Z) == t).all()
    assert lines.group(Z, 2).max() == 1
    Z[:2] = Z[:, :2] = -1  # 아무 데도 안 맞는 두 음
    assert lines.group(Z).max() == 2
    assert (lines.group(np.ones((15, 15))) == 0).all()


def test_same_note_written_twice():
    N, at = lines._once(np.array([[0, 1, 60], [.02, .9, 60], [.5, 1, 64], [1.2, 2, 60], [1.25, 2.4, 60]], float))
    assert at.tolist() == [0, 0, 1, 2, 2] and N[2].tolist() == [1.2, 2.4, 60]


def test_cut_moves_notes_and_undoes():
    """소리도 음표도 제 악기를 따라가고, 모두 더하면 원래 소리이며, 되돌리면 처음과 같다."""
    st, y, notes = song("lines_a")
    d, before = st["dir"], load_audio(st["stems"]["synth"])[0]
    out = app.do_cut(st, app._label("synth", app._names(st)), app.CUT_WAYS[4])[0]
    assert list(out["stems"]) == ["synth-1", "synth-2", "bass"], out["stems"]
    x = [load_audio(out["stems"][f"synth-{i}"])[0] for i in (1, 2)]
    assert np.abs(sum(x) - before).max() < 1e-5
    err = [10 * np.log10((a ** 2).sum() / ((a - b) ** 2).sum()) for a, b in zip(y, x)]
    assert min(err) > 8, err
    score = S.load_score(out["stems"], d)
    got = S.notes_by_track(score)
    assert len(got["synth-1"]) == 38 and len(got["synth-2"]) == 10 and len(got["bass"]) == 1, {k: len(v) for k, v in got.items()}
    assert {n[2] for n in got["synth-2"]} == {60, 62, 64, 65} and score["maybe"][0]["t"] in ("synth-1", "synth-2")
    assert set(score["peaks"]) == {"synth-1", "synth-2", "bass"} and not list(Path(d).glob("tmp*"))
    S.undo(out["stems"], d)
    assert set(out["stems"]) == {"synth", "bass"} and len(S.notes_by_track(S.load_score(out["stems"], d))["synth"]) == 48
    assert np.abs(load_audio(out["stems"]["synth"])[0] - before).max() < 1e-7


def test_cut_without_score():
    """노트를 만들기 전에도 소리를 듣고 나눈다."""
    st, y, notes = song("lines_b", scored=False)
    real, lines.listen = lines.listen, lambda path: [n[:3] for n in notes]
    try:
        out = app.do_cut(st, app._label("synth", app._names(st)), app.CUT_WAYS[4])[0]
    finally:
        lines.listen = real
    assert list(out["stems"]) == ["synth-1", "synth-2", "bass"] and all(Path(p).is_file() for p in out["stems"].values())
    assert not (Path(st["dir"]) / "stems" / "synth.wav").exists()


def test_nothing_to_split():
    """선율이 하나뿐이거나 음이 적으면 아무것도 바꾸지 않고 이유를 말한다."""
    st, y, notes = song("lines_c")
    for k in (0, 1):
        s = S.load_score(st["stems"], st["dir"])
        s["notes"] = [n for n in s["notes"] if n["t"] == "bass"] + [{"t": "synth", "s": a, "e": b, "p": p, "v": .8} for a, b, p, j in notes if j == k]
        S._save(s, st["stems"], st["dir"])
        try:
            app.do_cut(st, app._label("synth", app._names(st)), app.CUT_WAYS[4])
            raise AssertionError("나뉘면 안 됨")
        except app.gr.Error as e:
            assert "선율" in str(e), e
        assert set(st["stems"]) == {"synth", "bass"} and Path(st["stems"]["synth"]).is_file()


if __name__ == "__main__":
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and (not sys.argv[1:] or name in sys.argv[1:]):
            try:
                f()
                print("통과", name, flush=True)
            except Exception:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                bad += 1
    print("모든 테스트 통과" if not bad else f"{bad}개 실패")
    sys.exit(bool(bad))
