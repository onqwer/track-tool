"""곡을 열면 노트까지 다 만든 뒤에 편집 화면이 열린다."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"
os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다

from tracktool import app, jobs  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402
from tracktool.notes import NotesUnavailable  # noqa: E402
from tracktool.score import load_score  # noqa: E402
from fake_model import FakeModel  # noqa: E402

TMP = Path(tempfile.mkdtemp())
app.OUTPUT_ROOT = TMP / "output"
app.unload_model = lambda: None
_separate, _build = app.separate, app.build_score
app.separate = lambda file, out, **k: _separate(file, out, **{**k, "careful": False, "best": False}, model=FakeModel())
built: list = []
app.build_score = lambda stems, d, *a: (built.append(Path(d).name), _build(stems, d, *a))[1]


def song(path, seconds=8, sr=44100):
    t = np.arange(seconds * sr) / sr
    f = 220 * 2 ** (np.floor(t * 2) % 5 * 2 / 12)
    y = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-(t % 0.5) * 4)
    return str(save_audio(np.stack([y, y]), sr, path, "wav"))


def made(state):
    return bool(load_score(state["stems"], state["dir"]))


def test_separate_then_reopen():
    said, n = [], jobs.finished()
    st = app.do_separate(song(TMP / "a.wav"), progress=lambda f, desc=None, **k: said.append(desc))[0]
    assert made(st) and len(built) == 1
    steps = [s.split(" · ")[0] for s in said]
    assert steps == sorted(steps) and set(steps) == {"1/2 트랙 나누기", "2/2 노트 만들기"}, said
    assert jobs.finished() == n + 1  # 진행 막대는 하나
    again = app.do_reopen(Path(st["dir"]).name)[0]
    assert made(again) and len(built) == 1  # 저장된 노트가 있으면 새로 만들지 않는다
    (Path(st["dir"]) / "stems" / "score.json").unlink(missing_ok=True)
    (Path(st["dir"]) / "score.json").unlink(missing_ok=True)
    assert not made(st)
    assert made(app.do_reopen(Path(st["dir"]).name)[0]) and len(built) == 2  # 노트가 없던 예전 작업도 만든 뒤에 연다


def test_load_and_chat():
    st = app.do_load([song(TMP / "s1.wav"), song(TMP / "s2.wav", 6)])[0]
    assert made(st)
    k = len(built)
    out = app.do_chat_apply({"action": "separate", "reply": "", "separate": {"keep": ["vocals"]}}, [], None, song(TMP / "b.wav"))
    assert made(out[4 + app.N_EDIT]) and len(built) == k + 1  # 구성을 바꾼 뒤 한 번만


def test_opens_without_notes():
    """음표 기능이 없거나 실패해도 나눈 트랙은 열린다. 안내는 한 번."""
    warned, keep = [], (app.gr.Warning, app.build_score)
    app.gr.Warning = lambda m, *a, **k: warned.append(m)
    try:
        for e in (NotesUnavailable("음표 분석 기능이 설치되지 않았어요."), RuntimeError("boom")):
            def fail(*a, e=e):
                raise e
            app.build_score = fail
            warned.clear()
            st = app.do_separate(song(TMP / "c.wav"))[0]
            assert st["stems"] and not made(st) and len([m for m in warned if "파형만" in m]) == 1, warned
    finally:
        app.gr.Warning, app.build_score = keep


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("통과:", name)
