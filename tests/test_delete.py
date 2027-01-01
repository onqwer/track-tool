"""저장된 작업을 앱 안에서 지운다. 고르고 확인한 작업만, 쓰는 중이 아닐 때만."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracktool import app, pack  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402

app.OUTPUT_ROOT = Path(tempfile.mkdtemp()) / "output"


def make(name):
    d = app.OUTPUT_ROOT / name
    for k in ("bass", "drums"):
        save_audio(np.zeros((2, 4410), "float32"), 44100, d / "stems" / f"{k}.wav", "float")
    return {"dir": str(d), "source": None, "stems": {k: str(d / "stems" / f"{k}.wav") for k in ("bass", "drums")}}


def delete(state, names):
    return app.do_delete_jobs(state, names)


def test_only_picked():
    a, b, c = (make(f"{k}_20270101_10000{i}") for i, k in enumerate("abc"))
    (app.OUTPUT_ROOT / "downloads").mkdir()
    (app.OUTPUT_ROOT / "downloads" / "a.wav").write_bytes(b"x")
    names = [Path(x["dir"]).name for x in (a, b)]
    assert len(app.do_list_jobs()["choices"]) == 3 and app.do_list_jobs()["value"] == []
    asked, text, box = app.do_ask_delete(names)
    assert set(asked) == set(names) and "2개" in text and "되돌릴 수 없어요" in text and box["visible"]
    assert Path(a["dir"]).is_dir()  # 묻기만 했을 때는 그대로다
    out = delete(c, asked)
    assert not Path(a["dir"]).exists() and not Path(b["dir"]).exists() and Path(c["dir"]).is_dir()
    assert (app.OUTPUT_ROOT / "downloads" / "a.wav").is_file() and not list((app.OUTPUT_ROOT / app.TRASH).iterdir())
    assert out[0] == app.gr.skip() and "2개를 지웠어요" in out[-1]  # 열어 둔 c는 그대로
    out = delete(c, [Path(c["dir"]).name])
    assert out[0] == {} and out[2]["value"] == app.EMPTY and not app.recent_jobs()  # 열어 둔 작업을 지우면 화면을 비운다
    assert "이미" in delete({}, [Path(c["dir"]).name])[-1]


def test_wrong_names():
    d = make("keep_20270101_110000")
    outside = app.OUTPUT_ROOT.parent / "outside"
    (outside / "stems").mkdir(parents=True)
    (outside / "stems" / "x.wav").write_bytes(b"x")
    for bad in ("../outside", str(outside), "", ".", "downloads", app.TRASH):
        delete({}, [bad])
    assert outside.is_dir() and Path(d["dir"]).is_dir() and (app.OUTPUT_ROOT / "downloads").is_dir()
    try:
        app.do_ask_delete([])
        raise AssertionError("고르지 않았는데 물었다")
    except app.gr.Error:
        pass


def test_busy():
    """나누는 중이거나 노트를 만드는 중이거나 파일을 못 옮기면 아무것도 지우지 않는다."""
    d = make("busy_20270101_120000")
    name, size = Path(d["dir"]).name, app._job_size("busy_20270101_120000")
    def still(out):
        assert "지우지 못했어요" in out[-1] and out[0] == app.gr.skip() and app._job_size(name) == size
    with app._busy(d["dir"]):
        still(delete(d, [name]))
    with app._note_lock(d):
        still(delete(d, [name]))
    keep = app.os.replace
    try:
        def locked(*a):
            raise PermissionError(13, "쓰는 중")
        app.os.replace = locked
        still(delete(d, [name]))
    finally:
        app.os.replace = keep
    if os.name == "nt":  # 재생하느라 파일이 열려 있을 때
        with open(d["stems"]["bass"], "rb"):
            still(delete(d, [name]))


def test_other_screen():
    """다른 화면이 지운 작업을 열어 둔 채로 저장하거나 듣기를 눌러도 폴더가 되살아나지 않는다."""
    import json
    d = make("gone_20270101_130000")
    name = Path(d["dir"]).name
    pack.wake(d["dir"])
    delete({}, [name])
    assert app.do_save(d, json.dumps({"dir": name, "set": {k: [1, 0, False, False, "", {}] for k in d["stems"]}})) == ""
    assert "error" in json.loads(app.do_hear(d, json.dumps({"dir": name, "t": "bass"})))
    app.do_show_score(d)
    try:
        app.do_score(d)
        raise AssertionError("없는 작업의 노트를 만들었다")
    except app.gr.Error:
        pass
    assert not Path(d["dir"]).exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("통과:", name)
