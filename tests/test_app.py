"""화면 뒤 동작(app.py) 회귀 테스트. 가짜 AI 응답만 쓰고 모델은 받지 않는다.   python tests/test_app.py"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
TMP = Path(tempfile.mkdtemp(prefix="tracktool_app_"))
os.environ["TRACKTOOL_OUTPUT"] = str(TMP / "output")

from tracktool import app, notes  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.edit import EditOptions, Session, TrackSettings, export_all  # noqa: E402
from tracktool.samples import bpm_from_name  # noqa: E402

SR = 44100


def clicks(path, bpm, sec=12.0, amp=0.5):
    """bpm 간격으로 짧은 킥이 나는 음원."""
    t = np.arange(int(SR * sec)) / SR
    y = np.zeros_like(t)
    for k in np.arange(0, sec, 60 / bpm):
        i = int(k * SR)
        tt = t[: min(int(0.1 * SR), len(t) - i)]
        y[i:i + len(tt)] += amp * np.sin(2 * np.pi * 80 * tt) * np.exp(-tt * 25)
    return str(save_audio(np.stack([y, y]), SR, path, "wav"))


def fake_ai(action):
    app.chat_interpret = lambda msg, ctx, history: (seen.append(ctx), action)[1]


seen: list = []
ANALYZE = {"action": "analyze", "reply": "", "analyze": {"track": "원본", "items": ["bpm"]}}
SEPARATE = {"action": "separate", "reply": "", "separate": {"method": "hpss", "keep": []}}
REST = [0, 0, 0, 0, 0, 1, True, "wav"] + [0, 0, False, False] * app.MAX_TRACKS


def ask(state, src):
    return app.do_chat_send("?", [], state, src, None, *REST)[0][-1]["content"]


def test_new_upload():
    """A곡을 분리한 뒤 B곡을 올리면 AI 대화는 B곡을 다뤄야 한다."""
    a, b = clicks(TMP / "a.wav", 100), clicks(TMP / "b.wav", 140)
    state = app.do_separate(a, app.METHODS["hpss"][0], "auto", 1)[0]
    app._song_info(state)
    bpm_a = state["bpm"]
    fake_ai(ANALYZE)
    copy = shutil.copy2(a, TMP / "copy_of_a.wav")  # 화면을 거치면 경로만 다른 같은 파일이 온다
    assert "**원본**" in ask(state, str(copy)) and "song" in seen[-1]
    ans = ask(state, b)
    assert "**새로 올린 음원**" in ans and f"{app.analyze(b).bpm:.1f}" in ans, ans
    assert "song" not in seen[-1] and state["bpm"] == bpm_a, "앞 곡 정보가 섞이면 안 됨"
    out = app.do_chat_apply(SEPARATE, [], state, b)
    new_state = out[4 + app.N_EDIT]
    assert new_state["source"] == b, new_state["source"]
    out = app.do_chat_apply(SEPARATE, [], state, None)  # 새로 올린 게 없으면 원래 곡
    assert out[4 + app.N_EDIT]["source"] == a


def test_loaded_stems():
    """트랙만 불러왔으면 첫 트랙이 아니라 모두 섞은 소리로 답한다."""
    old = clicks(TMP / "old.wav", 90)
    s1 = str(save_audio(np.zeros((2, SR * 12)), SR, TMP / "s1.wav", "wav"))  # 첫 트랙은 무음
    s2 = clicks(TMP / "s2.wav", 120)
    state = app.do_load([s1, s2], old)[0]
    fake_ai(ANALYZE)
    ans = ask(state, old)
    assert "불러온 트랙 전체" in ans and "판별하기 어려워요" not in ans, ans
    assert state["bpm"] == app.analyze(s2).bpm
    assert "**새로 올린 음원**" in ask(state, clicks(TMP / "later.wav", 140))


def test_notes_bpm():
    """음표를 바로 뽑아도 MIDI에 곡의 BPM이 들어간다."""
    state = {"stems": {"bass": clicks(TMP / "n.wav", 140)}, "source": None, "dir": str(TMP / "n")}
    got = {}
    real, app.transcribe = app.transcribe, lambda *a, **k: (got.update(k), {"notes": [], "summary": "", "png": "", "midi": "", "csv": ""})[1]
    try:
        app.do_notes(state, app._label("bass"))
    finally:
        app.transcribe = real
    assert got["bpm"] and got["bpm"] == state["bpm"], got


def test_notes_not_installed():
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] == "basic_pitch"}
    sys.modules["basic_pitch"] = None  # import 하면 ImportError
    try:
        notes.transcribe("x.wav", TMP / "none")
        raise AssertionError("안내가 나와야 함")
    except notes.NotesUnavailable as e:
        assert "install_extra.bat" in str(e)
    finally:
        del sys.modules["basic_pitch"]
        sys.modules.update(saved)


def test_stem_export_no_clipping():
    t = np.arange(SR) / SR
    src = {k: np.stack([amp * np.sin(2 * np.pi * f * t)] * 2) for k, amp, f in (("bass", 0.5, 55), ("vocals", 0.2, 440))}
    stems = {k: save_audio(v, SR, TMP / "clip" / f"{k}.wav", "float") for k, v in src.items()}
    files = export_all(Session(stems, {"bass": TrackSettings(gain_db=12)}), TMP / "clip_out", EditOptions())
    bass, voc = load_audio(files["bass"])[0], load_audio(files["vocals"])[0]
    assert abs(np.abs(bass).max() - 10 ** (-1 / 20)) < 1e-3
    k = np.abs(voc).max() / np.abs(src["vocals"]).max()  # 두 트랙이 같은 비율로 줄었고 파형이 그대로인지
    assert np.allclose(bass, src["bass"] * 10 ** (12 / 20) * k, atol=1e-3)
    same = export_all(Session(stems), TMP / "clip_out2", EditOptions())  # 안 넘으면 손대지 않음
    assert np.allclose(load_audio(same["bass"])[0], src["bass"], atol=1e-5)


def test_bpm_from_name():
    for name, want in {"loop_120bpm": 120, "loop_01_120bpm": 120, "808_bass_140bpm": 140, "Am_128": 128, "BPM 95 pad": 95,
                       "70s_funk_110_bpm": 110, "808_bass_140": 140, "take_02": None, "pad": None}.items():
        assert bpm_from_name(name) == want, (name, bpm_from_name(name))


def test_reopen_recent():
    """연결이 끊겨도 output에 남은 분리 결과를 다시 열 수 있고, 폴더 밖 경로는 열리지 않는다."""
    d = app.OUTPUT_ROOT / "phone_song"
    for n, bpm in (("zz", 90), ("bass", 100), ("vocals", 120)):
        (d / "stems").mkdir(parents=True, exist_ok=True)
        clicks(d / "stems" / f"{n}.wav", bpm, sec=1)
    (app.OUTPUT_ROOT / "empty" / "stems").mkdir(parents=True, exist_ok=True)
    jobs = app.recent_jobs()
    assert jobs[0] == "phone_song" and "empty" not in jobs, jobs
    st = app.do_reopen("phone_song")[0]
    assert set(st["stems"]) == {"vocals", "bass", "zz"} and list(st["stems"])[-1] == "zz", st["stems"]
    assert app.do_preview(st, 0, 0, 0, 0, 0, 1, True, *([0, 0, False, False] * 6))
    for bad in (None, "empty", "../phone_song", str(d)):
        try:
            app.do_reopen(bad)
        except app.gr.Error:
            continue
        raise AssertionError(bad)


def test_webapp():
    """홈 화면에 설치할 수 있는 설정(manifest·아이콘)과 외부 공유 버튼이 없는지."""
    from fastapi.testclient import TestClient
    seen = {}
    real = app.gr.Blocks.launch
    app.gr.Blocks.launch = lambda self, **k: seen.update(k, demo=self)
    try:
        app.launch(inbrowser=False)
    finally:
        app.gr.Blocks.launch = real
    demo = seen.pop("demo")
    assert seen["pwa"] and seen["server_name"] == "127.0.0.1"
    demo.favicon_path = seen["favicon_path"]
    c = TestClient(app.gr.routes.App.create_app(demo))
    m = c.get("/manifest.json").json()
    assert m["name"] == "TrackTool" and m["display"] == "standalone", m
    for i in m["icons"]:
        r = c.get(i["src"])
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG", i
    shared = [b for b in demo.blocks.values() if type(b).__name__ in ("Audio", "Image", "Chatbot")
              and (b.buttons is None or "share" in b.buttons)]
    assert not shared, shared


if __name__ == "__main__":
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        fn()
        print("통과:", fn.__name__)
    print("\n모든 테스트 통과.")
