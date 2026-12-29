"""화면 뒤 동작(app.py) 회귀 테스트. 가짜 AI 응답만 쓰고 모델은 받지 않는다.   python tests/test_app.py"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
TMP = Path(tempfile.mkdtemp(prefix="tracktool_app_"))
os.environ["TRACKTOOL_OUTPUT"] = str(TMP / "output")

from tracktool import app, notes  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.edit import EditOptions, Session, TrackSettings, export_all  # noqa: E402
from tracktool.samples import bpm_from_name  # noqa: E402
from fake_model import FakeModel  # noqa: E402

SR = 44100
_separate = app.separate
app.separate = lambda file, out, **k: _separate(file, out, **k, model=FakeModel())
app.unload_model = lambda: None  # 테스트가 실제 Ollama를 건드리지 않게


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
SEPARATE = {"action": "separate", "reply": "", "separate": {"keep": []}}
REST = [0, 0, 0, 0, 0, 1, True, "wav"] + [0, 0, False, False] * app.MAX_TRACKS


def ask(state, src):
    return app.do_chat_send("?", [], state, src, None, *REST)[0][-1]["content"]


def test_new_upload():
    """A곡을 분리한 뒤 B곡을 올리면 AI 대화는 B곡을 다뤄야 한다."""
    a, b = clicks(TMP / "a.wav", 100), clicks(TMP / "b.wav", 140)
    state = app.do_separate(a)[0]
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
    assert app.do_preview(st, 0, 0, 0, 0, 0, 1, True, *([0, 0, False, False] * app.MAX_TRACKS))
    for bad in (None, "empty", "../phone_song", str(d)):
        try:
            app.do_reopen(bad)
        except app.gr.Error:
            continue
        raise AssertionError(bad)


def song3(name):
    """베이스·보컬 자리·드럼 자리에 소리가 있는 곡 (가짜 모델이 3트랙으로 나눔)."""
    t = np.arange(SR * 6) / SR
    y = 0.2 * np.sin(2 * np.pi * 55 * t) + 0.2 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 1500 * t) * np.exp(-(t % 0.5) * 20)
    return str(save_audio(np.stack([y, y]), SR, TMP / name, "wav"))


def test_chat_separate():
    """AI 대화의 분리 지시: 따로 둘 트랙만 남고, 없는 악기는 알려 주고, 다시 지시하면 재분리 없이 바뀐다."""
    src, calls = song3("chat.wav"), []
    real = app.separate
    app.separate = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    say = lambda keep, state: app.do_chat_apply({"action": "separate", "separate": {"keep": keep}}, [], state, src)  # noqa: E731
    n = 4 + app.N_EDIT
    try:
        out = say([], {})
        width = len(out)
        st = out[n]
        assert set(st["stems"]) == {"vocals", "drums", "bass", "other"}, st["stems"]
        out = say(["vocals", "trumpet"], st)
        st = out[n]
        assert set(st["stems"]) == {"vocals", "other"} and "찾지 못한 소리: 트럼펫" in out[0][-1]["content"], out[0]
        out = say(["electric-guitar", "kick"], st)  # raw에 있는 kick만
        assert set(out[n]["stems"]) == {"kick", "other"} and len(calls) == 1, calls
        before = dict(out[n]["stems"])
        out = say(["trumpet"], out[n])
        assert out[n]["stems"] == before and "그대로" in out[0][-1]["content"] and len(out) == width
    finally:
        app.separate = real


def test_track_limits():
    many = [clicks(TMP / f"m{i}.wav", 100, sec=0.3) for i in range(app.MAX_TRACKS + 2)]
    warned = []
    real, app.gr.Warning = app.gr.Warning, warned.append
    try:
        assert len(app.do_load(many)[0]["stems"]) == app.MAX_TRACKS and str(app.MAX_TRACKS + 2) in warned[0]
        assert len(app.do_load(many[:3])[0]["stems"]) == 3 and len(warned) == 1
    finally:
        app.gr.Warning = real
    try:
        app.do_replan({"raw": {"x": "x"}}, ["x"] * app.MAX_TRACKS)
        raise AssertionError("막혀야 함")
    except app.gr.Error as e:
        assert "15개까지" in str(e)


def test_track_player():
    """편집 탭은 누른 트랙만, 가벼운 파일로, 이어받기로 재생한다. 앞이 조용한 트랙은 소리 나는 곳부터 시작한다."""
    import re
    from fastapi.testclient import TestClient
    d = app.OUTPUT_ROOT / "재생 #1 100%"  # 주소에서 뜻이 있는 글자가 든 폴더 이름
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(SR * 12) / SR)
    late = np.where(np.arange(SR * 12) < SR * 6, 0, tone)
    for n, a in (("vocals", late), ("bass", tone), ("drums", tone * 0)):
        save_audio(np.stack([a, a]), SR, d / "stems" / f"{n}.wav", "float")
    out = app.do_reopen(d.name)
    boxes = {n: out[4 + i * 6 + 1]["value"] for i, n in enumerate(out[0]["stems"])}
    assert out[4 + 3 * 6 + 1]["value"] == "" and out[4 + 3 * 6]["visible"] is False
    assert "#t=6" in boxes["vocals"] and "0:06부터" in boxes["vocals"], boxes["vocals"]
    assert "#t=" not in boxes["bass"] and "거의 소리가 없는" in boxes["drums"]
    assert all('preload="none"' in b for b in boxes.values())
    demo = app.build()
    demo.allowed_paths = [str(app.OUTPUT_ROOT)]
    c = TestClient(app.gr.routes.App.create_app(demo))
    url = re.search(r'<audio[^>]* src="([^"#]+)', boxes["vocals"])[1]
    r = c.get(url, headers={"Range": "bytes=1000-1999"})
    assert r.status_code == 206 and len(r.content) == 1000 and r.headers["content-type"] == "audio/mpeg", (r.status_code, r.headers)
    wav = c.get(re.search(r'<a href="([^"]+)', boxes["vocals"])[1])
    assert wav.content == (d / "stems" / "vocals.wav").read_bytes()  # 받기는 원본 그대로
    mp3 = TMP / "listen.mp3"
    mp3.write_bytes(c.get(url).content)
    a, sr = load_audio(mp3)
    assert mp3.stat().st_size * 8 < (d / "stems" / "vocals.wav").stat().st_size
    assert sr == SR and abs(a.shape[1] / SR - 12) < 0.1 and abs(np.abs(a[:, SR * 8:SR * 10]).max() - 0.3) < 0.02
    save_audio(np.stack([tone, tone]), SR, d / "stems" / "vocals.wav", "float")  # 트랙이 바뀌면 듣기용도 새로
    assert "#t=" not in app.do_reopen(d.name)[5]["value"]
    m = next((d / "stems" / "listen").rglob("vocals.mp3"))
    assert np.abs(load_audio(m)[0][:, SR:SR * 3]).max() > 0.25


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


def test_job_status():
    """진행률·완료·실패가 PC 쪽에 기록돼 어느 화면에서든 보이는지. 겹쳐 부른 작업은 하나로 센다."""
    from tracktool import jobs
    seen = []

    def fake(file, out, progress=None, **k):
        progress(0.37, "트랙 <분리> 중")
        seen.append(jobs.status_html())
        return {"other": Path(clicks(TMP / "job.wav", 100, sec=1))}, {}, []
    real, app.separate = app.separate, fake
    try:
        n = jobs.finished()
        app.do_separate("job.wav", "cpu")
        assert "트랙 분리 37%" in seen[0] and "&lt;분리&gt;" in seen[0], seen[0]
        html, now, recent = app.do_tick(n)
        assert "✅ 트랙 분리 완료" in html and now == n + 1 and "choices" in recent, html
        assert "choices" not in app.do_tick(now)[2]
        act = {"action": "separate", "separate": {"keep": []}}
        app.do_chat_apply(act, [], {}, "job.wav")
        assert seen[1].count("tt-job") == 1 and "AI 지시 실행 37%" in seen[1], seen[1]
    finally:
        app.separate = real
    try:
        app.do_separate(None, "cpu")
    except app.gr.Error:
        assert "⚠️ 트랙 분리 실패" in jobs.status_html() and "올리거나" in jobs.status_html()


if __name__ == "__main__":
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        fn()
        print("통과:", fn.__name__)
    print("\n모든 테스트 통과.")
