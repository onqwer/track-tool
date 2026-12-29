"""화면 뒤 동작(app.py) 회귀 테스트. 가짜 AI 응답만 쓰고 모델은 받지 않는다.   python tests/test_app.py"""
import json
import os
import shutil
import sys
import atexit
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
TMP = Path(tempfile.mkdtemp(prefix="tracktool_app_"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)  # 시험 결과가 디스크에 쌓이지 않게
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


def test_layers():
    """한 트랙에 겹친 두 신디를 나누고, 다시 열어도 유지되고, 구성을 다시 만들면 원래대로 돌아온다."""
    t = np.arange(SR * 8) / SR
    hold = 0.2 * np.sin(2 * np.pi * 330 * t) * np.minimum(t, 1)
    pluck = 0.3 * np.sin(2 * np.pi * 1760 * t) * np.exp(-(t % 0.5) * 12)
    a, b = np.stack([hold, 0.2 * hold]), np.stack([0.2 * pluck, pluck])
    d, bass = app.OUTPUT_ROOT / "layers_song", 0.3 * np.stack([np.sin(2 * np.pi * 55 * t)] * 2)
    raw = {"bass": bass, "synth": a + b}
    for k, v in raw.items():
        save_audio(v / 2, SR, d / "stems" / "raw" / f"{k}.flac", "flac")
        save_audio(v, SR, d / "stems" / f"{k}.wav", "float")
    save_audio(bass + a + b, SR, d / "stems" / "raw" / "_mix.wav", "float")
    out = app.do_reopen(d.name)
    st, width = out[0], len(out)
    assert out[-3]["value"] == out[-1]["value"] == "신스 (synth)", (out[-3], out[-1])
    out = app.do_layers(st, "신스 (synth)", 2)
    st = out[0]
    assert list(st["stems"]) == ["synth-1", "synth-2", "bass"] or list(st["stems"]) == ["bass", "synth-1", "synth-2"], st["stems"]
    x = [load_audio(st["stems"][f"synth-{i}"])[0] for i in (1, 2)]
    assert np.abs(sum(x) - (a + b)).max() < 1e-4
    err = lambda e, r: float(np.sum((e - r) ** 2) / np.sum(r ** 2))  # noqa: E731
    assert min(max(err(x[0], a), err(x[1], b)), max(err(x[0], b), err(x[1], a))) < 0.05
    out = app.do_reopen(d.name)
    assert set(out[0]["stems"]) == {"bass", "synth-1", "synth-2"} and len(out) == width
    assert all(s.keep for s in out[0]["stats"]), out[0]["stats"]
    assert "신스 1겹 (synth-1)" in str(out)
    back = app.do_replan(out[0], ["bass", "synth"])[0]
    assert set(back["stems"]) == {"bass", "synth", "other"} and not (d / "stems" / "synth-1.wav").exists()
    assert np.abs(load_audio(back["stems"]["synth"])[0] - (a + b)).max() < 1e-3
    for bad in (dict(state={}, which="", count=2), dict(state=back, which="없음", count=2), dict(state=back, which="신스 (synth)", count=9)):
        try:
            app.do_layers(**bad)
        except app.gr.Error:
            continue
        raise AssertionError(bad)


def test_bass_kept_and_voices():
    """신스 안에도 든 베이스는 따로 남고, 신스는 곡의 흐름(멜로디·화음)대로 나뉜다."""
    from tracktool.plan import apply_plan, load_stats
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)  # noqa: E731
    n = SR * 16

    def play(notes, amp, decay=0.5):
        y = np.zeros(n)
        for at, m, sec in notes:
            t = np.arange(int(sec * SR)) / SR
            tone = sum(np.sin(2 * np.pi * hz(m) * k * t) / k ** 1.5 for k in range(1, 7))
            y[int(at * SR):][:len(t)] += amp * tone * np.minimum(1, np.minimum(t, sec - t) / 0.01) * np.exp(-t * decay)
        return y
    roots = [45, 41, 36, 43] * 2
    chords = play([(i * 2, r + d, 1.9) for i, r in enumerate(roots) for d in (12, 19, 24)], 0.05)
    lead = play([(i * 0.5, 76 + (0, 3, 5, 7, 5, 3, 2, 0)[i % 8], 0.45) for i in range(32)], 0.15)
    bass = play([(i * 0.5, roots[i // 4] - 5, 0.4) for i in range(32)], 0.2)
    chords, lead, bass = chords * [[1], [.4]], lead * [[.5], [1]], bass * [[1], [1]]
    d = TMP / "voices_song"
    raw = {}
    for k, v in {"bass": bass, "synth": chords + lead + bass}.items():
        raw[k] = save_audio(v / 2, SR, d / "stems" / "raw" / f"{k}.flac", "flac")
    save_audio(chords + lead + bass, SR, d / "stems" / "raw" / "_mix.wav", "float")
    keep = [s.name for s in load_stats(raw) if s.keep]
    assert set(keep) == {"bass", "synth"}, keep
    got = apply_plan(raw, keep, d / "stems")
    err = lambda e, r: float(np.sum((e - r) ** 2) / np.sum(r ** 2))  # noqa: E731
    synth = load_audio(got["synth"])[0]
    assert err(load_audio(got["bass"])[0], bass) < 0.01 and err(synth, chords + lead) < 0.05
    # 모델이 절반 크기로 내놓은 신스는 원곡 크기로 돌아오고, '나머지'에 남지 않는다
    small = {"bass": raw["bass"], "synth": save_audio((chords + lead) / 4, SR, TMP / "small" / "raw" / "synth.flac", "flac")}
    small["bass"] = save_audio(bass / 2, SR, TMP / "small" / "raw" / "bass.flac", "flac")
    save_audio(chords + lead + bass, SR, TMP / "small" / "raw" / "_mix.wav", "float")
    fixed = {k: load_audio(v)[0] for k, v in apply_plan(small, ["bass", "synth"], TMP / "small").items()}
    assert err(fixed["synth"], chords + lead) < 0.01 and np.sum(fixed["other"] ** 2) < 0.01 * np.sum(lead ** 2)
    st = {"stems": {k: str(v) for k, v in got.items()}, "raw": {k: str(v) for k, v in raw.items()}, "dir": str(d), "source": None}
    out = app.do_layers(st, "신스 (synth)", 2, app.LAYER_WAYS[0])[0]["stems"]
    parts = {k: load_audio(v)[0] for k, v in out.items() if k.startswith("synth-")}
    assert "synth-melody" in parts and "bass" in out and "synth" not in out, out
    assert np.abs(sum(parts.values()) - synth).max() < 1e-4
    assert err(parts["synth-melody"], lead) < 0.2, err(parts["synth-melody"], lead)
    # 노트는 다시 열어도 남고(트랙 순서가 달라져도), 트랙이 바뀌면 버린다
    from tracktool.score import build_score, load_score
    build_score(out, d)
    assert load_score(dict(reversed(out.items())), d)
    names = ["low", "melody", "arp", "chords"]
    for r in names:
        save_audio(lead, SR, app.OUTPUT_ROOT / "order_song" / "stems" / f"synth-{r}.wav", "float")
    assert list(app.do_reopen("order_song")[0]["stems"]) == [f"synth-{r}" for r in names]
    save_audio(lead, SR, out["synth-melody"], "float")
    assert load_score(out, d) is None


def test_give_back():
    """모델이 중간에 놓쳐 '나머지'로 간 소리는 제 트랙으로 돌아오고, 따로 두지 않은 악기는 나머지에 남는다."""
    from tracktool.restore import give_back
    n = SR * 70  # 1분마다 나눠 처리하는 경계도 지난다
    t, rng = np.arange(n) / SR, np.random.default_rng(0)
    voice = 0.2 * sum(np.sin(2 * np.pi * 220 * k * t + 3 * np.sin(2 * np.pi * 5 * t)) / k for k in (1, 2, 3, 4))
    hits = 0.4 * rng.standard_normal(n) * np.exp(-(t % 0.5) * 40)
    organ = 0.2 * sum(np.sin(2 * np.pi * 1500 * k * t) for k in (1, 1.5))
    voice, hits, organ = (np.stack([x, x]).astype("f4") for x in (voice, hits, organ))
    cut = np.zeros(n, "f4")
    for a in (10, 30, 59):
        cut[a * SR:(a + 2) * SR] = 1
    lost = voice * cut
    tracks = {"vocals": voice - lost, "drums": hits.copy(), "bass": hits * 0}
    before = {k: v.copy() for k, v in tracks.items()}
    rest = give_back(tracks, lost + organ, SR, {"organ": organ})
    err = lambda e, r: float(np.sum((e - r) ** 2) / np.sum(r ** 2))  # noqa: E731
    assert err((tracks["vocals"] - before["vocals"]) * cut, lost) < 0.2, err((tracks["vocals"] - before["vocals"]) * cut, lost)
    assert err(rest, organ) < 0.1, err(rest, organ)
    assert np.array_equal(tracks["bass"], before["bass"])
    assert np.abs(sum(tracks.values()) + rest - (voice + hits + organ)).max() < 1e-4


def test_pick_sound():
    """예시로 고른 소리를 곡 전체에서(다른 높이에서도) 뽑고, 합치면 원래 트랙이 된다."""
    from tracktool.pick import parse_spans
    assert parse_spans("0:05-0:12, 30~34.5\n1:00-2:00", 90) == [(5, 12), (30, 34.5), (60, 90)] and parse_spans("", 9) == []
    n = SR * 24
    t = np.arange(n) / SR
    step = lambda hz: hz * 2 ** (np.array([0, 5, 7, 3])[(t // 2 % 4).astype(int)] / 12)  # noqa: E731
    phase = lambda f: 2 * np.pi * np.cumsum(f) / SR  # noqa: E731
    dark, bright = phase(step(220)), phase(step(311))
    a = 0.2 * sum(np.sin(dark * k) / k ** 2 for k in (1, 2, 3)) * (t > 8)
    b = 0.2 * sum(np.sin(bright * k) / k ** 0.3 for k in range(1, 12, 2)) * ((t < 8) | (t > 16)) * np.exp(-(t % 0.5) * 6)
    a, b = np.stack([a, 0.5 * a]).astype("f4"), np.stack([0.5 * b, b]).astype("f4")
    d = app.OUTPUT_ROOT / "pick_song"
    p = save_audio(a + b, SR, d / "stems" / "synth.wav", "float")
    st = {"stems": {"synth": str(p)}, "dir": str(d), "source": None}
    out = app.do_pick(st, "신스 (synth)", "0:01-0:07", "0:09-0:15")[0]
    assert list(out["stems"]) == ["synth-pick", "synth-rest"] and not p.exists()
    got, rest = (load_audio(out["stems"][k])[0] for k in ("synth-pick", "synth-rest"))
    err = lambda e, r: float(np.sum((e - r) ** 2) / np.sum(r ** 2))  # noqa: E731
    both = slice(int(16.5 * SR), None)  # 둘이 겹친 곳
    assert err(got[:, both], b[:, both]) < 0.2 and err(rest[:, both], a[:, both]) < 0.2, (err(got[:, both], b[:, both]), err(rest[:, both], a[:, both]))
    assert np.abs(got + rest - a - b).max() < 1e-4
    assert "신스 뽑은 소리 (synth-pick)" in str(app.do_reopen(d.name))
    back = app.do_unpick(out)[0]["stems"]
    assert list(back) == ["synth"] and np.abs(load_audio(back["synth"])[0] - a - b).max() < 1e-4
    for want in ("", "0:01-0:01.5", "엉뚱"):
        try:
            app.do_pick(app.do_reopen(d.name)[0], "신스 (synth)", want, "")
        except app.gr.Error:
            continue
        raise AssertionError(want)


def test_remaster():
    """목표 음량과 최고점을 지키고, 참고 곡 음색에 가까워지고, 저음은 가운데로 모인다."""
    from tracktool.remaster import lufs, remaster, tone, true_peak
    rng, t = np.random.default_rng(0), np.arange(SR * 12) / SR
    x = np.zeros((2, SR * 12))
    x[0] = np.sin(2 * np.pi * 997 * t)
    assert abs(lufs(x, SR) + 3.01) < 0.05  # ITU-R BS.1770 기준 신호
    noise = (rng.standard_normal((2, SR * 12)) * 0.05).astype("f4")
    bass = np.stack([0.1 * np.sin(2 * np.pi * 60 * t), 0.02 * np.sin(2 * np.pi * 60 * t + 1)]).astype("f4")
    tracks = {"vocals": noise * (t % 4 < 2).astype("f4"), "bass": bass, "synth": noise[::-1].copy()}
    for goal in (-14.0, -10.0):
        y, info = remaster(tracks, SR, goal)
        assert abs(lufs(y, SR) - goal) < 0.3 and true_peak(y) <= -0.9, info
    mid = y[:, SR:-SR]
    low = np.abs(np.fft.rfft(mid))[:, int(60 * mid.shape[1] / SR)]
    assert abs(low[0] - low[1]) < 0.05 * low.max(), low
    ref = np.cumsum(rng.standard_normal((2, SR * 12)), 1).astype("f4")  # 고음이 훨씬 적은 소리
    z = remaster(tracks, SR, -14.0, (ref, SR))[0]
    far = lambda v: float(np.abs(tone(v, SR)[1] - tone(ref, SR)[1]).mean())  # noqa: E731
    assert far(z) < far(y) - 1, (far(z), far(y))
    d = app.OUTPUT_ROOT / "remaster_song"
    st = {"stems": {k: str(save_audio(v, SR, d / "stems" / f"{k}.wav", "float")) for k, v in tracks.items()}, "dir": str(d), "source": None}
    page, note, files = app.do_remaster(st, None, "크게 (-10)", 1.5, *([0, 0, False, False] * app.MAX_TRACKS))
    assert page.count("<audio") == 3 and "-10." in note and all(Path(f).is_file() for f in files), note


def test_mix_tracks():
    """노트 보기에서 고른 트랙들만 섞어 주고, 다른 작업의 요청이나 없는 트랙은 거절한다."""
    d = app.OUTPUT_ROOT / "mix_song"
    t = np.arange(SR * 3) / SR
    x = {k: np.stack([0.2 * np.sin(2 * np.pi * f * t)] * 2).astype("f4") for k, f in (("vocals", 440), ("bass", 110), ("drums", 2000))}
    st = {"stems": {k: str(save_audio(v, SR, d / "stems" / f"{k}.wav", "float")) for k, v in x.items()}, "dir": str(d)}
    ask = lambda **k: json.loads(app.do_mix_tracks(st, json.dumps({"dir": "mix_song", "keys": ["vocals", "bass"], "n": 1} | k)))  # noqa: E731
    r = ask()
    f = next((d / "stems" / "listen" / "mix").glob("*.mp3"))
    assert f.name in r["url"] and r["keys"] == ["vocals", "bass"]
    y = np.abs(np.fft.rfft(load_audio(f)[0][0][:SR * 2]))
    assert y[220] > 1000 and y[880] > 1000 and y[4000] < 50, (y[220], y[880], y[4000])
    made = f.stat().st_mtime_ns
    assert ask()["url"] == r["url"] and f.stat().st_mtime_ns == made  # 두 번째는 다시 만들지 않는다
    assert "error" in ask(dir="other") and "error" in ask(keys=["../x"]) and app.do_mix_tracks(st, "") == ""


def test_drop_ghosts():
    """울리는 중인 음의 재탕, 배음, 짧고 약한 잡음은 버리고 진짜 다시 친 음과 화음은 남긴다."""
    from tracktool.score import drop_ghosts
    note = lambda t, s, e, p, v: {"t": t, "s": s, "e": e, "p": p, "v": v}  # noqa: E731
    real = [note("bass", 0, 1, 40, .8), note("piano", 0, 1, 60, .7), note("piano", 0, 1, 64, .6), note("piano", .5, 1, 60, .7)]
    fake = [note("synth", 0, 1, 72, .35), note("piano", .3, 1.4, 64, .4), note("drone", .2, .3, 81, .3)]
    out = drop_ghosts(real + fake, lambda n: 6 if n["s"] == .5 else -1)
    assert [(n["t"], n["s"], n["p"]) for n in out] == [("bass", 0, 40), ("piano", 0, 60), ("piano", 0, 64), ("piano", .5, 60)], out
    assert next(n for n in out if n["p"] == 64)["e"] == 1.4  # 이어진 만큼 길어진다


def test_wrong_notes_moved():
    """주인이 분명히 다른 음표만 옮기고, 원래 자리를 기억했다가 소리는 그대로 두고 되돌린다."""
    import hashlib
    from types import SimpleNamespace
    from tracktool.owner import fix, gather
    from tracktool.score import _save, load_score, put_back
    every = gather({"bass": [(0.0, .5, 40, .8), (.4, .9, 40, .7), (1.0, 1.5, 72, .5)], "synth": [(1.02, 1.6, 72, .6), (2.0, 2.5, 64, .4)],
                    "mix": [(3.0, 3.5, 90, .3)]})
    assert [(n["p"], round(n["s"], 2)) for n in every] == [(40, 0), (40, .4), (72, 1.02), (64, 2), (90, 3)], every
    note = lambda t, s, p: {"t": t, "s": s, "e": s + .5, "p": p, "v": .7}  # noqa: E731
    have = [note("bass", 0, 40), note("bass", .4, 40), note("bass", 1.0, 72), note("vocals", 1.0, 72), note("bass", 9, 50)]
    song = SimpleNamespace(notes=every, tracks=["bass", "synth"])
    sure, maybe = fix(have, song, np.array([[.05, .4], [.2, .9], [.05, .9], [.1, .8], [.01, .02]]))
    # 확신이 모자라거나(0) 지금 트랙의 음일 수도 있으면(1) 두고, 보컬과 짝이 없는 음은 건드리지 않는다
    assert [(n["t"], n.get("f")) for n in sure] == [("bass", None), ("bass", None), ("synth", "bass"), ("vocals", None), ("bass", None)], sure
    assert [(n["t"], n["p"]) for n in maybe] == [("synth", 64)] and "f" not in have[2]
    d = TMP / "moved"
    st = {"dir": str(d), "stems": {k: str(save_audio(np.ones((2, 100)) * .1, SR, d / "stems" / f"{k}.wav", "float")) for k in ("bass", "synth", "vocals")}}
    _save({"notes": sure, "maybe": maybe, "peaks": {}, "seconds": 1, "beats": [], "bar": 0, "chords": [], "easy": [], "tracks": ["bass", "synth", "vocals"]}, st["stems"], d)
    (d / "score_mix.mp3").write_bytes(b"x")
    app._after_load(st)  # 듣기 파일을 만든다
    sums = lambda: [hashlib.sha1(Path(p).read_bytes()).hexdigest() for p in st["stems"].values()]  # noqa: E731
    was = sums()
    app.do_put_back(st, "[0, 2]")
    n = load_score(st["stems"], d)["notes"][2]
    assert n["t"] == "bass" and "f" not in n and sums() == was
    try:
        put_back(st["stems"], d, [0])
        raise AssertionError("옮긴 적 없는 음표인데 되돌렸다")
    except ValueError:
        pass


def test_presets():
    from tracktool.plan import StemStat
    names = ["vocals", "drums", "bass", "kick", "snare", "synth"]
    raw = TMP / "preset" / "raw"
    raw.mkdir(parents=True)
    stats = [StemStat(n, .1, .5, -20, n in ("vocals", "drums", "bass", "synth"), "") for n in names]
    from tracktool.plan import save_stats
    save_stats(stats, raw)
    st = {"raw": {n: str(raw / f"{n}.flac") for n in names}, "stats": stats}
    got = [set(app.do_preset(st, p)["value"]) for p in app.PRESETS]
    assert got == [{"vocals", "drums", "bass", "synth"}, {"vocals"}, {"vocals", "drums", "bass"},
                   {"vocals", "bass", "synth", "kick", "snare"}], got


def test_chords_and_owner():
    """화음 진행을 박자에 맞춰 찾고, 여러 트랙에 겹쳐 잡힌 음은 가장 크게 들리는 트랙에만 남긴다."""
    from tracktool.chords import bar_offset, find_chords
    from tracktool.score import _named, pick_owner
    sr, beat = 22050, 0.5
    prog = [(9, "m", (57, 60, 64)), (5, "", (53, 57, 60)), (0, "", (48, 52, 55)), (7, "7", (55, 59, 62, 65))]
    x = np.zeros(int(sr * beat * 34))
    for i, (_, _, ps) in enumerate(prog * 2):
        t = np.arange(int(sr * beat * 4)) / sr
        y = sum(np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * k * t) / k for p in ps for k in (1, 2, 3)) * np.exp(-t)
        a = int(sr * beat * (4 * i + 1))
        x[a:a + len(y)] += 0.1 * y
    beats = np.arange(34) * beat
    got = find_chords(x, x, beats)
    assert [(c["root"], c["shape"]) for c in got] == [(r, s) for r, s, _ in prog * 2], got
    assert all(abs(c["start"] - (0.5 + 2 * i)) < 0.01 for i, c in enumerate(got)) and bar_offset(got, beats) == 1
    assert [c["n"] for c in _named(got, True)][:4] == ["Am", "F", "C", "G"] and _named(got, False)[3]["n"] == "G7"
    assert find_chords(x * 0, None, beats) == [] and find_chords(x, None, []) == []
    found = {"synth": [(1.0, 2.0, 60, .5), (3.0, 3.5, 64, .5)], "other": [(1.03, 1.9, 60, .9), (1.0, 2.0, 67, .4)]}
    n = pick_owner(found, lambda k, *a: {"synth": 2, "other": 1}[k])
    assert sorted((a["t"], a["p"]) for a in n) == [("other", 67), ("synth", 60), ("synth", 64)], n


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
