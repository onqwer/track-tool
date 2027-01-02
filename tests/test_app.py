"""화면 뒤 동작(app.py) 회귀 테스트. 가짜 AI 응답만 쓰고 모델은 받지 않는다.   python tests/test_app.py"""
import json
import re
import os
import shutil
import sys
import atexit
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
TMP = Path(tempfile.mkdtemp(prefix="tracktool_app_"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)  # 시험 결과가 디스크에 쌓이지 않게
os.environ["TRACKTOOL_OUTPUT"] = str(TMP / "output")
os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"  # 화음 모델은 test_chord_ai가 본다

from tracktool import app, notes  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.edit import EditOptions, Session, TrackSettings, export_all  # noqa: E402
from tracktool.samples import bpm_from_name  # noqa: E402
from fake_model import FakeModel  # noqa: E402

SR = 44100
_separate = app.separate
app.separate = lambda file, out, **k: (ways.append((k.get("careful"), k.get("best"))), _separate(file, out, **{**k, "careful": False, "best": False}, model=FakeModel()))[1]  # 듣는 횟수는 test_auto_fetch가 본다
ways: list = []  # 화면이 고른 나누는 방법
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
    app.do_separate(b, way=app.WAYS[2])
    app.do_separate(b, way=app.WAYS[1])
    assert ways[-3:] == [(None, False), (None, True), (False, False)], ways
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


def test_export_together():
    """내보내기 하나에 볼륨·구간·템포·피치·음량 다듬기가 모두 들어가고, MIDI도 같은 구간·박자·높이로 나온다."""
    import pretty_midi
    from tracktool.remaster import lufs
    from tracktool.score import _save
    d = TMP / "together"
    st = {"stems": {"bass": clicks(d / "stems" / "bass.wav", 120), "drums": clicks(d / "stems" / "drums.wav", 120)}, "source": None, "dir": str(d)}
    st["bpm"], st["key"] = 120, "A"
    note = lambda t, a, b, p: {"t": t, "s": a, "e": b, "p": p, "v": .8}  # noqa: E731
    _save({"notes": [note("bass", 1, 1.5, 40), note("bass", 4, 5, 45), note("bass", 11, 12, 50)], "maybe": [], "peaks": {}, "seconds": 12,
           "beats": [], "bar": 0, "chords": [], "easy": [], "tracks": ["bass", "drums"]}, st["stems"], d)
    off = [0, 0, False, False] * (app.MAX_TRACKS - 2)
    page, note_md, files, _ = app.do_export(st, 3, 9, 0, 0, 2, 0.5, "스트리밍 (-14)", "wav", None, 0, True, True, True, *([-6, 0, False, False, 0, 0, True, False] + off))
    paths = {Path(p).name: Path(p) for p in files["value"]}
    y, sr = load_audio(paths["mix.wav"])
    assert abs(y.shape[1] / sr - 12) < 0.1 and np.abs(y).max() <= 10 ** (-0.9 / 20), y.shape  # 6초를 절반 속도로
    assert "mix_bass.wav" in paths and "mix_drums.wav" not in paths and "켜져 있는 트랙만" in note_md  # 끈 트랙은 빠지고 알려 준다
    assert page.count("<audio") == 2 and "LUFS" in note_md and "TrackTool.dawproject" in paths
    m = pretty_midi.PrettyMIDI(str(paths["음표.mid"]))
    got = [(round(n.start, 1), round(n.end, 1), n.pitch) for n in m.instruments[0].notes]
    assert got == [(2.0, 4.0, 47)] and abs(m.get_tempo_changes()[1][0] - 60) < 0.1, (got, m.get_tempo_changes())
    try:
        app.do_export(st, 0, 0, 0, 0, 0, 1, app.LEVELS[0], "wav", None, 0, True, True, True, *([0, 0, True, False] * app.MAX_TRACKS))
        raise AssertionError("모두 껐는데 내보냈다")
    except app.gr.Error as e:
        assert "꺼져" in str(e.message)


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
    assert app.do_export(st, 0, 0, 0, 0, 0, 1, app.LEVELS[0], "wav", None, 0, False, False, False, *([0, 0, False, False] * app.MAX_TRACKS))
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
    """플레이어는 누른 것만, 가벼운 파일로, 이어받기로 재생한다. 앞이 조용한 트랙은 소리 나는 곳부터 시작한다."""
    from fastapi.testclient import TestClient
    d = app.OUTPUT_ROOT / "재생 #1 100%"  # 주소에서 뜻이 있는 글자가 든 폴더 이름
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(SR * 12) / SR)
    late = np.where(np.arange(SR * 12) < SR * 6, 0, tone)
    for n, a in (("vocals", late), ("bass", tone), ("drums", tone * 0)):
        save_audio(np.stack([a, a]), SR, d / "stems" / f"{n}.wav", "float")
    from tracktool.player import player_html
    out = app.do_reopen(d.name)
    assert out[3 + 2 * 5]["visible"] is True and out[3 + 3 * 5]["visible"] is False
    play = lambda n: player_html(n, d / "stems" / f"{n}.wav", d / "listen")  # noqa: E731
    boxes = {n: play(n) for n in out[0]["stems"]}
    assert 'data-from="6"' in boxes["vocals"] and "0:06부터" in boxes["vocals"], boxes["vocals"]
    assert 'data-from="0"' in boxes["bass"] and "거의 소리가 없는" in boxes["drums"]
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
    assert 'data-from="0"' in play("vocals")
    m = next((d / "listen").glob("vocals.*.mp3"))
    assert np.abs(load_audio(m)[0][:, SR:SR * 3]).max() > 0.25


def test_layers():
    """한 트랙에 겹친 두 신디를 나누고, 다시 열어도 유지되고, 구성을 다시 만들면 원래대로 돌아온다."""
    t = np.arange(SR * 8) / SR
    hold = 0.2 * np.sin(2 * np.pi * 330 * t) * np.minimum(t, 1)
    pluck = 0.3 * np.sin(2 * np.pi * 1760 * t) * np.exp(-(t % 0.5) * 12)
    a, b = np.stack([hold, 0.2 * hold]), np.stack([0.2 * pluck, pluck])
    d, bass = app.OUTPUT_ROOT / "layers_song", np.stack([0.3 * np.sin(2 * np.pi * 55 * t) + 0.1 * np.sin(2 * np.pi * 200 * t)] * 2)  # 기타 소리가 조금 샌 베이스
    raw = {"bass": bass, "synth": a + b}
    for k, v in raw.items():
        save_audio(v / 2, SR, d / "stems" / "raw" / f"{k}.flac", "flac")
        save_audio(v, SR, d / "stems" / f"{k}.wav", "float")
    save_audio(bass + a + b, SR, d / "stems" / "raw" / "_mix.wav", "float")
    out = app.do_reopen(d.name)
    st, width = out[0], len(out)
    assert out[-3]["value"] == "신스 (synth)", out[-3]
    out = app.do_cut(st, "신스 (synth)", app.CUT_WAYS[0], 2)
    assert out[-3]["value"] == "신스 1겹 (synth-1)"  # 바로 합칠 수 있게 방금 나눈 것을 가리킨다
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
    # 고른 트랙만 다시 분리하고, 합치면 그대로 돌아온다
    real, app.reseparate = app.reseparate, lambda *k: real(*k, model=FakeModel())
    st2, before = out[0], load_audio(out[0]["stems"]["bass"])[0]
    try:
        cut = app.do_cut(st2, "베이스 (bass)", app.CUT_WAYS[3])
        made = [k for k in cut[0]["stems"] if k.startswith("bass-ai-")]
        assert "bass-ai-guitar" in made and "bass-ai-rest" in made and "bass" not in cut[0]["stems"] and "synth-1" in cut[0]["stems"], made
        assert "베이스 속 기타 (bass-ai-guitar)" in str(cut) and "베이스 남은 소리 (bass-ai-rest)" in str(cut)
        assert np.abs(sum(load_audio(cut[0]["stems"][k])[0] for k in made) - before).max() < 1e-5
        again = app.do_reopen(d.name)[0]
        assert set(made) <= set(again["stems"]) and all(s.keep for s in again["stats"])
        out = app.do_join(again, "베이스 속 기타 (bass-ai-guitar)")
        assert set(out[0]["stems"]) == {"bass", "synth-1", "synth-2"} and np.abs(load_audio(out[0]["stems"]["bass"])[0] - before).max() < 1e-5
    finally:
        app.reseparate = real
    back = app.do_replan(out[0], ["bass", "synth"])[0]
    assert set(back["stems"]) == {"bass", "synth", "other"} and not (d / "stems" / "synth-1.wav").exists()
    assert np.abs(load_audio(back["stems"]["synth"])[0] - (a + b)).max() < 1e-3
    for bad in (dict(state={}, which="", count=2), dict(state=back, which="없음", count=2), dict(state=back, which="신스 (synth)", count=99)):
        try:
            app.do_cut(way=app.CUT_WAYS[0], **bad)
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
    out = app.do_cut(st, "신스 (synth)", app.CUT_WAYS[1])[0]["stems"]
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
    out = app.do_cut(st, "신스 (synth)", app.CUT_WAYS[2], 2, "0:01-0:07", "0:09-0:15")[0]
    assert list(out["stems"]) == ["synth-pick", "synth-rest"] and not p.exists()
    got, rest = (load_audio(out["stems"][k])[0] for k in ("synth-pick", "synth-rest"))
    err = lambda e, r: float(np.sum((e - r) ** 2) / np.sum(r ** 2))  # noqa: E731
    both = slice(int(16.5 * SR), None)  # 둘이 겹친 곳
    assert err(got[:, both], b[:, both]) < 0.2 and err(rest[:, both], a[:, both]) < 0.2, (err(got[:, both], b[:, both]), err(rest[:, both], a[:, both]))
    assert np.abs(got + rest - a - b).max() < 1e-4
    assert "신스 뽑은 소리 (synth-pick)" in str(app.do_reopen(d.name))
    again = app.do_cut(out, "신스 남은 소리 (synth-rest)", app.CUT_WAYS[0], 2)[0]  # 조각을 또 나눠도 한 번에 합쳐진다
    assert list(again["stems"]) == ["synth-pick", "synth-rest-1", "synth-rest-2"], again["stems"]
    back = app.do_join(again, "신스 뽑은 소리 (synth-pick)")[0]["stems"]
    assert list(back) == ["synth"] and np.abs(load_audio(back["synth"])[0] - a - b).max() < 1e-4
    for want in ("", "0:01-0:01.5", "엉뚱"):
        try:
            app.do_cut(app.do_reopen(d.name)[0], "신스 (synth)", app.CUT_WAYS[2], 2, want, "")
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
    page, note, files, _ = app.do_export(st, 0, 0, 0, 0, 0, 1, "크게 (-10)", "mp3", None, 1.5, True, True, False, *([0, 0, False, False] * app.MAX_TRACKS))
    assert page.count("<audio") == 2 and "-10." in note and all(Path(f).is_file() for f in files["value"]), note


def test_mix_tracks():
    """재생 소리는 볼륨·좌우·끄기·이것만 설정 그대로이고, 다른 작업의 요청이나 엉뚱한 값은 거절한다."""
    d = app.OUTPUT_ROOT / "mix_song"
    t = np.arange(SR * 3) / SR
    x = {k: np.stack([0.2 * np.sin(2 * np.pi * f * t)] * 2).astype("f4") for k, f in (("vocals", 440), ("bass", 110), ("drums", 2000))}
    st = {"stems": {k: str(save_audio(v, SR, d / "stems" / f"{k}.wav", "float")) for k, v in x.items()}, "dir": str(d)}
    base = {"vocals": [0, 0, False, False], "bass": [0, 0, False, False], "drums": [0, 0, False, False]}

    def ask(change=None, **k):
        return json.loads(app.do_mix_tracks(st, json.dumps({"dir": "mix_song", "set": base | (change or {}), "key": "k", "n": 1} | k)))

    def heard(r):
        f = d / "stems" / "listen" / "mix" / re.search(r"(\w+\.mp3)", r["url"])[1]
        y = np.abs(np.fft.rfft(load_audio(f)[0][:, :SR * 2]))
        return {k: y[:, 2 * hz] for k, hz in (("vocals", 440), ("bass", 110), ("drums", 2000))}, f
    y, f = heard(ask({"vocals": [-12, 0, False, False], "bass": [0, 1, False, False], "drums": [0, 0, True, False]}))
    assert abs(y["vocals"][0] / y["bass"][1] - 10 ** (-12 / 20)) < 0.03 and y["bass"][0] < 50 and y["drums"].max() < 50, y
    made = f.stat().st_mtime_ns
    ask({"vocals": [-12, 0, False, False], "bass": [0, 1, False, False], "drums": [0, 0, True, False]})
    assert f.stat().st_mtime_ns == made  # 같은 설정이면 다시 만들지 않는다
    y, _ = heard(ask({"bass": [0, 0, False, True]}))
    assert y["bass"].min() > 1000 and y["vocals"].max() < 50
    for bad in (ask(dir="other"), ask({"../x": [0, 0, False, False]}), ask({k: [0, 0, True, False] for k in base}), ask({"bass": ["?", 0, 0, 0]}), ask({"bass": []})):
        assert "error" in bad, bad
    assert app.do_mix_tracks(st, "") == ""


def test_sheet():
    """오선 악보 자료: 고른 트랙만, 이름을 붙여 만들고, 같은 노트면 다시 만들지 않으며, 만들 수 없으면 까닭을 알려 준다."""
    from tracktool.score import _save
    d = TMP / "sheet"
    st = {"stems": {k: clicks(d / "stems" / f"{k}.wav", 120) for k in ("bass", "keys", "drums")}, "dir": str(d)}
    note = lambda t, a, b, p: {"t": t, "s": a, "e": b, "p": p, "v": .8}  # noqa: E731
    data = {"notes": [note("bass", 1, 1.5, 40), note("keys", 2, 3, 60), note("keys", 2, 3, 64)], "maybe": [], "peaks": {}, "seconds": 12,
            "beats": [i / 2 for i in range(24)], "bar": 0, "chords": [], "easy": [], "tracks": ["bass", "keys", "drums"]}
    _save(data, st["stems"], d)
    get = lambda tracks, folder="sheet": json.loads(app.do_sheet(st, json.dumps({"dir": folder, "key": "k", "tracks": tracks})))  # noqa: E731
    files = lambda: {f.name: f.stat().st_mtime_ns for f in (d / "stems" / "listen" / "sheet").glob("*.json")}  # noqa: E731
    r = get(["keys", "bass"])
    assert r["key"] == "k" and "url" in r, r
    one = files()
    sheet = json.loads((d / "stems" / "listen" / "sheet" / next(iter(one))).read_text(encoding="utf-8"))
    assert [p["track"] for p in sheet["parts"]] == ["bass", "keys"] and [n["p"] for n in sheet["parts"][1]["notes"]] == [60, 64], sheet["parts"]
    assert [n["start"] for n in sheet["parts"][1]["notes"]] == [96, 96] and all(p["name"] for p in sheet["parts"])  # 2초 = 넷째 박 뒤 = 둘째 마디 첫 박
    get(["bass", "keys"])
    assert files() == one
    get(["keys"])
    assert len(files()) == 2
    for bad in (get(["drums"]), get(["../x"]), get(["bass"], "other")):
        assert "error" in bad and "url" not in bad, bad
    _save(data | {"beats": []}, st["stems"], d)
    assert "박자" in get(["bass"])["error"] and app.do_sheet(st, "") == ""


def test_view_without_notes():
    """음표가 없어도 파형으로 듣고 섞을 수 있고, 그사이 지워진 트랙이면 화면을 건드리지 않는다."""
    from tracktool.score import load_view
    st = {"stems": {"bass": clicks(TMP / "view" / "stems" / "bass.wav", 100)}, "dir": str(TMP / "view")}
    v = load_view(st["stems"], st["dir"])
    assert v["notes"] == [] and len(v["peaks"]["bass"]) > 200 and abs(v["seconds"] - 12) < 0.1
    assert "tt-score" in app.do_show_score(st)["value"] and "곡이 없어요" in app.do_show_score({})["value"]
    assert "value" not in app.do_show_score({"stems": {"bass": str(TMP / "gone.wav")}, "dir": st["dir"]})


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
    twice, _ = fix([*have, note("synth", 1.03, 72)], song, np.array([[.05, .4], [.2, .9], [.05, .9], [.1, .8], [.01, .02]]))
    assert [(n["t"], n["s"]) for n in twice if n["p"] == 72] == [("vocals", 1.0), ("synth", 1.03)], twice  # 옮겨 갈 트랙에 이미 있으면 하나만
    d = TMP / "moved"
    st = {"dir": str(d), "stems": {k: str(save_audio(np.ones((2, 100)) * .1, SR, d / "stems" / f"{k}.wav", "float")) for k in ("bass", "synth", "vocals")}}
    _save({"notes": sure, "maybe": maybe, "peaks": {}, "seconds": 1, "beats": [], "bar": 0, "chords": [], "easy": [], "tracks": ["bass", "synth", "vocals"]}, st["stems"], d)
    (d / "score_mix.mp3").write_bytes(b"x")
    sums = lambda: [hashlib.sha1(Path(p).read_bytes()).hexdigest() for p in st["stems"].values()]  # noqa: E731
    was = sums()
    app.do_put_back(st, [0, 2])
    n = load_score(st["stems"], d)["notes"][2]
    assert n["t"] == "bass" and "f" not in n and sums() == was
    try:
        put_back(st["stems"], d, [0])
        raise AssertionError("옮긴 적 없는 음표인데 되돌렸다")
    except ValueError:
        pass


def test_note_undo():
    """옮기기·지우기·되돌리기: 소리 파일이 비트까지 그대로 돌아오고, 옛 화면의 명령과 쓰다 실패한 편집은 아무것도 바꾸지 않는다."""
    from tracktool import score as S
    from tracktool.player import score_rev
    d = TMP / "undo_song"
    t = np.arange(SR * 2) / SR
    tone = lambda f: np.stack([0.2 * np.sin(2 * np.pi * f * t)] * 2).astype("f4")  # noqa: E731
    st = {"dir": str(d), "stems": {k: str(save_audio(tone(f), SR, d / "stems" / f"{k}.wav", "float")) for k, f in (("bass", 440), ("synth", 880), ("drums", 3000))}}
    note = {"t": "bass", "s": 0.2, "e": 1.5, "p": 69, "v": .8}
    S._save({"notes": [note, dict(note, t="synth", p=81)], "maybe": [], "peaks": {}, "seconds": 2, "beats": [], "bar": 0, "chords": [], "easy": [],
             "tracks": list(st["stems"])}, st["stems"], d)
    files = lambda: [Path(p).read_bytes() for p in st["stems"].values()] + [S.ready_mix(st["stems"], d).read_bytes()]  # noqa: E731
    notes = lambda: S.load_score(st["stems"], d)["notes"]  # noqa: E731
    cmd = lambda **k: app.do_note_cmd(st, json.dumps({"dir": d.name, "rev": score_rev(d), "ids": []} | k))  # noqa: E731
    first, was = files(), notes()
    assert "tt-score" in cmd(op="move", ids=[0], to="synth")["value"]
    moved = files()
    assert notes()[0]["t"] == "synth" and moved[0] != first[0] and moved[3] == first[3]  # 옮겨도 전체 소리는 그대로
    cmd(op="erase", ids=[0])
    assert len(notes()) == 1 and files()[3] != first[3] and S.can_undo(st["stems"], d)  # 지우면 전체 소리도 새로 만든다
    old = files()
    app.do_note_cmd(st, json.dumps({"op": "erase", "ids": [0], "dir": d.name, "rev": "1"}))
    assert files() == old
    cmd(op="undo")
    assert files() == moved
    cmd(op="undo")
    assert files() == first and notes() == was and not S.can_undo(st["stems"], d)
    # 듣는 중(전송 중)이라 잠긴 듣기용 파일이 있어도 편집된다. 원본을 누가 받는 중이면 아무것도 바꾸지 않고 알린다
    listening = [open(p, "rb") for p in [S.mix_mp3(st["stems"], d)]]
    cmd(op="move", ids=[0], to="synth")
    cmd(op="undo")
    assert files() == first
    with open(st["stems"]["synth"], "rb"):
        for go in (lambda: cmd(op="move", ids=[0], to="synth"),):
            try:
                go()
                raise AssertionError("잠긴 파일인데 바꿨다")
            except app.gr.Error as e:
                assert "쓰고 있어요" in str(e.message), e.message
    assert files() == first and notes() == was
    cmd(op="move", ids=[0], to="synth")
    edited = files()
    with open(st["stems"]["synth"], "rb"):  # 되돌리기는 두 번째 파일에서 막혀도 첫 번째까지 제자리로
        try:
            cmd(op="undo")
            raise AssertionError("잠긴 파일인데 되돌렸다")
        except app.gr.Error:
            pass
    assert files() == edited and S.can_undo(st["stems"], d)
    cmd(op="undo")
    assert files() == first
    for f in listening:
        f.close()
    for bad in ("", "null", "[]", '{"op": "x"}', json.dumps({"op": "move", "ids": [0], "to": "drums", "dir": d.name, "rev": score_rev(d)})):
        try:
            app.do_note_cmd(st, bad)
            raise AssertionError(bad)
        except app.gr.Error:
            pass
    real = S.os.replace
    def full(a, b):
        if str(a).endswith(".part") and str(b).endswith("synth.wav"):
            raise OSError("디스크 부족")
        return real(a, b)
    S.os.replace = full
    try:
        S.move_notes(st["stems"], d, [0], "synth")
        raise AssertionError("실패해야 한다")
    except OSError:
        pass
    finally:
        S.os.replace = real
    assert files() == first and notes() == was and not list((d / "stems").glob("*.part"))


def test_replan_locked():
    """트랙을 다시 만들거나 합칠 때 누가 받는 중이면 예전 트랙이 그대로 남고, 새 조각도 남지 않는다."""
    from tracktool.plan import MIX_FILE, apply_plan
    d = TMP / "locked"
    t = np.arange(SR) / SR
    tone = lambda f: np.stack([0.2 * np.sin(2 * np.pi * f * t)] * 2).astype("f4")  # noqa: E731
    raw = {k: str(save_audio(tone(f), SR, d / "stems" / "raw" / f"{k}.flac", "flac")) for k, f in (("bass", 100), ("synth", 900))}
    save_audio(tone(100) + tone(900), SR, d / "stems" / "raw" / MIX_FILE, "flac")
    out = apply_plan(raw, ["bass", "synth"], d / "stems")
    look = lambda: {p.name: p.read_bytes() for p in (d / "stems").iterdir() if p.is_file() and p.name != app.pack.MARK}  # noqa: E731
    was = look()
    assert set(was) == {"bass.wav", "synth.wav", "other.wav"}
    with open(out["synth"], "rb"):
        try:
            apply_plan(raw, ["bass"], d / "stems")
            raise AssertionError("잠긴 파일인데 바꿨다")
        except PermissionError:
            pass
        st = {"dir": str(d), "raw": raw, "stems": {k: str(p) for k, p in out.items()}}
        real, app.split_layers = app.split_layers, lambda *a: {"synth-1": save_audio(tone(5), SR, d / "stems" / "synth-1.wav", "float")}
        try:
            app.do_cut(st, "신스 (synth)", app.CUT_WAYS[0], 2)
            raise AssertionError("잠긴 파일인데 나눴다")
        except app.gr.Error as e:
            assert "쓰고 있어요" in str(e.message) and "synth" in st["stems"]
        finally:
            app.split_layers = real
    assert look() == was
    assert set(apply_plan(raw, ["bass"], d / "stems")) == {"bass", "other"} == {n[:-4] for n in look()}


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
    from tracktool import __version__
    assert any(f"v{__version__}" in str(b.value) for b in demo.blocks.values() if isinstance(b, app.gr.Markdown))
    assert f"**버전 {__version__}**" in (Path(app.__file__).parents[1] / "README.md").read_text(encoding="utf-8")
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


def test_replay():
    """트랙을 악기로 바꿔 듣기: 원래 파일은 그대로, 내보내기·DAW 프로젝트에도 같은 소리, 음표를 고치면 따라 바뀌고, 다시 열어도 남는다."""
    import zipfile
    from tracktool import score as S
    from tracktool.player import score_rev
    d = app.OUTPUT_ROOT / "replay_song"
    x = np.arange(SR * 4) / SR
    tone = lambda f: np.stack([0.2 * np.sin(2 * np.pi * f * x) * (x < 3.5)] * 2).astype("f4")  # noqa: E731
    for k, f in (("bass", 110), ("synth", 440), ("drums", 3000)):
        save_audio(tone(f), SR, d / "stems" / f"{k}.wav", "float")
    st = app.do_reopen(d.name)[0]
    note = lambda k, a, b, p: {"t": k, "s": a, "e": b, "p": p, "v": .8}  # noqa: E731
    S._save({"notes": [note("bass", .5, 1, 45), note("bass", 1.5, 2, 45), note("synth", .5, 1.5, 69)], "maybe": [], "peaks": {}, "seconds": 4, "beats": [],
             "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"])}, st["stems"], d)
    raw = {k: Path(v).read_bytes() for k, v in st["stems"].items()}

    def ask(raw=False, **v):
        r = json.loads(app.do_mix_tracks(st, json.dumps({"dir": d.name, "key": "k", "raw": raw, "set": {k: [0, 0, False, False, v.get(k, "")] for k in st["stems"]}})))
        assert "error" not in r, r
        return r["url"]
    plain = ask()
    one = ask(bass="organ")
    live = app._sources(st)
    assert one != plain and live["bass"] != st["stems"]["bass"] and live["synth"] == st["stems"]["synth"]
    assert ask(True, bass="organ").split("?")[0] == plain.split("?")[0]  # 원본 재생: 듣는 소리만 원래대로
    assert app._voices(st) == {"bass": "organ"} and app._sources(st) == live  # 고른 악기와 내보내기는 그대로
    y, old = load_audio(live["bass"])[0], load_audio(st["stems"]["bass"])[0]
    cut = lambda a, s, e: a[:, int(s * SR):int(e * SR)]  # noqa: E731
    assert np.abs(cut(old, 2.6, 3.4)).max() > .1 and np.abs(cut(y, 2.6, 4)).max() < 1e-4 and not np.allclose(cut(y, .6, .9), cut(old, .6, .9), atol=.02)  # 음표만 연주하고 원래 소리는 남지 않는다
    # 박자에 맞춰 연주: 조금 늦게 친 음은 제자리로 가고, 저장된 음표와 원래 트랙은 그대로다
    sc = S.load_score(st["stems"], d)
    late = [dict(n, s=n["s"] + .03) if n["t"] == "bass" else n for n in sc["notes"]]
    S._save(sc | {"notes": late, "beats": [i * .5 for i in range(8)]}, st["stems"], d)
    at = {}
    for grid in (0, 1):
        app.session.put_grid(d, grid)
        a = np.abs(load_audio(app._sources(st)["bass"])[0].mean(0))
        at[grid] = np.argmax(a > .02) / SR
    assert abs(at[0] - .53) < .01 and abs(at[1] - .5) < at[0] - .5 - .012 and S.load_score(st["stems"], d)["notes"][0]["s"] == late[0]["s"], at
    S._save(sc, st["stems"], d)
    # 내보내기와 DAW 프로젝트에도 같은 소리
    on = [0, 0, False, False] * app.MAX_TRACKS
    _, md, files, _ = app.do_export(st, 0, 0, 0, 0, 0, 1, app.LEVELS[1], "wav", None, 0, True, True, True, *on)
    paths = {Path(q).name: q for q in files["value"]}
    assert np.abs(load_audio(paths["mix_bass.wav"])[0] - y).max() < 1e-5 and "베이스(오르간)" in md, md
    with zipfile.ZipFile(paths["TrackTool.dawproject"]) as z:
        z.extract(next(n for n in z.namelist() if n.endswith(".wav") and "bass" in n), TMP / "daw")
    daw = load_audio(next((TMP / "daw").rglob("*.wav")))[0]
    assert np.abs(daw / np.abs(daw).max() - y / np.abs(y).max()).max() < 1e-3
    # 음표를 지우면 연주에서도 빠진다
    app.do_note_cmd(st, json.dumps({"op": "erase", "ids": [1], "dir": d.name, "rev": score_rev(d)}))
    assert np.abs(cut(load_audio(app._sources(st)["bass"])[0], 1.6, 1.9)).max() < 0.05
    app.do_note_cmd(st, json.dumps({"op": "undo", "dir": d.name, "rev": score_rev(d)}))
    # 다시 열어도 남고, 원래 소리로 돌리면 처음과 같다. 원래 트랙 파일은 한 번도 바뀌지 않는다
    assert app._voices(app.do_reopen(d.name)[0]) == {"bass": "organ"}
    both = ask(bass="pluck" if "pluck" in app.sounds.play.KINDS else "pad", synth="saw", drums="saw")  # 음표가 없는 드럼은 원래 소리로 둔다
    live = app._sources(st)
    assert both not in (one, plain) and live["bass"] != st["stems"]["bass"] and live["synth"] != st["stems"]["synth"] and live["drums"] == st["stems"]["drums"]
    assert ask().split("?")[0] == plain.split("?")[0] and app._sources(st) == st["stems"]
    assert {k: Path(v).read_bytes() for k, v in st["stems"].items()} == raw
    # 모르는 악기 이름이나 망가진 저장 파일은 무시한다
    ask(bass="../x")
    (d / app.session.FILE).write_text("{", encoding="utf-8")
    assert app._voices(st) == {} and app._sources(st) == st["stems"]


def test_note_edit():
    """음 고치기: 고친 음 둘레만 바뀌고 나머지는 비트까지 원본. 되돌리기·다시 하기, 음 넣기, 트랙 합치기, 새어 든 소리 치우기."""
    from tracktool import score as S
    from tracktool.player import score_rev
    d = app.OUTPUT_ROOT / "edit_song"
    x = np.arange(SR * 12) / SR

    def play(notes, level=.2):
        y = np.zeros(len(x))
        for s, e, p in notes:
            on, f = (x >= s) & (x < e), 440 * 2 ** ((p - 69) / 12)
            u = x[on] - s
            y[on] += level * sum(np.sin(2 * np.pi * f * k * u) / k for k in (1, 2, 3)) * np.minimum(1, np.minimum(u, u[::-1]) / .01)
        return np.stack([y, y]).astype("f4")
    gt = [(1, 1.6, 57), (4, 4.6, 60), (8, 8.6, 64)]
    leak = play([(9.5, 10.5, 76)], .3)  # 건반이 치는 동안 쉬는 베이스에 조금 새어 있다
    parts = {"bass": play([(.5, 3, 40), (5, 7, 43)]) + leak * .01, "guitar": play(gt), "keys": play([(9.5, 10.5, 76)], .297), "drums": play([(.2, .3, 90)])}
    for k, a in parts.items():
        save_audio(a, SR, d / "stems" / f"{k}.wav", "float")
    st = app.do_reopen(d.name)[0]
    note = lambda k, s, e, p: {"t": k, "s": s, "e": e, "p": p, "v": .8}  # noqa: E731
    S._save({"notes": [note("guitar", *n) for n in gt] + [note("keys", 9.5, 10.5, 76)], "maybe": [], "peaks": {}, "seconds": 12,
             "beats": [i * .5 for i in range(24)], "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"])}, st["stems"], d)
    raw = lambda: {k: Path(v).read_bytes() for k, v in st["stems"].items()}  # noqa: E731
    heard = lambda k: load_audio(st["stems"][k])[0]  # noqa: E731
    send = lambda op, **v: app.do_note_cmd(st, json.dumps({"op": op, "dir": d.name, "rev": score_rev(d), **v}))  # noqa: E731
    first, g0 = raw(), heard("guitar")

    def peak(a, s, e):
        w = a.mean(0)[int(s * SR):int(e * SR)]
        return np.argmax(np.abs(np.fft.rfft(w * np.hanning(len(w)), 1 << 18))) * SR / (1 << 18)
    send("edit", ids=[1], up=2, later=1.0)
    g1, now = heard("guitar"), S.load_score(st["stems"], d)["notes"][1]
    assert (now["p"], now["s"], now["e"]) == (62, 5.0, 5.6)
    assert np.array_equal(g1[:, :int(3.5 * SR)], g0[:, :int(3.5 * SR)]) and np.array_equal(g1[:, int(6.2 * SR):], g0[:, int(6.2 * SR):])
    assert abs(1200 * np.log2(peak(g1, 5.05, 5.55) / (440 * 2 ** (-7 / 12)))) < 5 and np.abs(g1[:, int(4.1 * SR):int(4.5 * SR)]).max() < .01
    assert {k: v for k, v in raw().items() if k != "guitar"} == {k: v for k, v in first.items() if k != "guitar"}
    import pretty_midi
    _, _, files, _ = app.do_export(st, 0, 0, 0, 0, 0, 1, app.LEVELS[1], "wav", None, 0, False, True, False, *[0, 0, False, False] * app.MAX_TRACKS)
    mid = pretty_midi.PrettyMIDI(next(q for q in files["value"] if q.endswith(".mid")))
    got = [(round(n.start, 2), round(n.end, 2), n.pitch) for i in mid.instruments if i.name == "guitar" for n in i.notes]
    assert (5.0, 5.6, 62) in got and len(got) == 3, got  # 음표·소리·MIDI가 같다
    second = raw()
    send("undo")
    assert raw() == first and S.can_redo(st["stems"], d)
    send("redo")
    assert raw() == second and not S.can_redo(st["stems"], d)
    send("undo")
    # 세기, 박자 맞추기, 새 음
    send("edit", ids=[0], louder=-6)
    assert abs(20 * np.log10(np.abs(heard("guitar")[:, int(1.2 * SR):int(1.4 * SR)]).max() / np.abs(g0[:, int(1.2 * SR):int(1.4 * SR)]).max()) + 6) < .2
    send("undo")
    send("edit", ids=[0], later=.07)
    send("edit", ids=[0], snap=4)
    assert S.load_score(st["stems"], d)["notes"][0]["s"] in (1.0, 1.125)
    send("undo"), send("undo")
    send("add", to="guitar", at=6.5, p=67, len=.5)
    assert abs(1200 * np.log2(peak(heard("guitar"), 6.55, 6.95) / (440 * 2 ** (-2 / 12)))) < 5
    send("undo")
    assert raw() == first
    for bad in ({"ids": []}, {"ids": [999]}):
        try:
            send("edit", up=1, **bad)
            raise AssertionError("고른 음이 없는데 고침")
        except app.gr.Error:
            pass
    # 음표를 못 찾은 소리가 함께 나거나 같은 음이 이어지면, 고른 음의 시간과 배음만 떼고 나머지는 남긴다(0.6.0의 결함)
    u = np.arange(SR * 6) / SR
    held, other = .2 * np.sin(2 * np.pi * 220 * u), .15 * np.sin(2 * np.pi * 311 * u)
    got, lo = S._one(np.stack([held + other] * 2).astype("f4"), SR, {"s": 2.0, "e": 2.5, "p": 57}, [])
    got = np.pad(got.mean(0), (lo, 0))
    assert np.abs(got[int(2.8 * SR):]).max() < .01 and abs(np.abs(got[int(2.1 * SR):int(2.4 * SR)]).max() - .2) < .03
    # 새어 든 소리는 건반으로 돌아가고 합은 그대로다
    whole = sum(heard(k) for k in first)
    was = np.abs(heard("bass")[:, int(9.8 * SR):int(10.2 * SR)]).max()
    send("clean")
    assert np.abs(heard("bass")[:, int(9.8 * SR):int(10.2 * SR)]).max() < was / 30
    assert np.abs(sum(heard(k) for k in first) - whole).max() < 1e-5
    send("undo")
    assert raw() == first
    # 32dB 작게 연주해도 다른 트랙에 묻히지 않는 음이면 그대로 두고, 남의 음이 샌 것만 옮긴다(0.7.0의 결함)
    from tracktool.clean import clean_tracks
    v = np.arange(SR * 12) / SR
    tone = lambda f, a, b, g: np.stack([g * np.sin(2 * np.pi * f * v) * ((v > a) & (v < b))] * 2).astype("f4")
    loud, small = tone(880, 0, 12, .3), .3 * 10 ** (-32 / 20)
    bass = tone(110, 0, 4, .3) + tone(110, 5, 7, small) + tone(880, 9, 11, small)
    kept = clean_tracks({"bass": bass, "keys": loud, "other": loud * 0}, SR, device="cpu")["bass"]
    part = lambda x, a, b: np.abs(x[:, int(a * SR):int(b * SR)]).max()
    assert abs(part(kept, 5.5, 6.5) / small - 1) < .01 and part(kept, 9.5, 10.5) < small / 30
    # 합치기: 트랙이 하나 줄고 소리·음표가 모이며, 되돌리면 처음과 같다
    order, both = list(st["stems"]), heard("guitar") + heard("keys")
    on = [-3, .5, False, False] * app.MAX_TRACKS
    out = app.do_merge(st, json.dumps({"op": "merge", "names": ["guitar", "keys"], "dir": d.name, "rev": score_rev(d)}), *on)
    left = [k for k in st["stems"] if k in ("guitar", "keys")]
    assert len(left) == 1 and len(list((d / "stems").glob("*.wav"))) == 3 and np.abs(heard(left[0]) - both).max() < 1e-6
    assert {n["t"] for n in S.load_score(st["stems"], d)["notes"]} == set(left) and out[4]["value"] == -3
    assert S.can_undo(st["stems"], d) == "merge"
    app.do_merge(st, json.dumps({"op": "undo", "dir": d.name, "rev": score_rev(d)}), *on)
    assert raw() == first and list(st["stems"]) == order and len(S.load_score(st["stems"], d)["notes"]) == 4


def test_session():
    """작업 저장(6단계): 껐다 켜도 내보낸 파일이 같고, 옛 작업도 열리고, 볼륨·음표·볼륨을 한 줄로 되돌린다."""
    from tracktool import score as S
    from tracktool.player import score_rev
    x = np.arange(SR * 8) / SR
    tone = lambda f, a, b, g: np.stack([g * np.sin(2 * np.pi * f * x) * ((x >= a) & (x < b))] * 2).astype("f4")  # noqa: E731
    d = app.OUTPUT_ROOT / "keep_song"
    parts = {"bass": tone(110, 0, 8, .2), "guitar": tone(440, 1, 2, .2) + tone(494, 3, 3.5, .2) + tone(523, 5, 6, .2)}
    for k, a in parts.items():
        save_audio(a, SR, d / "stems" / f"{k}.wav", "float")
    st = app.do_reopen(d.name)[0]
    S._save({"notes": [{"t": "guitar", "s": s, "e": e, "p": p, "v": .8} for s, e, p in ((1.0, 2.0, 69), (3.0, 3.5, 71), (5.0, 6.0, 72))],
             "maybe": [], "peaks": {}, "seconds": 8, "beats": [i * .5 for i in range(16)], "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"]), "hits": 1}, st["stems"], d)
    knobs = lambda s: [u["value"] for i, u in enumerate(app._track_updates(s)[:len(s["stems"]) * 5]) if i % 5]  # noqa: E731
    pos = {k: i for i, k in enumerate(st["stems"])}
    now = {k: [0, 0, False, False, "", {}] for k in st["stems"]}

    def save(op=None, **new):
        now.update(new)
        r = json.loads(app.do_save(st, json.dumps({"dir": d.name, "set": now, "op": op, "n": 1})))
        now.update(r["set"] or {})
        return r["undo"], r["redo"]
    note = lambda op, **v: app.do_note_cmd(st, json.dumps({"op": op, "dir": d.name, "rev": score_rev(d), "set": now, **v}))  # noqa: E731
    raw = lambda: {k: Path(p).read_bytes() for k, p in st["stems"].items()}  # noqa: E731
    assert knobs(st) == [0, 0, False, False] * 2 and save() == ("", "") and not (d / app.session.FILE).exists()  # 바꾼 것이 없으면 쓰지 않는다
    first, plain = raw(), dict(now)

    # 6-3 볼륨 → 음표 → 볼륨을 세 번 되돌리면 처음과 같고, 다시 하기 세 번이면 끝과 같다
    assert save(bass=[-6, 0, False, False, "", {}]) == ("set", "")
    note("edit", ids=[0], later=.25)
    assert app.session.next_steps(st["stems"], d) == ("note", "")
    assert save(guitar=[3, .5, False, False, "", {}]) == ("set", "")
    last, end = raw(), dict(now)
    assert save("undo") == ("note", "set") and now["guitar"] == [0, 0, False, False, "", {}] and raw() == last
    note("undo")
    assert app.session.next_steps(st["stems"], d) == ("set", "note") and raw() == first
    assert save("undo") == ("", "set") and now == plain and knobs(st) == [0, 0, False, False] * 2
    assert save("redo") == ("set", "note")
    note("redo")
    assert app.session.next_steps(st["stems"], d) == ("note", "set")
    assert save("redo") == ("set", "") and now == end and raw() == last
    # 되돌린 뒤 새로 고치면 다시 할 것이 없다. 들어 보려고 누른 '이것만'은 기록하지 않는다
    save("undo")
    assert save(bass=[-6, 0, False, True, "", {}]) == ("note", "set")
    note("edit", ids=[1], louder=-3)
    assert app.session.next_steps(st["stems"], d) == ("note", "")
    # 막대를 끄는 동안의 여러 값은 한 번이고, 음표 편집에 실려 온 볼륨은 그 편집보다 먼저다
    save(bass=[-7, 0, False, False, "", {}]), save(bass=[-8, 0, False, False, "", {}]), save(bass=[-9, 0, False, False, "", {}])
    save("undo")
    assert now["bass"][0] == -6
    now["bass"] = [-4, 0, False, False, "", {}]
    note("edit", ids=[2], louder=-3)
    assert app.session.next_steps(st["stems"], d)[0] == "note"
    note("undo")
    save("undo")
    assert now["bass"][0] == -6
    # 다른 곡이나 예전 트랙 구성에서 늦게 온 값은 버린다
    keep = (d / app.session.FILE).read_bytes()
    assert app.do_save(st, json.dumps({"dir": "other", "set": now})) == app.do_save(st, json.dumps({"dir": d.name, "set": {"bass": now["bass"]}})) == app.do_save(st, "{") == ""
    assert (d / app.session.FILE).read_bytes() == keep

    # 6-1 껐다 켠 것처럼 새로 열어도 조절값·내보내기 설정·내보낸 소리가 같다
    save(guitar=[2.5, -.35, False, False, "organ", {}], bass=[-6, .1, False, False, "", {}])
    app.do_restore_export(st)
    fields = (1, 7, .5, .5, 0, 1.0, app.LEVELS[1], "flac", 0, True, True, False)
    app.do_save_export(st, *fields)

    def export(s, f):
        flat = [v for k in s["stems"] for v in knobs(s)[list(s["stems"]).index(k) * 4:][:4]]
        shutil.rmtree(d / "export", ignore_errors=True)
        app.do_export(s, *f[:8], None, *f[8:], *flat)
        import zipfile  # ZIP에는 저장한 시각이 들어가므로 안의 파일로 견준다
        inside = lambda p: {i: zipfile.ZipFile(p).read(i) for i in zipfile.ZipFile(p).namelist()} if p.suffix == ".zip" else p.read_bytes()  # noqa: E731
        return {p.name: inside(p) for p in (d / "export").iterdir() if p.is_file()}
    want = export(st, fields)
    fresh = app.do_reopen(d.name)[0]
    got = [u["value"] for u in app.do_restore_export(fresh)[:-1]]
    assert tuple(got) == fields and knobs(fresh)[pos["guitar"] * 4:][:2] == [2.5, -.35] and app._voices(fresh) == {"guitar": "organ"}
    again = export(fresh, got)
    assert again == want and len(want) >= 4, [k for k in want | again if want.get(k) != again.get(k)]
    assert "__type__" in app.do_restore_export(fresh)[0]  # 이미 되살린 곡이면 건드리지 않는다

    # 구간 반복용 소리: 길이가 샘플까지 맞고 전체 소리의 그 자리와 같다
    ask = {"dir": d.name, "key": "k", "set": {k: [0, 0, False, False, ""] for k in st["stems"]}}
    url = json.loads(app.do_mix_tracks(st, json.dumps(ask | {"clip": [1.5, 3.25]})))["url"]
    y, sr = load_audio(next((d / "stems" / "listen" / "mix").glob("*.flac")))
    whole = sum(load_audio(p)[0] for p in st["stems"].values())
    assert ".flac" in url and sr == SR and y.shape[1] == round(1.75 * SR) and np.abs(y - whole[:, round(1.5 * SR):][:, :y.shape[1]]).max() < 1e-4
    # 다음 음까지: 빈틈을 잇는다. 뒤에 음이 없으면 알려 준다
    note("edit", ids=[0], legato=True)
    n = S.load_score(st["stems"], d)["notes"]
    assert abs(n[0]["e"] - n[1]["s"]) < .002
    try:
        note("edit", ids=[2], legato=True)
        raise AssertionError("뒤에 음이 없는데 이음")
    except app.gr.Error:
        pass

    # 6-2 옛 작업: session.json이 없고 악기만 저장돼 있다. 깨진 저장 파일도 열린다
    (d / app.session.FILE).unlink()
    (d / app.session.OLD_VOICES).write_text('{"guitar": "organ"}', encoding="utf-8")
    old = app.do_reopen(d.name)[0]
    assert app._voices(old) == {"guitar": "organ"} and knobs(old) == [0, 0, False, False] * 2
    for bad in ("{", "[]", '{"tracks": {"bass": {"gain": "x"}}}', '{"tracks": {"bass": 3}}'):
        (d / app.session.FILE).write_text(bad, encoding="utf-8")
        assert knobs(app.do_reopen(d.name)[0]) == [0, 0, False, False] * 2, bad


def test_tracks():
    """트랙 다루기(7단계): 이름·색·순서·복제·지우기, 새 악기 트랙, MIDI 왕복. 모두 한 줄로 되돌린다."""
    import zipfile
    import xml.etree.ElementTree as ET
    from tracktool import score as S
    from tracktool.player import score_rev
    x = np.arange(SR * 6) / SR
    tone = lambda f, a, b: np.stack([.2 * np.sin(2 * np.pi * f * x) * ((x >= a) & (x < b))] * 2).astype("f4")  # noqa: E731
    d = app.OUTPUT_ROOT / "track_song"
    for k, a in {"bass": tone(110, 0, 6), "guitar": tone(440, 1, 2), "drums": tone(80, 0, .2)}.items():
        save_audio(a, SR, d / "stems" / f"{k}.wav", "float")
    st = app.do_reopen(d.name)[0]
    S._save({"notes": [{"t": "guitar", "s": 1.0, "e": 2.0, "p": 69, "v": .8}, {"t": "bass", "s": 0.0, "e": 5.0, "p": 45, "v": .7}, {"t": "drums", "s": 0.0, "e": .12, "p": 36, "v": .9}],
             "maybe": [], "peaks": {}, "seconds": 6, "beats": [i * .5 for i in range(12)], "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"]), "hits": 1, "ear": S.EAR}, st["stems"], d)
    flat = lambda: [0, 0, False, False] * app.MAX_TRACKS  # noqa: E731
    do = lambda op, *names, **v: app.do_merge(st, json.dumps({"op": op, "names": names, "dir": d.name, "rev": score_rev(d), **v}), *flat())  # noqa: E731
    note = lambda op, **v: app.do_note_cmd(st, json.dumps({"op": op, "dir": d.name, "rev": score_rev(d), **v}))  # noqa: E731
    raw = lambda: {k: Path(p).read_bytes() for k, p in st["stems"].items()}  # noqa: E731
    notes_of = lambda k: sorted((n["s"], n["e"], n["p"], n["v"]) for n in S.load_score(st["stems"], d)["notes"] if n["t"] == k)  # noqa: E731
    start, order = raw(), list(st["stems"])

    # 7-1 이름·색·순서는 보이는 것만 바꾼다. 다시 열어도 그대로다
    do("rename", "guitar", value="  메인 (리프)  기타 "), do("color", "guitar", value="#123456")
    do("down", order[0])
    assert list(st["stems"]) == [order[1], order[0], order[2]] and raw() == start
    again = app.do_reopen(d.name)[0]
    assert list(again["stems"]) == list(st["stems"]) and app._names(again) == {"guitar": "메인 (리프) 기타"}
    assert app._find(again, "메인 (리프) 기타 (guitar)") == "guitar" and app._short("guitar", app._names(again)) == "메인 (리프) 기타"
    do("up", order[0]), do("up", order[0])  # 맨 위에서는 더 올라가지 않는다
    assert list(st["stems"]) == order
    for bad in (("color", "red"), ("rename", "")):
        try:
            do(bad[0], "bass", value=bad[1])
            assert bad[0] == "rename"
        except app.gr.Error:
            assert bad[0] == "color"

    # 7-4 지운 트랙은 되돌릴 수 있고, 다시 할 수도 있다. 하나는 남긴다
    do("delete", "guitar", "drums")
    assert list(st["stems"]) == ["bass"] and not (d / "stems" / "guitar.wav").exists() and not notes_of("guitar")
    assert app.session.next_steps(st["stems"], d) == ("merge", "")
    try:
        do("delete", "bass")
        raise AssertionError("마지막 트랙을 지움")
    except app.gr.Error:
        pass
    do("undo")
    assert raw() == start and list(st["stems"]) == order and notes_of("guitar") == [(1.0, 2.0, 69, .8)]
    assert app.session.next_steps(st["stems"], d) == ("", "merge")
    do("redo")
    assert list(st["stems"]) == ["bass"]
    do("undo")
    assert raw() == start and list(st["stems"]) == order

    # 복제: 소리·음표·볼륨이 같고 바로 뒤에 온다. 드럼 복사본도 드럼이다
    app.session.put(d, {"drums": {"gain": -5}})
    app.do_merge(st, json.dumps({"op": "copy", "names": ["guitar", "drums"], "dir": d.name, "rev": score_rev(d)}),
                 *[v for k in st["stems"] for v in ((-5 if k == "drums" else 0), 0, False, False)], *[0, 0, False, False] * 13)
    keys = list(st["stems"])
    assert keys.index("guitar-copy1") == keys.index("guitar") + 1 and raw()["guitar-copy1"] == start["guitar"] and notes_of("guitar-copy1") == notes_of("guitar")
    assert S.is_drum("drums-copy1") and app.session.values(d, keys)["drums-copy1"]["gain"] == -5 and app._short("guitar-copy1", app._names(st)) == "메인 (리프) 기타 복사본"
    do("undo")
    assert raw() == start and list(st["stems"]) == order

    # 7-3 새 악기 트랙: 빈 트랙에 음을 넣으면 재생·완성본·트랙별 파일·MIDI·DAW에 들어간다
    do("new")
    new = list(st["stems"])[-1]
    assert new == "part1" and app._made(st) == [new] and not load_audio(st["stems"][new])[0].any()
    kinds = app._voices(st)
    note("add", to=new, at=2.0, p=60, len=1.0), note("add", to=new, at=4.0, p=64, len=.5)
    note("edit", ids=[4], later=.25, up=3, louder=-6), note("edit", ids=[4], snap=2)
    assert [n[:3] for n in notes_of(new)] == [(2.0, 3.0, 60), (4.25, 4.75, 67)], notes_of(new)
    assert raw() | {new: 0} == start | {new: 0}  # 다른 트랙은 그대로다
    for bad in (dict(ids=[0], to=new), dict(ids=[3], to="bass")):  # 원래 소리와 새 악기는 서로 옮기지 않는다
        try:
            note("move", **bad)
            raise AssertionError(bad)
        except app.gr.Error:
            pass
    live = load_audio(app._sources(st)[new])[0]
    loud = lambda y, a, b: float(np.sqrt((y[:, int(a * SR):int(b * SR)] ** 2).mean()))  # noqa: E731
    assert loud(live, 2, 2.5) > .01 > 100 * loud(live, 0, 1.9), (kinds, loud(live, 2, 2.5), loud(live, 0, 1.9))
    on = {k: [0, 0, False, k == new, kinds.get(k, "")] for k in st["stems"]}
    heard = json.loads(app.do_mix_tracks(st, json.dumps({"dir": d.name, "key": "k", "set": on, "clip": [2.0, 3.0]})))
    y = load_audio(max((d / "stems" / "listen" / "mix").glob("*.flac"), key=lambda p: p.stat().st_mtime_ns))[0]
    assert "url" in heard and loud(y, 0, .5) > .01
    solo = [v for k in st["stems"] for v in (0, 0, False, k == new)] + [0, 0, False, False] * (app.MAX_TRACKS - len(st["stems"]))
    app.do_export(st, 0, 0, 0, 0, 0, 1.0, app.LEVELS[1], "wav", None, 0, True, True, True, *solo)
    assert loud(load_audio(d / "export" / "mix.wav")[0], 2, 2.5) > .01 and (d / "export" / f"mix_{new}.wav").is_file()
    back = notes.read_midi(d / "export" / "음표.mid")
    assert [t["name"] for t in back] == ["새 악기 1"] and len(back[0]["notes"]) == 2
    with zipfile.ZipFile(d / "export" / "TrackTool.dawproject") as z:
        root = ET.fromstring(z.read("project.xml"))
        assert f"audio/{new}.wav" in z.namelist()
    assert {"새 악기 1", "새 악기 1 (MIDI)"} <= {t.get("name") for t in root.iter("Track")} and len(list(root.iter("Note"))) == 2
    assert next(t for t in root.iter("Track") if t.get("name") == "메인 (리프) 기타").get("color") == "#123456"
    do("rename", new, value="리드"), do("copy", new)
    assert app._names(st)["part2"] == "리드 복사본" and notes_of("part2") == notes_of(new) and app._voices(st).get("part2") == app._voices(st).get(new)
    do("undo")
    note("erase", ids=[4])
    assert len(notes_of(new)) == 1
    note("undo")

    # 노트를 다시 만들어도 새 악기 트랙과 그 음표는 남는다
    mine = notes_of(new)
    kept, carried = S._carry(st["stems"], d)
    assert kept == {new} and sorted((n["s"], n["e"], n["p"], n["v"]) for n in carried["notes"]) == mine
    Path(st["stems"][new]).unlink()
    left = {k: p for k, p in st["stems"].items() if k != new}
    assert S.keep_made(left, d, 5) == [new] and Path(left[new]).is_file()
    app.session.reset(d, [new])
    assert app.session.load(d)["tracks"].keys() == {new} and app.session.values(d, [new])[new]["voice"] == kinds.get(new, "")

    # 7-2 MIDI 왕복: 시작 1ms, 음높이 같음, 세기 1/127. 한글 이름·드럼·악기 번호도 지킨다
    r = np.random.default_rng(3)
    song = {k: sorted((float(s), float(s) + .1, int(p), int(v) / 127) for s, p, v in zip(r.uniform(0, 5.5, 60), r.permutation(60) + 30, r.integers(1, 128, 60))) for k in ("one", "two")}
    mid = notes.write_notes(song, TMP / "round", 93.7, {"one": "멜로디"}, {"one": "gm56", "two": "kit8"})[0]
    got = notes.read_midi(mid)
    assert [(t["name"], t["program"], t["drums"]) for t in got] == [("멜로디", 56, False), ("two", 8, True)]
    for t, want in zip(got, song.values()):
        assert len(t["notes"]) == 60 and all(abs(a[0] - b[0]) < .001 and a[2] == b[2] and abs(a[3] - b[3]) < 1 / 127 for a, b in zip(sorted(t["notes"], key=lambda n: n[2]), sorted(want, key=lambda n: n[2])))
    st = app.do_reopen(d.name)[0]
    S._save({"notes": [], "maybe": [], "peaks": {}, "seconds": 6, "beats": [], "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"]), "hits": 1, "made": []}, st["stems"], d)
    had = list(st["stems"])
    app.do_midi(st, str(mid), *flat())
    a, b = [k for k in st["stems"] if k not in had]
    assert app._names(st)[a] == "멜로디" and [n[:1] + n[2:] for n in notes_of(a)] == [(round(s, 3), p, round(v, 4)) for s, _, p, v in got[0]["notes"]]
    if app.sounds.play.KINDS.get("kit8"):
        assert (app._voices(st)[a], app._voices(st)[b]) == ("gm56", "kit8")
        assert loud(load_audio(app._sources(st)[b])[0], 0, 5) > .003
    do("undo")
    assert list(st["stems"]) == had
    (TMP / "bad.mid").write_bytes(b"nope")
    for f in (TMP / "bad.mid", notes.write_notes({"late": [(50.0, 51.0, 60, .5)]}, TMP / "late")[0]):
        try:
            app.do_midi(st, str(f), *flat())
            raise AssertionError(f)
        except app.gr.Error:
            pass
    assert list(st["stems"]) == had


def test_drum_hits():
    """드럼 다시 치기: 타점을 찾고, 옮기기·세기·지우기·넣기가 그 타격 둘레만 바꾸며, 되돌리면 비트까지 처음과 같다."""
    import pretty_midi
    from tracktool import score as S
    from tracktool.player import score_rev
    d, sec, r = app.OUTPUT_ROOT / "drum_song", 12, np.random.default_rng(0)
    u = np.arange(int(.35 * SR)) / SR
    noise = np.diff(r.standard_normal(len(u) + 1))
    sound = {"kick": .8 * np.sin(2 * np.pi * (50 * u + 4 * (1 - np.exp(-30 * u)))) * np.exp(-14 * u),
             "snare": (.3 * np.sin(2 * np.pi * 190 * u) + .12 * r.standard_normal(len(u))) * np.exp(-22 * u), "hh": .1 * noise * np.exp(-60 * u)}
    when = {"kick": np.arange(.5, 11, 1.0), "snare": np.arange(1, 11, 1.0), "hh": np.arange(.5, 11, .25) + .004}
    parts = {}
    for k, w in sound.items():
        y = np.zeros(sec * SR)
        for s in when[k]:
            a = int(s * SR)
            y[a:a + len(w)] += w
        parts[k] = np.stack([y, y]).astype("f4") * .5
        save_audio(parts[k] / 2, SR, d / "stems" / "raw" / f"{k}.flac", "flac")
    x = np.arange(sec * SR) / SR
    bass = np.stack([.2 * np.sin(2 * np.pi * 82.4 * x)] * 2).astype("f4")
    save_audio(sum(parts.values()), SR, d / "stems" / "drums.wav", "float")
    save_audio(bass, SR, d / "stems" / "bass.wav", "float")
    st = {"dir": str(d), "source": None, "stems": {k: str(d / "stems" / f"{k}.wav") for k in ("bass", "drums")}}
    old = {"notes": [{"t": "bass", "s": 0.0, "e": 11.9, "p": 40, "v": .8}], "maybe": [], "peaks": {}, "seconds": sec, "beats": [i * .5 for i in range(24)],
           "bar": 0, "chords": [], "easy": [], "tracks": ["bass", "drums"]}
    S._save(old, st["stems"], d)
    s = S.add_hits(st["stems"], d)  # 예전 노트에도 타점이 더해진다
    assert s["notes"][0]["t"] == "bass" and S.add_hits(st["stems"], d) == s
    for k, p in (("kick", 36), ("snare", 38), ("hh", 42)):
        got = [n["s"] for n in s["notes"] if n["t"] == "drums" and n["p"] == p]
        assert len(got) == len(when[k]) and np.abs(np.array(got) - when[k]).max() < .012, (k, len(got), len(when[k]))
    first, y0 = Path(st["stems"]["drums"]).read_bytes(), load_audio(st["stems"]["drums"])[0]
    now = lambda: load_audio(st["stems"]["drums"])[0]  # noqa: E731
    send = lambda op, **v: app.do_note_cmd(st, json.dumps({"op": op, "dir": d.name, "rev": score_rev(d), **v}))  # noqa: E731
    i = next(i for i, n in enumerate(s["notes"]) if n["t"] == "drums" and n["p"] == 38 and abs(n["s"] - 5) < .02)
    cut = lambda a, b, e: a[:, round(b * SR):round(b * SR) + round((e - b) * SR)]  # noqa: E731
    size = lambda a: float(np.sqrt((a ** 2).mean()))  # noqa: E731
    send("edit", ids=[i], later=.125)
    y1, snare = now(), cut(parts["snare"], 5, 5.1)
    assert np.array_equal(y1[:, :int(4.5 * SR)], y0[:, :int(4.5 * SR)]) and np.array_equal(y1[:, int(6.7 * SR):], y0[:, int(6.7 * SR):])
    assert size(cut(y1 - (y0 - parts["snare"]), 5, 5.1)) < size(snare) * .3  # 원래 자리에서 빠졌다
    assert size(cut(y1 - (y0 - parts["snare"]), 5.125, 5.225) - snare) < size(snare) * .3  # 새 자리에 같은 소리
    send("edit", ids=[i], later=-.125)  # 두 번 옮겨도 닳지 않는다
    assert np.abs(now() - y0).max() < 1e-4, np.abs(now() - y0).max()
    send("undo"), send("undo")
    assert Path(st["stems"]["drums"]).read_bytes() == first
    send("edit", ids=[i], louder=-6)
    assert size(cut(now() - (y0 - parts["snare"] / 2), 5, 5.1)) < size(snare) * .3
    send("undo")
    send("erase", ids=[i])
    assert size(cut(now() - (y0 - parts["snare"]), 5, 5.1)) < size(snare) * .3 and len(S.load_score(st["stems"], d)["notes"]) == len(s["notes"]) - 1
    send("undo")
    send("add", to="drums", at=5.375, p=37, len=.1)
    new = S.load_score(st["stems"], d)["notes"][-1]
    assert new["p"] in (36, 38) and size(cut(now() - y0, 5.375, 5.475)) > .02
    _, _, files, _ = app.do_export(st, 0, 0, 0, 0, 0, 1, app.LEVELS[1], "wav", None, 0, False, True, False, *[0, 0, False, False] * app.MAX_TRACKS)
    mid = pretty_midi.PrettyMIDI(next(q for q in files["value"] if q.endswith(".mid")))
    drum = next(m for m in mid.instruments if m.is_drum)
    assert any(abs(n.start - 5.375) < .01 and n.pitch == new["p"] for n in drum.notes)
    send("undo")
    assert Path(st["stems"]["drums"]).read_bytes() == first
    for bad in (dict(op="edit", ids=[i], up=1), dict(op="edit", ids=[i], longer=.1), dict(op="move", ids=[i], to="bass"), dict(op="erase", ids=[0, i])):
        try:
            send(**bad)
            raise AssertionError(bad)
        except app.gr.Error:
            pass
    # 소리 바꾸기(12단계): 고른 타격만 바뀌고 파일은 그대로, 되돌리거나 비우면 원래 소리 파일을 쓴다
    kept = {k: Path(p).read_bytes() for k, p in st["stems"].items()}
    clap = save_audio(np.stack([np.sin(np.arange(9000) * .4) * np.exp(-np.arange(9000) / 1500)] * 2).astype("f4"), SR, TMP / "내 클랩.wav", "float")
    page = app.do_own(st, str(clap))["value"]
    own = next(iter(app.sounds.names(d)))
    assert "내 클랩" in page and own in page
    mix = lambda v, b="": json.loads(app.do_mix_tracks(st, json.dumps({"dir": d.name, "key": "k", "set": {"bass": [0, 0, False, False, b, {}], "drums": [0, 0, False, False, v, {}]}})))  # noqa: E731
    assert "error" not in mix(f"hits:38={own}") and app._voices(st) == {"drums": f"hits:38={own}"}
    live = app._sources(st)
    assert live["bass"] == st["stems"]["bass"] and live["drums"] != st["stems"]["drums"]
    assert not np.array_equal(load_audio(live["drums"])[0], now())
    assert "error" not in mix(f"hits:38={own}", own) and app._sources(st)["bass"] != st["stems"]["bass"]
    files = app.do_export(st, 0, 0, 0, 0, 0, 1.0, app.LEVELS[1], "wav", None, 0, False, True, False, *[0, 0, False, False] * app.MAX_TRACKS)
    assert "스네어 → 내 클랩" in str(files)
    assert "error" not in mix("hits:38=own_000000000000") and app._voices(st) == {} and app._sources(st) == st["stems"]
    assert {k: Path(p).read_bytes() for k, p in st["stems"].items()} == kept
    try:
        app.do_own(st, str(TMP / "없는 파일.wav"))
        raise AssertionError("없는 파일")
    except app.gr.Error:
        pass

def test_hat_kinds():
    """열린·닫힌 하이햇은 파형이 달라 따로 떼야 한다. 늘 킥·스네어와 겹쳐도 옮긴 결과가 정답과 같다. 깨진 원자료는 건너뛴다."""
    from tracktool import drums as D
    d, sec, r = app.OUTPUT_ROOT / "hat_song", 16, np.random.default_rng(3)
    u = np.arange(int(.3 * SR)) / SR
    air = lambda fall: .1 * np.diff(r.standard_normal(len(u) + 1)) * np.exp(-fall * u)  # noqa: E731
    sound = {"shut": air(60), "open": air(14), "kick": .6 * np.sin(2 * np.pi * 55 * u) * np.exp(-14 * u),
             "snare": (.3 * np.sin(2 * np.pi * 190 * u) + .1 * r.standard_normal(len(u))) * np.exp(-22 * u)}
    beats = np.arange(.5, 15, .5)
    when = {"shut": [b for i, b in enumerate(beats) if i % 7 != 3], "open": [b for i, b in enumerate(beats) if i % 7 == 3], "kick": beats[::4], "snare": beats[2::4]}
    y = {k: np.zeros(sec * SR) for k in sound}
    for k, w in sound.items():
        for s in when[k]:
            y[k][int(s * SR):int(s * SR) + len(w)] += w
    y = {k: np.stack([v, v]).astype("f4") for k, v in y.items()}
    whole = sum(y.values())
    for k, v in {"kick": y["kick"], "snare": y["snare"], "hh": y["shut"] + y["open"]}.items():
        save_audio(v / 2, SR, d / "stems" / "raw" / f"{k}.flac", "flac")
    (d / "stems" / "raw" / "toms.flac").write_bytes(b"broken")
    st = {"drums": save_audio(whole, SR, d / "stems" / "drums.wav", "float")}
    notes = D.hits_in(st)
    assert {n["p"] for n in notes} == {36, 38, 42}
    pos = [D._place(n, SR) for n in notes if n["p"] == 42]
    kinds = D._groups(y["shut"] + y["open"], pos, SR)
    assert sorted(len(k[0]) for k in kinds) == sorted([len(when["shut"]), len(when["open"])])
    for k in ("shut", "open"):
        at = when[k][len(when[k]) // 2]
        i = next(i for i, n in enumerate(notes) if n["p"] == 42 and abs(n["s"] - at) < .02)
        got = D.edit_hits(st, d, "drums", whole, SR, [dict(n) for n in notes], {i: {**notes[i], "s": round(notes[i]["s"] + .2, 3)}})
        want, a, one = whole.copy(), int(at * SR), sound[k].astype("f4")
        want[:, a:a + len(one)] -= one
        want[:, a + round(.2 * SR):a + round(.2 * SR) + len(one)] += one
        off = 10 * np.log10(((got - want) ** 2).sum() / (2 * (one ** 2).sum()))
        assert off < -10, (k, round(float(off), 1))


def test_loop():
    """루프 넣기(12단계 ④)를 앱에서: 곡 박에 맞고, 되돌리기, 완성본에 들어감, 트랙 구성을 바꿔도 남음, 잘못된 파일은 거절."""
    from tracktool import score as S
    from test_auto_fetch import make_song
    st = app.do_separate(str(make_song(TMP / "loop_song.wav", 16.0)))[0]
    d, n = Path(st["dir"]), load_audio(next(iter(st["stems"].values())))[0].shape[1]
    S._save({"notes": [{"t": "bass", "s": i * .5, "e": i * .5 + .4, "p": 45, "v": .7} for i in range(30)], "maybe": [], "peaks": {}, "seconds": 16, "beats": [i * .5 for i in range(32)], "bar": 0,
             "chords": [], "easy": [], "tracks": list(st["stems"]), "hits": 1}, st["stems"], d)
    st["bpm"], st["key"] = 120.0, "C 장조"
    m = int(60 / 110 * SR)                       # 110BPM 한 마디: 박마다 짧은 소리
    x, click = np.zeros(m * 4, "f4"), (np.random.default_rng(0).normal(size=1500) * np.exp(-np.arange(1500) / 200) * .3).astype("f4")
    for i in range(4):
        x[i * m:i * m + 1500] += click * (1 if i else 1.5)
    f = save_audio(np.stack([x, x]), SR, TMP / "드럼 루프 110bpm.wav", "float")
    knobs = lambda: [0, 0, False, False] * len(st["stems"]) + [0, 0, False, False] * (app.MAX_TRACKS - len(st["stems"]))  # noqa: E731
    app.do_loop(st, str(f), json.dumps({"at": 4.2, "bars": 4, "speed": "auto", "key": True}), *knobs())
    assert "loop1" in st["stems"] and app._names(st)["loop1"] == "드럼 루프 110bpm" and S.load_score(st["stems"], d)["tracks"][-1] == "loop1"
    y = load_audio(st["stems"]["loop1"])[0][0]
    assert len(y) == n and not y[:int(3.98 * SR)].any() and not y[int(12.01 * SR):].any()
    for i in range(1, 16):                       # 4초부터 박마다(0.5초) 소리가 시작한다
        a = int((4 + i * .5) * SR)
        c = np.correlate(y[a - 900:a + 900 + 600], click[:600], "valid")
        assert abs(int(c.argmax()) - 900) < .005 * SR, (i, int(c.argmax()) - 900)
    loop = Path(st["stems"]["loop1"]).read_bytes()
    app.do_replan(st, ["bass"])
    assert Path(st["stems"]["loop1"]).read_bytes() == loop and "bass" in st["stems"] and app._names(st)["loop1"] == "드럼 루프 110bpm"
    S._save({"notes": [], "maybe": [], "peaks": {}, "seconds": 16, "beats": [i * .5 for i in range(32)], "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"]), "hits": 1}, st["stems"], d)
    app.do_loop(st, str(f), json.dumps({"at": 0, "bars": 2, "speed": "double"}), *knobs())
    assert "loop2" in st["stems"]
    S.undo(st["stems"], d)
    assert "loop2" not in st["stems"] and "loop1" in st["stems"]
    for bad, ask in ((TMP / "없음.wav", "{}"), (f, "이상함"), (save_audio(np.zeros((2, SR)), SR, TMP / "무음.wav", "float"), "{}"), (save_audio(np.ones((2, 2000)) * .1, SR, TMP / "짧음.wav", "float"), "{}")):
        try:
            app.do_loop(st, str(bad), ask, *knobs())
            raise AssertionError(bad)
        except app.gr.Error:
            pass


def test_parts():
    """구간 편집(8단계)을 화면 명령으로: 빼기·붙이기·표시·되돌리기, 트랙 구성을 바꿔도 이어짐, 완성본에 들어감."""
    from tracktool import score as S
    from tracktool.player import score_rev
    from test_auto_fetch import make_song
    song = str(make_song(TMP / "part_song.wav", 16.0))
    st = app.do_separate(song)[0]
    d = Path(st["dir"])
    n = load_audio(next(iter(st["stems"].values())))[0].shape[1]
    S._save({"notes": [{"t": "bass", "s": i * 1.0, "e": i + .8, "p": 45, "v": .7} for i in range(16)], "maybe": [], "peaks": {}, "seconds": 16, "beats": [i * .5 for i in range(32)], "bar": 0,
             "chords": [], "easy": [], "tracks": list(st["stems"]), "hits": 1}, st["stems"], d)
    do = lambda op, **v: app.do_note_cmd(st, json.dumps({"op": op, "dir": d.name, "rev": score_rev(d), **v}))  # noqa: E731
    raw = lambda: {k: Path(p).read_bytes() for k, p in st["stems"].items()}  # noqa: E731
    start = raw()
    do("part", kind="cut", s=4, e=8, tracks=None)
    assert all(load_audio(p)[0].shape[1] == n - 4 * SR for p in st["stems"].values()) and S.load_score(st["stems"], d)["seconds"] == 12
    do("marks", marks=[{"s": 2, "n": "후렴"}]), do("part", kind="repeat", s=0, e=4, tracks=["bass"], times=1)
    assert app.session.next_steps(st["stems"], d)[0] == "note"
    page = do("undo")["value"]
    assert "tt-score" in page and S.load_score(st["stems"], d)["marks"] == [{"s": 2, "n": "후렴"}]
    for bad in ({"kind": "cut", "s": 0, "e": 12, "tracks": None}, {"kind": "??", "s": 0, "e": 2, "tracks": None}, {"kind": "cut", "s": 0, "e": 2, "tracks": ["없음"]}, {"s": 0}):
        try:
            do("part", **bad)
            raise AssertionError(bad)
        except app.gr.Error:
            pass
    # 박자·화음 고치기(9단계)
    do("beats", how="double"), do("beats", how="meter", at=0, value=3), do("chord", s=0, e=4, name="Am7")
    s = S.load_score(st["stems"], d)
    assert len(s["beats"]) == 48 and s["meter"] == 3 and s["easy"][0]["n"] == "Am" and app._tempo(st) == (240.0, 3), (len(s["beats"]), app._tempo(st))
    try:
        do("fit", ids=[0, 1])                   # A2(45)는 이미 Am7 안에 있다
        raise AssertionError("맞은 음을 옮김")
    except app.gr.Error:
        pass
    do("chord", s=0, e=4, name="G"), do("fit", ids=[0, 1])
    assert [n["p"] for n in S.load_score(st["stems"], d)["notes"][:2]] == [43, 43]
    # 음정·박자 세밀 교정(11단계): 명령이 이어져 있고, 못 하는 것은 알린다
    was = raw()
    do("flex", ids=[2], later=.1)
    assert abs(S.load_score(st["stems"], d)["notes"][2]["s"] - 2.1) < .002 and raw()["bass"] != was["bass"]
    do("undo"), do("part", kind="stretch", s=1, e=3, size=2.5, tracks=["bass"])
    assert load_audio(st["stems"]["bass"])[0].shape[1] == n - 4 * SR
    do("undo")
    assert raw() == was
    for bad in (("tune", {"ids": []}), ("flex", {"ids": [2], "later": 0}), ("part", {"kind": "stretch", "s": 1, "e": 3, "size": 9, "tracks": ["bass"]})):
        try:
            do(bad[0], **bad[1])
            raise AssertionError(bad)
        except app.gr.Error:
            pass
    do("undo"), do("beats", how="found")        # 옮긴 음은 되돌린다(구성을 바꾸면 음표 편집은 사라지므로)
    out = json.loads(app.do_mix_tracks(st, json.dumps({"dir": d.name, "key": "k", "set": {k: [1, 0, False, False, ""] for k in st["stems"]}, "clip": [0, 12]})))
    assert "error" not in out
    files = app.do_export(st, 0, 0, 0, 0, 0, 1.0, app.LEVELS[1], "wav", None, 0, False, True, False, *[0, 0, False, False] * app.MAX_TRACKS)[2]["value"]
    assert load_audio(next(f for f in files if f.endswith("mix.wav")))[0].shape[1] == n - 4 * SR
    # 트랙 구성을 바꿔도 곡 전체에 한 편집은 남는다. 모두 더하면 편집한 원곡이다
    kept = sum(load_audio(p)[0] for p in st["stems"].values())
    app.do_replan(st, ["bass"])
    again = sum(load_audio(p)[0] for p in st["stems"].values())
    assert set(st["stems"]) == {"bass", "other"} and again.shape == kept.shape and np.abs(again - kept).max() < 1e-4
    st2 = app.do_separate(song)[0]
    assert {k: Path(p).read_bytes()[100:] for k, p in st2["stems"].items()} == {k: v[100:] for k, v in start.items()}


def test_fx():
    """효과와 자동화(10단계): 끄면 원본 그대로, 듣는 소리 = 내보낸 소리, 저장·되돌리기, 구간 편집을 따라감, 크기 표시, 3초."""
    import time
    from tracktool import effects as E, score as S
    from tracktool.player import score_rev
    alone = os.environ.get("TT_ALONE")  # 속도 기준(10-3)은 다른 시험과 함께 돌 때 잴 수 없다: TT_ALONE=1로 이 시험만 돌린다
    sec, d = 180 if alone else 40, app.OUTPUT_ROOT / "fx_song"
    x, rng = np.arange(SR * sec) / SR, np.random.default_rng(0)
    for i, k in enumerate(("bass", "guitar", "keys", "drums", "vocals", "other")):
        a = (.1 * np.sin(2 * np.pi * 110 * (i + 1) * x) + .02 * rng.normal(size=len(x))).astype("f4")
        save_audio(np.stack([a, a * .7]), SR, d / "stems" / f"{k}.wav", "float")
    st = app.do_reopen(d.name)[0]
    S._save({"notes": [{"t": "bass", "s": 0.0, "e": 2.0, "p": 45, "v": .7}], "maybe": [], "peaks": {}, "seconds": sec, "beats": [i * .5 for i in range(sec * 2)], "bar": 0, "chords": [], "easy": [],
             "tracks": list(st["stems"]), "hits": 1}, st["stems"], d)
    start = {k: Path(p).read_bytes() for k, p in st["stems"].items()}
    raw = {k: load_audio(p)[0] for k, p in st["stems"].items()}
    plain = {k: [0, 0, False, False, "", {}] for k in st["stems"]}

    def hear(set_, **more):
        t = time.time()
        r = json.loads(app.do_mix_tracks(st, json.dumps({"dir": d.name, "key": "k", "set": set_, "quick": True, **more})))
        assert "error" not in r, r
        t = time.time() - t
        import urllib.parse
        return load_audio(urllib.parse.unquote(r["url"].split("file=")[1].split("?")[0]))[0], r["top"], t
    y, top, _ = hear(plain)
    assert np.abs(y - sum(raw.values())).max() < 1.1 / 32768 and abs(top["tracks"]["bass"] - 20 * np.log10(np.abs(raw["bass"]).max())) < .06

    fx = {"cut": 60, "low": 3, "mid": -4, "high": 2, "thr": -30, "make": 3, "echo": .3, "verb": .3}
    now = plain | {"guitar": [-3, 0, False, False, "", fx]}
    E.warm()  # 앱은 켤 때 미리 불러 둔다
    y, top, took = hear(now)
    print(f"  {sec}초 6트랙에서 효과 넷을 켠 뒤 들을 수 있을 때까지 {took:.1f}초")
    assert took < 3 or not alone
    want = sum(v for k, v in raw.items() if k != "guitar") + 10 ** (-3 / 20) * E.apply(raw["guitar"], SR, fx)
    assert np.abs(y - want).max() < 1.1 / 32768
    assert app.session.values(d, st["stems"])["guitar"]["fx"] == E.clean(fx) and app.session.next_steps(st["stems"], d)[0] == "set"
    # 화면의 예전 값(효과 없이 넷만)이 와도 효과는 남고, 되돌리면 꺼진다
    app._remember(st, {k: v[:4] for k, v in now.items()})
    assert app.session.values(d, st["stems"])["guitar"]["fx"] == E.clean(fx)
    flat = [v for k in st["stems"] for v in now[k][:4]] + [0, 0, False, False] * (app.MAX_TRACKS - 6)
    export = lambda: load_audio(next(f for f in app.do_export(st, 0, 0, 0, 0, 0, 1.0, app.LEVELS[1], "wav", None, 0, False, False, False, *flat)[2]["value"] if f.endswith("mix.wav")))[0]  # noqa: E731
    assert np.abs(export() - want).max() < 2e-6      # 24비트 저장 오차 안에서 듣는 소리와 같다

    do = lambda op, **v: app.do_note_cmd(st, json.dumps({"op": op, "dir": d.name, "rev": score_rev(d), **v}))  # noqa: E731
    pts = [[10, 0], [20, -20]]
    do("auto", to="bass", kind="gain", points=pts)
    y, _, _ = hear(plain)
    want = sum(v for k, v in raw.items() if k != "bass") + E.ride(raw["bass"], SR, {"gain": pts})
    assert np.abs(y - want).max() < 1.1 / 32768
    do("part", kind="cut", s=0, e=10, tracks=None)
    assert S.load_score(st["stems"], d)["auto"]["bass"]["gain"][0] == [0, 0] and abs(np.interp(5, *np.array(S.load_score(st["stems"], d)["auto"]["bass"]["gain"]).T) + 10) < .02
    do("undo"), do("undo")
    assert "bass" not in (S.load_score(st["stems"], d).get("auto") or {}) and {k: Path(p).read_bytes() for k, p in st["stems"].items()} == start
    for bad in ({"kind": "??", "points": []}, {"kind": "gain", "points": [["x", 0]]}):
        try:
            do("auto", to="bass", **bad)
            raise AssertionError(bad)
        except app.gr.Error:
            pass
    y, _, _ = hear(plain, clip=[10, 12])
    assert y.shape[1] == 2 * SR and np.abs(y - sum(raw.values())[:, 10 * SR:12 * SR]).max() < 1e-6


if __name__ == "__main__":
    import traceback
    bad, skipped = [], []
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:  # 하나가 실패해도 끝까지 돌리고 모아서 보여 준다
        try:
            fn()
            print("통과:", fn.__name__)
        except Exception as e:
            if "음표 분석 기능이 설치되지" in traceback.format_exc():
                skipped.append(fn.__name__)
                print("건너뜀(음표 찾기 미설치):", fn.__name__)
                continue
            bad.append(fn.__name__)
            traceback.print_exc()
            print("실패:", fn.__name__, e)
    if skipped:
        print(f"\n건너뛴 테스트 {len(skipped)}개: {', '.join(skipped)}")
    if bad:
        sys.exit(f"\n실패 {len(bad)}개: {', '.join(bad)}")
    print("\n모든 테스트 통과.")
