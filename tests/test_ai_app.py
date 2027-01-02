"""AI 대화가 앱을 알고 부리는가. 진짜 AI는 부르지 않고 답을 정해 준다. python tests/test_ai_app.py"""
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402
from test_open_screen import _port  # noqa: E402
from tracktool import ai_app as A  # noqa: E402
from tracktool.ai_chat import EXAMPLES, normalize_action, schema_for  # noqa: E402

app, SONGS = T.app, T.SONGS
app.unload_model = lambda: None
HAVE = ["vocals", "drums", "bass", "synth"]
SAID = "document.querySelector('#tt-ai-said textarea, #tt-ai-said input').value"


def act(*do, voices=None):
    return normalize_action({"action": "do", "reply": "할게요.", "do": list(do)}, HAVE, (), {"tracks": {"bass": {"gain_db": -2}}}, voices)


def fresh_songs() -> None:
    """앞 시험이 나눈 트랙이나 되돌리기가 남지 않게 곡을 새로 만든다."""
    import shutil
    for name in SONGS:
        shutil.rmtree(T.TMP / name, ignore_errors=True)
    T.make_songs()


def test_guide():
    """설명에 적은 단추 이름이 실제 화면에 있다. 화면을 고치면 설명도 고치게 한다."""
    root = Path(A.__file__).parent
    seen = "".join((root / f).read_text(encoding="utf-8") for f in ("app.py", "assets/studio_frame.html", "assets/score.js"))
    for title, (_, text, where) in A.GUIDE.items():
        for word in re.findall(r"'([^']+)'", text):
            assert word in seen, f"'{title}' 설명의 '{word}'가 화면에 없음"
        assert not where or where in A.OPENS, title
    assert "오선 악보" in A.help_text(["오선 악보"]) and "말로 시킬 수 있어요" in A.help_text(["없는 제목"]) and A.help_text(None)


def test_schema():
    """답 형식: 명령마다 꼭 필요한 값이 있고, 예시의 답이 그 형식에 맞는다."""
    shapes = A.step_schemas([*HAVE, "keys", "guitar"])
    fits = lambda s, w: s["cmd"] in w["properties"]["cmd"]["enum"] and set(w["required"]) <= set(s) <= set(w["properties"]) and all(v in w["properties"][k].get("enum", [v]) for k, v in s.items())  # noqa: E731
    for q, a in EXAMPLES:
        for s in a.get("do", []):
            assert any(fits(s, w) for w in shapes), (q, s)
        if a["action"] == "help":
            assert set(a["help"]["topics"]) <= set(A.GUIDE), q
    kinds = [x["properties"]["action"]["enum"][0] for x in schema_for([])["anyOf"]]
    assert "help" in kinds and "do" not in kinds and "do" in [x["properties"]["action"]["enum"][0] for x in schema_for(HAVE)["anyOf"]]


def test_steps():
    got = act({"cmd": "fx", "tracks": ["보컬"], "kind": "reverb", "amount": "보통"}, {"cmd": "open", "where": "sheet"})
    assert got["do"] == [{"cmd": "fx", "tracks": ["vocals"], "kind": "reverb", "sets": {"vocals": {"verb": .3}}}, {"cmd": "open", "where": "sheet"}] and not got["now"]
    assert act({"cmd": "fx", "tracks": ["synth"], "kind": "high", "amount": "보통", "db": -5})["do"][0]["sets"] == {"synth": {"high": -5}}
    assert not any(act({"cmd": "fx", "tracks": ["bass"], "kind": "all", "amount": "끄기"})["do"][0]["sets"]["bass"].values())
    assert act({"cmd": "history", "how": "undo", "times": 3})["now"] and act({"cmd": "play", "how": "play", "range": {"from_bar": 9, "to_bar": 5}})["do"][0] == {"cmd": "play", "how": "play", "from_bar": 5, "to_bar": 9}
    # '더·덜'은 지금 걸린 값에서. 걸려 있지 않으면 세게·약하게 건다
    v = A.fx_values
    assert v("reverb", "+", None, {"verb": .4}) == {"verb": .6} and v("reverb", "+", None, {"verb": .9}) == {"verb": 1} and v("reverb", "-", None, {}) == {"verb": .15} and v("reverb", "+", None, {}) == {"verb": .51}
    assert v("low", "+", None, {"low": 3}) == {"low": 5} and v("low", "-", None, {}) == {"low": -4} and v("comp", 1.7, None, {}) == {"thr": -30.6, "make": 5.1} and v("high", 1.0, -40, {})["high"] == -15
    assert act({"cmd": "history", "how": "undo"}, {"cmd": "history", "how": "undo"})["do"] == [{"cmd": "history", "how": "undo", "times": 2}]
    # 볼륨만 시켰으면 늘 하던 표로 보이고, 지금 값에 더한다
    one = act({"cmd": "mix", "tracks": ["bass"], "gain_change_db": 3})
    assert one["action"] == "edit" and one["edit"]["tracks"] == {"bass": {"gain_db": 1.0}}
    both = act({"cmd": "play", "how": "play"}, {"cmd": "mix", "tracks": ["bass"], "gain_change_db": 3}, {"cmd": "mix", "tracks": ["drums"], "mute": True})
    assert both["do"][0] == {"cmd": "mix", "set": {"bass": {"gain_db": 1.0}, "drums": {"mute": True}}} and not both["now"]
    # 한 트랙만 빼고 당기면 다른 트랙과 어긋난다
    assert act({"cmd": "part", "how": "cut", "tracks": ["drums"], "range": {"from_bar": 1, "to_bar": 2}})["do"][0]["how"] == "silence"
    voices = {"gm0": "피아노", "gm42": "첼로", "gm1": "밝은 피아노"}
    assert [A.match_voice(x, voices) for x in ("피아노", "piano", "첼로", "원래 소리", "외계 악기", "")] == ["gm0", "gm0", "gm42", "", None, None]
    for bad in ({"cmd": "fx", "tracks": ["트라이앵글"], "kind": "reverb", "amount": "보통"}, {"cmd": "chord", "name": "H9"}, {"cmd": "beats", "how": "meter", "value": 99}, {"cmd": "beats", "how": "meter"},
                {"cmd": "notes", "how": "pitch", "tracks": ["bass"]}, {"cmd": "notes", "how": "move", "tracks": ["bass"]}, {"cmd": "track", "how": "merge", "tracks": ["bass"]}, {"cmd": "track", "how": "rename", "tracks": ["bass"]},
                {"cmd": "voice", "tracks": ["bass"], "voice": "외계 악기"}, {"cmd": "fx", "tracks": ["bass"], "kind": "all", "amount": "보통"}, {"cmd": "rm -rf"}, {"cmd": "fx"}, "글", None):
        r = act(bad, voices=voices)
        assert r["action"] == "answer" and r["reply"], bad
    assert act({"cmd": "play", "how": "play"}, {"cmd": "chord", "name": "H9"})["action"] == "answer"  # 일부만 하지 않는다
    # 지우라고 말하지 않았으면 지우지 않는다
    from tracktool.ai_chat import interpret
    gone = json.dumps({"action": "do", "reply": "", "do": [{"cmd": "track", "how": "delete", "tracks": ["drums"]}, {"cmd": "play", "how": "play"}]})
    hear = lambda msg, text=gone: interpret(msg, {"tracks": HAVE, "current": {}}, chat_fn=lambda m, mdl: text)  # noqa: E731
    for msg in ("드럼 끄고 틀어 줘", "드럼 없애고 틀어 줘"):
        assert hear(msg)["do"][0] == {"cmd": "mix", "set": {"drums": {"mute": True}}}, msg
    for msg in ("드럼 트랙 지우고 틀어 줘", "드럼 트랙을 없애고 틀어 줘", "드럼 삭제하고 틀어"):
        assert hear(msg)["do"][0]["how"] == "delete", msg
    anew = json.dumps({"action": "do", "reply": "", "do": [{"cmd": "make", "how": "again"}]})
    assert hear("악보 보여 줘", anew)["action"] == "answer" and hear("음표 처음부터 다시 찾아 줘", anew)["do"] == [{"cmd": "make", "how": "again"}]
    sep = json.dumps({"action": "separate", "reply": "", "separate": {"keep": ["vocals"]}})
    assert hear("보컬 빼 줘", sep)["edit"]["tracks"] == {"vocals": {"mute": True}}
    way = json.dumps({"action": "help", "reply": "", "help": {"topics": ["음표 고치기"]}})
    assert hear("음표 편집하는 데 열어 줘", way)["do"] == [{"cmd": "open", "where": "notes"}] and hear("곡 정보 창 보여 줘", way)["do"][0]["where"] == "info"
    assert all(hear(m, way)["action"] != "do" for m in ("음표 여는 방법 보여 줘", "음표는 어디서 열어", "음표는 어떻게 고쳐?"))
    w = A.as_written
    up = {"cmd": "notes", "how": "pitch", "value": 12}
    assert w("고른 음 낮춰 줘, 반음으로 네 칸", {**up, "value": -4})["value"] == -4
    assert [w(m, up)["value"] for m in ("신스 음을 반음 올려", "세 반음 내려 줘", "두 옥타브 낮춰", "한 옥타브 올려", "온음 하나 올려")] == [1, -3, -24, 12, 12]
    bpm = lambda m, how="double": w(m, {"cmd": "beats", "how": how})["how"]  # noqa: E731
    assert [bpm(m) for m in ("템포가 200으로 나오는데 실제론 100이야", "박자가 두 배로 잡혔어. 고쳐 줘")] == ["half"] * 2
    assert [bpm(m, "half") for m in ("BPM 70으로 떴는데 140이 맞아", "빠르기가 절반으로 나와", "BPM이 반밖에 안 되게 나와")] == ["double"] * 3 and bpm("두 배로 고쳐 줘") == "double"
    part = lambda m, **k: w(m, {"cmd": "part", "how": "copy", "to": {"bar": 20}, "range": {"from_bar": 1, "to_bar": 3}, **k})  # noqa: E731
    assert part("3마디만 소리 없애 줘", how="silence")["range"] == {"from_bar": 3, "to_bar": 3}
    for m in ("맨 앞 2마디 빼", "1마디부터 3마디까지 빼 줘", "1~3마디 빼 줘", "3마디까지 비워 줘", "1마디에서 3마디 빼 줘"):
        assert part(m, how="silence")["range"] == {"from_bar": 1, "to_bar": 3}, m
    assert part("이 구간 두 번 더 반복해서 넣어 줘")["how"] == "repeat" and part("이 구간 두 번 더 반복해서 넣어 줘")["times"] == 2 and "to" not in part("1마디에서 3마디를 한 번 더 넣어 줘")
    assert part("1마디에서 3마디를 20마디에 한 번 더 붙여")["how"] == "copy"
    give = {"cmd": "give", "from": ["guitar"], "to": "synth"}
    assert w("기타 음표를 전부 신스로 옮겨 줘", give)["cmd"] == "notes" and w("신스 트랙에 보컬이 섞여 있으니 구분해서 해당 노트 보컬로 합쳐", give) == give
    sec = lambda m: w(m, {"cmd": "shorten", "seconds": 7})["seconds"]  # noqa: E731
    assert [sec(m) for m in ("1분으로 줄여 줘", "1분 30초로 줄여", "45초짜리로 만들어", "2분 반으로 맞춰", "3분짜리를 1분으로")] == [60, 90, 45, 150, 7]
    steps, lost = A.normalize_steps([{"cmd": "곡 길이 줄이기", "seconds": 60}, {"cmd": "연주 다듬기"}, {"cmd": "연주 다듬기", "tracks": ["bass"]}, {"cmd": "곡 길이 줄이기"}], HAVE)
    assert [A.step_line(x, str) for x in steps] == ["곡을 1분쯤으로 줄이기", "곡 전체 연주 다듬기: 박자가 튀는 음만 고치기", "bass 연주 다듬기: 박자가 튀는 음만 고치기"] and len(lost) == 1, (steps, lost)
    cut = json.dumps({"action": "edit", "reply": "", "edit": {"tracks": {"vocals": {"mute": True}}, "start_sec": 10.0, "end_sec": 15.0}})
    assert hear("10초에서 15초까지 보컬만 무음으로", cut)["do"][0] == {"cmd": "part", "tracks": ["vocals"], "how": "silence", "from_sec": 10, "to_sec": 15, "times": 1}
    assert hear("1분 20초짜리로 편집해 줘", cut)["do"] == [{"cmd": "shorten", "seconds": 80}] and hear("보컬 트랙을 한 칸 아래로", cut)["do"][0]["how"] == "down"
    assert hear("10초부터 15초까지 보컬 빼고 내보내", cut)["action"] == "edit"
    some = json.dumps({"action": "do", "reply": "", "do": [{"cmd": "give", "from": ["bass"], "to": "vocals"}]})
    assert hear("보컬이 다른 트랙 여기저기 섞였어 다 찾아서 보컬로", some)["do"][0]["from"] == [] and hear("베이스에 섞인 보컬을 보컬로", some)["do"][0]["from"] == ["bass"]
    assert hear("전체 길이를 90초에 맞춰", cut)["do"][0]["seconds"] == 90
    assert [hear(m, cut)["do"][0]["name"] for m in ("여기에 2절이라고 표시해 줘", "여기 이름표로 브릿지라고 달아")] == ["2절", "브릿지"]
    vol = json.dumps({"action": "edit", "reply": "", "edit": {"tracks": {"vocals": {"gain_db": -1}}}})
    assert hear("보컬 리버브 좀 줄여", vol)["do"][0]["kind"] == "reverb" and all(hear(m, vol)["action"] == "edit" for m in ("보컬 줄여", "보컬 리버브 빼고 볼륨 내려", "보컬 1dB 내려"))
    assert hear("베이스를 선율별로 나눠 줘", json.dumps({"action": "separate", "reply": "", "separate": {"keep": []}}))["do"][0]["cmd"] == "split"
    for msg in ("보컬만 분리해 줘", "보컬 따로 빼 줘", "보컬만 빼 줘", "보컬을 뽑아 줘"):
        assert hear(msg, sep)["action"] == "separate", msg
    only = json.dumps({"action": "edit", "reply": "", "edit": {"tracks": {"vocals": {"solo": True}}}})
    assert set(hear("보컬이랑 베이스만 들려줘", only)["edit"]["tracks"]) == {"vocals", "bass"} and set(hear("보컬만 들려줘", only)["edit"]["tracks"]) == {"vocals"}
    assert set(hear("드럼 2dB 올리고 보컬만 들려줘", only)["edit"]["tracks"]) == {"vocals"}
    from tracktool.ai_chat import named
    assert named("기타 반주랑 보컬", ["guitar", "other", "vocals"]) == ["other", "vocals"] and named("내 패드", ["synth"], {"synth": "패드"}) == ["synth"]
    # AI가 고르는 말은 모두 부호로 돌아간다
    for name, words in A.SAY.items():
        assert len(set(words.values())) == len(words), name
    have = {"beats": A.BEATS, "part": A.PARTS, "notes": A.NOTES, "track": A.TRACKS, "play": A.PLAYS, "split": A.SPLITS, "make": A.MAKES, "where": A.OPENS, "kind": A.FX_KINDS}
    assert all(set(A.SAY[k]) == set(v) for k, v in have.items())
    assert act({"cmd": "듣기", "how": "반복 끄기"})["do"] == [{"cmd": "play", "how": "unloop"}] and act({"cmd": "효과", "tracks": ["bass"], "kind": "고음", "amount": "보통"})["do"][0]["kind"] == "high"
    assert hear("드럼 끄고 틀어 줘", json.dumps({"action": "do", "reply": "", "do": [{"cmd": "트랙 관리", "how": "트랙 삭제", "tracks": ["drums"]}, {"cmd": "듣기", "how": "재생"}]}))["do"][0]["cmd"] == "mix"
    rub = json.dumps({"action": "do", "reply": "", "do": [{"cmd": "음표 고치기", "how": "지우기", "range": "전체", "tracks": ["vocals"]}]})
    assert hear("보컬 떨림 좀 줄여 줘", rub)["action"] == "answer" and hear("보컬 음 다 지워 줘", rub)["do"][0]["how"] == "erase"
    # 고를 말은 모두 안내에 적혀 있다
    assert all(w in A.RULES for k, v in A.SAY.items() for w in v.values())
    for junk in (None, "x", {}, 3):
        assert normalize_action({"action": "do", "reply": "", "do": junk}, HAVE)["action"] == "answer"


def test_lines():
    """적용 전에 보이는 글이 실제로 할 일과 같다."""
    label = {"bass": "베이스", "drums": "드럼", "synth": "신스"}.get
    line = lambda *s: A.step_line(act(*s, voices={"gm0": "피아노"})["do"][0], label)  # noqa: E731
    assert line({"cmd": "part", "how": "copy", "range": {"from_bar": 1, "to_bar": 4}, "to": {"bar": 33}}) == "1마디~4마디: 복사해 붙이기 → 33마디 · 곡 전체"
    assert line({"cmd": "part", "how": "cut", "tracks": ["drums"], "range": {"from_sec": 10, "to_sec": 20}}) == "드럼 0:10.0~0:20.0: 소리 비우기"
    assert line({"cmd": "notes", "how": "pitch", "tracks": ["bass"], "value": -12}) == "베이스 음: 높이 바꾸기 -12반음"
    assert line({"cmd": "voice", "tracks": ["synth"], "voice": "피아노"}) == "신스: 소리를 피아노(으)로" and line({"cmd": "voice", "tracks": ["synth"], "voice": "원래"}) == "신스: 원래 소리로"
    assert line({"cmd": "fx", "tracks": ["bass"], "kind": "reverb", "amount": "끄기"}) == "베이스: 울림(리버브) 끄기"
    for how in A.MAKES:
        assert line({"cmd": "make", "how": how})
    for how in A.BEATS:
        assert line({"cmd": "beats", "how": how, "value": 3})


def test_split():
    """트랙 더 나누기는 PC가 바로 하고, 나머지 일은 새 화면에 넘긴다. 나누지 못하면 까닭을 적고 나머지도 하지 않는다."""
    fresh_songs()
    st = app.do_reopen(SONGS[0])[0]
    size = 4 + app.N_EDIT + 2 + app.MAX_TRACKS * 5 + app.N_PLAN + 10 + 1

    def ask(*do):
        app.chat_interpret = lambda msg, ctx, history: normalize_action({"action": "do", "reply": "", "do": list(do)}, ctx["tracks"], (), ctx["current"], ctx["voices"], ctx["fx"])
        h, pending, _, go, _ = app.do_chat_send("?", [], st, None, None, *[0, 0, 0, 0, 0, 1, app.LEVELS[0], "wav"], *[0, 0, False, False] * app.MAX_TRACKS)
        assert go["visible"] and app.do_chat_todo(pending)[0] == app.gr.skip()  # 적용을 누르기 전에는 아무것도 하지 않는다
        return h, pending
    h, pending = ask({"cmd": "split", "track": "synth", "way": "similar"}, {"cmd": "open", "where": "sheet"})
    assert "신스: 더 나누기 (비슷한 소리끼리)" in h[-1]["content"]
    was, out = list(st["stems"]), app.do_chat_apply(pending, h, st, None)
    now = out[4 + app.N_EDIT]
    todo, left = app.do_chat_todo(out[1])
    assert len(out) == size and len(now["stems"]) > len(was) and "bass" in now["stems"], (len(out), size, list(now["stems"]))
    assert json.loads(todo)["steps"] == [{"cmd": "open", "where": "sheet"}] and left == {} and "✅" in out[0][-1]["content"]
    h, pending = ask({"cmd": "split", "track": "bass", "way": "join"}, {"cmd": "open", "where": "sheet"})
    out = app.do_chat_apply(pending, h, now, None)
    assert len(out) == size and "⚠️" in out[0][-1]["content"] and out[1] == {}, out[0][-1]


def test_task():
    """맡긴 일은 적용을 기다리지 않고 바로 하고, 잰 값과 앞뒤 소리를 대화에 적는다. 안 된 것은 까닭을 적고 뒤의 일도 하지 않는다."""
    import test_tasks as K
    from tracktool import score, separate, session
    fresh_songs()
    st = app.do_reopen(SONGS[0])[0]
    real = separate.find_in
    size = 4 + app.N_EDIT + 2 + app.MAX_TRACKS * 5 + app.N_PLAN + 10 + 2

    def say(msg, *do):
        app.chat_interpret = lambda m, ctx, history: normalize_action({"action": "do", "reply": "해 볼게요.", "do": list(do)}, ctx["tracks"], (), ctx["current"], ctx["voices"], ctx["fx"])
        h, pending, _, go, _ = app.do_chat_send(msg, [], st, None, None, *[0, 0, 0, 0, 0, 1, app.LEVELS[0], "wav"], *[0, 0, False, False] * app.MAX_TRACKS)
        assert not go["visible"] and app.do_chat_todo(pending)[0] == app.gr.skip()
        out = app.do_chat_auto(pending, h, st, None)
        assert len(out) == size, (len(out), size)
        return out, out[0][-1]["content"]
    from tracktool import tasks

    class Ear(K.HighIsVoice):
        names, over = ["bass", "synth", "drums"], 200   # 신스(330Hz)를 베이스로 듣는다
    tasks.find_in = lambda path, want, device, tick, model=None: real(path, want, "cpu", tick, Ear())
    look, open_it = {"cmd": "give", "from": ["synth"], "to": "bass"}, {"cmd": "open", "where": "sheet"}
    try:
        out, text = say("신스에 섞인 베이스를 베이스로", look, open_it)
        assert "✅" in text and "되돌려" in text and "음표 " in text, text
        assert json.loads(app.do_chat_todo(out[1])[0])["steps"] == [open_it]   # 나머지는 새 화면이 이어서 한다
        assert {n["t"] for n in score.load_score(st["stems"], st["dir"])["notes"]} == {"bass"}
        out, text = say("신스에 섞인 베이스를 베이스로", look, open_it)   # 이제 신스에는 소리가 없다
        assert "⚠️" in text and "찾지 못했어요" in text and out[1] == {}, text
        score.undo(st["stems"], st["dir"])
        out, _ = say("베이스가 시끄러워", {"cmd": "balance", "how": "fix", "want": ["bass_down"]})
        gain = session.values(st["dir"], st["stems"])["bass"]["gain"]
        said = " ".join(x["content"] for x in out[0] if isinstance(x["content"], str))
        files = [x["content"]["path"] for x in out[0] if isinstance(x["content"], dict)]
        assert gain < -1 and len(files) == 2 and all(Path(f).is_file() for f in files) and "베이스가 과함 →" in said, (gain, said)
        before = session.values(st["dir"], st["stems"])
        out, text = say("어디가 문제야", {"cmd": "balance", "how": "tell", "want": []})
        assert session.values(st["dir"], st["stems"]) == before and "🔎" in text, text
        assert app.do_chat_auto({"action": "do", "do": []}, [], st, None)[0] == app.gr.skip()
        session.step(st["stems"], st["dir"])   # 한 번 되돌리면 처음 값(다음 시험도 같은 곡을 쓴다)
        assert session.values(st["dir"], st["stems"])["bass"]["gain"] == 0
    finally:
        tasks.find_in = real


def test_screen():
    """말로 시킨 일이 화면에서 정말로 되고, 결과가 대화에 적힌다."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    fresh_songs()
    queue: list = []

    def fake(msg, ctx, history):
        return normalize_action({"action": "do", "reply": "할게요. 적용을 누르면 반영돼요.", "do": queue.pop(0)}, ctx["tracks"], (), ctx["current"], ctx["voices"], ctx["fx"])
    app.chat_interpret = fake
    exe, port, shots = os.environ.get("TRACKTOOL_CHROMIUM"), _port(), os.environ.get("TRACKTOOL_SHOTS")
    from tracktool.mobile import CSS, HEAD
    from tracktool.score import load_score
    demo = app.build().queue()
    demo.launch(server_name="127.0.0.1", server_port=port, css=CSS, head=HEAD, prevent_thread_lock=True, inbrowser=False, allowed_paths=[str(T.TMP)])
    try:
        with sync_playwright() as p:
            try:
                b = p.chromium.launch(**({"executable_path": exe} if exe else {}))
            except Exception as e:  # noqa: BLE001
                print(f"건너뜀: 크로미엄을 띄우지 못함 ({str(e)[:80]})")
                return
            errors = []
            pg = b.new_context(viewport={"width": 1400, "height": 900}, locale="ko-KR", color_scheme="dark").new_page()
            pg.set_default_timeout(20000)
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/?__theme=dark")
            row = f'#tt-joblist .tt-jrow[data-job="{SONGS[0]}"]'
            pg.wait_for_selector(row, timeout=60000)
            pg.wait_for_timeout(500)
            pg.dblclick(f"{row} .tt-jtext")
            pg.wait_for_selector(".tt-daw .tt-lcd", state="visible", timeout=60000)
            pg.wait_for_timeout(700)
            here = T.TMP / SONGS[0]

            def score():
                return load_score(app.session and {k: str(p) for k, p in stems().items()}, here)

            def stems():
                return {t: here / "stems" / f"{t}.wav" for t in json.loads(pg.evaluate("JSON.stringify(window.ttApp.conf.tracks)"))}

            def say(*do, apply=True):
                """시키고 끝날 때까지 기다려 결과 글을 돌려준다."""
                if not pg.locator("#tt-chat-box").is_visible():
                    pg.evaluate("document.querySelector('.tt-daw [data-a=schat]').click()")
                told = pg.evaluate(SAID)
                queue.append(list(do))
                x = pg.locator("#tt-chat-box textarea, #tt-chat-box input").first
                x.fill("해 줘")
                x.press("Enter")
                if apply:
                    pg.wait_for_selector("#tt-chat-apply", state="visible")
                    pg.click("#tt-chat-apply")
                end = time.time() + 40
                while time.time() < end and pg.evaluate(SAID) == told:
                    pg.wait_for_timeout(100)
                assert pg.evaluate(SAID) != told, "결과가 오지 않음: " + pg.inner_text("#tt-chat")[-300:]
                done = json.loads(pg.evaluate(SAID))["done"]
                print(f"  {time.time() - end + 40:4.1f}초", [(r["line"], r.get("err", "")) for r in done], flush=True)
                pg.wait_for_timeout(500)
                talk = pg.inner_text("#tt-chat")  # 대화에도 글자 그대로 적힌다
                assert all(r["line"] in talk and r.get("err", "") in talk for r in done), (done, talk[-400:])
                return "\n".join(("⚠️ " if r.get("err") else "✅ ") + r["line"] + " " + r.get("err", "") for r in done)
            knob = lambda q: pg.evaluate(f"document.querySelector('{q}').value")  # noqa: E731

            # 효과와 볼륨을 함께: PC에 저장된 값까지
            said = say({"cmd": "mix", "tracks": ["bass"], "gain_change_db": -4}, {"cmd": "fx", "tracks": ["bass"], "kind": "reverb", "amount": "보통"})
            pg.wait_for_timeout(1200)
            kept = app.session.values(here, stems())["bass"]
            assert said.count("✅") == 2 and kept["gain"] == -4 and kept["fx"] == {"verb": .3}, (said, kept)
            # 더 세게: 지금 값에서
            say({"cmd": "fx", "tracks": ["bass"], "kind": "reverb", "amount": "더"})
            pg.wait_for_timeout(1000)
            assert app.session.values(here, stems())["bass"]["fx"] == {"verb": .45}
            # 되돌리기는 묻지 않고 바로
            said = say({"cmd": "history", "how": "undo"}, apply=False)
            pg.wait_for_timeout(600)
            assert "✅" in said and app.session.values(here, stems())["bass"]["fx"] == {"verb": .3}, said
            # 박자: 화면이 새로 그려진 뒤 다음 일(악보 열기)을 잇는다
            was = len(score()["beats"])
            said = say({"cmd": "beats", "how": "double"}, {"cmd": "open", "where": "sheet"})
            assert said.count("✅") == 2 and len(score()["beats"]) >= 2 * was - 1, (said, was, len(score()["beats"]))
            assert pg.evaluate("document.querySelector('.tt-daw').dataset.low") == "sheet"
            say({"cmd": "history", "how": "undo"}, apply=False)
            assert len(score()["beats"]) == was
            # 음표: 신스만 반 박 뒤로
            at = lambda t: [n["p"] for n in score()["notes"] if n["t"] == t]  # noqa: E731
            low = at("synth")
            said = say({"cmd": "notes", "how": "pitch", "tracks": ["synth"], "value": -2})  # 시험 곡의 음은 너무 짧아 PC가 거절한다
            assert low and at("synth") == low and said.endswith("(음표 6개) 이 음은 너무 짧거나 작아서 높이나 길이를 바꿀 수 없어요. 위치와 세기는 바꿀 수 있어요."), said
            when = lambda: [round(n["s"], 2) for n in score()["notes"] if n["t"] == "synth"]  # noqa: E731
            had = when()
            said = say({"cmd": "notes", "how": "shift", "tracks": ["synth"], "value": .5})
            assert "✅" in said and when() == [round(x + .25, 2) for x in had], (said, had, when())
            # 초로 고른 음만 지우기(0초와 0.5초의 두 음). 음표가 없는 트랙은 까닭을 말한다
            said = say({"cmd": "notes", "how": "erase", "tracks": ["synth"], "range": {"from_sec": 0, "to_sec": 1}})
            assert "음표 2개" in said and at("synth") == low[2:], (said, at("synth"))
            assert "음표가 없어요" in say({"cmd": "notes", "how": "snap", "tracks": ["bass"]})
            assert "음표가 없는 트랙" in say({"cmd": "voice", "tracks": ["bass"], "voice": "피아노"})
            # 악기, 화음(마디로 고른 자리), 박자, 표시
            said = say({"cmd": "voice", "tracks": ["synth"], "voice": "피아노"}, {"cmd": "chord", "name": "Dm7", "range": {"from_bar": 2, "to_bar": 2}})
            new, bar2 = score(), score()["beats"][1 + 4]
            assert said.count("✅") == 2 and app.session.values(here, stems())["synth"]["voice"] and any(c["n"] == "Dm7" and abs(c["s"] - bar2) < .02 and abs(c["e"] - bar2 - 2) < .02 for c in new["chords"]), (said, new["chords"])
            said = say({"cmd": "make", "how": "mark", "name": "후렴"}, {"cmd": "beats", "how": "meter", "value": 3})
            assert said.count("✅") == 2 and score()["meter"] == 3 and [m["n"] for m in score()["marks"]] == ["후렴"], said
            # 없는 자리는 까닭을 말하고, 뒤의 일도 하지 않는다
            said = say({"cmd": "part", "how": "cut", "range": {"from_bar": 900, "to_bar": 901}}, {"cmd": "track", "how": "copy", "tracks": ["bass"]})
            assert said.count("⚠️") == 2 and "끝나요" in said and "앞의 일" in said, said
            # 구간 빼기: 곡이 그만큼 짧아진다
            long = score()["seconds"]
            said = say({"cmd": "part", "how": "cut", "range": {"from_sec": 2, "to_sec": 4}})
            assert "✅" in said and abs(long - 2 - score()["seconds"]) < .06, (said, long, score()["seconds"])
            # 트랙 이름과 복제: 트랙 수가 바뀌는 일도 차례로
            many = len(stems())
            said = say({"cmd": "track", "how": "rename", "tracks": ["bass"], "name": "저음 <b>"}, {"cmd": "track", "how": "copy", "tracks": ["bass"]})
            assert said.count("✅") == 2 and len(stems()) == many + 1, said
            assert app.session.load(here)["names"]["bass"] == "저음 <b>"
            new = next(t for t in stems() if t not in ("bass", "synth"))
            said = say({"cmd": "track", "how": "delete", "tracks": [new]})
            assert "✅" in said and len(stems()) == many, said
            # 반복해서 듣기
            said = say({"cmd": "play", "how": "loop", "range": {"from_sec": 1, "to_sec": 3}}, apply=False)
            assert "✅" in said and pg.get_attribute(".tt-daw [data-a=loop]", "aria-pressed") == "true", said
            say({"cmd": "play", "how": "pause"}, apply=False)
            if shots:
                pg.screenshot(path=f"{shots}/ai_app.png")
            # 내보내기 단추까지 누른다
            said = say({"cmd": "make", "how": "export", "format": "mp3"})
            assert "✅" in said, said
            end = time.time() + 60
            while time.time() < end and not list(here.rglob("*.mp3")):
                pg.wait_for_timeout(300)
            assert [x for x in here.rglob("*.mp3") if "export" in str(x) or "완성" in x.name or "mix" in x.name.lower()] or list(here.rglob("*.mp3")), "내보낸 mp3가 없음"
            assert knob("#tt-ai-do textarea, #tt-ai-do input") and not errors, errors
            b.close()
    finally:
        demo.close()


if __name__ == "__main__":
    for f in (test_guide, test_schema, test_steps, test_lines, test_split, test_task, test_screen):
        f()
        print("통과:", f.__name__)
