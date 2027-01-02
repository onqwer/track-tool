"""AI 대화가 바꿀 값을 '지금 → 바뀐 뒤'로 보여 주기. 진짜 AI는 부르지 않는다. python tests/test_chat_card.py"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402
from tracktool.ai_chat import changes, describe  # noqa: E402

app, SONGS = T.app, T.SONGS
app.unload_model = lambda: None
REST = [0, 0, 0, 0, 0, 1, app.LEVELS[0], "wav"]


def edit(**e):
    return {"action": "edit", "reply": "", "edit": {"tracks": {}, **e}}


def test_relative():
    """'올려·내려'는 AI가 바꿀 양만 읽고, 지금 값에 더하는 계산은 앱이 한다."""
    from tracktool.ai_chat import normalize_action
    now = {"tracks": {"bass": {"gain_db": -2}, "synth": {"gain_db": 11}}, "semitones": 1}

    def got(e, now=now):
        return normalize_action({"action": "edit", "reply": "", "edit": e}, ["bass", "synth"], (), now)["edit"]
    assert got({"tracks": {"베이스": {"gain_change_db": 3}}})["tracks"] == {"bass": {"gain_db": 1.0}}
    assert got({"tracks": {"bass": {"gain_change_db": -3}, "synth": {"gain_change_db": 6}}})["tracks"] == {"bass": {"gain_db": -5.0}, "synth": {"gain_db": 12.0}}
    assert got({"tracks": {"bass": {"gain_db": 0}}})["tracks"] == {"bass": {"gain_db": 0.0}}  # 값을 정해 말한 것
    assert got({"semitones_change": 2})["semitones"] == 3 and got({"semitones_change": -1})["semitones"] == 0 and got({"semitones": 5})["semitones"] == 5
    assert got({"tracks": {"bass": {"gain_change_db": 3}}}, None)["tracks"] == {"bass": {"gain_db": 3.0}}

    # '이것만'에 덧붙인 다른 트랙의 끄기는 뺀다. 함께 말한 다른 값은 남는다
    assert got({"tracks": {"bass": {"solo": True}, "synth": {"mute": True, "solo": False}}})["tracks"] == {"bass": {"solo": True}}
    assert got({"tracks": {"bass": {"solo": True}, "synth": {"mute": True, "pan": .5}}})["tracks"] == {"bass": {"solo": True}, "synth": {"pan": .5}}
    assert got({"tracks": {"synth": {"mute": True}}})["tracks"] == {"synth": {"mute": True}}


def test_pick_model():
    """이 PC에 있는 모델 가운데 가장 나은 것을 쓴다. 이름 하나만 찾다가 '모델이 없다'고 하지 않는다."""
    import os
    from tracktool import ai_edit
    best, last = ai_edit.MODELS[0], ai_edit.MODELS[-1]
    was = os.environ.pop("TRACKTOOL_OLLAMA_MODEL", None)
    try:
        assert ai_edit.pick_model([last]) == (last, True) and ai_edit.pick_model([last, "다른것:1b", best]) == (best, True)
        assert ai_edit.pick_model(["다른것:1b"]) == (best, False) and ai_edit.pick_model([]) == (best, False)
        os.environ["TRACKTOOL_OLLAMA_MODEL"] = "내모델"
        assert ai_edit.pick_model([best]) == ("내모델", False) and ai_edit.pick_model(["내모델:latest"]) == ("내모델:latest", True)
    finally:
        os.environ.pop("TRACKTOOL_OLLAMA_MODEL", None)
        if was:
            os.environ["TRACKTOOL_OLLAMA_MODEL"] = was
    from tracktool.ai_edit import MODELS
    bat = (Path(__file__).resolve().parents[1] / "install_ai.bat").read_text(encoding="utf-8")
    assert f"set MODEL={MODELS[0]}\n" in bat.replace("\r", ""), "install_ai.bat이 받는 모델과 앱이 먼저 찾는 모델이 다름"


def test_changes():
    now = {"tracks": {"bass": {"gain_db": -2, "pan": 0, "mute": False, "solo": False}}, "start_sec": 0, "end_sec": 0, "fade_in_sec": 0,
           "fade_out_sec": 0, "semitones": 0, "tempo": 1, "normalize": "크게 (-10)", "format": "wav"}
    e = {"tracks": {"bass": {"gain_db": 1.0, "pan": -.3, "mute": False, "solo": True}}, "start_sec": 0, "end_sec": 75.5, "fade_out_sec": 3,
         "semitones": -2, "tempo": 1.25, "normalize": app.LEVELS[0], "format": "mp3"}
    assert changes(e, now, {"bass": "베|이스"}) == [
        ("베|이스 볼륨", "-2.0dB", "+1.0dB"), ("베|이스 좌우", "가운데", "왼쪽 30%"), ("베|이스 이것만", "아님", "이것만"), ("끝", "곡 끝까지", "1:15.5"),
        ("페이드 아웃", "0초", "3초"), ("높이", "+0반음", "-2반음"), ("빠르기", "1배", "1.25배"), ("완성본 음량", "크게 (-10)", app.LEVELS[0]), ("형식", "WAV 24비트", "MP3")]
    text = describe({"action": "edit", "edit": {**e, "ignored_tracks": ["플루트<b>"]}}, {"bass": "베|이스"}, now)
    assert "| 베\\|이스 볼륨 | -2.0dB | **+1.0dB** |" in text and "플루트&lt;b&gt;" in text
    assert changes({"tracks": {"bass": {"gain_db": -2}}}, now) == [] and "볼륨 +1.0dB" in describe({"action": "edit", "edit": e})


def test_send():
    T.make_songs()
    st = app.do_reopen(SONGS[0])[0]
    knobs = [-2, 0, False, False] * app.MAX_TRACKS

    def say(act):
        app.chat_interpret = lambda msg, ctx, history: act
        h, pending, _, go, _ = app.do_chat_send("?", [], st, None, None, *REST, *knobs)
        return h[-1]["content"], pending, go["visible"]
    text, pending, go = say(edit(tracks={"bass": {"gain_db": 1.0}}))
    assert "| 베이스 볼륨 | -2.0dB | **+1.0dB** |" in text and "적용" in text and pending and go
    text, pending, go = say(edit(tracks={"bass": {"gain_db": -2.0}}))
    assert "바꿀 것이 없어요" in text and not pending and not go
    # 완성본 음량: 맞춤이 여러 가지다. 표에 적은 것이 실제로 들어간다
    for was, want in ((app.LEVELS[2], True), (app.LEVELS[2], False), (app.LEVELS[1], True), (app.LEVELS[0], False)):
        app.chat_interpret = lambda msg, ctx, history: edit(normalize=want)  # noqa: B023
        h, pending, _, go, _ = app.do_chat_send("?", [], st, None, None, *REST[:6], was, "wav", *knobs)
        put = app.do_ai_apply(st, pending["edit"])[app.MAX_TRACKS * 4 + 6]["value"]
        assert go["visible"] and f"| 완성본 음량 | {was} | **{put}** |" in h[-1]["content"], (was, want, h[-1]["content"])
    assert "없어요" in say(edit(normalize=True))[0]
    # 사용자가 지은 이름이 표나 화면을 깨지 않는다
    app.session.describe(st["dir"], "names", {"bass": "<img src=x onerror=alert(1)>|*a*`b`"})
    text, pending, _ = say(edit(tracks={"bass": {"gain_db": 1.0}}))
    row = next(x for x in text.splitlines() if "볼륨" in x)
    assert "<img" not in row and "&lt;img" in row and "\\|\\*a\\*\\`b\\`" in row, row
    # 제안한 뒤 다른 곡을 열었으면 적용하지 않는다
    other = app.do_reopen(SONGS[1])[0]
    out = app.do_chat_apply(pending, [], other, None)
    assert "다른 곡" in out[0][-1]["content"] and all("value" not in u for u in out[4:4 + app.N_EDIT])
    out = app.do_chat_apply(pending, [], st, None)
    assert "적용했어요" in out[0][-1]["content"] and out[4]["value"] == 1.0 and len(out) == 4 + app.N_EDIT + 2 + app.MAX_TRACKS * 5 + app.N_PLAN + 10 + 1


def test_screen():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    T.make_songs()
    name, heard = "<img src=x onerror=alert(1)>|*a*`b`", []  # 이름은 어디서도 실행되거나 꾸며지지 않고 글자 그대로 보인다
    app.session.describe(T.TMP / SONGS[0], "names", {"bass": name})
    app.chat_interpret = lambda msg, ctx, history: (heard.append((msg, ctx["current"]["tracks"]["bass"]["gain_db"])), edit(tracks={"bass": {"gain_db": 3.0, "pan": .5}}))[1]
    exe, port, shots = os.environ.get("TRACKTOOL_CHROMIUM"), _port(), os.environ.get("TRACKTOOL_SHOTS")
    from tracktool.mobile import CSS, HEAD
    demo = app.build().queue()
    demo.launch(server_name="127.0.0.1", server_port=port, css=CSS, head=HEAD, prevent_thread_lock=True, inbrowser=False, allowed_paths=[str(T.TMP)])
    try:
        with sync_playwright() as p:
            try:
                b = p.chromium.launch(**({"executable_path": exe} if exe else {}))
            except Exception as e:  # noqa: BLE001  브라우저가 깔리지 않은 PC
                print(f"건너뜀: 크로미엄을 띄우지 못함 ({str(e)[:80]})")
                return
            errors = []
            pg = b.new_context(viewport={"width": 1400, "height": 900}, locale="ko-KR", color_scheme="dark").new_page()
            pg.set_default_timeout(12000)
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/?__theme=dark")
            row = f'#tt-joblist .tt-jrow[data-job="{SONGS[0]}"]'
            pg.wait_for_selector(row, timeout=60000)
            pg.wait_for_timeout(500)
            pg.dblclick(f"{row} .tt-jtext")
            pg.wait_for_selector(".tt-score .tt-lcd", state="visible", timeout=60000)
            pg.click("[data-a=schat]:visible")
            pg.locator(".tt-say").nth(1).click()  # 자주 쓰는 지시는 누르면 그대로 간다
            pg.wait_for_selector("#tt-chat table")
            cells = pg.evaluate("[...document.querySelectorAll('#tt-chat table tbody td')].map(x => x.textContent.trim())")
            assert cells == [f"{name} 볼륨", "+0.0dB", "+3.0dB", f"{name} 좌우", "가운데", "오른쪽 50%"], cells
            assert heard == [(app.CHAT_SAYS[1], 0)], heard
            pg.wait_for_selector("#tt-chat-apply", state="visible")
            above = pg.evaluate("document.querySelector('#tt-chat-apply').getBoundingClientRect().top < document.querySelector('#tt-chat-box').getBoundingClientRect().top")
            assert above
            if shots:
                Path(shots).mkdir(parents=True, exist_ok=True)
                pg.wait_for_timeout(400)
                pg.screenshot(path=f"{shots}/11_대화.png")
            pg.click("#tt-chat-apply")
            pg.wait_for_selector("#tt-chat-apply", state="hidden")
            pg.wait_for_timeout(1000)
            pg.locator(".tt-say").nth(1).click()  # 이제 지금 값이 3dB이다
            end = time.time() + 12
            while time.time() < end and len(heard) < 2:
                pg.wait_for_timeout(100)
            assert heard[1:] == [(app.CHAT_SAYS[1], 3)], heard
            pg.get_by_text("바꿀 것이 없어요").wait_for()
            assert not pg.locator("#tt-chat-apply").is_visible()
            pg.set_viewport_size({"width": 390, "height": 844})
            pg.wait_for_timeout(500)
            assert pg.evaluate("document.documentElement.scrollWidth - innerWidth") <= 1
            assert not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
