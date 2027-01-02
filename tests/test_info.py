"""곡 정보: 악보에서 고른 트랙을 보고, 빠르기·박자·조는 악보의 값으로 보여 준다. python tests/test_info.py"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402

app, SONGS = T.app, T.SONGS


def ask(song, *tracks):
    return json.dumps({"dir": song, "tracks": tracks, "loop": None})


def cards(page):
    return {k: (v, w) for k, v, w in re.findall(r"<div><small>(.*?)</small><b>(.*?)</b><small>(.*?)</small></div>", page)}


def refused(f, word):
    try:
        f()
    except app.gr.Error as e:
        assert word in str(e), e
        return
    raise AssertionError("거절하지 않음: " + word)


def test_cards():
    T.make_songs()
    st = app.do_reopen(SONGS[0])[0]
    title, page, table, more, spec = app.do_analyze(st, ask(SONGS[0]))
    c = cards(page)
    assert "원곡" in title and c["빠르기"] == ("120.0 BPM", "악보") and c["박자"] == ("4/4", "악보") and c["조"] == ("C 장조 → F# 단조", "악보"), c
    assert c["길이"][0] == "0:20.0" and "음표" not in c and "추정" in table and spec["visible"]
    title, page, *_ = app.do_analyze(st, ask(SONGS[0], "synth"))
    c = cards(page)
    assert "신스" in title and c["음표"] == ("6개", "C4 ~ F4") and "빠르기" not in c and c["쉬는 시간"][0] == "0%", c
    assert c["가장 큰 순간"][0] == "-20.0 dB" and c["평균 크기"][0] == "-23.0 dB", c  # 크기 0.1인 사인
    app.session.describe(st["dir"], "names", {"synth": "<img src=x>*a*"})
    title, _, table, *_ = app.do_analyze(st, ask(SONGS[0], "synth"))
    assert all("<img" not in x and "&lt;img src=x&gt;\\*a\\*" in x for x in (title, table)), title
    st = app.do_reopen(SONGS[1])[0]
    assert cards(app.do_analyze(st, ask(SONGS[1]))[1])["박자"] == ("3/4", "악보")
    refused(lambda: app.do_analyze(st, ask(SONGS[1], "synth", "bass")), "하나만")
    refused(lambda: app.do_analyze(st, ask(SONGS[0])), "곡이 바뀌었어요")
    refused(lambda: app.do_analyze(st, "null"), "새로고침")
    # 악보가 없으면 소리로 추정했다고 적는다
    r = app.analyze(next(iter(st["stems"].values())))
    assert cards(app._info_cards(r, None))["조"][1] == "소리로 추정"


def test_screen():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    T.make_songs()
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
            pg.set_default_timeout(15000)
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/?__theme=dark")
            row = f'#tt-joblist .tt-jrow[data-job="{SONGS[0]}"]'
            pg.wait_for_selector(row, timeout=60000)
            pg.wait_for_timeout(500)
            pg.dblclick(f"{row} .tt-jtext")
            pg.wait_for_selector(".tt-score .tt-lcd", state="visible", timeout=60000)
            pg.locator("[role=tab]", has_text="곡 정보").click()
            pg.click("#tt-info-go")
            pg.locator("#tt-info", has_text="120.0 BPM").wait_for()
            assert "원곡" in pg.locator("#tt-info-title").inner_text()
            if shots:
                Path(shots).mkdir(parents=True, exist_ok=True)
                pg.locator("#tt-info").scroll_into_view_if_needed()
                pg.screenshot(path=f"{shots}/08_곡정보.png")
            pg.get_by_role("button", name="자세히").click()  # 접혀 있는 동안 온 내용도 보인다
            pg.get_by_text("무음 비율").wait_for()
            pg.locator(".tt-nm").nth(0).click()
            name = pg.locator(".tt-nm").nth(0).text_content()
            pg.click("#tt-info-go")
            pg.locator("#tt-info-title", has_text=name).wait_for()
            assert pg.locator("#tt-info", has_text="쉬는 시간").count() == 1
            # 다른 곡을 열면 앞 곡의 정보가 지워진다
            pg.locator("[role=tab]", has_text="곡 열기").click()
            pg.dblclick(f'#tt-joblist .tt-jrow[data-job="{SONGS[1]}"] .tt-jtext')
            pg.wait_for_function("() => !document.querySelector('#tt-info .tt-cards2')")
            pg.locator("[role=tab]", has_text="곡 정보").click()
            assert pg.get_by_text("무음 비율").count() == 0
            pg.click("#tt-info-go")
            pg.locator("#tt-info", has_text="3/4").wait_for()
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
