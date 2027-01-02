"""손가락 화면(폴드 접힘·펼침, 아이패드, 작은 폰): 누르는 것의 크기와 길게 눌러 여는 메뉴. python tests/test_touch.py"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402

app, SONGS = T.app, T.SONGS
SIZES = {"fold": (555, 876), "open": (812, 1088), "ipad": (1180, 820), "phone": (390, 844)}
# 화면에 보이는 누를 것 가운데 가로나 세로가 작은 것. 마디 줄 옆 '모두 고르기'는 줄 높이(46px)에 맞춰 40px이다
SMALL = """() => [...document.querySelectorAll('.tt-score button, .tt-score select, .tt-score summary, .tab-container button, label:has(> input[type=radio]), label:has(> input[type=checkbox])')].filter(x => {
  const r = x.getBoundingClientRect(), s = getComputedStyle(x); return r.width > 2 && r.height > 2 && s.visibility !== 'hidden' && x.offsetParent && x.checkVisibility() && !x.closest('.tt-corner') && (r.height < 47.5 || r.width < 44);
}).map(x => (x.dataset.a || x.dataset.k || x.textContent).slice(0, 16) + ' ' + Math.round(x.getBoundingClientRect().width) + 'x' + Math.round(x.getBoundingClientRect().height))"""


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
            for name, (w, h) in SIZES.items():
                c = b.new_context(viewport={"width": w, "height": h}, has_touch=True, is_mobile=True, locale="ko-KR", color_scheme="dark")
                pg, errors = c.new_page(), []
                pg.set_default_timeout(15000)
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(f"http://127.0.0.1:{port}/?__theme=dark")
                row = f'#tt-joblist .tt-jrow[data-job="{SONGS[0]}"]'
                pg.wait_for_selector(row, timeout=60000)
                pg.wait_for_timeout(500)
                pg.dblclick(f"{row} .tt-jtext")
                pg.wait_for_selector(".tt-score .tt-lcd", state="visible", timeout=60000)
                pg.wait_for_timeout(700)
                cdp = c.new_cdp_session(pg)

                def press(x, y, ms=700, to=None):
                    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
                    if to:
                        for i in range(1, 6):
                            cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x + (to[0] - x) * i / 5, "y": y + (to[1] - y) * i / 5}]})
                    pg.wait_for_timeout(ms)
                    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
                    pg.wait_for_timeout(300)

                def items():
                    return pg.locator(".tt-menu button").all_text_contents() if pg.locator(".tt-menu").is_visible() else []

                def over():
                    return pg.evaluate("document.documentElement.scrollWidth - innerWidth")

                # 옆 칸과 아래 칸을 하나씩 열어 본다. 누르는 것은 모두 48px이고 화면을 넘지 않는다
                show = lambda a: pg.evaluate("a => [...document.querySelectorAll(`.tt-daw [data-a=${a}]`)].find(x => x.getClientRects().length).click()", a)  # noqa: E731
                slim, slow = name in ("fold", "phone"), []
                for a in ("insp", "vtools", "sbeats", "swork", "schat", "vtracks", "vnotes", "lowsheet", "lowfx", "menus") if slim else ("sparts", "sbeats", "swork", "schat", "keys", "insp", "lowsheet", "lowfx", "lownotes"):
                    show(a)
                    pg.wait_for_timeout(350)
                    slow += [(a, x) for x in pg.evaluate(SMALL)] + ([(a, "넘침", over())] if over() > 1 else [])
                    if shots:
                        Path(shots).mkdir(parents=True, exist_ok=True)
                        pg.screenshot(path=f"{shots}/19_{name}_{a}.png")
                assert not slow, (name, slow)
                if slim:
                    show("menus")
                    show("vtracks")
                elif pg.evaluate("document.querySelector('.tt-daw').dataset.side"):
                    show("insp")
                pg.wait_for_timeout(200)
                if shots:
                    Path(shots).mkdir(parents=True, exist_ok=True)
                    pg.screenshot(path=f"{shots}/12_{name}_편집.png")
                # 곡 상태 칸은 긴 조와 화음(F# 단조, F#m7b5)에서도 잘리지 않는다
                pg.focus(".tt-roll")
                [pg.keyboard.press("ArrowRight") for _ in range(7)]  # 2초씩
                pg.wait_for_timeout(300)
                lcd = pg.evaluate("() => { const r = document.querySelector('.tt-daw').getBoundingClientRect(), x = [...document.querySelectorAll('.tt-lcd > *')].filter(e => e.offsetParent); return [x.map(e => e.textContent), Math.round(Math.max(...x.map(e => e.getBoundingClientRect().right)) - r.right)]; }")
                assert lcd[1] <= 0 and "F# 단조" in lcd[0], (name, lcd)
                pg.keyboard.press("Home")
                # 트랙 이름: 길게 누르면 메뉴. 손을 떼어도 남아 있고, 누른 것으로 치지 않는다
                nm = pg.locator(".tt-nm").nth(1)
                r = nm.bounding_box()
                mid = (r["x"] + r["width"] / 2, r["y"] + r["height"] / 2)
                press(*mid)
                assert items()[:2] == ["이것만 듣기", "끄기"] and nm.get_attribute("aria-checked") == "true", (name, items())
                if shots:
                    pg.screenshot(path=f"{shots}/12_{name}_메뉴.png")
                assert not pg.evaluate(SMALL), (name, pg.evaluate(SMALL))
                pg.locator(".tt-menu button").nth(1).tap()
                pg.wait_for_timeout(300)
                assert not items() and pg.locator(".tt-head1").nth(1).locator("[data-k=mute]").get_attribute("aria-pressed") == "true"
                pg.locator(".tt-head1").nth(1).locator("[data-k=mute]").tap()  # 저장되므로 다음 기기를 위해 되돌린다
                pg.wait_for_timeout(300)
                # 짧게 누르면 메뉴 없이 고르기만
                r2 = nm.bounding_box()
                press(r2["x"] + r2["width"] / 2, r2["y"] + r2["height"] / 2, ms=60)
                assert not items() and nm.get_attribute("aria-checked") == "false", (name, items(), nm.get_attribute("aria-checked"), r, r2)
                # 마디 줄: 메뉴가 열리고 재생 위치는 그대로. 밀면 메뉴 대신 재생 위치가 옮겨진다
                pg.evaluate("document.querySelector('.tt-daw').scrollIntoView()")
                pg.wait_for_timeout(200)
                cv = pg.locator(".tt-roll").bounding_box()
                top = pg.evaluate("([x, y]) => document.elementFromPoint(x, y)?.className", [cv["x"] + 120, cv["y"] + 6])
                assert top == "tt-ruler", (name, top, cv)
                at = lambda: pg.locator("audio").first.evaluate("a => a.currentTime")  # noqa: E731
                was = at()
                press(cv["x"] + 120, cv["y"] + 6)
                assert "여기부터 재생" in items() and at() == was, (name, items(), was, at())
                pg.locator(".tt-hint").first.tap()
                pg.wait_for_timeout(300)
                assert not items(), "메뉴 밖을 눌러도 닫히지 않음"
                press(cv["x"] + 60, cv["y"] + 6, to=(cv["x"] + 140, cv["y"] + 6))
                assert not items() and at() > was, (name, at())
                # 화음 칸
                press(cv["x"] + 40, cv["y"] + 26)
                assert any("화음 고치기" in x for x in items()), (name, items())
                pg.locator(".tt-hint").first.tap()
                # 음표: 고르지 않은 음도, 이미 고른 음도(떼면서 풀리지 않는다)
                note = pg.evaluate("""() => { const r = document.querySelector('.tt-roll canvas').getBoundingClientRect(), g = document.querySelector('.tt-roll canvas'), x = 8;
                  const h = document.querySelectorAll('.tt-head1')[1].getBoundingClientRect(), k = g.width / r.width, d = g.getContext('2d').getImageData(x * k, (h.top - r.top) * k, 1, h.height * k).data;
                  let best = 0, y = 0; for (let i = 0; i < d.length / 4; i++) { const v = d[i * 4 + 1] + d[i * 4 + 2]; if (v > best) { best = v; y = i; } } return [r.left + x, h.top + y / k + 1]; }""")
                for _ in range(2):
                    press(*note)
                    assert "같은 음 모두 고르기" in items() and "1" in pg.locator(".tt-picked").text_content(), (name, items(), note)
                    pg.keyboard.press("Escape")
                    pg.wait_for_timeout(200)
                    assert not items() and pg.locator(".tt-pick").is_visible(), name
                # 손동작 안내
                if not slim:
                    pg.locator("[data-a=keys]:visible").tap()
                    guide = pg.locator(".tt-shorts")
                    assert "길게 누르기" in guide.inner_text() and "Ctrl+Z" in guide.inner_text(), (name, guide.inner_text())
                    if shots:
                        pg.screenshot(path=f"{shots}/12_{name}_안내.png")
                assert over() <= 1 and not errors, (name, over(), errors)
                c.close()
                print("  ", name)
            b.close()
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
