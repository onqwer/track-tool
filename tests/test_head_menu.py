"""트랙 이름의 오른쪽 클릭 메뉴와 '끝나면 알림'. python tests/test_head_menu.py   playwright가 없으면 건너뛴다."""
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402
from tracktool import jobs  # noqa: E402
from tracktool import score as S  # noqa: E402

app, TMP, SONGS = T.app, T.TMP, T.SONGS
SPY = """window.ttDoneLong = 1500; window.told = [];
window.Notification = class { constructor(t, o) { told.push(o.body); } close() {} static requestPermission() { Notification.permission = "granted"; return Promise.resolve("granted"); } };
Notification.permission = "default"; window.seen = true; document.hasFocus = () => window.seen;"""


def test_screen():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    T.make_songs()
    d = TMP / SONGS[0]
    stems = lambda: app.do_reopen(SONGS[0])[0]["stems"]  # noqa: E731
    exe, port = os.environ.get("TRACKTOOL_CHROMIUM"), _port()
    from tracktool.mobile import CSS, HEAD
    demo = app.build().queue()
    demo.launch(server_name="127.0.0.1", server_port=port, css=CSS, head=HEAD, prevent_thread_lock=True, inbrowser=False, allowed_paths=[str(TMP)])
    try:
        with sync_playwright() as p:
            try:
                b = p.chromium.launch(**({"executable_path": exe} if exe else {}))
            except Exception as e:  # noqa: BLE001  브라우저가 깔리지 않은 PC
                print(f"건너뜀: 크로미엄을 띄우지 못함 ({str(e)[:80]})")
                return
            errors = []
            pg = b.new_context(viewport={"width": 1400, "height": 900}, locale="ko-KR", color_scheme="dark").new_page()
            pg.add_init_script(SPY)
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/?__theme=dark")
            row = f'#tt-joblist .tt-jrow[data-job="{SONGS[0]}"]'
            pg.wait_for_selector(row, timeout=60000)
            pg.wait_for_timeout(1500)

            # 끝나면 알림: 보고 있으면 알리지 않고, 보고 있지 않으면 제목과 알림으로, 돌아오면 제목이 처음대로
            plain = pg.title()

            def work(seconds, seen):
                pg.evaluate(f"window.seen = {str(seen).lower()}")
                t = threading.Thread(target=jobs.job("시험 일")(lambda: time.sleep(seconds)))
                t.start()
                while t.is_alive():
                    pg.wait_for_timeout(100)
                pg.wait_for_timeout(3000)
                got = pg.title(), pg.evaluate("told.splice(0)")
                pg.evaluate("window.seen = true; window.dispatchEvent(new Event('focus'))")
                assert pg.title() == plain
                return got
            bell = pg.locator(".tt-bell").first
            assert bell.is_visible() and bell.get_attribute("aria-pressed") == "false"
            title, told = work(4, False)
            assert "시험 일 완료" in title and told == [], (title, told)
            bell.click()
            pg.wait_for_timeout(300)
            assert bell.get_attribute("aria-pressed") == "true" and "켜짐" in bell.text_content()
            assert work(4, True) == (plain, [])
            title, told = work(4, False)
            assert len(told) == 1 and "시험 일 완료" in told[0], told
            assert work(.3, False) == (plain, [])  # 금방 끝난 일
            bell.click()
            pg.wait_for_timeout(300)
            assert bell.get_attribute("aria-pressed") == "false" and work(4, False)[1] == []

            # 트랙 이름의 오른쪽 클릭
            pg.dblclick(f"{row} .tt-jtext")
            pg.wait_for_selector(".tt-score .tt-lcd", state="visible", timeout=60000)
            pg.wait_for_timeout(600)
            items = lambda: pg.evaluate("document.querySelector('.tt-menu').hidden ? null : [...document.querySelector('.tt-menu').children].map(x => x.firstChild.textContent)")  # noqa: E731
            on = lambda: pg.evaluate("[...document.querySelectorAll('.tt-nm[aria-checked=true]')].map(x => x.textContent)")  # noqa: E731
            order = lambda: pg.evaluate("[...document.querySelectorAll('.tt-nm')].map(x => x.textContent)")  # noqa: E731

            def menu(i):
                pg.locator(".tt-head1 .tt-nm").nth(i).click(button="right")
                pg.wait_for_timeout(200)
                return items()

            def pick(text):
                pg.locator(".tt-menu button", has_text=text).first.click()
                pg.wait_for_timeout(300)

            def until(ok, what):
                end = time.time() + 30
                while time.time() < end and not ok():
                    pg.wait_for_timeout(200)
                assert ok(), what
                pg.wait_for_timeout(1800)
            names = order()
            assert len(names) == 2
            got = menu(1)
            assert on() == [names[1]] and got == ["이것만 듣기", "끄기", "복제", "위로", "아래로", "더 나누기·다시 분리…", "지우기…"], got
            pick("이것만 듣기")
            assert pg.locator('.tt-head1 [data-k="solo"]').nth(1).get_attribute("aria-pressed") == "true" and menu(1)[0] == "'이것만' 풀기"
            pick("풀기")
            menu(1)
            pick("더 나누기")
            pg.wait_for_timeout(1500)
            box = pg.locator("#tt-cut input").first
            assert box.is_visible() and box.input_value().startswith(names[1]), (box.input_value(), names)
            pg.evaluate("document.querySelector('.tt-top').scrollIntoView({block: 'center'})")
            menu(1)
            pick("위로")
            until(lambda: order() == names[::-1], "순서가 안 바뀜")
            menu(0)
            pick("복제")
            until(lambda: len(order()) == 3, "복제되지 않음")
            # 고른 것 여럿 가운데 하나를 누르면 모두에 쓰고, 지우기는 한 번 더 묻는다
            pg.evaluate("[...document.querySelectorAll('.tt-nm[aria-checked=true]')].forEach(x => x.click())")
            pg.locator(".tt-head1 .tt-nm").nth(0).click()
            pg.locator(".tt-head1 .tt-nm").nth(1).click(modifiers=["Control"])
            got = menu(1)
            assert "고른 트랙 2개 하나로 합치기" in got and got[-1] == "고른 트랙 2개 지우기…", got
            pick("지우기…")
            assert items() == ["고른 트랙 2개 지우기 (되돌릴 수 있음)", "그만두기"], items()
            pick("그만두기")
            assert len(order()) == 3 and items() is None
            pg.locator(".tt-head1 .tt-nm").nth(1).click()
            menu(0)
            pick("지우기…")
            pick("지우기 (되돌릴")
            until(lambda: len(order()) == 2, "지워지지 않음")
            s = S.load_score(stems(), d)
            assert s and len(stems()) == 2
            pg.click('[data-a="undo"]:visible')
            until(lambda: len(order()) == 3, "되돌려지지 않음")
            assert not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
