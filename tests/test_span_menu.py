"""편집 화면 위쪽 줄의 오른쪽 클릭 메뉴: 화음 칸, 마디 줄, 반복 구간.

python tests/test_span_menu.py   브라우저 시험이라 playwright가 없으면 건너뛴다. 화면만이 아니라 저장된 score.json까지 본다."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402

app, TMP, SONGS = T.app, T.TMP, T.SONGS


def test_span_menu():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    T.make_songs()
    f = next((TMP / SONGS[0]).rglob("score.json"))  # '기본' 화음은 이웃한 Am7과 Am을 한 칸으로 합쳐 보인다
    d = json.loads(f.read_text(encoding="utf-8"))
    d["chords"] = [{"s": 0., "e": 4., "n": "C"}, {"s": 4., "e": 7., "n": "Am7"}, {"s": 7., "e": 10., "n": "Am"}, {"s": 10., "e": 20., "n": "F#m7b5"}]
    d["easy"] = [{"s": 0., "e": 4., "n": "C"}, {"s": 4., "e": 10., "n": "Am"}, {"s": 10., "e": 20., "n": "F#dim"}]
    f.write_text(json.dumps(d), encoding="utf-8")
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

            def page(song, w=1400, h=900, touch=False):
                pg = b.new_context(viewport={"width": w, "height": h}, has_touch=touch, is_mobile=touch, locale="ko-KR", color_scheme="dark").new_page()
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(f"http://127.0.0.1:{port}/?__theme=dark")
                row = f'#tt-joblist .tt-jrow[data-job="{song}"]'
                pg.wait_for_selector(row, timeout=60000)
                pg.wait_for_timeout(400)
                pg.dblclick(f"{row} .tt-jtext")
                pg.wait_for_selector(".tt-score .tt-lcd", state="visible", timeout=60000)
                pg.wait_for_timeout(600)
                return pg

            # 위쪽 줄의 오른쪽 클릭: 화음 칸, 마디 줄, 반복 구간. 저장된 것까지 본다
            pg = page(SONGS[0])
            pg.song = SONGS[0]

            def head_menu(t, y):
                if pg.evaluate("document.querySelector('.tt-daw').dataset.side"):  # 옆 칸이 열려 있으면 뒤쪽 시간이 가려진다
                    pg.click("[data-a=sideshut]:visible")
                    pg.wait_for_timeout(200)
                r = pg.evaluate("t => { const c = document.querySelector('.tt-roll'); c.scrollLeft = t / 20 * document.querySelector('.tt-space').offsetWidth - c.clientWidth / 2; const r = c.getBoundingClientRect(); return [r.left - c.scrollLeft, r.top, document.querySelector('.tt-space').offsetWidth]; }", t)
                pg.mouse.click(r[0] + t / 20 * r[2], r[1] + y, button="right")
                pg.wait_for_timeout(200)
                return pg.evaluate("document.querySelector('.tt-menu').hidden ? null : [...document.querySelector('.tt-menu').children].map(x => x.textContent)")

            def saved():
                return json.loads(next((TMP / SONGS[0]).rglob("score.json")).read_text(encoding="utf-8"))

            def until(ok, what):
                end = time.time() + 25
                while time.time() < end and not ok(saved()):
                    pg.wait_for_timeout(150)
                assert ok(saved()), what
                pg.wait_for_function("() => { const r = document.querySelector('.tt-daw'); return r && r.querySelector('.tt-lcd') && !r.classList.contains('tt-busy'); }", timeout=20000)
                pg.wait_for_timeout(500)
            got = head_menu(6, 26)
            assert got == ["Am 화음 고치기", "화음 없음으로", "이 화음 반복해 듣기"], got
            pg.click(".tt-menu button:nth-child(1)")
            pg.wait_for_timeout(300)
            assert pg.evaluate("[document.querySelector('[data-root]').value, document.querySelector('[data-shape]').value]") == ["A", "m"]
            pg.evaluate("document.querySelector('.tt-top').scrollIntoView({block: 'center'})")
            head_menu(6, 26)
            pg.click(".tt-menu button:nth-child(3)")
            pg.wait_for_timeout(400)
            assert pg.evaluate("[document.querySelector('[data-a=loop]').getAttribute('aria-pressed'), document.querySelector('.tt-range').textContent.split(' (')[0]]") == ["true", "0:04.0 ~ 0:10.0"]
            got = head_menu(6, 7)
            assert got == ["빼고 당겨 붙이기 (곡 전체)", "바로 뒤에 한 번 더 (곡 전체)", "복사 (곡 전체)", "오려 두기 (곡 전체)", "이 구간만 내보내기로 정하기", "반복 끄기C"], got  # C는 단축키
            pg.click(".tt-menu [data-a=loop]:visible")
            pg.wait_for_timeout(300)
            assert pg.evaluate("document.querySelector('[data-a=loop]').getAttribute('aria-pressed')") == "false"
            # 한 칸에 진짜 화음이 하나면 그 화음(F#m7b5)을 고른다
            assert head_menu(12, 26)[0] == "F#dim 화음 고치기"
            pg.click(".tt-menu button:nth-child(1)")
            pg.wait_for_timeout(300)
            assert pg.evaluate("[document.querySelector('[data-root]').value, document.querySelector('[data-shape]').value]") == ["F#", "m7b5"]
            pg.evaluate("document.querySelector('.tt-top').scrollIntoView({block: 'center'})")
            # 반복하는 중에 구간 밖을 눌러도 누른 자리에 표시가 달린다(반복 시작이 아니라)
            head_menu(6, 26)
            pg.click(".tt-menu button:nth-child(3)")
            pg.wait_for_timeout(400)
            head_menu(14.1, 7)
            pg.click(".tt-menu button:nth-child(3)")
            until(lambda s: bool(s.get("marks")), "표시가 저장되지 않음")
            assert abs(saved()["marks"][0]["s"] - 14) < .3, saved()["marks"]
            head_menu(14.2, 7)
            pg.click(".tt-menu button:last-child")
            until(lambda s: not s.get("marks"), "표시가 지워지지 않음")
            if pg.evaluate("document.querySelector('[data-a=loop]').getAttribute('aria-pressed')") == "true":
                pg.click("[data-a=loop]:visible")
            got = head_menu(8.6, 7)
            assert got == ["여기부터 재생", "이 마디부터 네 마디 반복", "여기에 표시 달기"], got
            pg.click(".tt-menu button:nth-child(3)")
            until(lambda s: len(s.get("marks") or []) == 1 and abs(s["marks"][0]["s"] - 8.5) < .3, "표시가 저장되지 않음")
            got = head_menu(saved()["marks"][0]["s"] + .2, 7)
            assert got[-1] == "'표시 1' 표시 지우기", got
            pg.click(".tt-menu button:last-child")
            until(lambda s: not s.get("marks"), "표시가 지워지지 않음")
            head_menu(6, 26)
            pg.click(".tt-menu [data-a=cnone]:visible")
            until(lambda s: not any(4 <= c["s"] < 10 for c in s["chords"]), "화음이 지워지지 않음")
            pg.context.close()
            assert not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
