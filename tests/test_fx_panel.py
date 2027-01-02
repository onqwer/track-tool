"""효과 칸: 켜진 효과 목록, EQ 곡선(실제 소리 계산과 같은가), 점 끌기, 저장.

python tests/test_fx_panel.py   브라우저 시험이라 playwright가 없으면 건너뛴다."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402

from tracktool import effects, session  # noqa: E402

app, TMP, SONGS = T.app, T.TMP, T.SONGS


def test_fx_panel():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    T.make_songs()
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

            pg = page(SONGS[0])
            pg.click('.tt-heads .tt-nm:text-is("신스")')
            pg.evaluate("document.querySelector('.tt-fx').open = true")
            # 그린 곡선 = 소리를 만드는 필터의 응답. 여러 설정, 20Hz~20kHz
            from scipy.signal import sosfreqz
            hz = np.geomspace(20, 20000, 60)
            for f in ({"cut": 80}, {"low": 9}, {"low": -15}, {"mid": 12, "midf": 3000}, {"mid": -6}, {"high": 15}, {"cut": 400, "low": 4.5, "mid": -12, "midf": 200, "high": -7}):
                want = 20 * np.log10(np.abs(sosfreqz(effects.sections(f, 44100), worN=hz, fs=44100)[1]) + 1e-12)
                got = np.array(pg.evaluate("([f, hz]) => hz.map(x => ttEqDb(f, x))", [f, hz.tolist()]))
                assert np.abs(got - want).max() < 1e-3, (f, np.abs(got - want).max())
            assert pg.evaluate("ttEqDb({}, 1000)") == 0

            names = lambda: pg.evaluate("[...document.querySelectorAll('.tt-slots button')].map(b => b.textContent[0])")  # noqa: E731
            shown = lambda: pg.evaluate("[...document.querySelectorAll('.tt-knobs2 [data-f]')].filter(r => r.offsetParent).map(r => r.dataset.f)")  # noqa: E731
            val = lambda k: pg.evaluate(f"+document.querySelector('[data-f={k}]').value")  # noqa: E731
            assert names() == ["○"] * 4 and shown() == ["cut", "low", "mid", "midf", "high"]
            box = lambda: pg.evaluate("() => { const c = document.querySelector('.tt-eq'); c.scrollIntoView({block: 'center'}); const r = c.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }")  # noqa: E731

            def spot(f, d):
                x, y, w, h = box()
                return x + np.log(f / 20) / np.log(1000) * w, y + h / 2 - d / 18 * (h / 2 - 8)

            def drag(a, z):
                pg.mouse.move(*spot(*a)); pg.mouse.down(); pg.mouse.move(*spot(*z), steps=5); pg.mouse.up()

            drag((1000, 0), (3000, 9))
            assert abs(val("mid") - 9) <= .5 and abs(val("midf") - 3000) <= 50, (val("mid"), val("midf"))
            drag((120, 0), (600, -6))  # 저음·고음은 위아래로만
            assert abs(val("low") + 6) <= .5 and val("high") == 0
            drag((20.5, 0), (100, 0))
            assert abs(val("cut") - 100) <= 10, val("cut")
            drag((3000, 9), (19000, 18))  # 끝을 넘지 않는다
            assert (val("mid"), val("midf")) == (15, 6000)
            before = [val(k) for k in ("cut", "low", "mid", "midf", "high")]
            drag((400, 14), (400, -14))  # 점이 없는 곳은 아무 일도 없다
            assert before == [val(k) for k in ("cut", "low", "mid", "midf", "high")] and names() == ["●", "○", "○", "○"]
            # 다른 효과를 펼치고 켜고 끈다
            pg.click(".tt-slots button:nth-child(4)")
            assert shown() == ["verb", "tail"] and not pg.is_visible(".tt-eq")
            assert pg.is_disabled("[data-off='3']")
            pg.evaluate("() => { const r = document.querySelector('[data-f=verb]'); r.value = .5; r.oninput(); }")
            assert names() == ["●", "○", "○", "●"]
            # 켜진 것을 펼쳐 둔 글자도 읽힌다(대비 4.5 이상)
            pg.wait_for_timeout(500)  # 단추 색이 다 바뀐 뒤
            for i in (1, 2, 4):
                c = pg.evaluate("i => { const s = getComputedStyle(document.querySelector(`.tt-slots button:nth-child(${i})`)); return [s.color, s.backgroundColor].map(v => v.match(/[\\d.]+/g).slice(0, 3).map(Number)); }", i)
                lum = [sum(k * (v / 3294.6 if v <= 10 else ((v / 255 + .055) / 1.055) ** 2.4) for k, v in zip((.2126, .7152, .0722), x)) for x in c]
                assert (max(lum) + .05) / (min(lum) + .05) >= 4.5, (i, c)
            stem = lambda: next((v["fx"] for v in session.values(folder, stems).values() if v["fx"]), {})  # noqa: E731
            folder = next((TMP / SONGS[0]).rglob("score.json")).parent
            stems = {Path(f).stem: f for f in (TMP / SONGS[0]).rglob("*.wav")}
            for _ in range(60):
                if stem().get("verb"):
                    break
                pg.wait_for_timeout(250)
            assert stem() == {"cut": val("cut"), "low": val("low"), "mid": 15, "midf": 6000, "verb": .5}, stem()
            pg.click("[data-off='3']")
            assert names() == ["●", "○", "○", "○"] and val("verb") == 0 and val("mid") == 15
            # 두 트랙을 고르고 끌면 둘 다 같은 값으로 저장된다. 건드리지 않은 값은 트랙마다 그대로다
            other = pg.evaluate("[...document.querySelectorAll('.tt-heads .tt-nm')].findIndex(b => b.textContent !== '신스')")
            pg.click(f".tt-heads .tt-nm >> nth={other}", modifiers=["Control"])
            pg.click(".tt-slots button:nth-child(1)")
            drag((8000, 0), (8000, 10))
            for _ in range(60):
                two = [v["fx"] for v in session.values(folder, stems).values() if v["fx"].get("high")]
                if len(two) == 2:
                    break
                pg.wait_for_timeout(250)
            assert len(two) == 2 and two[0]["high"] == two[1]["high"] and sorted(f.get("mid", 0) for f in two) == [0, 15], two
            # 폴드8 안쪽 화면의 손가락: 점을 끌 수 있고 넘치지 않는다
            pg = page(SONGS[1], 555, 876, True)
            pg.click(".tt-heads .tt-nm >> nth=0")
            pg.evaluate("document.querySelector('.tt-fx').open = true")
            x, y = spot(8000, 0)
            far = spot(8000, 12)[1]
            cdp = pg.context.new_cdp_session(pg)
            send = lambda k, *pt: cdp.send("Input.dispatchTouchEvent", {"type": k, "touchPoints": [{"x": float(pt[0]), "y": float(pt[1])}] if pt else []})  # noqa: E731
            send("touchStart", x, y)
            for q in range(1, 6):
                send("touchMove", x, y + (far - y) * q / 5)
            send("touchEnd")
            for _ in range(25):   # PC가 바쁘면 늦게 바뀐다
                if abs(val("high") - 12) <= 1:
                    break
                pg.wait_for_timeout(200)
            assert abs(val("high") - 12) <= 1, val("high")
            assert pg.evaluate("document.querySelector('.tt-adjust').scrollWidth <= document.querySelector('.tt-adjust').clientWidth")
            assert not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
