"""편집 화면(로직식 배치): 아래 편집 칸에서 음 고치기, 칸이 그대로 남는지, 트랙이 많은 곡, 기기별 배치. python tests/test_studio.py"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402

app, SONGS, MANY = T.app, T.SONGS, "트랙이 많은 곡"
# 이름: 너비, 높이, 손가락, 배치
VIEWS = {"PC": (1920, 1080, False, "pc"), "작은_PC": (1280, 720, False, "pc"), "아이패드_가로": (1180, 820, True, "pad"), "아이패드_세로": (820, 1180, True, "tall"),
         "폴드_접힘": (555, 876, True, "slim"), "폴드_펼침": (812, 1088, True, "tall"), "폴드_펼침_가로": (1088, 812, True, "pad"), "폰": (390, 844, True, "slim"),
         "폴드_접힘_가로": (876, 555, True, "slim"), "폰_가로": (844, 390, True, "slim")}


def many_song() -> None:
    sr = 22050
    d, t = T.TMP / MANY, np.arange(sr * 20) / sr
    names = ["vocals", "drums", "bass", "guitar", "synth", "strings", "brass", "flute", "organ", "harp", "cello", "violin", "piano", "other"]
    stems = {k: str(T.save_audio(np.stack([.05 * np.sin(2 * np.pi * (110 + 20 * i) * t)] * 2).astype("f4"), sr, d / "stems" / f"{k}.wav", "wav")) for i, k in enumerate(names)}
    T.S._save({"notes": [{"t": k, "s": i * .5, "e": i * .5 + .3, "p": 50 + j, "v": .8} for j, k in enumerate(names) for i in range(8)], "maybe": [], "peaks": {k: [50] * 400 for k in stems}, "seconds": 20,
               "beats": [i * .5 for i in range(40)], "bar": 0, "meter": 4, "chords": [], "easy": [], "tracks": names, "hits": 1, "ear": 9, "sung": 1, "beats_by": "시험", "beats_tried": 99}, stems, d)


def saved(song: str) -> dict:
    return json.loads(next((T.TMP / song).rglob("score.json")).read_text(encoding="utf-8"))


def notes(song: str) -> list[dict]:
    return [n for n in saved(song)["notes"] if n["t"] == "synth"]


# 아래 편집 칸에서 시각 t에 있는 음의 화면 자리(그 세로줄에서 가장 밝은 곳의 가운데)
NOTE = """t => { const c = document.querySelector('.tt-edroll canvas'), r = c.getBoundingClientRect(), k = c.width / r.width, px = document.querySelector('.tt-space').offsetWidth / D20, x = t * px - document.querySelector('.tt-edroll').scrollLeft;
  const d = c.getContext('2d').getImageData(Math.round(x * k), 0, 1, c.height - 70 * k).data, v = i => d[i * 4 + 1] + d[i * 4 + 2]; let best = 0; for (let i = 0; i < d.length / 4; i++) best = Math.max(best, v(i));
  const on = []; for (let i = 0; i < d.length / 4; i++) if (v(i) > best * .9) on.push(i); return [r.left + x, r.top + (on[0] + on[on.length - 1]) / 2 / k, px]; }""".replace("D20", "20")


def test_screen():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    T.make_songs()
    many_song()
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
            errors: list[str] = []

            def page(song, w, h, touch=False, theme="dark"):
                pg = b.new_context(viewport={"width": w, "height": h}, has_touch=touch, is_mobile=touch, locale="ko-KR", color_scheme=theme).new_page()
                pg.set_default_timeout(15000)
                pg.on("pageerror", lambda e: errors.append(f"{song} {w}x{h} {e}"))
                pg.goto(f"http://127.0.0.1:{port}/?__theme={theme}")
                enter(pg, song)
                return pg

            def enter(pg, song):
                row = f'#tt-joblist .tt-jrow[data-job="{song}"]'
                pg.wait_for_selector(row, timeout=60000)
                pg.wait_for_timeout(400)
                pg.dblclick(f"{row} .tt-jtext")
                pg.wait_for_selector(".tt-daw .tt-lcd", state="visible", timeout=60000)
                pg.wait_for_timeout(600)

            def wait(pg, song, before):
                end = time.time() + 25
                while time.time() < end and notes(song) == before:
                    pg.wait_for_timeout(100)
                assert notes(song) != before, "고친 음이 저장되지 않음"
                pg.wait_for_function("() => { const r = document.querySelector('.tt-daw'); return r && r.querySelector('.tt-lcd') && !r.classList.contains('tt-busy'); }", timeout=20000)
                pg.wait_for_timeout(1200)
                return notes(song)

            def pull(pg, a, z):
                pg.mouse.move(*a); pg.mouse.down(); pg.mouse.move(*z, steps=6)
                text = pg.inner_text(".tt-picked")
                pg.mouse.up()
                return text
            state = "(() => { const d = document.querySelector('.tt-daw').dataset; return [d.fit, d.low, d.side || '', document.documentElement.scrollWidth - innerWidth]; })()"

            # ① PC에서 음 고치기. 밝은 테마로 들어온다
            song = SONGS[0]
            pg = page(song, 1920, 1080, theme="light")
            assert pg.evaluate("[document.documentElement.classList.contains('tt-studio'), document.body.classList.contains('dark')]") == [True, True]
            pg.click('.tt-heads .tt-nm:text-is("신스")')
            pg.click("[data-a=sparts]:visible")
            pg.wait_for_timeout(300)
            old = notes(song)
            x, y, px = pg.evaluate(NOTE, old[2]["s"] + .1)
            pull(pg, (x, y), (x + px, y))  # 1초 뒤로
            new = wait(pg, song, old)
            gone = [n for n in old if n not in new]
            came = [n for n in new if n not in old]
            assert len(gone) == len(came) == 1 and abs(came[0]["s"] - gone[0]["s"] - 1) < .02 and came[0]["p"] == gone[0]["p"] and abs(came[0]["e"] - came[0]["s"] - .3) < .003, (gone, came)
            assert pg.evaluate(state)[1:3] == ["notes", "parts"], ("고친 뒤 칸이 바뀜", pg.evaluate(state))
            old = new
            x, y, px = pg.evaluate(NOTE, old[0]["s"] + .1)
            text = pull(pg, (x, y), (x, y - 40))  # 위로: 끄는 동안 보인 높이 그대로 저장된다
            new = wait(pg, song, old)
            up = [n for n in new if n not in old][0]
            assert up["p"] > old[0]["p"] and up["s"] == old[0]["s"] and ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][up["p"] % 12] + str(up["p"] // 12 - 1) == text.split(" ")[0], (up, text)
            old = new
            at = old[-1]
            x, y, px = pg.evaluate(NOTE, at["e"] - .05)
            pull(pg, (x + .05 * px - 2, y), (x + .55 * px - 2, y))  # 오른쪽 끝을 끌면 길이
            new = wait(pg, song, old)
            long = [n for n in new if n not in old][0]
            assert long["s"] == at["s"] and abs(long["e"] - at["e"] - .5) < .02, (at, long)
            # 오선 악보: 아래 칸을 채우고 오선이 제 크기로 그려진다
            pg.click("[data-a=lowsheet]:visible")
            pg.wait_for_selector(".tt-sheet svg", timeout=20000)
            got = pg.evaluate("() => { const r = document.querySelector('.tt-sheet svg').getBoundingClientRect(), b = document.querySelector('.tt-sheet > div').getBoundingClientRect(), l = document.querySelector('.tt-low').getBoundingClientRect(); return [r.width, r.height, b.width, b.height, l.bottom - b.bottom]; }")
            assert got[0] > 300 and got[1] > 50 and got[3] > 120 and got[4] >= 0, got
            if shots:
                Path(shots).mkdir(parents=True, exist_ok=True)
                pg.screenshot(path=f"{shots}/19_PC_악보.png")
            pg.click("[data-a=lownotes]:visible")
            pg.wait_for_timeout(300)
            # 빈 곳에서 끌면 네모 안의 음을 모두 고른다
            pg.keyboard.press("Escape")
            r = pg.locator(".tt-edroll").bounding_box()
            pg.mouse.move(r["x"] + r["width"] * .55, r["y"] + 4); pg.mouse.down(); pg.mouse.move(r["x"] + 1, r["y"] + r["height"] - 80, steps=6); pg.mouse.up()
            pg.wait_for_timeout(200)
            assert "6" in pg.inner_text(".tt-picked"), pg.inner_text(".tt-picked")
            if shots:
                Path(shots).mkdir(parents=True, exist_ok=True)
                pg.screenshot(path=f"{shots}/19_PC_네모.png")
            # 재생·정지, 곡 목록으로 나가면 밝은 테마로 돌아오고 다시 들어오면 그대로 열린다
            pg.click("[data-a=play]:visible")
            pg.wait_for_function("() => document.querySelector('.tt-daw audio, audio').currentTime > .3", timeout=20000)
            pg.click("[data-a=home]:visible")
            pg.wait_for_selector("#tt-joblist .tt-jrow", state="visible")
            pg.wait_for_timeout(500)
            assert pg.evaluate("[document.documentElement.classList.contains('tt-studio'), document.body.classList.contains('dark'), [...document.querySelectorAll('audio')].every(a => a.paused)]") == [False, False, True]
            enter(pg, SONGS[1])  # 음표가 없는 트랙
            pg.click('.tt-heads .tt-nm:text-is("베이스")')
            pg.wait_for_timeout(300)
            if shots:
                pg.screenshot(path=f"{shots}/19_PC_음표없음.png")
            assert pg.is_visible(".tt-edsay") and "음표가 없" in pg.inner_text(".tt-edsay"), pg.inner_text(".tt-edsay")
            pg.context.close()

            # ② 트랙이 많은 곡: 이름과 줄이 함께 넘어가고 끝까지 닿는다
            pg = page(MANY, 1280, 720)
            pg.hover(".tt-roll")
            pg.mouse.wheel(0, 5000)
            pg.wait_for_timeout(300)
            got = pg.evaluate("() => { const h = document.querySelector('.tt-heads'), r = document.querySelector('.tt-roll'), l = [...document.querySelectorAll('.tt-head1')].at(-1).getBoundingClientRect(); return [h.scrollTop, r.scrollTop, l.bottom - r.getBoundingClientRect().bottom]; }")
            assert got[0] == got[1] > 100 and got[2] <= 20, got
            pg.context.close()

            # 반쯤 접은 폴드: 편 채로 열어 두고 접으면 칸의 경계가 접히는 선으로 온다(책처럼, 탁자처럼)
            for w, h, way in ((812, 1088, "vertical"), (1088, 812, "horizontal")):
                pg = page(SONGS[0], w, h, True)
                pg.evaluate("document.querySelectorAll('.tt-head1 .tt-nm')[1].click()")
                pg.click("[data-a=sparts]:visible")
                line = (w if way == "vertical" else h) // 2
                pg.context.new_cdp_session(pg).send("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": True, "displayFeature": {"orientation": way, "offset": line, "maskLength": 0}})
                pg.wait_for_timeout(600)
                got = pg.evaluate("[window.viewport?.segments?.length, document.querySelector('.tt-side').getBoundingClientRect().left, document.querySelector('.tt-low').getBoundingClientRect().top]")
                assert got[0] != 2 or abs(got[1 if way == "vertical" else 2] - line) <= 1, (way, line, got)
                pg.context.close()

            # ③ 기기마다: 넘치지 않고, 배치가 맞고, 트랙 줄과 아래 편집 칸이 쓸 만큼 보인다
            bad = {}
            for name, (w, h, touch, fit) in VIEWS.items():
                pg = page(SONGS[0], w, h, touch)
                got = pg.evaluate(state)
                room = pg.evaluate("document.querySelector('.tt-roll').clientHeight")
                if shots:
                    pg.screenshot(path=f"{shots}/19_{name}.png")
                pg.evaluate("document.querySelectorAll('.tt-head1 .tt-nm')[1].click()")
                if got[0] == "slim":
                    pg.click("[data-a=vnotes]:visible")
                pg.wait_for_timeout(400)
                low = pg.evaluate("document.querySelector('.tt-edroll').clientHeight")
                if shots:
                    pg.screenshot(path=f"{shots}/19_{name}_음표.png")
                small = []
                if touch:  # 누를 것은 48px(눕힌 폰의 왼쪽 탭은 40px까지)이고 서로 겹치거나 가려지지 않는다
                    small = pg.evaluate("""() => [...document.querySelectorAll('.tt-top button, .tt-tabs button, .tt-menubar > button, .tt-lowbar button')].filter(x => x.getClientRects().length && !x.disabled).map(x => {
                      const r = x.getBoundingClientRect(), e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2), min = x.closest('.tt-tabs') ? 40 : 47.5;
                      return r.width < 47.5 || r.height < min || r.right > innerWidth + 1 || !(e && x.contains(e)) ? `${x.dataset.a} ${Math.round(r.left)},${Math.round(r.top)} ${Math.round(r.width)}x${Math.round(r.height)}` : null; }).filter(Boolean)""")
                if small:
                    bad[name, "단추"] = small
                if (fit and got[0] != fit) or got[3] > 1 or room < 130 or low < 130:
                    bad[name] = (got, "트랙 줄", room, "편집 칸", low)
                if name == "폴드_접힘":  # 두 손가락으로 벌리면 확대, 고른 음은 손가락으로 끌린다
                    cdp, was = pg.context.new_cdp_session(pg), pg.evaluate("document.querySelector('.tt-space').offsetWidth")
                    send = lambda k, *pts: cdp.send("Input.dispatchTouchEvent", {"type": k, "touchPoints": [{"x": float(x), "y": float(y), "id": i} for i, (x, y) in enumerate(pts)]})  # noqa: E731
                    r = pg.locator(".tt-edroll").bounding_box()
                    cx, cy = r["x"] + 200, r["y"] + 120
                    send("touchStart", (cx - 30, cy), (cx + 30, cy))
                    for i in range(1, 7):
                        send("touchMove", (cx - 30 - 8 * i, cy), (cx + 30 + 8 * i, cy))
                    send("touchEnd")
                    pg.wait_for_timeout(300)
                    wide = pg.evaluate("document.querySelector('.tt-space').offsetWidth")
                    assert wide > was * 1.5, (was, wide)
                    old = notes(SONGS[0])
                    at = next(n for n in old if n["s"] >= .4)
                    pg.evaluate("t => { const r = document.querySelector('.tt-roll'); r.scrollLeft = t * document.querySelector('.tt-space').offsetWidth / 20 - 80; }", at["s"])
                    pg.wait_for_timeout(300)
                    x, y, px = pg.evaluate(NOTE, at["s"] + .1)
                    pg.touchscreen.tap(x, y)
                    pg.wait_for_timeout(400)
                    assert pg.is_visible(".tt-pick"), "손가락으로 음이 골라지지 않음"
                    x, y, px = pg.evaluate(NOTE, at["s"] + .1)
                    send("touchStart", (x, y))
                    for i in range(1, 7):
                        send("touchMove", (x + px * .5 * i / 6, y))
                    send("touchEnd")
                    new = wait(pg, SONGS[0], old)
                    came = [n for n in new if n not in old]
                    assert len(came) == 1 and abs(came[0]["s"] - at["s"] - .5) < .03, (at, came)
                pg.context.close()
            assert not bad, "\n".join(f"{k} {v}" for k, v in bad.items())
            assert not errors, errors
            b.close()
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
