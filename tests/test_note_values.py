"""고른 음의 값(높이·위치·길이·세기)을 숫자로 보고 적어 고치기, 음표 오른쪽 클릭 메뉴.

python tests/test_note_values.py   브라우저 시험이라 playwright가 없으면 건너뛴다(준비는 test_open_screen.py 머리글과 같다).
화면의 글만이 아니라 저장된 score.json의 노트가 적은 값대로 바뀌었는지를 본다."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import VIEWS, _port  # noqa: E402

app, TMP, SONGS = T.app, T.TMP, T.SONGS


def notes(song: str) -> list[dict]:
    return json.loads(next((TMP / song).rglob("score.json")).read_text(encoding="utf-8"))["notes"]


def test_values():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    T.make_songs()
    exe, shots, port = os.environ.get("TRACKTOOL_CHROMIUM"), os.environ.get("TRACKTOOL_SHOTS"), _port()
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

            def spot(pg, i):
                """i번 음의 한가운데(화면 좌표). 신스 레인의 음 그림은 캔버스라 시각과 높이로 찾는다"""
                n = notes(pg.song)[i]
                return pg.evaluate("""([t, seconds]) => { const c = document.querySelector(".tt-roll"), r = c.getBoundingClientRect(), w = document.querySelector(".tt-space").offsetWidth; return [r.left + t / seconds * w - c.scrollLeft, r.top, r.bottom]; }""", [(n["s"] + n["e"]) / 2, 20])

            def pick(pg, i, button="left"):
                x, top, bottom = spot(pg, i)
                pg.evaluate("document.querySelector('.tt-roll canvas').style.cursor = ''")  # 앞서 남은 모양을 보고 빈 자리를 누르지 않게
                for y in range(int(top) + 45, int(bottom), 3):  # 음이 놓인 높이를 찾을 때까지 내려간다
                    pg.mouse.move(x, y)
                    if pg.evaluate("document.querySelector('.tt-roll canvas').style.cursor") in ("grab", "ew-resize"):
                        pg.mouse.click(x, y, button=button)
                        pg.wait_for_timeout(100)
                        return
                raise AssertionError(f"{i}번 음을 화면에서 찾지 못함")

            shown = "() => Object.fromEntries([...document.querySelectorAll('[data-val]')].map(x => [x.dataset.val, x.value]))"

            def write(pg, k, text, ok=True):
                """값을 적고 Enter. 저장된 노트가 바뀔 때까지 기다려 돌려준다"""
                old = notes(pg.song)
                pg.fill(f"[data-val={k}]", text)
                pg.press(f"[data-val={k}]", "Enter")
                if ok:  # 저장하는 동안에는 적을 수 없다(적어도 버려지므로). 이미 새로 그려졌으면 다시 적을 수 있다
                    assert pg.evaluate("() => { const r = document.querySelector('.tt-score'); return !r.classList.contains('tt-busy') || [...r.querySelectorAll('[data-val]')].every(x => x.disabled); }")
                end = time.time() + (25 if ok else 2)
                while time.time() < end and notes(pg.song) == old:
                    pg.wait_for_timeout(150)
                new = notes(pg.song)
                assert (new != old) == ok, (k, text, "저장이 안 바뀜" if ok else "저장이 바뀜", pg.evaluate("document.querySelector('.tt-picked').textContent"))
                if ok:
                    pg.wait_for_function("() => { const r = document.querySelector('.tt-score'); return r && !r.classList.contains('tt-busy') && r.querySelector('.tt-pick') && !r.querySelector('.tt-pick').hidden; }", timeout=20000)
                    pg.wait_for_timeout(1600)  # 잇단 편집은 1.5초 안에는 받지 않는다
                return new

            pg = page(SONGS[0])
            pg.song = SONGS[0]
            pick(pg, 3)  # 120BPM, 한 박 0.5초, 첫 박은 둘째 박(0.5초): 1.5초는 1마디 3박
            assert pg.evaluate(shown) == {"p": "D#4", "s": "1.3.00", "d": "0.60", "v": "102"}, pg.evaluate(shown)
            if shots:
                Path(shots).mkdir(parents=True, exist_ok=True)
                pg.screenshot(path=f"{shots}/음값_PC.png")
            # 보이는 값을 그대로 두고 Enter: 반올림한 만큼 움직이지 않는다
            write(pg, "v", "102", ok=False)
            for k, wrong in (("p", "H4"), ("p", "200"), ("s", "1.5"), ("s", "99"), ("d", "0"), ("v", "0"), ("v", "몰라")):  # 4박 곡에 5박은 없다, 99마디는 곡 밖
                write(pg, k, wrong, ok=False)
                assert pg.evaluate("k => document.querySelector(`[data-val=${k}]`).classList.contains('tt-wrong')", k), (k, wrong)
            pg.press("[data-val=v]", "Escape")
            new = write(pg, "p", "F4")
            assert [n["p"] for n in new] == [60, 61, 62, 65, 64, 65], new
            new = write(pg, "s", "2.1.50")  # 2마디 첫 박 = 2.5초, 반 박 뒤 = 2.75초
            at = next(n for n in new if n["p"] == 65 and abs(n["s"] - 2.5) > .01)
            assert abs(at["s"] - 2.75) < .002 and abs(at["e"] - at["s"] - .3) < .003, at
            assert pg.evaluate(shown)["s"] == "2.1.50", pg.evaluate(shown)
            new = write(pg, "d", "1")
            at = next(n for n in new if abs(n["s"] - 2.75) < .002)
            assert abs(at["e"] - at["s"] - .5) < .003, at
            new = write(pg, "v", "63")
            at = next(n for n in new if abs(n["s"] - 2.75) < .002)
            assert round(at["v"] * 127) == 63 and pg.evaluate(shown)["v"] == "63", (at, pg.evaluate(shown))
            assert [n["v"] for n in new if n is not at] == [.8] * 5
            write(pg, "v", "6")  # 가장 여린 값: 보이는 그대로 적을 수 있다
            assert pg.evaluate(shown)["v"] == "6" and not pg.evaluate("document.querySelector('[data-val=v]').disabled")
            write(pg, "v", "63")

            # 여러 음: 마지막 음에 적은 만큼을 모두에 더한다
            pg.focus(".tt-roll")
            pg.keyboard.press("Control+a")
            old = [n["s"] for n in notes(pg.song)]
            bar, beat, rest = pg.evaluate("document.querySelector('[data-val=s]').value").split(".")
            new = write(pg, "s", f"{int(bar) + 1}.{beat}.{rest}")  # 한 마디 = 2초 뒤로
            moved = [round(b["s"] - a, 3) for a, b in zip(old, new)]
            assert len(new) == 6 and all(abs(x - 2) < .006 for x in moved) and max(moved) - min(moved) < .002, moved

            # 세기 막대 줄: 트랙 하나를 고르면 나온다. 막대를 끌면 그 음의 세기가 놓은 높이대로 저장되고 다른 음은 그대로다
            pg.click("[data-a=clear]")
            pg.click('.tt-heads .tt-nm:text-is("신스")')
            pg.wait_for_timeout(500)
            strip = pg.evaluate("""() => { const h = document.querySelector(".tt-vel"); if (!h) return null; h.scrollIntoView({block: "end"}); scrollBy(0, 260); const r = h.getBoundingClientRect(), c = document.querySelector(".tt-roll canvas").getBoundingClientRect(); return [r.bottom, document.querySelector(".tt-space").offsetWidth, c.left]; }""")
            assert strip, "트랙을 골라도 세기 막대 줄이 없음"
            at = min((n for n in notes(pg.song) if n["s"] > .2), key=lambda n: n["s"])
            x, head = strip[2] + at["s"] / 20 * strip[1] + 1, lambda v: strip[0] - 4 - v * 50  # VEL 64, 아래 4, 위 10을 비운다
            before = notes(pg.song)
            pg.mouse.move(x, head(at["v"]))
            assert pg.evaluate("document.querySelector('.tt-roll canvas').style.cursor") == "ns-resize", "막대 머리를 찾지 못함"
            if shots:
                pg.screenshot(path=f"{shots}/음값_세기줄.png")
            pg.mouse.down()
            pg.mouse.move(x, head(.6), steps=4)
            pg.mouse.move(x, head(.4), steps=4)
            pg.mouse.up()
            end = time.time() + 25
            while time.time() < end and notes(pg.song) == before:
                pg.wait_for_timeout(150)
            changed = [(a, b) for a, b in zip(before, notes(pg.song)) if a != b]
            assert len(changed) == 1 and abs(changed[0][1]["v"] - .4) < .02 and {**changed[0][1], "v": 0} == {**changed[0][0], "v": 0}, changed
            pg.wait_for_timeout(1800)
            pg.focus(".tt-roll")
            pg.keyboard.press("Control+a")  # 여러 음을 고르고 하나를 끌면 모두 같은 비율로
            before = notes(pg.song)
            strip = pg.evaluate("() => { const r = document.querySelector('.tt-vel').getBoundingClientRect(), c = document.querySelector('.tt-roll canvas').getBoundingClientRect(); return [r.bottom, document.querySelector('.tt-space').offsetWidth, c.left]; }")
            pg.mouse.move(x, head(.4))
            pg.mouse.down()
            pg.mouse.move(x, head(.48), steps=4)
            pg.mouse.up()
            end = time.time() + 25
            while time.time() < end and notes(pg.song) == before:
                pg.wait_for_timeout(150)
            rate = [b["v"] / a["v"] for a, b in zip(before, notes(pg.song))]
            assert abs(rate[0] - 1.2) < .05 and max(rate) - min(rate) < .01, rate
            pg.wait_for_timeout(1800)
            pg.evaluate("document.querySelector('.tt-top').scrollIntoView({block: 'center'})")

            # 오른쪽 클릭: 그 음을 고르고 메뉴가 화면 안에 열린다. 밖을 누르면 닫힌다
            pg.keyboard.press("Escape")
            pick(pg, 0, "right")
            box = pg.evaluate("() => { const m = document.querySelector('.tt-menu'), r = m.getBoundingClientRect(); return [!m.hidden, r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight, [...m.children].map(x => x.dataset.a)]; }")
            assert box == [True, True, ["note", "same", "after", "legato", "snap", "erase"]], box
            if shots:
                pg.screenshot(path=f"{shots}/음값_메뉴.png")
            pg.keyboard.press("Escape")
            assert pg.evaluate("document.querySelector('.tt-menu').hidden")
            pick(pg, 0, "right")
            count = len(notes(pg.song))
            pg.click(".tt-menu [data-a=after]")
            pg.wait_for_timeout(300)
            assert pg.evaluate("[document.querySelector('.tt-menu').hidden, document.querySelector('.tt-picked').textContent.includes('음표 6개')]") == [True, True]
            assert len(notes(pg.song)) == count
            pg.context.close()

            # 여섯 모습: 값 칸이 화면 밖으로 나가거나 글자가 잘리지 않는다
            bad = {}
            for name, w, h, mn in VIEWS:
                pg = page(SONGS[1], w, h, bool(mn))
                pg.focus(".tt-roll")
                pg.keyboard.press("Control+a")
                pg.wait_for_timeout(200)
                got = pg.evaluate("""mn => { const out = []; for (const x of document.querySelectorAll(".tt-edit input, .tt-edit button")) { const r = x.getBoundingClientRect(); if (!r.width) continue;
                    if (r.left < 0 || r.right > innerWidth + 1 || x.scrollWidth > x.clientWidth + 2 || r.height < mn - .5) out.push([x.ariaLabel || x.textContent, Math.round(r.left), Math.round(r.right), Math.round(r.height)]); }
                    if (document.documentElement.scrollWidth > innerWidth + 1) out.push("가로 넘침"); return out; }""", mn)
                if got:
                    bad[name] = got
                # 고른 음 칸은 넘기지 않아도 화면 안에 다 보이고(진행 막대 위), 아래로 넘기면 재생 막대가 위에 붙어 있다
                box = pg.evaluate("() => { const r = document.querySelector('.tt-pick').getBoundingClientRect(), j = document.querySelector('#tt-jobs .tt-job')?.getBoundingClientRect(); return [r.top, r.bottom, j ? j.top : innerHeight]; }")
                if box[0] < 0 or box[1] > box[2] + 1:
                    bad[name, "고른 음 칸"] = box
                seen = pg.evaluate("() => { const p = document.querySelector('.tt-pick').getBoundingClientRect(); return [p.top - document.querySelector('.tt-roll').getBoundingClientRect().top, ...[...document.querySelectorAll('[data-val]')].map(x => p.bottom - x.getBoundingClientRect().bottom)]; }")
                if seen[0] < 180 or min(seen[1:]) < 0:  # 악보가 180px은 보이고, 값 칸 넷은 칸 안에서 넘기지 않아도 보인다
                    bad[name, "악보가 가려지거나 값이 안 보임"] = seen
                if shots:
                    pg.screenshot(path=f"{shots}/음값_{name}.png")
                top = pg.evaluate("""async () => { const s = document.querySelector(".tt-score"), t = s.querySelector(".tt-top"); scrollTo(0, t.getBoundingClientRect().top + scrollY + 60); await new Promise(r => setTimeout(r, 200)); return [Math.round(t.getBoundingClientRect().top), scrollY]; }""")
                if top[1] > 60 and top[0] < 0:
                    bad[name, "재생 막대"] = top
                pg.context.close()
            assert not bad, json.dumps({str(k): v for k, v in bad.items()}, ensure_ascii=False)
            assert not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
