"""편집 화면 맨 위 막대(U2): 마디·박, 시각, 빠르기, 박자, 조, 화음이 늘 보이고 자리에 따라 바뀌는가. 단축키 안내가 실제와 같은가.

python tests/test_top_bar.py   브라우저 시험이라 playwright가 없으면 건너뛴다(준비는 test_open_screen.py 머리글과 같다).
TRACKTOOL_SHOTS=폴더 를 주면 모습마다 그림을 남긴다."""
import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp(prefix="tracktool_bar_"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
os.environ["TRACKTOOL_OUTPUT"] = str(TMP)
os.environ["TRACKTOOL_BASIC_CHORDS"] = os.environ["TRACKTOOL_BASIC_HITS"] = "1"
os.environ["TRACKTOOL_NO_DOWNLOAD"] = "1"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from test_open_screen import VIEWS, _port  # noqa: E402
os.environ["TRACKTOOL_OUTPUT"] = str(TMP)
from tracktool import app, score as S  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402
app.OUTPUT_ROOT = TMP

SONGS = ("바뀌는 조_20270101_100000", "왈츠_20270101_090000", "박 없음_20270101_080000")


def make_songs() -> None:
    """① 4박 120BPM, 첫 박 앞에 한 박, 10초에서 조가 바뀜 ② 3박 90BPM ③ 노트·박·화음 없음"""
    sr = 22050
    for name, gap, meter, bar in zip(SONGS, (.5, 2 / 3, 0), (4, 3, 0), (1, 0, 0)):
        d, t = TMP / name, np.arange(sr * 20) / sr
        stems = {k: str(save_audio(np.stack([.1 * np.sin(2 * np.pi * f * t)] * 2).astype("f4"), sr, d / "stems" / f"{k}.wav", "wav")) for k, f in (("synth", 330), ("bass", 82))}
        if not gap:
            continue
        chords = [{"s": 0., "e": 4., "n": "C"}, {"s": 4., "e": 10., "n": "Am7"}, {"s": 10., "e": 20., "n": "F#m7b5"}]
        keys = [{"s": 0., "e": 10., "n": "C major"}, {"s": 10., "e": 20., "n": "F# minor"}] if meter == 4 else []
        S._save({"notes": [{"t": "synth", "s": i * gap, "e": i * gap + .3, "p": 60 + i, "v": .8} for i in range(6)], "maybe": [], "peaks": {k: [50] * 400 for k in stems}, "seconds": 20,
                 "beats": [round(i * gap, 3) for i in range(int(20 / gap))], "bar": bar, "meter": meter, "chords": chords, "easy": chords, "tracks": list(stems), "hits": 1, "ear": 9, "sung": 1,
                 "beats_by": "시험", "beats_tried": 99, **({"key": "C major", "keys": keys} if keys else {})}, stems, d)


# 화면에 보이는 것만: 칸마다 글자, 오른쪽 넘침, 가려짐(그 자리를 눌렀을 때 다른 것이 잡히면 가려진 것)
LOOK = """() => {
  const r0 = document.querySelector(".tt-daw"), top = r0.querySelector(".tt-top"), out = { text: {}, bad: [], small: [] };
  for (const s of [".tt-pos", ".tt-now", "[data-a=totempo]", "[data-a=tometer]", ".tt-key", "[data-a=tochord]"]) {
    const x = r0.querySelector(s), r = x.getBoundingClientRect(); if (x.hidden) { out.text[s] = null; continue; }
    out.text[s] = x.textContent;
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    if (r.width < 5 || r.left < 0 || r.right > innerWidth + 1 || r.top < 0 || r.bottom > innerHeight || !(hit === x || x.contains(hit))) out.bad.push(s + " " + [r.left, r.top, r.right, r.bottom].map(Math.round));
    if (x.scrollWidth > x.clientWidth + 1) out.bad.push(s + " 글자 잘림");
  }
  for (const b of top.querySelectorAll("button, select")) { const r = b.getBoundingClientRect(); if (r.width && (r.right > innerWidth + 1 || r.width < MIN - .5 || r.height < MIN - .5)) out.small.push((b.ariaLabel || b.textContent) + ` ${Math.round(r.width)}x${Math.round(r.height)}`); }
  const rows = new Set([...top.querySelectorAll("button, select, .tt-now")].filter(x => x.getBoundingClientRect().width).map(x => { const r = x.getBoundingClientRect(); return Math.round((r.top + r.height / 2) / 24); }));
  out.rows = rows.size; out.height = Math.round(top.getBoundingClientRect().height); out.page = document.documentElement.scrollWidth - innerWidth;
  return out; }"""
# 글자와 막대 바탕의 밝기 대비(WCAG). 4.5보다 작으면 읽기 어렵다
CONTRAST = """() => { const lum = c => { const v = c.match(/[\\d.]+/g).slice(0, 3).map(x => (x /= 255) <= .03928 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4); return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]; };
  const box = document.querySelector(".tt-lcd"), bg = lum(getComputedStyle(box).backgroundColor);
  return [...box.children].map(x => { const c = lum(getComputedStyle(x).color); return [x.className || x.dataset.a, (Math.max(c, bg) + .05) / (Math.min(c, bg) + .05)]; }).filter(x => x[1] < 4.5); }"""


def test_bar():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    make_songs()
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

            def open_song(pg, name, theme="dark"):
                pg.goto(f"http://127.0.0.1:{port}/?__theme={theme}")
                row = f'#tt-joblist .tt-jrow[data-job="{name}"]'
                pg.wait_for_selector(row, timeout=60000)
                pg.wait_for_timeout(400)
                pg.dblclick(f"{row} .tt-jtext")
                pg.wait_for_selector(".tt-score .tt-lcd", state="visible", timeout=60000)
                pg.wait_for_timeout(600)

            def text(pg):
                return pg.evaluate(LOOK.replace("MIN", "0"))["text"]

            def go(pg, seconds):  # 오른쪽 화살표는 2초씩
                pg.focus(".tt-roll")
                pg.keyboard.press("Home")
                for _ in range(seconds // 2):
                    pg.keyboard.press("ArrowRight")
                pg.wait_for_timeout(100)
                return text(pg)

            bad = {}
            for name, w, h, mn in VIEWS:
                pg = b.new_context(viewport={"width": w, "height": h}, has_touch=bool(mn), is_mobile=bool(mn), locale="ko-KR", color_scheme="dark").new_page()
                open_song(pg, SONGS[0])
                for ab in (False, True):  # 악기로 연주하는 트랙이 있으면 단추 셋이 더 뜬다
                    pg.evaluate("on => { document.querySelector('.tt-ab').hidden = !on; document.querySelector('.tt-top').scrollIntoView({block: 'start'}); }", ab)
                    pg.wait_for_timeout(150)
                    got = pg.evaluate(LOOK.replace("MIN", str(mn)))
                    if got["bad"] or got["small"] or got["page"] > 1 or got["rows"] > (3 if ab and w < 900 else 2):
                        bad[name, ab] = got
                    if shots:
                        Path(shots).mkdir(parents=True, exist_ok=True)
                        pg.screenshot(path=f"{shots}/막대_{name}{'_악기' if ab else ''}.png")
                # 가장 긴 글: 긴 곡의 뒤쪽, 세 자리 빠르기, 긴 화음과 조
                pg.evaluate("""() => { const put = (s, v) => { document.querySelector(s).textContent = v; }; put(".tt-pos", "256.4"); put(".tt-now", "12:34 / 15:00"); put("[data-a=totempo]", "188.8 BPM"); put(".tt-key", "A# 단조"); put("[data-a=tochord]", "A#maj7"); }""")
                got = pg.evaluate(LOOK.replace("MIN", str(mn)))
                if got["bad"] or got["page"] > 1 or got["rows"] > (3 if w < 900 else 2):
                    bad[name, "긴 글"] = got
                pg.context.close()
            assert not bad, json.dumps({str(k): v for k, v in bad.items()}, ensure_ascii=False, indent=1)

            pg = b.new_page(viewport={"width": 1400, "height": 900})
            errors = []
            for theme in ("light", "dark"):
                open_song(pg, SONGS[0], theme)
                assert pg.evaluate(CONTRAST) == [], (theme, pg.evaluate(CONTRAST))
            pg.on("pageerror", lambda e: errors.append(str(e)))
            open_song(pg, SONGS[0])
            keys = (".tt-pos", "[data-a=totempo]", "[data-a=tometer]", ".tt-key", "[data-a=tochord]")
            at = {s: [go(pg, s)[k] for k in keys] for s in (0, 2, 8, 12)}
            # 첫 박은 0.5초(둘째 박)라 0초는 0마디 4박, 2초는 1마디 4박, 8초는 4마디 4박, 12초는 6마디 4박
            assert at == {0: ["0.4", "120.0 BPM", "4/4", "C 장조", "C"], 2: ["1.4", "120.0 BPM", "4/4", "C 장조", "C"], 8: ["4.4", "120.0 BPM", "4/4", "C 장조", "Am7"],
                          12: ["6.4", "120.0 BPM", "4/4", "F# 단조", "F#m7b5"]}, at
            assert text(pg)[".tt-now"] == "0:12 / 0:20"

            # 화음 칸: 고치는 곳이 펴지고 그 화음이 골라져 있으며, 실제로 보인다
            pg.click("[data-a=tochord]:visible")
            pg.wait_for_timeout(300)
            there = pg.evaluate("""() => { const d = document.querySelector(".tt-beats"), r = document.querySelector("[data-root]"), q = r.getBoundingClientRect(), h = document.elementFromPoint(q.left + 5, q.top + 5);
                return [d.open, document.activeElement === r, r.value, document.querySelector("[data-shape]").value, h === r]; }""")
            assert there == [True, True, "F#", "m7b5", True], there
            for a, want in (("totempo", "bdouble"), ("tometer", None)):
                pg.evaluate("document.querySelector('[data-a=sideshut]').click()")
                pg.click(f"[data-a={a}]:visible")
                got = pg.evaluate("[document.querySelector('.tt-beats').open, document.activeElement.dataset.a || null, 'meter' in document.activeElement.dataset]")
                assert got == [True, want, want is None], (a, got)

            # 안내에 적힌 키를 모두 눌러 본다. 적힌 일이 되는지는 바뀐 상태로 본다
            pg.click("[data-a=keys]:visible")
            listed = pg.evaluate("[...document.querySelectorAll('.tt-shorts dt')].map(x => x.textContent)")
            picked = "document.querySelector('.tt-pick').hidden ? '' : document.querySelector('.tt-picked').textContent"
            pg.focus(".tt-roll")
            tried = []

            def press(label, key, before, after, check):
                old = pg.evaluate(before)
                pg.keyboard.press(key)
                pg.wait_for_timeout(150)
                new = pg.evaluate(after)
                assert check(old, new), (label, old, new)
                tried.append(label)
            now = "document.querySelector('.tt-now').textContent.split(' /')[0]"
            wide = "document.querySelector('.tt-space').offsetWidth"
            loops = "document.querySelector('[data-a=loop]').getAttribute('aria-pressed')"
            plays = "document.querySelector('[data-a=play]').ariaLabel"
            press("Home", "Home", now, now, lambda a, c: c == "0:00")
            press("→", "ArrowRight", now, now, lambda a, c: (a, c) == ("0:00", "0:02"))
            press("←", "ArrowLeft", now, now, lambda a, c: (a, c) == ("0:02", "0:00"))
            press("+", "+", wide, wide, lambda a, c: c > a)
            press("−", "-", wide, wide, lambda a, c: c < a)
            press("C", "c", loops, loops, lambda a, c: (a, c) == ("false", "true"))
            pg.keyboard.press("c")
            press("Ctrl+A", "Control+a", picked, picked, lambda a, c: a != c and "6" in c)
            press("Esc", "Escape", picked, picked, lambda a, c: a and not c)
            insp, low = "document.querySelector('.tt-daw').dataset.insp", "document.querySelector('.tt-daw').dataset.low"
            press("I", "i", insp, insp, lambda a, c: (a, c) == ("1", "0"))
            press("E", "e", low, low, lambda a, c: (a, c) == ("notes", ""))
            pg.keyboard.press("i")
            pg.keyboard.press("e")
            press("Space", " ", plays, plays, lambda a, c: a != c)
            pg.keyboard.press(" ")
            # 서버를 부르는 것과 들리는 것만 바꾸는 것은 표의 짝이 맞는지만 본다
            assert set(listed) - set(tried) == {"A", "↑", "↓", "Delete", "Ctrl+Z", "Ctrl+Y"}  # I와 E는 위에서 눌러 봤다, listed
            sent = []
            pg.route("**/queue/join*", lambda r: (sent.append(json.dumps(r.request.post_data_json["data"], ensure_ascii=False)), r.abort()))
            pg.keyboard.press("Control+a")
            pg.keyboard.press("ArrowUp")
            pg.wait_for_timeout(1500)
            assert sent, "↑가 아무것도 보내지 않음"
            pg.close()

            pg = b.new_page(viewport={"width": 1400, "height": 900})
            pg.on("pageerror", lambda e: errors.append(str(e)))
            open_song(pg, SONGS[1])
            assert [go(pg, 2)[k] for k in keys] == ["2.1", "90.0 BPM", "3/4", None, "C"], text(pg)
            open_song(pg, SONGS[2])
            assert [text(pg)[k] for k in keys] == [None, "박 없음", None, None, None], text(pg)
            assert text(pg)[".tt-now"] == "0:00 / 0:20" and not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
