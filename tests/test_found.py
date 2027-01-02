"""편집 화면의 '샘플' 칸: 찾기 → 듣기 → 트랙에 넣기. python tests/test_found.py   playwright가 없으면 화면 시험만 건너뛴다."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402
from tracktool import samples  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

app, TMP, SONGS = T.app, T.TMP, T.SONGS
SHOP = TMP.parent / (TMP.name + "_shop")
SR = 22050


class Ear:
    """낮은 소리와 높은 소리만 가르는 가짜 모델. 들은 소리의 길이도 적어 둔다."""
    sr = SR
    heard: list = []

    def text(self, texts):
        return np.array([[1., 0.]] * len(texts))

    def audio(self, clips):
        out = []
        for c in clips:
            f = np.abs(np.fft.rfft(c))
            hz = np.fft.rfftfreq(len(c), 1 / SR)[f.argmax()]
            self.heard.append(len(c) / SR)
            out.append([1., 0.] if hz < 200 else [0., 1.])
        return np.array(out)


def make_shop():
    app.get_embedder = samples.get_embedder = lambda: Ear()
    t = np.arange(SR * 2) / SR
    beat = np.exp(-8 * (t % .5))
    for name, x in (("Bass_loop_120bpm", np.sin(2 * np.pi * 82.4 * t) * beat), ("Lead_loop_120bpm", np.sin(2 * np.pi * 440 * t) * beat),
                    ("Kick_oneshot", np.sin(2 * np.pi * 60 * t) * np.exp(-9 * t)), ("<b>Pad_oneshot", np.sin(2 * np.pi * 523 * t) * np.exp(-3 * t))):
        save_audio(np.stack([x, x]).astype("f4") * .5, SR, SHOP / f"{name.replace('<b>', '')}.wav", "wav")
    samples.build_index(SHOP, TMP, embedder=Ear())


def ask(*tracks, song=SONGS[0], loop=None):
    return json.dumps({"dir": song, "tracks": tracks, "loop": loop})


def refused(f, word):
    try:
        f()
    except app.gr.Error as e:
        assert word in str(e), e
        return
    raise AssertionError("거절하지 않음: " + word)


def test_found():
    T.make_songs()
    make_shop()
    assert Path(samples.last_folder(TMP)) == SHOP.resolve() and samples.last_folder(TMP / "없는 곳") == ""
    st = app.do_reopen(SONGS[0])[0]
    page, found, head = app.do_search(st, str(SHOP), ask("bass"), 2)
    assert {Path(p).stem for p, _ in found} == {"Bass_loop_120bpm", "Kick_oneshot"} and "전체" in head and page.count("tt-frow") == 2
    Ear.heard.clear()
    _, found, head = app.do_search(st, str(SHOP), ask("synth", loop=[4, 8]), 2)
    assert {Path(p).stem for p, _ in found} == {"Lead_loop_120bpm", "Pad_oneshot"} and "0:04.0~0:08.0" in head
    assert abs(max(Ear.heard) - 4) < .1, Ear.heard  # 정한 구간만 들었다
    _, found, _ = app.do_search(st, str(SHOP), ask("bass"), 9, "", "loop")
    assert len(found) == 2 and {k for _, k in found} == {"loop"}
    page, found, _ = app.do_search(st, str(SHOP), ask("bass"), 9, "vocals", "")
    assert found == [] and "없어요" in page
    assert app.do_search(st, str(SHOP), ask(), 9)[2].startswith("**원곡** 전체")
    refused(lambda: app.do_search(st, str(SHOP), ask("bass", "synth"), 9), "하나만")
    refused(lambda: app.do_search(st, str(SHOP), ask("bass", song="다른 곡"), 9), "곡이 바뀌었어요")
    refused(lambda: app.do_search(st, str(SHOP), "", 9), "새로고침")
    page, found, head, _ = app.do_recommend(st, str(SHOP), "drums")
    assert [Path(p).stem for p, _ in found] == ["Kick_oneshot"] and "BPM" in head
    refused(lambda: app.do_hear_sample(found, '{"i": 5}'), "목록")
    refused(lambda: app.do_hear_sample(found, '{"i": -1}'), "목록")
    refused(lambda: app.do_hear_sample([("C:/없는.wav", "loop")], '{"i": 0}'), "없어졌어요")
    refused(lambda: app.do_put_sample(st, found, '{"i": 0, "dir": "다른 곡"}'), "곡이 바뀌었어요")
    assert Path(app.do_hear_sample(found, '{"i": 0}')).parent.name == "_preview"


def test_put():
    """한 번 소리 넣기: 다른 샘플레이트·모노, 곡 끝, 볼륨, 되돌리기와 다시 하기, 꽉 찬 트랙."""
    T.make_songs()
    make_shop()
    st, n = app.do_reopen(SONGS[1])[0], 48000
    f = TMP / "ping_48k.wav"
    import soundfile as sf
    sf.write(str(f), (.5 * np.sin(2 * np.pi * 1000 * np.arange(n) / n)).astype("f4"), n)  # 모노 1초
    knobs = [-4, .25, False, False] * app.MAX_TRACKS
    put = lambda at, file=f, kind="one-shot": app.do_put_sample(st, [(str(file), kind)], json.dumps({"i": 0, "dir": SONGS[1], "at": at}), *knobs)  # noqa: E731
    put(3.5)
    a, sr = load_audio(st["stems"]["loop1"])
    hit = np.flatnonzero(np.abs(a[0]) > .05) / sr
    assert sr == SR and a.shape == (2, SR * 20) and abs(hit[0] - 3.5) < .01 and abs(hit[-1] - 4.5) < .01, (sr, a.shape, hit[0], hit[-1])
    w = a[0][int(3.6 * sr):int(4.4 * sr)]
    assert abs(np.abs(np.fft.rfft(w)).argmax() * sr / len(w) - 1000) < 3  # 높이가 그대로다
    assert app._names(st)["loop1"] == "ping_48k" and app.session.load(st["dir"])["tracks"]["synth"]["gain"] == -4
    note = lambda op: app.do_note_cmd(st, json.dumps({"op": op, "dir": SONGS[1], "rev": app.score_rev(st["dir"])}))  # noqa: E731
    app.do_merge(st, json.dumps({"op": "delete", "names": ["loop1"], "dir": SONGS[1], "rev": app.score_rev(st["dir"])}), *knobs)
    assert "loop1" not in st["stems"]
    note("undo")
    assert np.array_equal(load_audio(st["stems"]["loop1"])[0], a) and app._names(st)["loop1"] == "ping_48k"
    note("undo")
    assert "loop1" not in st["stems"]
    note("redo")
    assert np.array_equal(load_audio(st["stems"]["loop1"])[0], a) and app._names(st)["loop1"] == "ping_48k"
    put(19.5)  # 곡 끝을 넘는 부분은 잘린다
    assert load_audio(st["stems"]["loop2"])[0].shape[1] == SR * 20
    refused(lambda: put(20), "끝나기 전")
    while len(st["stems"]) < app.MAX_TRACKS:
        put(1)
    had = dict(st["stems"])
    refused(lambda: put(1), "트랙")
    refused(lambda: put(1, SHOP / "Lead_loop_120bpm.wav", "loop"), "트랙")
    assert st["stems"] == had


def test_screen():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    T.make_songs()
    make_shop()
    d = TMP / SONGS[0]
    exe, port, shots = os.environ.get("TRACKTOOL_CHROMIUM"), _port(), os.environ.get("TRACKTOOL_SHOTS")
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
            pg = b.new_context(viewport={"width": 1400, "height": 900}, locale="ko-KR", color_scheme="dark").new_page(); pg.set_default_timeout(12000)
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/?__theme=dark")
            row = f'#tt-joblist .tt-jrow[data-job="{SONGS[0]}"]'
            pg.wait_for_selector(row, timeout=60000)
            pg.wait_for_timeout(500)
            pg.dblclick(f"{row} .tt-jtext")
            pg.wait_for_selector(".tt-score .tt-lcd", state="visible", timeout=60000)
            pg.wait_for_timeout(600)
            names = lambda: pg.evaluate("[...document.querySelectorAll('.tt-nm')].map(x => x.textContent)")  # noqa: E731

            def until(ok, what):
                end = time.time() + 30
                while time.time() < end and not ok():
                    pg.wait_for_timeout(200)
                assert ok(), what
                pg.wait_for_timeout(1500)

            def sound(k):  # 새로 생긴 트랙의 소리
                a, sr = load_audio(app.do_reopen(SONGS[0])[0]["stems"][k])
                x = np.abs(a[0]).reshape(-1)
                on = np.flatnonzero(x > .01) / sr
                return on[0], on[-1]
            # 악보에서 고른 트랙이 기준이다. 샘플 칸을 아직 열지 않았어도 된다
            pg.locator(".tt-nm").nth(1).click()
            pg.locator("[role=tab]", has_text="샘플").click()
            pg.wait_for_selector("#tt-smp-search", state="visible")
            pg.wait_for_timeout(500)
            pg.click("#tt-smp-search")
            pg.wait_for_selector("#tt-found .tt-frow", timeout=20000)
            files = lambda: pg.evaluate("[...document.querySelectorAll('#tt-found .tt-ftext b')].map(x => x.textContent)")  # noqa: E731
            assert len(files()) == 4, files()
            assert names()[1] in pg.locator("#tt-smp-head").inner_text(), pg.locator("#tt-smp-head").inner_text()
            if shots:
                Path(shots).mkdir(parents=True, exist_ok=True)
                pg.locator("#tt-found").scroll_into_view_if_needed()
                pg.screenshot(path=f"{shots}/09_샘플.png")
            # 듣기: 그 파일이 들린다
            one = next(i for i, f in enumerate(files()) if "Kick" in f)
            pg.locator("#tt-found [data-fact=hear]").nth(one).click()
            pg.wait_for_function("() => { const a = document.querySelector('#tt-smp-audio'); return a && !a.textContent.includes('비어') && a.querySelector('button[aria-label]'); }", timeout=15000)
            # 한 번 소리: 재생 위치에 한 번
            pg.evaluate("document.querySelector('.tt-roll').focus()")
            pg.keyboard.press("Home")
            for _ in range(3):
                pg.keyboard.press("ArrowRight")
            at = pg.evaluate("window.ttPlace().now")
            assert abs(at - 6) < .1, at
            pg.locator("#tt-found [data-fact=put]").nth(one).click()
            until(lambda: len(names()) == 3, "한 번 소리가 들어가지 않음")
            s, e = sound("loop1")
            assert abs(s - at) < .02 and e < at + 2.1, (s, e)
            # 루프: 반복 구간에만
            pg.evaluate("document.querySelector('.tt-top').scrollIntoView({block: 'center'})")
            pg.click("[data-a=loop]")
            pg.wait_for_timeout(300)
            span = pg.evaluate("window.ttPlace().loop")
            assert span and span[1] > span[0]
            two = next(i for i, f in enumerate(files()) if "Lead" in f)
            pg.locator("#tt-found [data-fact=put]").nth(two).click()
            until(lambda: len(names()) == 4, "루프가 들어가지 않음")
            s, e = sound("loop2")
            assert abs(s - span[0]) < .1 and abs(e - span[1]) < .6, (s, e, span)
            pg.evaluate("document.querySelector('.tt-top').scrollIntoView({block: 'center'})")
            pg.click('[data-a="undo"]')
            until(lambda: len(names()) == 3, "되돌려지지 않음")
            assert json.loads((next(d.rglob("score.json"))).read_text(encoding="utf-8"))["tracks"]
            # 폰 너비에서 옆으로 넘치지 않는다
            pg.set_viewport_size({"width": 390, "height": 844})
            pg.wait_for_timeout(500)
            if shots:
                pg.locator("#tt-found").scroll_into_view_if_needed()
                pg.screenshot(path=f"{shots}/09_샘플_폰.png")
            assert pg.evaluate("document.documentElement.scrollWidth - innerWidth") <= 1
            assert pg.evaluate("[...document.querySelectorAll('.tt-frow button')].every(b => { const r = b.getBoundingClientRect(); return r.right <= innerWidth && r.height >= 44; })")
            assert not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
