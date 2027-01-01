"""나누기 구성: 무엇이 달라지는지, 다시 만들면 무엇이 사라지는지 누르기 전에 알린다.

python tests/test_split_plan.py   화면 부분은 playwright가 없으면 건너뛴다."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402

from fake_model import FakeModel  # noqa: E402
from test_auto_fetch import make_song  # noqa: E402
from tracktool import score as S  # noqa: E402
from tracktool import session  # noqa: E402

app, TMP = T.app, T.TMP
_separate = app.separate
app.separate = lambda file, out, **k: _separate(file, out, **{**k, "careful": False, "best": False}, model=FakeModel())


def song(name):
    """가짜 모델로 나눈 곡 하나(베이스·보컬·드럼·나머지, 원자료까지)."""
    st = app.do_separate(str(make_song(TMP / f"{name}.wav", 16.0)))[0]
    d = Path(st["dir"])
    S._save({"notes": [{"t": "bass", "s": i * 1.0, "e": i + .8, "p": 45, "v": .7} for i in range(16)], "maybe": [], "peaks": {}, "seconds": 16, "beats": [i * .5 for i in range(32)],
             "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"]), "hits": 1}, st["stems"], d)
    return st, d


def test_says_what_is_lost():
    st, d = song("lost")
    now = [s.name for s in st["stats"] if s.keep]
    ask = lambda: app.do_ask_replan(st)[1]  # noqa: E731
    note = lambda keep: (lambda r: (r[0], r[1]["interactive"]))(app.do_keep_note(st, keep))  # noqa: E731
    assert "bass" in now and "지금 구성과 같아요" in note(now)[0] and not note(now)[1]
    text, ok = note([n for n in now if n != "bass"])
    assert ok and "'나머지'로 넣기: **베이스**" in text and "새로" not in text and f"따로 {len(now) - 1}개" in text, text
    assert "새로 따로 두기: **킥" in note(now + ["kick"])[0]
    assert not note([str(i) for i in range(app.MAX_AUTO + 1)])[1]
    assert app.do_keep_note(None, [])[0] == ""
    # 줄에 적힌 크기는 잰 값이다
    k = next(s for s in st["stats"] if s.name == "bass")
    assert f"{k.share * 100:.1f}%" in app._keep_label(k) and [app._keep_label(k.__class__("bass", x, 1, 0, True, "")).count("▰") for x in (0, .002, .1, .101, .64, 1, 1.3)] == [0, 1, 1, 2, 7, 10, 10]
    # 사라질 것을 하나씩 만들 때마다 적힌다
    assert "사라질 편집은 없어요" in ask(), ask()
    session.put(d, {k: v | {"gain": -6.0} if k == "bass" else v for k, v in session.values(d, st["stems"]).items()})
    assert "트랙 1개의 설정" in ask() and "음표" not in ask().split("없어요.")[0], ask()
    from tracktool.player import score_rev
    app.do_note_cmd(st, json.dumps({"op": "part", "dir": d.name, "rev": score_rev(d), "kind": "repeat", "s": 0, "e": 4, "tracks": ["bass"], "times": 1}))
    assert "고친 음표" in ask(), ask()
    # 정말로 그것이 사라지고, 사라진 뒤에는 없다고 말한다
    app.do_replan(st, [n for n in now if n != "drums"])
    assert session.values(d, st["stems"])["bass"] == session.PLAIN and "drums" not in st["stems"]
    assert "사라질 편집은 없어요" in ask(), ask()
    assert "지금 구성과 같아요" in note([n for n in now if n != "drums"])[0]


def test_tracks_changed():
    """복제·합치기·지우기는 적는다. 나눈 조각을 도로 합친 것은 처음과 같은 소리라 잃는 것이 없다. 다른 곡에는 쓰지 않는다."""
    import numpy as np
    from tracktool.audio_io import load_audio
    from tracktool.player import score_rev
    st, d = song("joined")
    keep, was = [s.name for s in st["stats"] if s.keep], load_audio(st["stems"]["bass"])[0]
    label = lambda k: app._label(k, app._names(st))  # noqa: E731
    app.do_cut(st, label("bass"), app.CUT_WAYS[0], 2)
    assert "더 나눈 조각" in app.do_ask_replan(st)[1]
    app.do_join(st, label(next(k for k in st["stems"] if k.startswith("bass-"))))
    assert np.abs(load_audio(st["stems"]["bass"])[0] - was).max() < 1e-5 and "사라질 편집은 없어요" in app.do_ask_replan(st)[1]
    app.do_replan(st, keep)
    assert np.abs(load_audio(st["stems"]["bass"])[0] - was).max() < 1e-5
    for op, names, word in (("copy", ["bass"], "복제한 트랙 1개"), ("merge", ["bass", "vocals"], "합치거나 지운 트랙"), ("delete", ["vocals"], "합치거나 지운 트랙")):
        st, d = song(f"op_{op}")
        app.do_merge(st, json.dumps({"op": op, "names": names, "dir": d.name, "rev": score_rev(d)}), *[0, 0, False, False] * app.MAX_TRACKS)
        assert word in app.do_ask_replan(st)[1], (op, list(st["stems"]), app.do_ask_replan(st)[1])
    other = song("another")[0]
    before = dict(other["stems"])
    try:
        app.do_replan_sure(other, ["bass"], app.do_ask_replan(st)[2])
        raise AssertionError("다른 곡에 썼다")
    except app.gr.Error as e:
        assert "다른 곡" in str(e.message) and other["stems"] == before


def test_what_stays():
    """알림에 적은 대로 고친 화음은 사라지고 표시·곡 전체 구간 편집·자동화는 남는가. 음표까지 새로 만든 뒤에 본다."""
    from tracktool.player import score_rev
    st, d = song("stays")
    do = lambda op, **v: app.do_note_cmd(st, json.dumps({"op": op, "dir": d.name, "rev": score_rev(d), **v}))  # noqa: E731
    do("part", kind="cut", s=12, e=16, tracks=None)
    do("marks", marks=[{"s": 2, "n": "후렴"}])
    S.set_auto(st["stems"], d, "bass", "gain", [[0, -6], [8, 0]])
    do("chord", s=0, e=4, name="F#m7b5")
    text = app.do_ask_replan(st)[1]
    assert "박자·화음" in text and "그대로예요" in text, text
    app.do_replan(st, [s.name for s in st["stats"] if s.keep and s.name != "vocals"])
    app.do_score(st)
    s = S.load_score(st["stems"], d)
    assert not any(c["n"] == "F#m7b5" for c in s["chords"]), s["chords"]
    assert [m["n"] for m in s["marks"]] == ["후렴"] and abs(s["seconds"] - 12) < .01 and s["auto"]["bass"]["gain"][0] == [0, -6], (s["marks"], s["seconds"], s["auto"])
    assert "사라질 편집은 없어요" in app.do_ask_replan(st)[1]


def test_split_screen():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    d2 = song("second")[1]
    st, d = song("screen")
    session.put(d, {k: v | {"gain": -6.0} if k == "bass" else v for k, v in session.values(d, st["stems"]).items()})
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

            pg = page(d.name)
            pg.get_by_role("tab", name="나누기").click()
            pg.wait_for_selector("#tt-keep label", state="visible", timeout=20000)
            note = lambda: pg.inner_text("#tt-keepnote")  # noqa: E731

            def until(check, why):
                for _ in range(100):
                    if check():
                        return
                    pg.wait_for_timeout(200)
                raise AssertionError((why, note()))

            until(lambda: "지금 구성과 같아요" in note(), "처음")
            assert pg.is_disabled("#tt-replan") and "들림" in pg.inner_text("#tt-keep")
            box = pg.locator("#tt-keep label", has_text="(bass)").locator("input")
            box.uncheck()
            until(lambda: "베이스" in note() and pg.is_enabled("#tt-replan"), "바꾸면 눌린다")
            pg.click("#tt-replan")
            pg.wait_for_selector("#tt-replanyes", state="visible")
            until(lambda: "트랙 1개의 설정" in pg.inner_text("#tt-replanask"), "사라질 것")
            pg.click("#tt-replanno")
            pg.wait_for_selector("#tt-replanyes", state="hidden")
            assert (d / "stems" / "bass.wav").exists()
            pg.click("#tt-replan")
            pg.wait_for_selector("#tt-replanyes", state="visible")
            box.check()  # 묻는 동안 구성을 바꾸면 다시 묻는다
            pg.wait_for_selector("#tt-replanyes", state="hidden")
            box.uncheck()
            until(lambda: pg.is_enabled("#tt-replan"), "다시 눌린다")
            pg.click("#tt-replan")
            pg.click("#tt-replanyes")
            until(lambda: not (d / "stems" / "bass.wav").exists() and "지금 구성과 같아요" in note() and not pg.is_visible("#tt-replanyes"), "다시 만듦")
            # 묻는 창을 띄운 채 다른 곡을 열면 창이 닫히고 그 곡은 그대로다
            pg.locator("#tt-keep label", has_text="(vocals)").locator("input").uncheck()
            until(lambda: pg.is_enabled("#tt-replan"), "또 눌린다")
            pg.click("#tt-replan")
            pg.wait_for_selector("#tt-replanyes", state="visible")
            files = sorted(f.name for f in (d2 / "stems").glob("*.wav"))
            pg.evaluate("window.scrollTo(0, 0)")
            pg.get_by_role("tab", name="1. 곡 열기").click()
            pg.dblclick(f'#tt-joblist .tt-jrow[data-job="{d2.name}"] .tt-jtext')
            pg.wait_for_selector(".tt-score .tt-lcd", state="visible", timeout=60000)  # 곡이 열리면 편집 탭으로 넘어간다
            until(lambda: "지금 구성과 같아요" in note() and not pg.is_visible("#tt-replanyes"), "새 곡에는 묻는 창이 없다")
            assert pg.locator("#tt-keep label", has_text="(bass)").locator("input").is_checked()  # 베이스를 뺀 앞 곡이 아니다
            assert sorted(f.name for f in (d2 / "stems").glob("*.wav")) == files
            pg = page(d.name, 375, 812, True)
            pg.get_by_role("tab", name="나누기").click()
            pg.wait_for_selector("#tt-keep label", state="visible", timeout=20000)
            assert pg.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
            assert not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
