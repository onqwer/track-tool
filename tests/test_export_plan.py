"""내보내기 화면: 누르기 전에 보이는 예상이 실제로 나온 파일과 같은가, 화면의 단추가 듣는가.

python tests/test_export_plan.py   둘째 시험은 브라우저라 playwright가 없으면 건너뛴다."""
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_top_bar as T  # noqa: E402  곡과 임시 작업 폴더를 함께 쓴다
from test_open_screen import _port  # noqa: E402

from tracktool.audio_io import save_audio  # noqa: E402
from tracktool.score import _save  # noqa: E402

app, TMP, SONGS = T.app, T.TMP, T.SONGS


def test_plan_is_what_comes_out():
    """파일 수는 똑같고, 크기는 말한 것을 넘지 않으면서 WAV는 그 절반보다 작지 않다. 잘 눌리지 않는 잡음으로 잰다."""
    d, sr, rng = TMP / "plan", 44100, np.random.default_rng(1)
    st = {"stems": {n: str(save_audio(rng.uniform(-.3, .3, (2, sr * 12)), sr, d / "stems" / f"{n}.wav")) for n in ("bass", "vocals", "other")}, "source": None, "dir": str(d)}
    st["bpm"], st["key"] = 120, "A"
    some = {"maybe": [], "peaks": {}, "seconds": 12, "bar": 0, "chords": [], "easy": [], "tracks": list(st["stems"])}
    note = {"t": "bass", "s": 4, "e": 5, "p": 40, "v": .8}
    off = [0, 0, False, False] * (app.MAX_TRACKS - 3)
    L = app.LEVELS[0]
    plan_of = lambda fields, c: app.do_export_plan(st, *fields, *[x for i, x in enumerate(c) if i % 4 > 1])  # noqa: E731
    for name, beats, notes, fields, mix in (
        ("모두", [i / 2 for i in range(24)], [note], (0, 0, 0, 0, 0, 1, L, "wav", 0, True, True, True), [0, 0, False, False] * 3),
        ("구간·빠르기·하나 끔", [], [note], (3, 9, 0, 0, 0, .5, L, "wav16", 0, True, True, False), [0, 0, False, False] * 2 + [0, 0, True, False]),
        ("이것만, 음표 없는 트랙", [], [note], (0, 0, 1, 2, 2, 1, L, "flac", 0, True, True, True), [0, 0, False, False, 0, 0, False, True, 0, 0, False, False]),
        ("완성본만", [], [], (2, 99, 0, 0, 0, 1, L, "mp3", 0, False, False, False), [0, 0, False, False] * 3),
    ):
        _save({**some, "beats": beats, "notes": notes}, st["stems"], d)
        c = mix + off
        plan = plan_of(fields, c)
        files = app.do_export(st, *fields[:8], None, *fields[8:], *c)[2]["value"]
        n, minute, sec, mb = re.search(r"파일 (\d+)개 · (\d+):(\d+) · 많아야 ([\d.,]+)MB", plan).groups()
        real = sum(Path(f).stat().st_size for f in files) / 1e6
        print(f"  {name}: 파일 {len(files)}개 {real:.2f}MB / 예상 {plan.splitlines()[0]}")
        assert int(n) == len(files), (name, plan, [Path(f).name for f in files])
        assert real <= float(mb) and (fields[7] != "wav" or real > float(mb) / 2), (name, real, plan)
        import soundfile as sf
        assert abs(sf.info(str(files[0])).duration - int(minute) * 60 - int(sec)) < 1.1, (name, plan)
    assert "많아야" not in plan_of((0, 0, 0, 0, 0, 1, L, "wav", 0, True, True, True), [0, 0, True, False] * app.MAX_TRACKS)
    assert "끝이 시작보다 앞" in plan_of((9, 3, 0, 0, 0, 1, L, "wav", 0, True, True, True), [0, 0, False, False] * 3 + off)
    assert app.do_export_plan(None, *[0] * 12) == ""
    assert app._plain("[a](b) *c* <d>_") == r"\[a\](b) \*c\* &lt;d&gt;\_" and app._plain("베이스 2 (synth)") == "베이스 2 (synth)"


def test_export_screen():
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
            pg.get_by_role("tab", name="내보내기").click()
            plan = lambda: pg.inner_text("#tt-expplan")  # noqa: E731

            def until(check, why):
                for _ in range(80):
                    if check(plan()):
                        return
                    pg.wait_for_timeout(200)
                raise AssertionError((why, plan()))

            until(lambda t: "0:20" in t and "많아야" in t, "탭을 열면 예상이 나온다")
            n = int(re.search(r"파일 (\d+)개", plan())[1])
            pg.get_by_label("DAW 프로젝트도").uncheck()
            until(lambda t: f"파일 {n - 1}개" in t and "DAW" not in t, "체크를 끄면 줄어든다")
            # 반복을 켜지 않았으면 아무것도 바꾸지 않고 알려 준다
            pg.click("#tt-span")
            pg.wait_for_selector("text=먼저 위 악보에서", timeout=10000)
            assert pg.input_value("#tt-end input") == "0"
            pg.click("[data-a=loop]")
            pg.wait_for_timeout(500)
            pg.click("#tt-span")
            until(lambda t: "초만" in t, "반복 구간만")
            a, z = float(pg.input_value("#tt-start input")), float(pg.input_value("#tt-end input"))
            assert 0 <= a < z < 20, (a, z)
            pg.click("#tt-whole")
            until(lambda t: "초만" not in t and "0:20" in t, "곡 전체")
            # 트랙을 끄면 탭을 다시 열지 않아도 알려 준다
            pg.evaluate("document.querySelector('.tt-heads [data-k=mute]').click()")
            until(lambda t: "빠지는 트랙" in t, "끈 트랙을 알린다")
            # 접힌 칸의 값도 예상에 적힌다. 다시 열어도 남는다
            pg.click("text=바꿔서 내보내기")
            pg.get_by_label("페이드 인 (초)").fill("2")
            pg.get_by_label("페이드 인 (초)").press("Tab")
            until(lambda t: "페이드 2초" in t, "접힌 칸의 값")
            pg.wait_for_timeout(800)
            pg = page(SONGS[0])
            pg.get_by_role("tab", name="내보내기").click()
            until(lambda t: "페이드 2초" in t and "DAW" not in t, "설정이 남는다")
            pg = page(SONGS[1], 375, 812, True)
            pg.get_by_role("tab", name="내보내기").click()
            until(lambda t: "많아야" in t, "폰")
            assert pg.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
            assert min(pg.evaluate("['#tt-span', '#tt-whole'].map(s => document.querySelector(s).offsetHeight)")) >= 38
            assert not errors, errors
    finally:
        demo.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
