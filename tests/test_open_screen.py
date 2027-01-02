"""곡 열기 화면(시안 02, U1). python tests/test_open_screen.py

화면 없이 도는 시험과, 크로미엄이 있으면 여섯 기기 모습으로 실제로 띄워 보는 시험이 있다.
브라우저 시험: pip install playwright 뒤 TRACKTOOL_CHROMIUM=<chromium 실행 파일>(없으면 playwright 기본 브라우저),
TRACKTOOL_CHROMIUM_ARGS=<인자 JSON 파일>(선택), TRACKTOOL_SHOTS=<그림 폴더>(선택, 저장소 밖에 둔다)."""
import json
import os
import re
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp(prefix="tracktool_open_"))
os.environ["TRACKTOOL_OUTPUT"] = str(TMP)
os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracktool import app  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402
from tracktool.jobs import job  # noqa: E402

JOBS = [("봄날의 산책_20270101_101500", 5, 221), ("Tom & Jerry's 곡_20261231_220000", 4, 12), ("City Night_20261230_120000", 6, 255)]
# 기기마다 (이름, 너비, 높이, 누르는 것의 최소 크기). 아이패드 11″ 1180×820pt·44pt, 폴드8 접힘 555×876·펼침 812×1088(추정)·48px. 근거는 docs/cloud/ui-mockups.md
VIEWS = [("PC", 1920, 1080, 0), ("아이패드_가로", 1180, 820, 44), ("아이패드_세로", 820, 1180, 44),
         ("폴드8_접힘", 555, 876, 48), ("폴드8_펼침_세로", 812, 1088, 48), ("폴드8_펼침_가로", 1088, 812, 48)]


def panel(pg, tab: str) -> None:
    """편집 화면의 오른쪽 '작업' 칸을 펴고 그 안의 탭을 연다. '1. 곡 열기'면 편집 화면을 나간다"""
    if tab.startswith("1"):
        pg.click("[data-a=home]:visible")
        return
    pg.wait_for_selector(".tt-daw .tt-lcd", state="visible", timeout=60000)
    pg.wait_for_timeout(400)  # 다른 곡을 막 열었으면 화면이 새로 그려진 뒤
    if pg.evaluate("document.querySelector('.tt-daw').dataset.side") != "work":
        if not pg.locator("[data-a=swork]:visible").count():  # 폰·접은 폴드는 아래 탭 '도구' 안에 있다
            pg.click("[data-a=vtools]:visible")
        pg.click("[data-a=swork]:visible")
    pg.get_by_role("tab", name=tab).click()


def make_jobs():
    shutil.rmtree(TMP, ignore_errors=True)
    for i, (name, n, sec) in enumerate(JOBS):
        d = TMP / name / "stems"
        for k in ["vocals", "drums", "bass", "guitar", "other", "piano"][:n]:
            save_audio(np.zeros((2, 800 * sec), np.float32), 800, d / f"{k}.wav", "wav")
        os.utime(TMP / name, (1e9 + 1e6 * (10 - i),) * 2)


def test_list_html():
    make_jobs()
    html, picked = app.do_job_list()
    assert picked == JOBS[0][0] and html.count('class="tt-jrow') == 3 and html.count("tt-on") == 1, html
    assert "5트랙 · 3:41 · 1월 1일 10:15" in html and "<b>Tom &amp; Jerry&#x27;s 곡</b>" in html  # 이름은 글자로만(윈도우 폴더 이름에 쓸 수 있는 글자)
    assert 'data-job="Tom &amp; Jerry&#x27;s 곡_20261231_220000"' in html
    again, kept = app.do_job_list(JOBS[2][0])
    assert kept == JOBS[2][0] and again.count("tt-on") == 1 and 'tt-on" data-job="City Night' in again
    assert app.do_job_list("없는 작업")[1] == JOBS[0][0]
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir()
    assert app.do_job_list() == (app._job_list_html([], None), "") and "아직" in app.do_job_list()[0]


def test_delete_one_asks_first():
    make_jobs()
    names, ask, box = app.do_ask_delete_one(json.dumps({"name": JOBS[1][0], "n": 1}))
    assert names == [JOBS[1][0]] and "지울까요" in ask and box["visible"] is True
    assert app.do_ask_delete_one("") == (app.gr.skip(),) * 3
    assert len(app.recent_jobs()) == 3  # 묻기만 하고 지우지 않는다


def test_cards():
    assert set(app.WAY_CARDS) == set(app.WAYS)
    handoff = (ROOT / "docs" / "HANDOFF.md").read_text(encoding="utf-8")
    for text in app.WAY_CARDS.values():  # 카드에 적은 시간은 잰 값이어야 한다
        for t in re.findall(r"\d+분 \d+초", text.split("⏱")[1]):
            assert t in handoff or t == "3분 41초", t
    assert "9.2배" in handoff and "약 9배" in app.WAY_CARDS[app.WAYS[2]]


SEEN = """() => [...document.querySelectorAll("#tt-joblist details[open] button")].map(b => {
  const r = b.getBoundingClientRect(), at = y => document.elementFromPoint(r.left + r.width / 2, y);
  return [b.innerText, b.contains(at(r.top + 4)) && b.contains(at(r.bottom - 4))];
})"""  # 스크롤하지 않고도 단추의 위아래가 모두 보이고 눌리는가(playwright의 click은 알아서 스크롤해 가려진 것을 놓친다)


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


CHECK = """(min) => {
  const vw = innerWidth, over = [], small = [];
  if (document.documentElement.scrollWidth > vw + 1) over.push("page " + document.documentElement.scrollWidth);
  const tab = document.getElementById("tt-open");
  const vis = el => { const r = el.getBoundingClientRect(), cs = getComputedStyle(el);
    return r.width > 2 && r.height > 2 && cs.visibility !== "hidden" && cs.opacity !== "0" && !el.closest("#tt-job-pick,#tt-job-del,#tt-recent,[hidden]"); };
  for (const el of tab.querySelectorAll("*")) if (vis(el) && el.getBoundingClientRect().right > vw + 1) over.push(el.tagName + "." + el.className);
  if (min) for (const el of tab.querySelectorAll("button, summary, input:not([type=radio]):not([type=checkbox]):not([type=file]), select, .tt-cards label, .tt-jrow, a[href]")) {
    if (!vis(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.height < min - 0.5 || r.width < min - 0.5) small.push(`${el.tagName} "${(el.innerText || el.value || "").trim().slice(0, 20)}" ${Math.round(r.width)}x${Math.round(r.height)}`);
  }
  return { over: over.slice(0, 10), small };
}"""


def test_in_browser():
    """여섯 모습에서 가로 넘침과 작은 단추가 없고, 목록의 고르기·⋯ 열기·⋯ 지우기가 된다"""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("건너뜀: playwright 없음")
        return
    exe = os.environ.get("TRACKTOOL_CHROMIUM")
    args = json.loads(Path(os.environ["TRACKTOOL_CHROMIUM_ARGS"]).read_text()) if os.environ.get("TRACKTOOL_CHROMIUM_ARGS") else []
    shots = os.environ.get("TRACKTOOL_SHOTS")
    make_jobs()
    port = _port()
    from tracktool.mobile import CSS, HEAD
    demo = app.build().queue()
    demo.launch(server_name="127.0.0.1", server_port=port, css=CSS, head=HEAD, prevent_thread_lock=True, inbrowser=False)
    url = f"http://127.0.0.1:{port}/?__theme=dark"
    try:
        with sync_playwright() as p:
            try:
                b = p.chromium.launch(executable_path=exe, args=args) if exe else p.chromium.launch()
            except Exception as e:  # noqa: BLE001  브라우저가 깔리지 않은 PC
                print(f"건너뜀: 크로미엄을 띄우지 못함 ({str(e)[:80]})")
                return
            bad = {}
            # 목록이 뜨자마자 고른 곡이 '열기'로 정말 간다. 목록을 두 번 그리면 화면에는 고른 줄이 남는데 서버에는 가장 최근 곡이 간다
            pg, sent = b.new_page(), []
            pg.add_init_script("""const t = setInterval(() => { const r = document.querySelector('#tt-joblist .tt-jrow:nth-child(3) .tt-jtext');
                if (r) { r.click(); if (r.closest('.tt-jrow').classList.contains('tt-on')) { clearInterval(t); window.chose = 1; } } }, 10);""")
            pg.goto(url)
            pg.wait_for_function("window.chose", timeout=60000)
            pg.wait_for_timeout(2500)
            pg.route("**/queue/join*", lambda r: (sent.append(r.request.post_data_json["data"]), r.abort()))
            pg.click("#tt-reopen")
            pg.wait_for_timeout(500)
            assert any(x and x[0] == JOBS[2][0] for x in sent), sent
            pg.close()
            for name, w, h, mn in VIEWS:
                ctx = b.new_context(viewport={"width": w, "height": h}, has_touch=bool(mn), locale="ko-KR", color_scheme="dark")
                pg = ctx.new_page()
                # 목록을 읽기 전에도 '나눈 곡이 없다'고 잘못 말하지 않는다
                pg.add_init_script("window.wrong = 0; new MutationObserver(() => { if (document.querySelector('#tt-joblist .tt-jnone')) window.wrong++; }).observe(document, {childList: true, subtree: true});")
                pg.goto(url)
                pg.wait_for_selector("#tt-joblist .tt-jrow", timeout=60000)
                pg.wait_for_timeout(500)
                assert pg.evaluate("window.wrong") == 0, name
                got = pg.evaluate(CHECK, mn)
                if shots:
                    Path(shots).mkdir(parents=True, exist_ok=True)
                    pg.screenshot(path=f"{shots}/02_곡_열기_{name}.png", full_page=True)
                pg.click("#tt-joblist .tt-jrow:nth-child(2) summary")
                pg.wait_for_timeout(200)
                menu = pg.evaluate(CHECK, mn)
                if shots:
                    pg.screenshot(path=f"{shots}/02_곡_열기_{name}_메뉴.png")
                for i in (1, 2, 3):  # 어느 줄의 메뉴도 목록 밖으로 잘리지 않는다
                    row = pg.locator(f"#tt-joblist .tt-jrow:nth-child({i})")
                    if not row.locator("details[open]").count():
                        row.locator("summary").click()
                        pg.wait_for_timeout(100)
                    seen = pg.evaluate(SEEN)
                    if seen != [["열기", True], ["지우기", True]]:
                        bad[f"{name} {i}째 줄 메뉴"] = seen
                if got["over"] or got["small"] or menu["over"] or menu["small"]:
                    bad[name] = (got, menu)
                ctx.close()
            assert not bad, json.dumps(bad, ensure_ascii=False)

            pg = b.new_page(viewport={"width": 1180, "height": 820}, locale="ko-KR")
            pg.goto(url)
            pg.wait_for_selector("#tt-joblist .tt-jrow", timeout=60000)
            pg.click("#tt-joblist .tt-jrow:nth-child(3) .tt-jtext")  # 줄을 누르면 고른다
            pg.wait_for_function("document.querySelector('#tt-joblist .tt-jrow:nth-child(3)').classList.contains('tt-on')")
            assert pg.eval_on_selector("#tt-job-pick textarea, #tt-job-pick input", "e => e.value") == JOBS[2][0]
            pg.fill("#tt-joblist .tt-jfind", "city")  # 찾기
            assert pg.eval_on_selector_all("#tt-joblist .tt-jrow:not([hidden])", "rs => rs.length") == 1
            pg.fill("#tt-joblist .tt-jfind", "")
            pg.click("#tt-joblist .tt-jrow:nth-child(2) summary")  # ⋯ → 지우기: 먼저 묻는다
            pg.click("#tt-joblist .tt-jrow:nth-child(2) [data-jact=del]")
            pg.wait_for_selector(".tt-sure", state="visible", timeout=30000)
            assert "Jerry" in pg.inner_text(".tt-sure") and len(app.recent_jobs()) == 3
            pg.click(".tt-sure button:has-text('네, 지우기')")
            pg.wait_for_function("document.querySelectorAll('#tt-joblist .tt-jrow').length === 2", timeout=30000)
            assert len(app.recent_jobs()) == 2 and not (TMP / JOBS[1][0]).exists()
            pg.click("#tt-joblist .tt-jrow:nth-child(2) summary")  # ⋯ → 열기: 그 작업이 열린다
            pg.click("#tt-joblist .tt-jrow:nth-child(2) [data-jact=open]")
            pg.wait_for_function("document.body.innerText.includes('City Night')&&[...document.querySelectorAll('[role=tab]')].some(t=>t.getAttribute('aria-selected')==='true'&&t.innerText.includes('편집'))",
                                 timeout=60000)
            pg.goto(url)  # 옛 곡을 골라 둔 채 새 곡이 끝나면 새 곡이 골라진다('열기'가 옛 곡을 열지 않게)
            pg.click("#tt-joblist .tt-jrow:nth-child(2) .tt-jtext", timeout=60000)
            pg.wait_for_timeout(1500)
            new = TMP / "방금 나눈 곡_20270102_090000"
            shutil.copytree(TMP / JOBS[0][0], new)
            os.utime(new)
            job("시험")(lambda: None)()  # 일이 끝났다고 알린다
            pg.wait_for_selector("#tt-joblist .tt-jrow[data-job^='방금']", timeout=10000)
            pg.wait_for_timeout(300)
            assert pg.get_attribute("#tt-joblist .tt-on", "data-job") == new.name
            assert pg.eval_on_selector("#tt-job-pick textarea, #tt-job-pick input", "e => e.value") == new.name
            b.close()
    finally:
        demo.close()


if __name__ == "__main__":
    try:
        for fn in (test_list_html, test_delete_one_asks_first, test_cards, test_in_browser):
            fn()
            print("통과", fn.__name__)
        print("모든 테스트 통과")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
