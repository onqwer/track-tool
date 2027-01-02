"""폰·태블릿 화면과 설치형 웹앱(PWA) 설정. 계산은 모두 PC가 하고 폰은 화면만 보여 준다."""
import json
from pathlib import Path

ICON = Path(__file__).parent / "assets" / "icon.png"
JS = [(Path(__file__).parent / "assets" / f).read_text(encoding="utf-8") for f in ("player.js", "staff.js", "score.js")]

# 편집 화면의 틀과 모양. 모양은 Gradio가 css=의 선택자에 이름을 붙이므로 머리말에 그대로 넣는다.
STUDIO = (Path(__file__).parent / "assets" / "studio.css").read_text(encoding="utf-8").replace(".tt-daw", ".tt-daw" * 3)  # 세 번 겹쳐 Gradio의 글·단추 모양보다 앞서게
FRAME = "window.ttFrame = " + json.dumps((Path(__file__).parent / "assets" / "studio_frame.html").read_text(encoding="utf-8").strip()).replace("</", "<\\/") + ";"

# 곡 열기의 최근 작업 목록(app._job_list_html): 줄을 누르면 고르고, 두 번 누르거나 ⋯의 '열기'로 연다. 숨은 칸에 적어 Python에 알린다.
OPEN_JS = """
(() => {
  const box = id => document.querySelector(`#${id} textarea, #${id} input`);
  const put = (id, v) => { const b = box(id); if (!b) return; b.value = v; b.dispatchEvent(new Event("input", { bubbles: true })); };
  const pick = (row, go) => {
    document.querySelectorAll("#tt-joblist .tt-jrow").forEach(r => { r.classList.toggle("tt-on", r === row); r.setAttribute("aria-selected", r === row); });
    put("tt-job-pick", row.dataset.job);
    if (go) setTimeout(() => { const b = document.getElementById("tt-reopen"); if (b && !b.disabled) b.click(); }, 80);
  };
  const shut = keep => document.querySelectorAll("#tt-joblist details[open]").forEach(d => { if (d !== keep) d.open = false; });
  document.addEventListener("click", e => {
    if (!e.target.closest("#tt-joblist")) { shut(null); return; }
    const row = e.target.closest(".tt-jrow"), act = e.target.closest("[data-jact]");
    if (act && row) {
      e.preventDefault(); shut(null);
      if (act.dataset.jact === "open") pick(row, true);
      else put("tt-job-del", JSON.stringify({ name: row.dataset.job, n: Date.now() }));
    } else if (row && !e.target.closest("details")) pick(row, false);
  });
  document.addEventListener("toggle", e => { if (e.target.matches?.("#tt-joblist details") && e.target.open) { shut(e.target); e.target.lastElementChild.scrollIntoView({ block: "nearest" }); } }, true);  // 화면 아래 끝 줄의 메뉴도 다 보이게
  document.addEventListener("dblclick", e => { const row = e.target.closest("#tt-joblist .tt-jrow"); if (row && !e.target.closest("details")) pick(row, true); });
  document.addEventListener("keydown", e => {
    const row = e.target.closest?.("#tt-joblist .tt-jrow");
    if (row && e.target === row && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); pick(row, e.key === "Enter"); }
  });
  document.addEventListener("input", e => {
    if (!e.target.matches?.("#tt-joblist .tt-jfind")) return;
    const q = e.target.value.trim().toLowerCase();
    document.querySelectorAll("#tt-joblist .tt-jrow").forEach(r => { r.hidden = !!q && !r.textContent.toLowerCase().includes(q); });
  });
})();
"""

# 찾은 샘플 목록(app._found_list): ▶는 듣기, '트랙에 넣기'는 재생 위치(반복 중이면 반복 구간의 처음)에 넣기. 몇 번째인지만 보낸다.
FOUND_JS = """
(() => {
  const put = (id, v) => { const b = document.querySelector(`#${id} textarea, #${id} input`); if (!b) return; b.value = v; b.dispatchEvent(new Event("input", { bubbles: true })); };
  let last = 0, lastBtn = null;
  document.addEventListener("click", e => {
    const b = e.target.closest?.("#tt-found [data-fact]"); if (!b) return;
    const row = b.closest(".tt-frow"), i = +row.dataset.i, n = Date.now();
    if (b === lastBtn && n - last < 600) return;  // 두 번 눌러 두 번 들어가지 않게
    last = n; lastBtn = b;
    document.querySelectorAll("#tt-found .tt-frow").forEach(r => r.classList.toggle("tt-on", r === row));
    if (b.dataset.fact === "hear") { document.querySelectorAll("audio").forEach(a => a.pause()); put("tt-smp-hear", JSON.stringify({ i, n })); return; }
    const p = window.ttPlace && window.ttPlace(true); if (!p) return;
    put("tt-smp-put", JSON.stringify({ i, n, dir: p.dir, at: p.loop ? p.loop[0] : p.now, bars: p.bars, speed: p.speed, key: p.key }));
  });
})();
"""

# 끝나면 알림: 오래 걸린 일이 끝났을 때 이 창을 보고 있지 않으면 창 제목에 적고, 켜 두었으면 브라우저 알림도 띄운다.
# 숨은 창은 브라우저가 시계를 1분에 한 번까지 늦추므로 '완료' 글(jobs.DONE_SEC초)을 못 볼 수 있다. 그때는 끝났다고만 적는다.
DONE_JS = """
(() => {
  const LONG = window.ttDoneLong || 20000, KEY = "tt-done", can = () => "Notification" in window && window.isSecureContext;
  const on = () => { try { return can() && Notification.permission === "granted" && localStorage.getItem(KEY) === "1"; } catch (_) { return false; } };
  const away = () => document.hidden || !document.hasFocus();
  const face = () => document.querySelectorAll(".tt-bell").forEach(b => {
    b.hidden = !can(); b.setAttribute("aria-pressed", on());
    b.textContent = can() && Notification.permission === "denied" ? "🔕 브라우저가 알림을 막고 있어요" : on() ? "🔔 끝나면 알림 켜짐" : "🔔 끝나면 알림 받기";
  });
  document.addEventListener("click", async e => {
    if (!e.target.closest?.(".tt-bell")) return;
    const was = on();
    if (!was && Notification.permission === "default") await Notification.requestPermission();
    try { localStorage.setItem(KEY, was ? "0" : "1"); } catch (_) { /* 저장을 막은 브라우저 */ }
    face();
  });
  let began = 0, title = "", plain = null;
  const back = () => { if (plain !== null && !away()) { document.title = plain; plain = null; } };
  const tell = async text => {
    if (plain === null) plain = document.title;
    document.title = text;
    if (!on()) return;
    try { const n = new Notification("TrackTool", { body: text, icon: "/pwa_icon/192", tag: "tt-done" }); n.onclick = () => { window.focus(); n.close(); }; }
    catch (_) { (await navigator.serviceWorker?.getRegistration())?.showNotification("TrackTool", { body: text, icon: "/pwa_icon/192", tag: "tt-done" }); }  // 안드로이드
  };
  setInterval(() => {
    face(); back();
    const b = document.querySelector("#tt-jobs .tt-job b"), t = b ? b.textContent.trim() : "";
    if (t.startsWith("⏳")) { began = began || Date.now(); title = t.replace("⏳", "").replace(/\\d+%$/, "").trim(); return; }
    if (began && Date.now() - began >= LONG && away()) tell(t || `${title} 끝남`);
    began = 0;
  }, 1000);
  document.addEventListener("visibilitychange", back); window.addEventListener("focus", back);
})();
"""
NEWS_JS = """
(() => {
  let was = "", timer = 0;
  setInterval(() => {
    const x = document.getElementById("tt-status"); if (!x) return;
    const t = x.textContent.trim(); if (t === was) return; was = t; clearTimeout(timer); x.classList.remove("tt-new");
    if (!t || !document.documentElement.classList.contains("tt-studio")) return;
    x.classList.add("tt-new"); timer = setTimeout(() => x.classList.remove("tt-new"), 7000);
  }, 400);
  document.addEventListener("click", e => { const x = e.target.closest?.("#tt-status.tt-new"); if (x) x.classList.remove("tt-new"); });
})();
"""
BELL = '<button type="button" class="tt-bell" aria-pressed="false" hidden>🔔 끝나면 알림 받기</button>'

HEAD = ('<meta name="theme-color" content="#1f2937">'
        '<meta name="apple-mobile-web-app-title" content="TrackTool">'
        '<link rel="apple-touch-icon" href="/pwa_icon/192">'
        f"<style>{STUDIO}</style>"
        + "".join(f"<script>{x}</script>" for x in [FRAME, *JS, OPEN_JS, FOUND_JS, DONE_JS, NEWS_JS]))

# Gradio는 css의 선택자마다 앞에 .gradio-container… .contain을 붙인다. .gradio-container·body·html로 시작하는 규칙은 적용되지 않으므로 HEAD의 <style>에 넣는다.
# 640px 이하: 폰, 접은 폴드. 펼친 폴드·태블릿은 데스크톱 배치를 그대로 쓴다.
CSS = """
input[type=range] { touch-action: pan-y; }
/* 트랙 플레이어 */
.tt-player { padding: 8px 12px; background: var(--block-background-fill); height: 100%; }
.tt-player .tt-head { display: flex; align-items: center; gap: 8px; }
.tt-player .tt-head b { flex: 1; min-width: 0; overflow-wrap: anywhere; line-height: 1.3; }
.tt-player .tt-play { flex: none; width: 44px; height: 44px; border-radius: 50%; border: 0; background: #f97316; color: #111827; font-size: 16px; cursor: pointer; }
.tt-player .tt-time { font-size: 13px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.tt-player .tt-head a { padding: 10px 4px; font-size: 13px; }
.tt-player .tt-seek { position: relative; cursor: pointer; touch-action: pan-y; margin-top: 4px; }
.tt-player .tt-wave { display: block; width: 100%; height: 44px; }
.tt-player .tt-wave path { stroke: #f97316; stroke-width: .6; fill: none; }
.tt-player .tt-pos { position: absolute; top: 0; bottom: 0; left: 0; width: 2px; background: #ef4444; pointer-events: none; }
.tt-player small { display: block; margin-top: 2px; }
#tt-knobs { display: none !important; }
.tt-small, .tt-small p { font-size: 13px !important; color: var(--body-text-color-subdued); }
.tt-empty { padding: 24px 12px; text-align: center; }
#tt-keep label { flex: 1 1 340px; word-break: keep-all; font-variant-numeric: tabular-nums; }
/* Gradio가 전체에 건 overflow: hidden은 스크롤 칸이 되어 위 막대와 고른 음 칸이 화면에 붙지 못한다. clip은 넘침만 자르고 스크롤 칸을 만들지 않는다 */
.gradio-container { overflow: clip !important; }
#tt-info-ask, #tt-smp-span, #tt-smp-hear, #tt-smp-put, #tt-ai-do, #tt-ai-end, #tt-ai-ran, #tt-ai-said, #tt-note-ask, #tt-merge-ask, #tt-mix-ask, #tt-mix-out, #tt-sheet-ask, #tt-sheet-out, #tt-hear-ask, #tt-hear-out, #tt-pick-ask, #tt-save-ask, #tt-save-out, #tt-midi, #tt-own, #tt-loop, #tt-loop-ask, #tt-job-pick, #tt-job-del, #tt-recent { position: absolute !important; width: 1px !important; height: 1px !important; min-width: 0 !important; overflow: hidden !important;
  opacity: 0; pointer-events: none; }
/* 진행 막대: 어느 탭, 어느 위치에서도 보이게 화면 아래에 고정 */
#tt-jobs { position: fixed !important; left: 0; right: 0; bottom: 0; z-index: 900; pointer-events: none;
  margin: 0 !important; padding: 0 !important; border: 0 !important; background: none !important; overflow: visible !important; }
.tt-cards2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 8px; }
.tt-cards2 > div { display: flex; flex-direction: column; gap: 2px; padding: 12px; border: 1px solid var(--border-color-primary); border-radius: 10px; background: var(--background-fill-secondary); }
.tt-cards2 b { font-size: 20px; line-height: 1.3; overflow-wrap: anywhere; }
.tt-cards2 small { color: var(--body-text-color-subdued); font-size: 13px; }
.tt-found { display: flex; flex-direction: column; gap: 4px; }
.tt-frow { display: flex; align-items: center; gap: 12px; padding: 6px 8px; border-radius: 8px; }
.tt-frow:hover { background: var(--background-fill-secondary); }
.tt-frow.tt-on { background: rgba(59, 130, 246, .22); }
.tt-ftext { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.tt-ftext b { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tt-ftext small { color: var(--body-text-color-subdued); font-size: 13px; }
.tt-frow button { flex: none; min-width: 44px; min-height: 44px; padding: 0 12px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: none; color: var(--body-text-color); cursor: pointer; }
.tt-bell { min-height: 36px; padding: 0 12px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: none; color: var(--body-text-color); font-size: 14px; cursor: pointer; }
.tt-bell[aria-pressed=true] { border-color: #f97316; }
#tt-jobs .tt-job { background: #1f2937; color: #f9fafb; font-size: 14px; line-height: 1.5; padding: 10px 16px;
  padding-bottom: calc(10px + env(safe-area-inset-bottom)); overflow-wrap: anywhere; }
#tt-jobs .tt-job b { color: inherit; }
#tt-jobs .bar { height: 6px; margin-top: 6px; border-radius: 3px; background: #4b5563; overflow: hidden; }
#tt-jobs .bar i { display: block; height: 100%; border-radius: 3px; background: #f97316; transition: width .5s; }
#tt-jobs .bar i.wait { width: 100%; opacity: .5; }
.gradio-container .main.fillable { padding-bottom: 96px !important; }
/* 1. 곡 열기 (시안 02): 끌어 놓기·링크, 나누는 방법 카드, 최근 작업 목록과 ⋯ 메뉴. 누르는 것은 모두 48px 이상(폴드 48px, 아이패드 44pt) */
#tt-open .tt-drop { border: 2px dashed var(--border-color-primary) !important; border-radius: 10px; }
#tt-open .tt-link { align-items: flex-end; }
#tt-open button, #tt-open input:not([type=radio]):not([type=checkbox]), #tt-open select, #tt-open summary, #tt-open .tt-jrow { min-height: 48px; }
#tt-open .tt-cards .wrap { display: flex; flex-wrap: wrap; gap: 10px; }
#tt-open .tt-cards label { flex: 1 1 220px; min-width: 0; align-items: flex-start; padding: 12px 14px; border: 2px solid var(--border-color-primary);
  border-radius: 10px; white-space: pre-line; line-height: 1.45; cursor: pointer; }
#tt-open .tt-cards label > span { white-space: pre-line; }
#tt-open .tt-cards label.selected, #tt-open .tt-cards label:has(input:checked) { border-color: #f97316; background: rgba(249, 115, 22, .12); }
#tt-open .tt-cards input[type=radio] { width: 22px; height: 22px; margin-top: 2px; flex: none; }
#tt-open .tt-go { align-items: center; flex-wrap: wrap; }
#tt-open .tt-go > .block:last-child, #tt-open .tt-go > button { margin-left: auto; }
#tt-joblist .tt-jhead { display: flex; align-items: center; gap: 12px; margin: 8px 0; }
#tt-joblist .tt-jhead b { font-size: 16px; }
#tt-joblist .tt-jfind { margin-left: auto; width: min(260px, 50%); padding: 8px 12px; border: 1px solid var(--border-color-primary); border-radius: 8px;
  background: var(--input-background-fill); color: var(--body-text-color); font-size: 16px; box-sizing: border-box; }
#tt-joblist .tt-jlist { display: flex; flex-direction: column; gap: 4px; max-height: 420px; overflow-y: auto; }
#tt-joblist .tt-jrow { display: flex; align-items: center; gap: 10px; padding: 4px 4px 4px 12px; border-radius: 8px; cursor: pointer; box-sizing: border-box; }
#tt-joblist .tt-jrow[hidden] { display: none; }
#tt-joblist .tt-jrow:hover { background: var(--background-fill-secondary); }
#tt-joblist .tt-jrow.tt-on { background: rgba(59, 130, 246, .22); }
#tt-joblist .tt-jrow:focus-visible { outline: 2px solid #f97316; }
#tt-joblist .tt-jtext { flex: 1; min-width: 0; display: flex; flex-direction: column; }
#tt-joblist .tt-jtext b, #tt-joblist .tt-jtext small { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#tt-joblist .tt-jtext small { color: var(--body-text-color-subdued); font-size: 13px; }
#tt-joblist .tt-jmenu { position: relative; flex: none; }
#tt-joblist .tt-jmenu summary { list-style: none; width: 48px; display: flex; align-items: center; justify-content: center; border-radius: 8px; font-size: 20px; cursor: pointer; }
#tt-joblist .tt-jmenu summary::-webkit-details-marker { display: none; }
#tt-joblist .tt-jmenu[open] summary { background: var(--background-fill-secondary); }
/* ⋯ 옆으로, 그 줄 안에 편다. 아래로 펴면 스크롤되는 목록(.tt-jlist)에 잘려 '지우기'가 안 보인다 */
#tt-joblist .tt-jmenu > div { position: absolute; right: calc(100% + 2px); top: 0; z-index: 30; display: flex; box-sizing: border-box;
  background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: 8px; box-shadow: 0 8px 24px rgba(0, 0, 0, .35); }
#tt-joblist .tt-jmenu button { white-space: nowrap; min-width: 64px; padding: 0 14px; border: 0; border-radius: 6px; background: none; color: var(--body-text-color); font-size: 15px; cursor: pointer; }
#tt-joblist .tt-jmenu button:hover { background: var(--background-fill-secondary); }
#tt-joblist .tt-jmenu button[data-jact=del] { color: #f87171; }
#tt-open .label-wrap { align-items: center; }
#tt-open .label-wrap > .icon { align-self: center; height: auto !important; }
/* 48px로 키운 제목 줄에서 돌아간 화살표가 48px 너비가 되어 잘리지 않게 */
.tt-sure { border: 1px solid #f87171; border-radius: 10px; padding: 10px 12px; }
@media (max-width: 640px) {
  #tt-open .tt-cards label { flex-basis: 100%; }
  #tt-joblist .tt-jfind { width: 50%; }
  .gradio-container .main.fillable { padding: 12px 12px 96px !important; }
  /* 16px보다 작으면 아이폰·아이패드가 입력할 때 화면을 확대한다 */
  input:not([type=range]):not([type=checkbox]), textarea { font-size: 16px !important; }
  input[type=checkbox] { width: 22px; height: 22px; }
  #tt-chat { height: 200px !important; min-height: 0 !important; }
  .tt-stack { flex-direction: column !important; }
  .tt-stack > * { width: 100% !important; min-width: 0 !important; }
  /* 위 막대: 재생과 확대가 한 줄, (악기 듣기가 있으면 한 줄), 곡 상태가 한 줄 */
  .tab-wrapper button { padding-left: 4px !important; padding-right: 4px !important; font-size: 14px !important; }
}
/* 손가락 화면(폴드 48px, 아이패드 44pt): 누르는 것은 모두 48px. 트랙 칸은 넓혀서 이름과 단추를 한 줄에 둔다 */
@media (pointer: coarse) {
  .tab-wrapper, .tab-container { height: auto !important; min-height: 48px; }
  .tab-wrapper button { min-width: 48px; }
  .tab-wrapper button, .label-wrap { min-height: 48px; }
  label:has(> input[type=radio]), label:has(> input[type=checkbox]) { display: inline-flex; align-items: center; min-height: 48px; }
}
"""
