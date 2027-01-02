"""폰·태블릿 화면과 설치형 웹앱(PWA) 설정. 계산은 모두 PC가 하고 폰은 화면만 보여 준다."""
from pathlib import Path

ICON = Path(__file__).parent / "assets" / "icon.png"
JS = [(Path(__file__).parent / "assets" / f).read_text(encoding="utf-8") for f in ("player.js", "staff.js", "score.js")]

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
BELL = '<button type="button" class="tt-bell" aria-pressed="false" hidden>🔔 끝나면 알림 받기</button>'

HEAD = ('<meta name="theme-color" content="#1f2937">'
        '<meta name="apple-mobile-web-app-title" content="TrackTool">'
        '<link rel="apple-touch-icon" href="/pwa_icon/192">'
        + "".join(f"<script>{x}</script>" for x in [*JS, OPEN_JS, FOUND_JS, DONE_JS]))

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
/* 노트 왼쪽의 트랙 칸과, 고른 트랙만 바꾸는 조정 칸 하나 */
.tt-score .tt-body { display: grid; grid-template-columns: 96px minmax(0, 1fr); background: #111827; border-radius: 6px; overflow: hidden; }
.tt-score .tt-heads { background: #1f2937; color: #f9fafb; border-right: 1px solid #4b5563; }
.tt-score .tt-corner { display: flex; flex-direction: column; justify-content: center; gap: 2px; padding: 2px 3px; box-sizing: border-box; }
.tt-score .tt-corner button { width: 100%; min-height: 20px !important; }
.tt-score .tt-head1 { box-sizing: border-box; border-top: 1px solid #374151; border-left: 4px solid var(--c); display: flex; flex-direction: column; justify-content: center; gap: 3px; padding: 2px 3px; min-width: 0; }
.tt-score .tt-head1.tt-on { background: #374151; box-shadow: inset 0 0 0 1px var(--c); }
.tt-score .tt-head1.tt-off { opacity: .55; }
.tt-score .tt-head1 > div { display: flex; gap: 2px; min-width: 0; }
.tt-score .tt-heads button { background: transparent; color: #f9fafb; border: 1px solid #6b7280; min-width: 0; min-height: 28px; padding: 0 1px; font-size: 11px; letter-spacing: -.5px; }
.tt-score .tt-heads button.tt-nm { width: 100%; border: 0; text-align: left; overflow: hidden; text-overflow: ellipsis; font-size: 12px; font-weight: 600; padding: 0 4px; }
.tt-score .tt-heads button.tt-nm[aria-checked=true] { background: var(--c); color: #111827; }
.tt-score .tt-heads button[data-k] { flex: 1 1 auto; }
.tt-score .tt-heads button[data-k][aria-pressed=true] { background: #f97316; color: #111827; border-color: #f97316; }
.tt-score .tt-adjust { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; margin-top: 6px; padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; min-height: 58px; box-sizing: border-box; }
.tt-score .tt-adjust b { min-width: 8em; overflow-wrap: anywhere; }
.tt-score .tt-adjust label { display: flex; align-items: center; gap: 8px; flex: 1 1 240px; font-size: 14px; white-space: nowrap; }
.tt-score .tt-adjust select { flex: 1; min-width: 0; font-size: 14px; }
.tt-score .tt-own { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; flex: 1 1 100%; }
.tt-score .tt-hits:not([hidden]) { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; flex: 1 1 100%; }
.tt-score .tt-adjust .tt-hits label { flex: 0 1 190px; }
.tt-score .tt-hits select { min-width: 0; }
.tt-score .tt-adjust .tt-own label { flex: 0 1 220px; }
.tt-score .tt-own input[type=text] { flex: 1; min-width: 0; padding: 8px; border: 1px solid var(--border-color-primary); border-radius: 6px; background: var(--input-background-fill); color: var(--body-text-color); font-size: 14px; }
.tt-score .tt-own input[type=color] { width: 44px; height: 40px; padding: 2px; border: 1px solid var(--border-color-primary); border-radius: 6px; background: none; cursor: pointer; }
.tt-score.tt-bare [data-a=copy], .tt-score.tt-bare [data-a=drop], .tt-score.tt-bare [data-a=newtrack], .tt-score.tt-bare [data-a=midi] { display: none; }
.tt-score .tt-cover { flex-basis: 100%; font-size: 13px; color: var(--body-text-color-subdued); }
.tt-score .tt-cover:empty { display: none; }
.tt-score .tt-adjust input[type=range] { flex: 1; min-width: 0; height: 32px; accent-color: #f97316; }
.tt-score .tt-adjust input[type=number] { width: 74px; padding: 6px; border: 1px solid var(--border-color-primary); border-radius: 6px; background: var(--input-background-fill); color: var(--body-text-color); font-size: 14px; }
.tt-small, .tt-small p { font-size: 13px !important; color: var(--body-text-color-subdued); }
.tt-empty { padding: 24px 12px; text-align: center; }
.tt-score.tt-plain [data-a=box], .tt-score.tt-plain [data-a=easy], .tt-score.tt-plain [data-a=maybe] { display: none; }
.tt-score.tt-plain .tt-sheet, .tt-score.tt-bare .tt-sheet { display: none; }
.tt-score .tt-sheet .tt-hint { margin: 0 0 6px; }
.tt-score.tt-plain [data-a=add], .tt-score.tt-plain [data-a=clean], .tt-score.tt-plain [data-a=merge] { display: none; }
.tt-score .tt-edit { display: flex; flex-wrap: wrap; gap: 6px 12px; flex-basis: 100%; }
.tt-score .tt-edit span { display: flex; align-items: center; gap: 4px; font-size: 14px; white-space: nowrap; }
.tt-score .tt-pick .tt-edit span { color: #f9fafb; }
.tt-score .tt-edit button { min-width: 44px; }
.tt-score .tt-edit input[data-val] { width: 4.6em; min-height: 40px; box-sizing: border-box; padding: 0 6px; border: 1px solid #4b5563; border-radius: 6px; background: #111827; color: #f9fafb; font-size: 16px; text-align: center; font-variant-numeric: tabular-nums; }
.tt-score .tt-edit input[data-val=s] { width: 5.6em; }
.tt-score .tt-edit input[data-val]:focus { outline: 2px solid #f97316; }
.tt-score .tt-edit input.tt-wrong { border-color: #f87171; background: #450a0a; }
.tt-score .tt-vel { position: relative; }
.tt-score .tt-vel::after { content: "세기"; position: absolute; left: 8px; bottom: 24px; font-size: 12px; color: #d1d5db; }
.tt-score .tt-edit .tt-unit { color: #d1d5db; }
.tt-score { position: relative; }
.tt-score .tt-menu { position: absolute; z-index: 40; min-width: 190px; padding: 4px; border: 1px solid #4b5563; border-radius: 8px; background: #1f2937; box-shadow: 0 8px 24px rgba(0, 0, 0, .45); }
.tt-score .tt-menu:not([hidden]) { display: flex; flex-direction: column; }
.tt-score .tt-menu button { display: flex; justify-content: space-between; gap: 16px; min-height: 36px; padding: 0 12px; border: 0; border-radius: 5px; background: none; color: #f9fafb; font-size: 14px; text-align: left; align-items: center; }
.tt-score .tt-menu button:hover, .tt-score .tt-menu button:focus { background: #374151; }
.tt-score .tt-menu small { color: #d1d5db; }
.tt-score .tt-roll.tt-adding { cursor: copy; }
.tt-score.tt-busy .tt-pick button, .tt-score.tt-busy [data-a=undo], .tt-score.tt-busy [data-a=redo], .tt-score.tt-busy [data-a=clean], .tt-score.tt-busy [data-a=merge], .tt-score.tt-busy .tt-own, .tt-score.tt-busy [data-a=newtrack] { opacity: .45; pointer-events: none; }
/* 노트 보기 */
.tt-score button, .tt-score select { padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border-color-primary);
  background: var(--button-secondary-background-fill); color: var(--button-secondary-text-color); font-size: 13px; min-height: 40px; min-width: 40px; white-space: nowrap; }
.tt-score button { margin: 0 !important; }
.tt-score [hidden] { display: none !important; }
.tt-score button.tt-go, .tt-score button[aria-pressed=true] { background: #f97316; border-color: #f97316; color: #111827; }
.tt-score .tt-top { position: sticky; top: 0; z-index: 20; background: var(--block-background-fill); padding-top: 4px; }
.tt-score .tt-bar, .tt-score .tt-tools { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 6px 0; }
.tt-score .tt-right { margin-left: auto; display: flex; gap: 6px; }
.tt-score .tt-now { font-variant-numeric: tabular-nums; font-size: 14px; }
/* 위 막대의 곡 상태 칸. 값이 바뀌어도 자리가 흔들리지 않게 너비를 잡아 둔다 */
.tt-score .tt-lcd { display: inline-flex; align-items: center; gap: 2px; padding: 0 8px; border-radius: 8px; background: #111827; color: #f9fafb; font-variant-numeric: tabular-nums; }
.tt-score .tt-lcd > * { padding: 0 6px; font-size: 14px; white-space: nowrap; text-align: center; }
.tt-score .tt-lcd > span { color: #f9fafb; }  /* 밝은 화면에서는 Gradio가 글자를 어둡게 정한다 */
.tt-score .tt-lcd > button { background: none; border: 0; color: #fdba74; }
.tt-score .tt-lcd .tt-pos { min-width: 3.4em; font-weight: 700; font-size: 16px; }
.tt-score .tt-lcd .tt-key { min-width: 4.2em; }
.tt-score .tt-lcd [data-a=tochord] { min-width: 4.6em; }
.tt-score .tt-shorts { padding: 8px 10px; margin-bottom: 6px; border: 1px solid var(--border-color-primary); border-radius: 8px; font-size: 13px; max-height: 45vh; overflow-y: auto; }
.tt-score .tt-shorts small { margin-left: 8px; color: var(--body-text-color-subdued); }
.tt-score .tt-shorts dl { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 4px 16px; margin: 6px 0 0; }
.tt-score .tt-shorts dl div { display: flex; gap: 8px; }
.tt-score .tt-shorts dt { min-width: 4.6em; font-weight: 700; }
.tt-score .tt-shorts dd { margin: 0; }
@media (pointer: coarse) and (max-width: 480px) { .tt-score .tt-right [data-a=keys] { display: none; } }
@media (pointer: coarse) { .tt-score .tt-top button, .tt-score .tt-top select { min-height: 48px; min-width: 48px; } }
@media (pointer: coarse) { .tt-score .tt-pick button, .tt-score .tt-pick select, .tt-score .tt-edit input[data-val] { min-height: 48px; min-width: 48px; } }
.tt-score .tt-hint { font-size: 13px; color: var(--body-text-color-subdued); }
.tt-score .tt-more summary { cursor: pointer; padding: 8px 0; font-size: 14px; }
.tt-score .tt-more b { font-size: 13px; min-width: 6em; }
.tt-score .tt-more button:disabled, .tt-score .tt-fx button:disabled { opacity: .45; }
.tt-score .tt-fx { flex-basis: 100%; }
.tt-score .tt-fx summary { cursor: pointer; padding: 8px 0; font-size: 14px; }
#tt-keep label { flex: 1 1 340px; word-break: keep-all; font-variant-numeric: tabular-nums; }
.tt-score .tt-slots { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
.tt-score .tt-slots button { flex: 1 1 130px; }
.tt-score .tt-slots .tt-lit { border-color: #f97316; box-shadow: inset 0 -3px #f97316; }
.tt-score .tt-slots .tt-lit[aria-pressed=true] { box-shadow: inset 0 -3px #111827; }
.tt-score .tt-eq { display: block; width: 100%; height: 170px; margin-bottom: 6px; border-radius: 8px; }
.tt-score .tt-eq[hidden], .tt-score .tt-knobs2 > .tt-bar[hidden] { display: none; }
.tt-score .tt-knobs2 > .tt-bar label { flex: 0 1 260px; }
.tt-score .tt-knobs2 > .tt-bar > b { display: none; }
@media (pointer: coarse) { .tt-score .tt-fx button { min-height: 48px; } .tt-score .tt-knobs2 input[type=range] { min-height: 48px; } }
.tt-score .tt-fx b { font-size: 13px; min-width: 7em; }
.tt-score .tt-fx label { font-size: 13px; display: inline-flex; align-items: center; gap: 4px; }
.tt-score .tt-fx input[type=range] { width: 96px; min-height: 32px; }
.tt-score .tt-fx output { min-width: 4.2em; font-variant-numeric: tabular-nums; }
.tt-score .tt-head1 { position: relative; }
.tt-score .tt-by { position: absolute; left: 6px; bottom: 1px; max-width: calc(100% - 12px); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font: 10px/1.2 sans-serif; color: #fdba74; }
.tt-score .tt-ab { display: inline-flex; gap: 4px; }
.tt-score .tt-top1 { position: absolute; right: 4px; top: 2px; font: 10px/1.2 sans-serif; font-variant-numeric: tabular-nums; color: #9ca3af; }
.tt-score .tt-top1.tt-hot { color: #f87171; font-weight: 700; }
.tt-score .tt-marks { display: flex; flex-wrap: wrap; gap: 4px; }
.tt-score .tt-range, .tt-score .tt-clip span, .tt-score .tt-chord, .tt-score .tt-bpm { font-size: 13px; }
.tt-score input[data-mark] { min-height: 40px; width: 11em; padding: 4px 8px; border-radius: 6px; border: 1px solid var(--border-color-primary); background: var(--input-background-fill); color: var(--body-text-color); font-size: 16px; }
.tt-score .tt-roll { position: relative; overflow-x: auto; overflow-y: hidden; background: #111827; touch-action: pan-x pan-y; }
.tt-score .tt-roll:focus-visible { outline: 2px solid #f97316; }
.tt-score .tt-roll.tt-boxing { touch-action: none; overscroll-behavior: contain; cursor: crosshair; }
.tt-score .tt-roll canvas { position: sticky; left: 0; display: block; }
.tt-score .tt-ruler, .tt-score .tt-line { position: absolute; top: 0; cursor: ew-resize; touch-action: none; user-select: none; -webkit-user-select: none; }
.tt-score .tt-ruler { left: 0; height: 46px; }
.tt-score .tt-line { width: 24px; bottom: 0; }
/* 음표를 고르면 화면 아래에 붙는 편집 줄 */
.tt-score .tt-pick { position: sticky; bottom: 0; z-index: 20; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 6px;
  padding: 8px 10px calc(8px + env(safe-area-inset-bottom)); background: #1f2937; color: #f9fafb; border-radius: 8px; }
body:has(#tt-jobs .tt-job) .tt-score .tt-pick { bottom: 64px; }  /* 진행 막대에 가리지 않게 */
.tt-score .tt-picked { color: #f9fafb !important; font-size: 14px; }
.tt-score .tt-pick .tt-act { display: flex; flex-wrap: wrap; gap: 6px; margin-left: auto; }
.block:has(.tt-score), .block:has(.tt-score) *:has(> .tt-score) { overflow: visible !important; }
/* Gradio가 전체에 건 overflow: hidden은 스크롤 칸이 되어 위 막대와 고른 음 칸이 화면에 붙지 못한다. clip은 넘침만 자르고 스크롤 칸을 만들지 않는다 */
.gradio-container { overflow: clip !important; }
.tt-score .tt-pick { max-height: 42vh; overflow-y: auto; box-sizing: border-box; }  /* 좁은 화면에서 악보를 다 가리지 않게 */
#tt-info-ask, #tt-smp-span, #tt-smp-hear, #tt-smp-put, #tt-note-ask, #tt-merge-ask, #tt-mix-ask, #tt-mix-out, #tt-sheet-ask, #tt-sheet-out, #tt-hear-ask, #tt-hear-out, #tt-pick-ask, #tt-save-ask, #tt-save-out, #tt-midi, #tt-own, #tt-loop, #tt-loop-ask, #tt-job-pick, #tt-job-del, #tt-recent { position: absolute !important; width: 1px !important; height: 1px !important; min-width: 0 !important; overflow: hidden !important;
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
#tt-open .label-wrap > .icon { align-self: center; height: auto !important; }  /* 48px로 키운 제목 줄에서 돌아간 화살표가 48px 너비가 되어 잘리지 않게 */
.tt-sure { border: 1px solid #f87171; border-radius: 10px; padding: 10px 12px; }
@media (max-width: 640px), (pointer: coarse) and (max-height: 850px) {
  /* 고른 음 칸: 값 넷을 맨 위 두 줄에 두고 나머지는 칸 안에서 넘긴다. 고른 음표가 위에 보여야 한다 */
  .tt-score .tt-pick { max-height: 30vh; align-content: flex-start; }
  .tt-score .tt-picked { width: 100%; order: -2; }
  .tt-score .tt-edit { order: -1; gap: 6px; }
  .tt-score .tt-edit span { gap: 2px; }
  .tt-score .tt-edit input[data-val] { width: 4em; }
  .tt-score .tt-edit input[data-val=s] { width: 4.9em; }
  .tt-score .tt-edit button { padding-left: 6px; padding-right: 6px; }
}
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
  .tt-score .tt-top .tt-right { order: 1; }
  .tt-score .tt-top .tt-ab { order: 2; flex-basis: 100%; align-items: center; }
  .tt-score .tt-top .tt-lcd { order: 3; flex: 1 1 100%; justify-content: space-between; padding: 0 2px; }
  .tt-score .tt-lcd > * { padding: 0 4px; }
  .tt-score .tt-body { grid-template-columns: 76px minmax(0, 1fr); }
  .tt-score .tt-adjust b { width: 100%; }
  .tt-score .tt-adjust label { flex-basis: 100%; }
  .tt-score .tt-pick .tt-act { margin-left: 0; width: 100%; }
  .tt-score .tt-pick select { flex: 1; min-width: 0; }
  .tab-wrapper button { padding-left: 4px !important; padding-right: 4px !important; font-size: 14px !important; }
}
/* 손가락 화면(폴드 48px, 아이패드 44pt): 누르는 것은 모두 48px. 트랙 칸은 넓혀서 이름과 단추를 한 줄에 둔다 */
.tt-score .tt-hands { grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)) !important; margin-bottom: 10px !important; }
.tt-score .tt-hands dt { min-width: 7em !important; }
@media (pointer: coarse) {
  .tt-score button, .tt-score select, .tt-score input[type=number], .tt-score input[data-mark], .tt-score .tt-menu button { min-height: 48px; }
  .tt-score .tt-adjust input[type=range], .tt-score summary { min-height: 48px; box-sizing: border-box; }
  .tt-score summary { padding: 13px 0 !important; }
  .tt-score .tt-heads, .tt-score .tt-roll { user-select: none; -webkit-user-select: none; -webkit-touch-callout: none; }
  .tt-score .tt-body { grid-template-columns: 180px minmax(0, 1fr); }
  .tt-score .tt-head1 { flex-direction: row; align-items: center; }
  .tt-score .tt-heads button { min-height: 48px; font-size: 13px; }
  .tt-score .tt-corner { flex-direction: row; align-items: center; }
  .tt-score .tt-corner button { min-height: 40px !important; }
  .tt-score .tt-heads button.tt-nm { flex: 1; width: auto; font-size: 13px; line-height: 1.25; white-space: normal; word-break: keep-all; overflow-wrap: anywhere; max-height: 52px; }
  .tt-score .tt-heads button[data-k] { flex: none; width: 48px; }
  .tt-score .tt-top1 { right: auto; left: 8px; }
  .tt-score .tt-on .tt-top1, .tt-score .tt-on .tt-by { color: #f9fafb; }
  .tab-wrapper, .tab-container { height: auto !important; min-height: 48px; }
  .tt-score button, .tt-score select, .tab-wrapper button { min-width: 48px; }
  .tab-wrapper button, .label-wrap { min-height: 48px; }
  label:has(> input[type=radio]), label:has(> input[type=checkbox]) { display: inline-flex; align-items: center; min-height: 48px; }
}
@media (pointer: coarse) and (max-width: 900px) {
  .tt-score .tt-top .tt-right { order: 1; }
  .tt-score .tt-top .tt-ab { order: 2; flex-basis: 100%; align-items: center; }
  .tt-score .tt-top .tt-lcd { order: 3; flex: 1 1 100%; justify-content: space-between; }
}
@media (pointer: coarse) and (max-width: 640px) { .tt-score .tt-shorts .tt-kb { display: none; } }
@media (pointer: coarse) and (max-width: 520px) {
  .tt-score .tt-body { grid-template-columns: 112px minmax(0, 1fr); }
  .tt-score .tt-top .tt-lcd > * { min-width: 0 !important; padding: 0 2px; font-size: 12px; letter-spacing: -.3px; }
  .tt-score .tt-top .tt-lcd > button { min-width: 44px !important; }
  .tt-score .tt-head1 { flex-direction: column; align-items: stretch; justify-content: flex-start; }
  .tt-score .tt-heads button.tt-nm { flex: none; width: 100%; white-space: nowrap; }
  .tt-score .tt-by { top: 2px; bottom: auto; left: 46px; max-width: 60px; }
  .tt-score .tt-heads button[data-k] { flex: 1; width: auto; }
}
"""
