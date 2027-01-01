"""폰·태블릿 화면과 설치형 웹앱(PWA) 설정. 계산은 모두 PC가 하고 폰은 화면만 보여 준다."""
from pathlib import Path

ICON = Path(__file__).parent / "assets" / "icon.png"
JS = [(Path(__file__).parent / "assets" / f).read_text(encoding="utf-8") for f in ("player.js", "staff.js", "score.js")]

HEAD = ('<meta name="theme-color" content="#1f2937">'
        '<meta name="apple-mobile-web-app-title" content="TrackTool">'
        '<link rel="apple-touch-icon" href="/pwa_icon/192">'
        + "".join(f"<script>{x}</script>" for x in JS))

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
.tt-score .tt-hint { font-size: 13px; color: var(--body-text-color-subdued); }
.tt-score .tt-more summary { cursor: pointer; padding: 8px 0; font-size: 14px; }
.tt-score .tt-more b { font-size: 13px; min-width: 6em; }
.tt-score .tt-more button:disabled, .tt-score .tt-fx button:disabled { opacity: .45; }
.tt-score .tt-fx { flex-basis: 100%; }
.tt-score .tt-fx summary { cursor: pointer; padding: 8px 0; font-size: 14px; }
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
#tt-note-ask, #tt-merge-ask, #tt-mix-ask, #tt-mix-out, #tt-sheet-ask, #tt-sheet-out, #tt-hear-ask, #tt-hear-out, #tt-pick-ask, #tt-save-ask, #tt-save-out, #tt-midi, #tt-own, #tt-loop, #tt-loop-ask { position: absolute !important; width: 1px !important; height: 1px !important; min-width: 0 !important; overflow: hidden !important;
  opacity: 0; pointer-events: none; }
/* 진행 막대: 어느 탭, 어느 위치에서도 보이게 화면 아래에 고정 */
#tt-jobs { position: fixed !important; left: 0; right: 0; bottom: 0; z-index: 900; pointer-events: none;
  margin: 0 !important; padding: 0 !important; border: 0 !important; background: none !important; overflow: visible !important; }
#tt-jobs .tt-job { background: #1f2937; color: #f9fafb; font-size: 14px; line-height: 1.5; padding: 10px 16px;
  padding-bottom: calc(10px + env(safe-area-inset-bottom)); overflow-wrap: anywhere; }
#tt-jobs .tt-job b { color: inherit; }
#tt-jobs .bar { height: 6px; margin-top: 6px; border-radius: 3px; background: #4b5563; overflow: hidden; }
#tt-jobs .bar i { display: block; height: 100%; border-radius: 3px; background: #f97316; transition: width .5s; }
#tt-jobs .bar i.wait { width: 100%; opacity: .5; }
.gradio-container .main.fillable { padding-bottom: 96px !important; }
@media (max-width: 640px) {
  .gradio-container .main.fillable { padding: 12px 12px 96px !important; }
  /* 16px보다 작으면 아이폰·아이패드가 입력할 때 화면을 확대한다 */
  .gradio-container input:not([type=range]):not([type=checkbox]), .gradio-container textarea { font-size: 16px !important; }
  .gradio-container input[type=checkbox] { width: 22px; height: 22px; }
  #tt-chat { height: 200px !important; min-height: 0 !important; }
  .tt-stack { flex-direction: column !important; }
  .tt-stack > * { width: 100% !important; min-width: 0 !important; }
  .tt-score .tt-body { grid-template-columns: 76px minmax(0, 1fr); }
  .tt-score .tt-adjust b { width: 100%; }
  .tt-score .tt-adjust label { flex-basis: 100%; }
  .tt-score .tt-picked { width: 100%; }
  .tt-score .tt-pick .tt-act { margin-left: 0; width: 100%; }
  .tt-score .tt-pick select { flex: 1; min-width: 0; }
  .tab-wrapper button { padding-left: 4px !important; padding-right: 4px !important; font-size: 14px !important; }
}
"""
