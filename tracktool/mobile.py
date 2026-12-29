"""폰·태블릿 화면과 설치형 웹앱(PWA) 설정. 계산은 모두 PC가 하고 폰은 화면만 보여 준다."""
from pathlib import Path

ICON = Path(__file__).parent / "assets" / "icon.png"

HEAD = ('<meta name="theme-color" content="#1f2937">'
        '<meta name="apple-mobile-web-app-title" content="TrackTool">'
        '<link rel="apple-touch-icon" href="/pwa_icon/192">'
        # 트랙 하나를 재생하면 듣던 트랙은 멈춘다
        '<script>document.addEventListener("play",e=>document.querySelectorAll(".tt-player audio")'
        '.forEach(a=>{if(a!==e.target)a.pause()}),true)</script>')

# 640px 이하: 폰, 접은 폴드. 펼친 폴드·태블릿은 데스크톱 배치를 그대로 쓴다.
CSS = """
input[type=range] { touch-action: pan-y; }
.tt-player { padding: 10px 12px; background: var(--block-background-fill); height: 100%; }
.tt-player .tt-head { display: flex; justify-content: space-between; gap: 8px; }
.tt-player .tt-wave { display: block; width: 100%; height: 48px; margin: 6px 0; }
.tt-player .tt-wave path { stroke: #f97316; stroke-width: .6; fill: none; }
.tt-player audio { display: block; width: 100%; height: 44px; }
.tt-player small { display: block; margin-top: 4px; }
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
  .tab-wrapper button { padding-left: 4px !important; padding-right: 4px !important; font-size: 14px !important; }
}
"""
