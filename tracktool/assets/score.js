// 노트 보기: 화음 줄 + 트랙별 음표·파형을 한 시간축에 그린다. 보이는 부분만 그려서 긴 곡도 폰에서 가볍다.
(() => {
  const COLORS = ["#f97316", "#38bdf8", "#a3e635", "#f472b6", "#facc15", "#a78bfa", "#34d399", "#fb7185", "#60a5fa", "#fbbf24",
    "#4ade80", "#e879f9", "#2dd4bf", "#fca5a5", "#93c5fd", "#d9f99d"];
  // EQ가 주파수 f를 몇 dB 바꾸는가. 소리를 만드는 effects.py의 biquad()·sections()와 같은 공식이다(맞는지는 tests/test_fx_panel.py가 견준다)
  const eqDb = window.ttEqDb = (fx, f, sr = 44100) => {
    const w = 2 * Math.PI * f / sr, one = (kind, at, gain, q) => {
      const v = 2 * Math.PI * Math.min(at, sr * 0.45) / sr, A = 10 ** (gain / 40), c = Math.cos(v), al = Math.sin(v) / (2 * q), r = 2 * Math.sqrt(A) * al;
      const [b, a] = kind === "peak" ? [[1 + al * A, -2 * c, 1 - al * A], [1 + al / A, -2 * c, 1 - al / A]]
        : kind === "low" ? [[A * (A + 1 - (A - 1) * c + r), 2 * A * (A - 1 - (A + 1) * c), A * (A + 1 - (A - 1) * c - r)], [A + 1 + (A - 1) * c + r, -2 * (A - 1 + (A + 1) * c), A + 1 + (A - 1) * c - r]]
        : kind === "high" ? [[A * (A + 1 + (A - 1) * c + r), -2 * A * (A - 1 + (A + 1) * c), A * (A + 1 + (A - 1) * c - r)], [A + 1 - (A - 1) * c + r, 2 * (A - 1 - (A + 1) * c), A + 1 - (A - 1) * c - r]]
        : [[(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al]];
      const size = k => Math.hypot(k[0] + k[1] * Math.cos(w) + k[2] * Math.cos(2 * w), k[1] * Math.sin(w) + k[2] * Math.sin(2 * w));
      return 20 * Math.log10(Math.max(size(b) / size(a), 1e-9));
    }, S = 0.7071;
    return (fx.cut ? one("cut", fx.cut, 0, S) : 0) + (fx.low ? one("low", 120, fx.low, S) : 0) + (fx.mid ? one("peak", fx.midf || 1000, fx.mid, 1) : 0) + (fx.high ? one("high", 8000, fx.high, S) : 0);
  };
  const HEAD = 46, NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const clock = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  const HITS = { 36: "킥", 38: "스네어", 42: "하이햇", 45: "탐", 49: "심벌" };
  // 새 악기 트랙의 드럼 키트: General MIDI의 타악기 자리
  const KIT = { 35: "킥 2", 36: "킥", 37: "림", 38: "스네어", 39: "박수", 40: "스네어 2", 41: "낮은 탐", 42: "하이햇", 43: "낮은 탐 2", 44: "하이햇 발", 45: "중간 탐", 46: "열린 하이햇",
    47: "중간 탐 2", 48: "높은 탐", 49: "크래시", 50: "높은 탐 2", 51: "라이드", 52: "차이나", 53: "라이드 벨", 54: "탬버린", 55: "스플래시", 56: "카우벨", 57: "크래시 2" };
  const pitch = p => NAMES[p % 12] + (Math.floor(p / 12) - 1);

  // Gradio는 새 내용을 그릴 때 바깥 상자(host)를 다시 쓴다. 상자에 동작을 걸면 다시 그릴 때마다 쌓이므로 안에 새 칸을 만들어 쓴다
  async function start(host) {
    const conf = JSON.parse(host.dataset.conf), voices = Object.fromEntries(Object.entries(conf.voices).filter(([t]) => conf.tracks.includes(t)));  // 악기로 연주하는 트랙 {트랙: 악기}
    const root = document.createElement("div");
    root.className = "tt-score"; host.replaceChildren(root);
    root.textContent = "노트를 불러오는 중…";
    let D;
    try { D = await (await fetch(conf.data)).json(); } catch (e) { root.textContent = "노트를 불러오지 못했어요. 새로고침해 주세요."; return; }
    if (!root.isConnected) return;  // 받는 사이에 또 새로 그렸다
    // 위: 듣기와 재생(넘겨도 화면에 붙어 있다) / 가운데: 악보 / 아래: 음표를 고르면 나오는 편집 줄
    root.innerHTML = `<div class="tt-top"><div class="tt-bar"><button data-a="play" class="tt-go">▶ 재생</button><button data-a="stop" title="멈추고 처음으로">■ 정지</button><button data-a="loop" aria-pressed="false" title="구간 반복 (C)">⟲ 반복</button><span class="tt-ab" role="group" aria-label="듣는 소리" hidden><button data-a="hearraw" title="분리된 원래 소리로 듣기 (A)">원본 재생</button><button data-a="hearplay" title="고른 악기로 연주한 소리로 듣기 (A)">악기 연주</button><label title="악기로 연주할 때만 쓰입니다. 원래 소리와 노트는 그대로예요">박자 <select data-grid aria-label="연주 박자"><option value="1">딱 맞춤</option><option value="0.5">반쯤 맞춤</option><option value="0">친 그대로</option></select></label></span><span class="tt-lcd" role="group" aria-label="지금 자리와 곡의 빠르기·박자·조·화음"><span class="tt-pos" title="마디 . 박"></span><span class="tt-now" title="지금 / 전체"></span><button data-a="totempo" title="빠르기 고치기"></button><button data-a="tometer" title="박자 고치기"></button><span class="tt-key" title="지금 자리의 조"></span><button data-a="tochord" title="지금 자리의 화음 고치기"></button></span>
        <span class="tt-right"><button data-a="out" aria-label="축소" title="축소 (-)">−</button><button data-a="in" aria-label="확대" title="확대 (+)">+</button><button
        data-a="fit" aria-label="곡 전체를 한 화면에" title="곡 전체를 한 화면에">⤢</button><button data-a="keys" aria-expanded="false" aria-label="단축키" title="단축키 보기">⌨</button></span></div>
      <div class="tt-shorts" hidden></div>
      <div class="tt-mix" role="status"></div></div>
      <div class="tt-body"><div class="tt-heads" role="group" aria-label="트랙"><div class="tt-corner"><button data-a="pickall"></button><button data-a="all" hidden>모두 듣기</button></div></div>
        <div class="tt-roll" tabindex="0" aria-label="화음과 트랙별 음표"><canvas></canvas><div class="tt-space"></div><div class="tt-ruler" title="끌어서 재생 위치 옮기기"></div><div class="tt-line" title="끌어서 재생 위치 옮기기"></div></div></div>
      <div class="tt-adjust"><b></b><label>볼륨 <input type="range" data-k="gain" min="-30" max="12" step="0.5" aria-label="볼륨"><input
        type="number" data-k="gain" min="-30" max="12" step="0.5" aria-label="볼륨 숫자"> dB</label><label>좌우 <input type="range" data-k="pan" min="-1" max="1" step="0.05" aria-label="좌우"><input
        type="number" data-k="pan" min="-1" max="1" step="0.05" aria-label="좌우 숫자"></label><label class="tt-voice">소리 <select data-k="voice" aria-label="소리"></select></label><span class="tt-hits" hidden title="찾은 타격만 바뀝니다. 심벌과 못 찾은 약한 타격은 원래 소리로 남습니다">타격 소리 <label>모두 <select data-hit="all"></select></label><label>킥 <select data-hit="36"></select></label><label>스네어 <select data-hit="38"></select></label><label>하이햇 <select data-hit="42"></select></label><label>탐 <select data-hit="45"></select></label></span><button data-a="own" title="한 음이나 한 번 친 소리(20초까지)를 넣어 악기나 드럼 타격으로 씁니다">내 소리 넣기</button><span class="tt-own"><label class="tt-name">이름 <input type="text" maxlength="40" data-name aria-label="트랙 이름"></label><input type="color" data-color aria-label="트랙 색" title="트랙 색"><button data-a="trackup" aria-label="트랙을 위로" title="트랙을 위로">▲</button><button data-a="trackdown" aria-label="트랙을 아래로" title="트랙을 아래로">▼</button><button data-a="copy">복제</button><button data-a="drop">트랙 지우기</button><button data-a="zero">처음 값으로</button><button data-a="merge" title="한 악기가 두 트랙으로 갈라졌을 때 하나로 더합니다">고른 트랙 합치기</button></span><small class="tt-cover"></small>
        <details class="tt-fx"><summary></summary><div class="tt-slots" role="group" aria-label="효과"></div><div class="tt-knobs2"></div><div class="tt-bar"><b>자동화</b><button data-a="rgain" aria-pressed="false">볼륨 그리기</button><button data-a="rpan" aria-pressed="false">좌우 그리기</button><button data-a="rclear">선 지우기</button><button data-a="fxoff">효과 모두 끄기</button><small class="tt-ride"></small></div></details></div>
      <div class="tt-tools"><button data-a="box" aria-pressed="false">⬚ 끌어서 고르기</button><button data-a="fixed">옮긴 음표 고르기</button><button
        data-a="undo">↶ 되돌리기</button><button data-a="redo">↷ 다시 하기</button><button data-a="add" aria-pressed="false">＋ 음 넣기</button><button data-a="newtrack" title="음표를 직접 넣어 악기로 연주하는 빈 트랙">＋ 새 악기 트랙</button><span class="tt-hint"></span></div>
      <details class="tt-more tt-sheet"><summary>오선 악보 — 고른 트랙만, 고르지 않으면 모든 트랙</summary><p class="tt-hint" role="status"></p><div></div></details>
      <details class="tt-more tt-parts"><summary>구간 편집 — 빼기·되풀이·복사·옮기기·늘이기·루프·표시</summary>
        <div class="tt-bar"><b>구간</b><span class="tt-range" role="status"></span></div>
        <div class="tt-bar"><b>고칠 곳</b><select data-where aria-label="고칠 곳"><option value="all">곡 전체</option><option value="some">고른 트랙만</option></select><button data-a="pcut"></button><button data-a="prepeat">바로 뒤에 한 번 더</button><button data-a="pcopy">복사</button><button data-a="pmove">오려 두기</button><button data-a="pblank" title="이 구간 앞에 같은 길이의 빈 자리를 넣습니다">앞에 빈 자리 넣기</button><button data-a="plonger" title="고른 트랙의 이 구간을 한 박 길게. 늘어난 만큼 뒤를 덮습니다">한 박 늘이기</button><button data-a="pshorter" title="고른 트랙의 이 구간을 한 박 짧게. 줄어든 만큼 빕니다">한 박 줄이기</button></div>
        <div class="tt-bar tt-clip" hidden><b>붙이기</b><span></span><button data-a="ppaste" class="tt-go">재생 위치에 붙이기</button><button data-a="pdrop">그만두기</button></div>
        <div class="tt-bar"><b>루프</b><button data-a="loopadd" title="딱 한 바퀴만 잘라 낸 소리 파일(60초까지)을 곡의 박자에 맞춰 새 트랙으로 넣습니다">루프 파일 넣기</button><label>빠르기 <select data-loopspeed aria-label="루프 빠르기"><option value="auto">자동</option><option value="half">절반으로 보기</option><option value="double">두 배로 보기</option></select></label><label><input type="checkbox" data-loopkey checked> 곡의 조에 맞추기</label><small>⟲ 반복을 켰으면 그 구간에, 아니면 재생 위치의 마디부터 8마디에 넣어요.</small></div>
        <div class="tt-bar"><b>표시</b><span class="tt-marks"></span><input type="text" data-mark maxlength="24" placeholder="이름 (예: 후렴)" aria-label="표시 이름"><button data-a="markadd">재생 위치에 표시</button><button data-a="markdel" hidden>이 표시 지우기</button><button data-a="markfind" title="화음과 쉬는 트랙이 되풀이되는 모양을 여덟 마디씩 견줍니다. 틀릴 수 있어요">비슷한 구간 찾기</button></div></details>
      <details class="tt-more tt-beats"><summary>박자·화음 고치기</summary>
        <div class="tt-bar"><b>빠르기</b><span class="tt-bpm"></span><button data-a="bdouble">2배로</button><button data-a="bhalf">절반으로</button><button data-a="bsteady" title="처음부터 끝까지 같은 빠르기로 만든 곡이면 박을 한 줄로 고르게 맞춥니다">고르게</button></div>
        <div class="tt-bar"><b>마디</b><select data-meter aria-label="한 마디의 박 수"></select><button data-a="bfirst">재생 위치가 첫 박</button></div>
        <div class="tt-bar"><b>박 자리</b><button data-a="bpull" title="재생 위치에서 가장 가까운 박 하나를 재생 위치로 옮깁니다">가까운 박을 재생 위치로</button><button data-a="bback" aria-label="모든 박을 0.01초 앞으로">모두 ◀</button><button data-a="bahead" aria-label="모든 박을 0.01초 뒤로">모두 ▶</button><button data-a="bfine" title="박마다 소리가 커지는 순간을 찾아 맞춥니다">소리에 맞추기</button><button data-a="bfound">처음 찾은 박으로</button></div>
        <div class="tt-bar"><b>화음</b><span class="tt-chord" role="status"></span><select data-root aria-label="근음"></select><select data-shape aria-label="화음 종류"></select><button data-a="cset">바꾸기</button><button data-a="cnone">화음 없음</button></div>
        <div class="tt-bar"><b>음</b><button data-a="cfit" title="고른 음을 그 자리 화음의 가장 가까운 음으로 옮깁니다">고른 음을 화음에 맞추기</button></div></details>
      <details class="tt-more"><summary>더보기 — 화음·놓친 음·MIDI·구간·소리 예시</summary>
        <div class="tt-bar"><b>음표 가져오기</b><button data-a="midi" title="MIDI 파일의 트랙마다 새 악기 트랙을 만듭니다">MIDI 불러오기</button><button data-a="again" title="지금 소리에서 음표를 처음부터 다시 찾습니다. 음표에 한 편집은 사라지고 되돌릴 수 없습니다. 소리와 새 악기 트랙은 그대로입니다">노트 새로 찾기</button></div>
        <div class="tt-bar"><b>보기</b><button data-a="easy"></button><button data-a="maybe" aria-pressed="false">놓친 음 후보</button></div>
        <div class="tt-bar"><b>분리 보정</b><button data-a="clean" title="쉬는 트랙에 남은 다른 악기 소리를 제 트랙으로 옮깁니다. 모두 더한 소리는 그대로입니다">새어 든 소리 치우기</button></div>
        <div class="tt-bar"><b>내보낼 구간</b><button data-a="from">재생 위치부터</button><button data-a="to">재생 위치까지</button><button data-a="span">반복 구간</button><button data-a="whole">곡 전체</button></div>
        <div class="tt-bar"><b>소리 뽑기 예시</b><button data-a="ex0">예시 시작</button><button data-a="want">여기까지 뽑을 소리</button><button
          data-a="other">여기까지 다른 소리</button><span class="tt-ex" role="status"></span></div></details>
      <div class="tt-pick" hidden><span class="tt-picked" role="status"></span><button data-a="note" title="고른 음을 다시 들어 봅니다">♪ 듣기</button><select data-hear aria-label="음표를 누를 때 들을 소리"><option value="track">누르면: 트랙 소리</option><option value="tone">누르면: 그 음만 (맑은 소리)</option><option value="off">누르면: 소리 없음</option></select><button data-a="same">같은 음 모두</button><button data-a="after" title="고른 음부터 같은 트랙의 뒤쪽 음을 모두 고릅니다">뒤의 음 모두</button><button data-a="soft" title="고른 음 가운데 가운데 세기의 6할보다 여린 음만 남깁니다. 하나만 골랐으면 그 트랙 전체에서 찾습니다">여린 음만</button><button data-a="clear">선택 풀기</button>
        <span class="tt-act"><select aria-label="옮길 트랙"></select><button data-a="move" class="tt-go">옮기기</button><button data-a="back">원래 자리로</button><button
        data-a="erase">소리 지우기</button></span>
        <div class="tt-edit"><span>높이 <button data-a="down" aria-label="반음 내리기">♭ −</button><input type="text" data-val="p" aria-label="높이 값" title="음이름(C4, F#3, Bb2)이나 번호(0~127)를 적고 Enter" autocomplete="off" spellcheck="false"><button data-a="up" aria-label="반음 올리기">♯ ＋</button></span>
        <span>위치 <button data-a="left" aria-label="앞으로 조금">◀</button><input type="text" data-val="s" aria-label="위치 값" title="" autocomplete="off" spellcheck="false"><button data-a="right" aria-label="뒤로 조금">▶</button></span>
        <span>길이 <button data-a="shorter" aria-label="짧게">−</button><input type="text" data-val="d" aria-label="길이 값" title="" autocomplete="off" spellcheck="false"><small class="tt-unit"></small><button data-a="longer" aria-label="길게">＋</button><button data-a="legato" title="다음 음이 시작할 때까지로 길이를 맞춥니다. 빈틈은 잇고 겹침은 줄여요">다음 음까지</button></span>
        <span>세기 <button data-a="softer" aria-label="작게">−</button><input type="text" data-val="v" aria-label="세기 값" title="6~127을 적고 Enter" autocomplete="off" spellcheck="false"><button data-a="louder" aria-label="크게">＋</button></span>
        <span><select data-snap aria-label="맞출 박자"><option value="1">1박</option><option value="2">반 박</option><option value="4" selected>1/4박</option><option value="3">셋잇단</option><option value="2s">8분 스윙</option><option value="4s">16분 스윙</option></select><select data-pull aria-label="맞추는 세기" title="100%는 박자에 딱 맞추고, 낮출수록 연주의 느낌이 남습니다"><option value="1">100%</option><option value="0.75">75%</option><option value="0.5">50%</option><option value="0.25">25%</option></select><button data-a="snap">박자 맞추기</button></span>
        <span class="tt-live">노래 음정 <button data-a="tfit" title="음마다 가장 가까운 반음에 맞춥니다. 떨림은 그대로 둡니다">반음에 맞추기</button><button data-a="tdown" aria-label="10센트 내리기">−10</button><button data-a="tup" aria-label="10센트 올리기">＋10</button><button data-a="tflat" title="음 안에서 높이가 흔들리는 폭을 절반으로">떨림 줄이기</button></span>
        <span class="tt-live"><button data-a="flex" title="음을 떼어 내지 않고 앞뒤 소리를 늘이거나 줄여 박자에 맞춥니다. 노래처럼 이어지는 소리에 좋아요">늘여서 박자 맞추기</button></span></div></div>
      <div class="tt-menu" role="menu" hidden></div>
      <audio preload="none"></audio>`;
    const small = root.clientWidth < 600, finger = matchMedia("(pointer: coarse)").matches, M = D.meter || 4;  // 한 마디의 박 수
    let heard = new Set(conf.tracks);
    const $ = s => root.querySelector(s), roll = $(".tt-roll"), cv = $("canvas"), g = cv.getContext("2d"), el = $("audio");
    // 구간 반복: <audio>는 되감을 때 수십 ms가 비므로, 그 구간만 받아 샘플 단위로 되풀이한다. 나머지 코드는 어느 쪽이든 au로만 다룬다
    const loop = { on: false, s: 0, e: 0, buf: null, src: "", node: null, soon: false, t0: 0, at: 0, seq: 0 };  // soon: 막 시작하는 중
    const ctx = () => { if (!window.ttCtx) { window.ttCtx = new (window.AudioContext || window.webkitAudioContext)(); try { navigator.audioSession.type = "playback"; } catch (_) { /* 아이폰만 있는 설정 */ } } return window.ttCtx; };
    const au = {
      get paused() { return loop.on ? !loop.node && !loop.soon : el.paused; },
      get currentTime() { const n = loop.e - loop.s; return !loop.on ? el.currentTime : !loop.node ? loop.at : loop.s + Math.max(ctx().currentTime - loop.t0, 0) % n; },
      set currentTime(t) { if (!loop.on) { el.currentTime = t; return; } const was = !this.paused; if (was) this.pause(); loop.at = t >= loop.s && t < loop.e ? t : loop.s; if (was) this.play(); },
      async play() {
        if (!loop.on) return el.play();
        const my = ++loop.seq, c = ctx(); if (!loop.buf || loop.node) return;
        loop.soon = true; await c.resume(); if (my !== loop.seq || !loop.on || !loop.buf) return;
        const n = c.createBufferSource(); n.buffer = loop.buf; n.loop = true; n.loopStart = 0; n.loopEnd = loop.e - loop.s; n.connect(c.destination);
        n.start(0, loop.at - loop.s); loop.t0 = c.currentTime - (loop.at - loop.s); loop.node = n; loop.soon = false; began();
      },
      pause() { if (!loop.on) return el.pause(); loop.seq++; loop.soon = false; if (!loop.node) return; loop.at = this.currentTime; loop.node.stop(); loop.node = null; face(); },
    };
    const fx = Object.fromEntries(conf.tracks.map(t => [t, { ...((conf.set[t] || [])[5] || {}) }])), fxOn = t => ["cut", "low", "mid", "high", "thr", "make", "echo", "verb"].some(k => fx[t][k]);
    const auto = D.auto || {}, RIDE = { gain: [12, -36], pan: [-1, 1] };  // 줄의 맨 위와 맨 아래 값
    let riding = null, curve = null;  // 그리는 중인 자동화 종류, 끌고 있는 점 {l, pts, i, x, y}
    const rideY = (l, kind, v) => { const [a, b] = RIDE[kind]; return l.y + 6 + (Math.min(Math.max(v, Math.min(a, b)), Math.max(a, b)) - a) / (b - a) * (l.h - 12); };
    const rideV = (l, kind, y) => { const [a, b] = RIDE[kind], v = a + Math.min(Math.max((y - l.y - 6) / (l.h - 12), 0), 1) * (b - a); return kind === "gain" ? Math.round(v * 2) / 2 : Math.round(v * 20) / 20; };
    const lanes = conf.tracks.map((t, i) => {
      const ns = D.notes.map((n, id) => ({ ...n, id })).filter(n => n.t === t), ps = ns.map(n => n.p), may = (D.maybe || []).filter(n => n.t === t);
      let lo = Math.min(...ps, 200) - 1, hi = Math.max(...ps, 0) + 1;
      const made = conf.made.includes(t), kit = made && (voices[t] || "").startsWith("kit");
      if (!ps.length) { lo = 60; hi = 72; }
      if (made) { lo = kit ? Math.min(35, ...ps) : Math.min(lo, 48); hi = kit ? Math.max(57, ...ps) : Math.max(hi, 72); }  // 새 음을 넣을 자리까지 보여 준다
      while (hi - lo < 14) { hi++; lo--; }
      const drum = conf.drums.includes(t);
      if (drum) { lo = 35; hi = 50; }  // 심벌(49)까지
      return { t, ns: drum ? ns.filter(n => n.p >= lo && n.p <= hi) : ns, drum, made, kit, may: may.filter(n => n.p >= lo && n.p <= hi), lo, hi, h: finger && root.clientWidth < 440 ? 104 : ns.length ? (small ? 72 : 92) : 64, c: conf.colors[t] || COLORS[i % COLORS.length], label: conf.labels[t] || t };
    });
    let H = HEAD;
    const stack = () => { H = HEAD; lanes.forEach(l => { l.y = H; H += l.h + (l.vel || 0); }); };  // vel: 펼친 줄 아래에 붙는 세기 막대 줄의 높이
    lanes.forEach(l => { l.low = l.h; }); stack();
    const picked = new Set();
    const fixed = D.notes.filter(n => n.f).length;
    let hints = false, exFrom = null;  // 예시를 시작한 때
    // 세기 막대 줄: 음마다 시작하는 곳에 세기만큼 높은 막대. 막대를 위아래로 끌면 그 음(고른 음이면 고른 음 모두)의 세기를 같은 비율로 바꾼다
    const VEL = 64, LOUD = [6 / 127, 1], velY = (l, v) => l.y + l.h + VEL - 4 - Math.min(Math.max(v, 0), 1) * (VEL - 14);
    let force = null;  // 끄는 중인 막대 {l, n, v}
    const loud = (n, k) => Math.min(Math.max(n.v * k, LOUD[0]), LOUD[1]);
    const field = k => document.querySelector(`#tt-ex-${k} textarea, #tt-ex-${k} input`);
    const at = s => { const m = /^\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*$/.exec(s); return m ? (+m[1] || 0) * 60 + +m[2] : NaN; };
    const spans = k => ((field(k) || {}).value || "").split(/[,\n]/).map(p => p.split(/[-~]/).map(at)).filter(p => p.length === 2 && p[1] > p[0]);
    const fine = t => Math.floor(t / 60) + ":" + (t % 60).toFixed(1).padStart(4, "0");
    let chord = null;  // 고치려고 고른 화음 칸 {s, e, n}
    let sel = null;  // 마디 줄을 끌어 고르는 중인 반복 구간 [처음, 지금](초)
    let scrub = null;  // 재생 바를 끄는 동안의 위치(초). 놓을 때 소리를 옮긴다
    const at0 = () => scrub === null ? au.currentTime : scrub;
    let px = root.clientWidth < 600 ? 50 : 70, easy = true, follow = true, boxing = false, rect = null, busy = 0;
    $(".tt-space").style.height = "0";
    roll.style.height = H + 16 + "px";

    const size = () => {
      if (!$(".tt-space")) return;  // 새 노트로 바뀌어 지워진 화면
      const w = roll.clientWidth, r = window.devicePixelRatio || 1;
      cv.width = w * r; cv.height = H * r; cv.style.width = w + "px"; cv.style.height = H + "px";
      $(".tt-space").style.width = Math.max(D.seconds * px, w) + "px"; $(".tt-ruler").style.width = Math.max(D.seconds * px, w) + "px";
      g.setTransform(r, 0, 0, r, 0, 0);
      draw();
    };
    const noteBox = (l, n, x0) => {
      const u = (l.h - 22) / (l.hi - l.lo + 1);
      return [n.s * px - x0, l.y + 18 + (l.hi - n.p) * u, Math.max((n.e - n.s) * px - 1, 3), Math.max(u - 0.5, 3)];
    };
    function draw() {
      const w = roll.clientWidth, x0 = roll.scrollLeft, a = x0 / px, b = (x0 + w) / px;
      if (!w) return;
      g.fillStyle = "#111827"; g.fillRect(0, 0, w, H);
      D.beats.forEach((t, i) => {
        if (t < a - 1 || t > b + 1) return;
        const x = t * px - x0, k = ((i - D.bar) % M + M) % M === 0;
        g.fillStyle = k ? "#4b5563" : "#1f2937"; g.fillRect(x, k ? 0 : HEAD, 1, H);
        if (k) { g.fillStyle = "#9ca3af"; g.font = "10px sans-serif"; g.fillText(Math.floor((i - D.bar) / M) + 1, x + 3, 10); }
      });
      (easy ? D.easy : D.chords).forEach((c, i) => {
        if (c.e < a || c.s > b) return;
        const x = c.s * px - x0, cw = (c.e - c.s) * px - 2;
        g.fillStyle = chord && Math.abs(c.s - chord.s) < 0.01 ? "#f97316" : "#1e3a5f"; g.fillRect(x, 14, cw, 26);
        g.fillStyle = "#e0f2fe"; g.font = "bold 14px sans-serif";
        g.save(); g.beginPath(); g.rect(x, 14, cw, 26); g.clip(); g.fillText(c.n, Math.max(x, 0) + 5, 32); g.restore();
      });
      lanes.forEach(l => {
        g.fillStyle = "#374151"; g.fillRect(0, l.y, w, 1); const dim = heard.has(l.t) ? 1 : 0.25;  // 지금 안 들리는 트랙은 흐리게
        const pk = D.peaks[l.t] || [0], step = D.seconds / pk.length, m = l.y + 9 + l.h / 2;
        g.fillStyle = l.c; g.globalAlpha = (l.ns.length ? 0.18 : 0.6) * dim;
        for (let i = Math.max(Math.floor(a / step), 0); i < pk.length && i * step < b; i++) {
          const v = pk[i] / 100 * (l.h - 22); g.fillRect(i * step * px - x0, m - v / 2, Math.max(step * px - 0.5, 1), Math.max(v, 0.5));
        }
        if (l.h > l.low) {  // 펼친 줄: 검은건반 자리를 어둡게, 도(C)마다 이름
          const u = (l.h - 22) / (l.hi - l.lo + 1);
          for (let p = l.lo; p <= l.hi; p++) {
            const ny = l.y + 18 + (l.hi - p) * u; g.globalAlpha = 1;
            if (l.drum) { if (HITS[p]) { g.fillStyle = "#ffffff10"; g.fillRect(0, ny, w, u); g.fillStyle = "#9ca3af"; g.font = "10px sans-serif"; g.fillText(HITS[p], 3, ny + u - 1); } continue; }
            if (l.kit) { if (KIT[p]) { g.fillStyle = p % 2 ? "#ffffff08" : "#ffffff14"; g.fillRect(0, ny, w, u); g.fillStyle = "#9ca3af"; g.font = "9px sans-serif"; g.fillText(KIT[p], 3, ny + u - 1); } continue; }
            if ([1, 3, 6, 8, 10].includes(p % 12)) { g.fillStyle = "#00000055"; g.fillRect(0, ny, w, u); }
            if (p % 12 === 0) { g.fillStyle = "#4b5563"; g.fillRect(0, ny + u, w, 1); g.fillStyle = "#9ca3af"; g.font = "9px sans-serif"; g.fillText(pitch(p), 3, ny + u - 1); }
          }
        }
        g.globalAlpha = 0.6; g.strokeStyle = "#e5e7eb"; g.lineWidth = 1;
        if (hints) l.may.forEach(n => { if (n.e >= a && n.s <= b) g.strokeRect(...noteBox(l, n, x0)); });
        g.globalAlpha = 1;
        l.ns.forEach(n => {
          if (n.e < a || n.s > b) return;
          const [x, ny, nw, nh] = noteBox(l, n, x0), on = picked.has(n.id);
          if (on && grab && dragged) {  // 끌고 있는 음: 옮길 자리를 겉선으로 보여 준다
            const u = (l.h - 22) / (l.hi - l.lo + 1); g.globalAlpha = 1; g.strokeStyle = "#ffffff"; g.lineWidth = 2;
            g.strokeRect(x + (grab.edge ? 0 : grab.dx * px), ny - grab.dy * u, Math.max(nw + (grab.edge ? grab.dx * px : 0), 3), nh);
          }
          g.globalAlpha = on ? 1 : (0.55 + 0.45 * Math.min(n.v, 1)) * dim; g.fillStyle = on ? "#ffffff" : l.c; g.fillRect(x, ny, nw, nh);
          if (n.f) { g.globalAlpha = 1; g.fillStyle = lanes.find(o => o.t === n.f)?.c || "#ffffff"; g.fillRect(x, ny - 1, 3, nh + 2); }  // 왼쪽 끝에 원래 트랙의 색
          if (on) { g.strokeStyle = l.c; g.lineWidth = 2; g.strokeRect(x - 1, ny - 1, nw + 2, nh + 2); }
        });
        g.globalAlpha = 1;
        if (l.vel) {
          const y0 = l.y + l.h; g.fillStyle = "#0b1120"; g.fillRect(0, y0, w, l.vel); g.fillStyle = "#374151"; g.fillRect(0, y0, w, 1); g.fillRect(0, velY(l, 0.5), w, 1);
          [false, true].forEach(on => l.ns.forEach(n => {  // 고른 음을 나중에 그려 맨 위에 둔다
            if (n.s < a - 1 || n.s > b + 1 || picked.has(n.id) !== on) return;
            const v = force && on ? loud(n, force.v / force.n.v) : n.v, x = n.s * px - x0, y = velY(l, v);
            g.fillStyle = on ? "#ffffff" : l.c; g.fillRect(x, y, 2, y0 + VEL - 4 - y); g.beginPath(); g.arc(x + 1, y, 4, 0, 7); g.fill();
          }));
        }
        ["gain", "pan"].forEach(kind => {
          const mine = curve && curve.l === l && kind === riding, pts = mine ? curve.pts : (auto[l.t] || {})[kind], hot = riding === kind && chosen.has(l.t);
          if (hot) { g.fillStyle = "#ffffff40"; g.fillRect(0, rideY(l, kind, 0), w, 1); }
          if (!pts || !pts.length) return;
          g.globalAlpha = hot ? 1 : 0.5; g.strokeStyle = kind === "gain" ? "#fde047" : "#67e8f9"; g.lineWidth = hot ? 2 : 1; g.beginPath(); g.moveTo(0, rideY(l, kind, pts[0][1]));
          pts.forEach(([t, v]) => g.lineTo(t * px - x0, rideY(l, kind, v))); g.lineTo(w, rideY(l, kind, pts[pts.length - 1][1])); g.stroke();
          if (hot) pts.forEach(([t, v]) => { g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(t * px - x0, rideY(l, kind, v), 5, 0, 7); g.fill(); });
          g.globalAlpha = 1;
        });
      });
      const num = s => parseFloat((document.querySelector(s + " input") || {}).value) || 0, s0 = num("#tt-start"), e0 = num("#tt-end");
      g.fillStyle = "#000000a0";  // 내보내지 않는 구간은 어둡게
      if (s0 > a) g.fillRect(0, 0, s0 * px - x0, H);
      if (e0 > 0 && e0 < b) g.fillRect(Math.max(e0 * px - x0, 0), 0, w, H);
      [["want", "#22c55e55"], ["other", "#ef444455"]].forEach(([k, c]) => { g.fillStyle = c; spans(k).forEach(([s, e]) => g.fillRect(s * px - x0, 0, (e - s) * px, H)); });
      if (exFrom !== null) { g.fillStyle = "#22c55e"; g.fillRect(exFrom * px - x0, 0, 2, H); }
      if (rect) { g.fillStyle = "#ffffff22"; g.strokeStyle = "#ffffff"; g.lineWidth = 1; const q = [rect[0] - x0, rect[1], rect[2] - rect[0], rect[3] - rect[1]]; g.fillRect(...q); g.strokeRect(...q); }
      const band = sel ? [Math.min(...sel), Math.max(...sel)] : loop.on ? [loop.s, loop.e] : null;
      if (band) { const p = band[0] * px - x0, q = (band[1] - band[0]) * px; g.fillStyle = "#facc1599"; g.fillRect(p, 0, q, 13); g.fillStyle = "#facc1514"; g.fillRect(p, 13, q, H); g.fillStyle = "#facc15"; g.fillRect(p, 0, 2, H); g.fillRect(p + q - 2, 0, 2, H); }
      (D.marks || []).forEach((m, i) => {
        if (m.s > b || m.s < a - 200 / px) return;
        const x = m.s * px - x0; g.font = "bold 10px sans-serif"; const mw = g.measureText(m.n).width + 8;
        g.fillStyle = "#c084fc"; g.fillRect(x, 0, 2, H); g.fillRect(x, 0, mw, 13); g.fillStyle = "#1e1b2e"; g.fillText(m.n, x + 5, 10);
      });
      const x = at0() * px - x0; g.fillStyle = "#f87171"; g.fillRect(x, 0, scrub === null ? 2 : 3, H);
      g.beginPath(); g.moveTo(x - 7, 0); g.lineTo(x + 9, 0); g.lineTo(x + 1, 12); g.fill();  // 잡는 곳
      $(".tt-line").style.left = at0() * px - 11 + "px";
    }
    const now = () => {
      const t = at0(), c = (easy ? D.easy : D.chords).find(c => c.s <= t && t < c.e);
      const i = D.beats.findLastIndex(b => b <= t + 0.03), k = (D.keys || []).find(k => k.s <= t && t < k.e), put = (s, v) => { const x = $(s); if (x.textContent !== v) x.textContent = v; };  // 재생 중 1초에 60번 오므로 바뀐 칸만 쓴다
      put(".tt-pos", i < 0 ? "–" : `${Math.floor((i - D.bar) / M) + 1}.${((i - D.bar) % M + M) % M + 1}`);
      put(".tt-now", clock(t) + " / " + clock(D.seconds));
      put(".tt-key", k ? k.n.replace(" major", " 장조").replace(" minor", " 단조") : "–");
      put('[data-a="tochord"]', c ? c.n : "–");
    };
    const isHit = n => conf.drums.includes(n.t);
    const called = (t, p) => conf.drums.includes(t) ? HITS[p] || "" : lanes.find(l => l.t === t)?.kit ? KIT[p] || pitch(p) : pitch(p);
    // 고른 음의 값: 높이는 음이름, 위치는 마디.박.백분의 박, 길이는 박, 세기는 6~127(뒤쪽의 가장 여린 값이 0.05다). 박을 못 찾은 곡은 초로 적는다.
    // 여러 음이면 마지막에 고른 음의 값을 보이고, 바꾼 만큼을 고른 음 모두에 더한다
    const B = D.beats, timed = B.length > 3;
    const beatOf = t => { const i = Math.min(Math.max(B.findLastIndex(b => b <= t), 0), B.length - 2); return i + (t - B[i]) / (B[i + 1] - B[i]); };
    const timeOf = b => { const i = Math.min(Math.max(Math.floor(b), 0), B.length - 2); return B[i] + (b - i) * (B[i + 1] - B[i]); };
    const values4 = n => {
      const c = Math.round((timed ? beatOf(n.s) - D.bar : 0) * 100), q = ((c % (M * 100)) + M * 100) % (M * 100);
      return { p: pitch(n.p), s: timed ? `${Math.floor(c / (M * 100)) + 1}.${Math.floor(q / 100) + 1}.${String(q % 100).padStart(2, "0")}` : n.s.toFixed(2),
        d: timed ? (beatOf(n.e) - beatOf(n.s)).toFixed(2) : (n.e - n.s).toFixed(2), v: String(Math.max(Math.round(n.v * 127), 1)) };
    };
    const showValues = n => { const v = values4(n); root.querySelectorAll("[data-val]").forEach(x => { x.value = v[x.dataset.val]; x.classList.remove("tt-wrong"); }); };
    $(".tt-unit").textContent = timed ? "박" : "초";
    $('[data-val="s"]').title = timed ? "마디.박.백분의 박(예: 12.3.50은 12마디 셋째 박의 한가운데)을 적고 Enter" : "초를 적고 Enter"; $('[data-val="d"]').title = `길이(${timed ? "박" : "초"})를 적고 Enter`;
    // 적은 글 → 편집 명령. 알 수 없는 글이면 null
    const typed = (k, text, n) => {
      const x = text.trim().replace(",", "."), num = /^\d+(\.\d+)?$/.test(x) ? +x : null;
      if (k === "p") {
        const m = /^([A-Ga-g])([#♯b♭]?)(-?\d)$/.exec(x), p = m ? { c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11 }[m[1].toLowerCase()] + ({ "#": 1, "♯": 1, b: -1, "♭": -1 }[m[2]] || 0) + 12 * (+m[3] + 1) : /^\d+$/.test(x) ? +x : null;
        return p === null || p < 0 || p > 127 ? null : { up: p - n.p };
      }
      if (k === "v") return num === null || num < 6 || num > 127 ? null : { louder: 20 * Math.log10(num / 127 / n.v) };
      if (k === "d") return !num ? null : { longer: (timed ? timeOf(beatOf(n.s) + num) - n.s : num) - (n.e - n.s) };
      if (!timed) return num === null || num >= D.seconds ? null : { later: num - n.s };
      const m = /^(-?\d+)(?:\.(\d+)(?:\.(\d{1,2}))?)?$/.exec(x), beat = m && +(m[2] || 1); if (!m || beat < 1 || beat > M) return null;
      const t = timeOf(D.bar + (+m[1] - 1) * M + beat - 1 + +(m[3] || "0").padEnd(2, "0") / 100); return t < -0.005 || t >= D.seconds ? null : { later: Math.max(t, 0) - n.s };
    };
    root.querySelectorAll("[data-val]").forEach(x => {
      const last = () => D.notes[[...picked].pop()], k = x.dataset.val;
      x.addEventListener("focus", () => x.select());
      x.addEventListener("input", () => x.classList.remove("tt-wrong"));
      x.addEventListener("keydown", e => { if (e.key === "Enter" && !e.isComposing) x.blur(); else if (e.key === "Escape") { const n = last(); if (n) showValues(n); x.blur(); } });
      x.addEventListener("change", () => {
        const n = last(); if (!n || x.value.trim() === values4(n)[k]) return n && showValues(n);  // 적은 값이 보이던 값과 같으면 반올림한 만큼 움직이지 않게 그대로 둔다
        const how = typed(k, x.value, n); if (!how) { x.classList.add("tt-wrong"); $(".tt-picked").textContent = "그 값은 쓸 수 없어요 · " + x.title; return; }
        edit(how);
      });
    });
    const tell = () => {
      const ids = [...picked], n = ids.length && D.notes[ids[ids.length - 1]];
      $(".tt-pick").hidden = !ids.length;
      if (n) $(".tt-picked").textContent = `음표 ${ids.length}개 · ${conf.labels[n.t] || n.t} ${called(n.t, n.p)} (${clock(n.s)})${n.f ? ` · 원래 ${conf.labels[n.f] || n.f}` : ""}`;
      const beat = ids.length && ids.every(i => isHit(D.notes[i]));  // 드럼 타격은 높이·길이·트랙을 바꾸지 않는다
      root.querySelectorAll('.tt-pick [data-a="up"], .tt-pick [data-a="shorter"]').forEach(b => { b.parentElement.hidden = beat; });
      root.querySelectorAll(".tt-live").forEach(b => { b.hidden = beat || ids.some(i => conf.made.includes(D.notes[i].t)); });
      $(".tt-act select").hidden = $('[data-a="move"]').hidden = beat;
      if (n) showValues(n);
      $('[data-a="back"]').hidden = !ids.some(i => D.notes[i].f);
      $(".tt-hint").textContent = ids.length ? (ids.some(i => isHit(D.notes[i]) && D.notes[i].p === 42) ? "하이햇은 겹쳐 울린 다른 소리가 조금 남을 수 있어요." : "") : (conf.ear === "edited" ? "이 노트는 예전 방식으로 찾은 것이에요. 더보기의 '노트 새로 찾기'를 누르면 더 정확하게 다시 찾아요(몇 분에서 십여 분). " : "") + (fixed ? `틀린 자리의 음표 ${fixed}개를 제 트랙으로 옮겨 뒀어요(왼쪽 끝 색 = 원래 트랙). ` : "") + (D.notes.length ? "음표를 누르면 고를 수 있어요." : "");
      draw();
    };
    // 편집은 PC에 맡긴다. rev가 다르면(다른 기기에서 먼저 고침) PC가 거절해 엉뚱한 음표가 바뀌지 않는다
    const act = (op, to, more) => {
      const box = document.querySelector("#tt-note-ask textarea, #tt-note-ask input");
      if (!box || Date.now() - busy < 1500) return;
      busy = Date.now();
      clearTimeout(saver); saver = 0;
      const was = !au.paused || hold; hold = false; au.pause();  // 듣는 중이었으면 반영된 뒤 이어서 재생한다
      keep(); Object.assign(window.ttView, { picked: ["edit", "fit", "tune", "flex"].includes(op) ? [...picked] : [], from: conf.rev, play: was });  // 이어서 또 고칠 수 있게 고른 음을 지킨다
      root.classList.add("tt-busy"); root.querySelectorAll("[data-val]").forEach(x => { x.disabled = true; });  // 끝나면 화면이 새로 그려진다. 실패하면 진행 막대가 사라질 때 푼다
      const wait = setInterval(() => { if (!root.isConnected) clearInterval(wait); else if (Date.now() - busy > 2500 && !(document.querySelector("#tt-jobs")?.textContent || "").includes("⏳")) { clearInterval(wait); root.classList.remove("tt-busy"); $("[data-meter]").value = M; root.querySelectorAll("[data-val]").forEach(x => { x.disabled = false; }); if (picked.size) tell(); if (lost) { held = lost; range(); } if (was) go(); } }, 500);
      box.value = JSON.stringify({ ...more, op, to, set: full() ? values() : undefined, ids: [...picked], rev: conf.rev, dir: conf.dir, n: busy }); box.dispatchEvent(new Event("input", { bubbles: true }));
    };
    // 고른 음 고치기: 한 번에 움직이는 크기는 1/4박(박자를 못 찾은 곡은 0.1초)
    const step = () => { const n = picked.size ? D.notes[[...picked][0]].s : 0, i = D.beats.findIndex(t => t > n); return i > 0 ? (D.beats[i] - D.beats[i - 1]) / 4 : 0.1; };
    const edit = how => { if (picked.size) act("edit", null, how); };
    let adding = !!(window.ttView && window.ttView.dir === conf.dir && window.ttView.adding);  // 음을 이어서 넣을 수 있게 끌 때까지 켜 둔다
    // 트랙 수가 바뀌는 일은 화면 전체를 새로 맞춰야 해서 따로 보낸다
    const join = (op, names, more) => {
      const box = document.querySelector("#tt-merge-ask textarea, #tt-merge-ask input");
      if (!box || Date.now() - busy < 1500) return;
      busy = Date.now(); au.pause(); clearTimeout(saver); saver = 0;
      if (["merge", "delete", "new", "copy"].includes(op)) chosen.clear();
      keep(); window.ttView.fresh = op === "new" ? [...conf.tracks] : null;  // 새로 생긴 트랙을 골라 펼쳐 준다
      box.value = JSON.stringify({ ...more, op, names, dir: conf.dir, rev: conf.rev, n: busy }); box.dispatchEvent(new Event("input", { bubbles: true }));
    };
    const go = () => au.play().catch(e => { if (e.name !== "AbortError") say("재생하지 못했어요. 새로고침해 주세요."); });
    // 듣는 중에 트랙이나 볼륨을 바꾸면 새 소리가 준비될 때까지 멈췄다가 그 자리부터 이어 재생한다
    let mixing = false, hold = false;  // hold: 준비되면 이어서 재생할지
    const face = () => { $('[data-a="play"]').textContent = !au.paused || hold ? "⏸ 일시정지" : "▶ 재생"; };
    const wait = () => { mixing = true; if (!au.paused) { hold = true; au.pause(); } face(); };
    const load = async url => {
      if (loop.on) {
        if (loop.src !== url || !loop.buf) {
          const my = turn; wait(); say("반복할 구간을 받는 중…");
          let b; try { b = await ctx().decodeAudioData(await (await fetch(url)).arrayBuffer()); } catch (e) { return my === turn && fail("구간을 불러오지 못했어요. 다시 눌러 주세요."); }
          if (my !== turn || !loop.on || !root.isConnected) return;
          loop.buf = b; loop.src = url; say("");
        }
        const was = !au.paused || hold; mixing = hold = false;
        if (was && au.paused && root.offsetParent) go();
        return face();
      }
      const was = !au.paused || hold; mixing = hold = false;
      if (el.getAttribute("src") !== url) { const t = el.currentTime; el.src = url; el.currentTime = t; }
      if (was && au.paused && root.offsetParent) go();
      face();
    };
    const fail = s => { mixing = hold = false; face(); say(s); };
    const say = s => { $(".tt-mix").textContent = s; };
    // 숨은 조절값(#tt-knobs)이 곧 재생·내보내기 소리다. 왼쪽 트랙 칸과 조정 칸, AI 대화가 모두 이 값을 바꾼다
    // 원본 재생: 악기로 바꾼 트랙도 원래 소리로 들어 본다. 듣는 소리만 바뀌고 고른 악기와 내보내기는 그대로다
    let raw = false, grid = conf.grid ?? 1;
    $("[data-grid]").value = String(grid); $("[data-grid]").onchange = e => { grid = +e.target.value; conf.grid = grid; raw = false; refresh(); keep(); };
    const swapped = () => lanes.filter(l => voices[l.t] && !l.made);
    const showAB = () => {
      const on = swapped(); if (!on.length) raw = false;
      $(".tt-ab").hidden = !on.length;
      $('[data-a="hearraw"]').setAttribute("aria-pressed", raw); $('[data-a="hearplay"]').setAttribute("aria-pressed", !raw);
      heads.forEach((x, i) => { const v = lanes[i].made || !raw ? voices[conf.tracks[i]] : ""; x.voice.hidden = !v; if (v) x.voice.textContent = "♪ " + (v.startsWith("hits:") ? "타격 바꿈" : voiceName(v)); });
    };
    const voiceName = v => { for (const [, ks] of conf.kinds) if (ks[v]) return ks[v]; return "악기"; };
    const knob = (k, i) => document.querySelector(`#tt-${k}-${i} input[type=${k === "gain" || k === "pan" ? "number" : "checkbox"}]`);
    const setting = i => { const n = k => +(knob(k, i) || {}).value || 0, b = k => !!(knob(k, i) || {}).checked; return [n("gain"), n("pan"), b("mute"), b("solo")]; };
    let told = JSON.stringify(voices);  // PC가 알고 있는 값
    // 소리 나는 시간 가운데 음표가 있는 비율. 악기로 바꾸면 나머지 시간은 조용하다
    const cover = lanes.map(l => {
      const pk = D.peaks[l.t] || [], step = D.seconds / pk.length; let all = 0, hit = 0;
      pk.forEach((v, i) => { if (v < 1) return; all++; const t = (i + 0.5) * step; if (l.ns.some(n => n.s <= t && t <= n.e)) hit++; });
      return all ? Math.round(100 * hit / all) : 0;
    });
    // 바꾼 값은 PC에 바로 저장한다. 다시 열어도 그대로이고, 볼륨·좌우·악기는 음표 편집과 한 줄로 되돌린다
    const full = () => conf.tracks.every((_, i) => ["gain", "pan", "mute", "solo"].every(k => knob(k, i)));
    const values = () => Object.fromEntries(conf.tracks.map((t, i) => [t, [...setting(i), voices[t] || "", { ...fx[t] }]]));
    const buttons = () => { $('[data-a="undo"]').hidden = !conf.undo; $('[data-a="redo"]').hidden = !conf.redo; };
    let saved = JSON.stringify(Object.fromEntries(conf.tracks.map(t => [t, conf.set[t]]))), saver = 0, queue = Promise.resolve();
    // 한 번에 하나씩 차례로 보낸다. 되돌리기를 연달아 눌러도 앞의 답을 놓치지 않는다
    const tellPC = op => { clearTimeout(saver); saver = 0; const r = queue.then(() => send(op)); queue = r.catch(() => {}); return r; };
    const send = async op => {
      const ask = document.querySelector("#tt-save-ask textarea, #tt-save-ask input"), out = document.querySelector("#tt-save-out textarea, #tt-save-out input");
      if (!ask || !out || !full()) return null;
      const set = values(), n = Date.now() + Math.random();
      ask.value = JSON.stringify({ dir: conf.dir, set, op, n }); ask.dispatchEvent(new Event("input", { bubbles: true }));
      for (let i = 0; i < 600; i++) {  // 오래 걸리는 음표 편집이 끝나기를 기다릴 수 있다
        await new Promise(r => setTimeout(r, 50));
        if (!root.isConnected) return null;
        let r; try { r = JSON.parse(out.value); } catch (e) { continue; }
        if (r.dir === conf.dir && r.n === n) { saved = JSON.stringify(r.set || set); conf.undo = r.undo; conf.redo = r.redo; buttons(); return r; }
      }
      return null;
    };
    const save = () => { clearTimeout(saver); saver = !full() || JSON.stringify(values()) === saved ? 0 : setTimeout(() => root.isConnected && JSON.stringify(values()) !== saved ? tellPC() : saver = 0, 400); };
    const step1 = async op => {  // 되돌리기·다시 하기: 무엇이 마지막 일이었는지는 PC가 안다
      if (stepping || root.classList.contains("tt-busy")) return;
      stepping = true; try { await walk(op); } finally { stepping = false; }
    };
    let stepping = false;
    const walk = async op => {
      if (saver) await tellPC(); else await queue;
      const kind = conf[op];
      if (kind === "merge") return join(op);
      if (kind === "note") return act(op);
      if (kind !== "set") return;
      const r = await tellPC(op); if (!r || !r.set) return;
      conf.tracks.forEach((t, i) => {
        const v = r.set[t], cur = setting(i);
        if (cur[0] !== v[0]) type(knob("gain", i), String(v[0])); if (cur[1] !== v[1]) type(knob("pan", i), String(v[1]));
        if (v[4]) voices[t] = v[4]; else delete voices[t];
        if (v[5]) fx[t] = { ...v[5] };
      });
      base = null; refresh();
    };
    const mixes = {};
    let turn = 0;
    const refresh = async () => {
      if (!root.isConnected) return;
      const clip = loop.on ? [loop.s, loop.e] : null, set = values(), my = ++turn;
      save(); showAB();
      const key = JSON.stringify([conf.tracks.map(t => set[t]), clip, raw, raw ? 0 : grid]), plays = t => set[t][4] && !(raw && !conf.made.includes(t));
      const solo = conf.tracks.filter(t => set[t][3]), on = solo.length ? solo : conf.tracks.filter(t => !set[t][2]);
      heard = new Set(on);
      show(solo.length);
      draw(); say("");
      if (!on.length) { au.pause(); return fail("모든 트랙이 꺼져 있어요."); }
      if (!clip && on.length === conf.tracks.length && on.every(t => !set[t][0] && !set[t][1] && !plays(t) && !fxOn(t) && !auto[t]) && (raw || told === JSON.stringify(voices))) { meter(null, set, on); return load(conf.mix); }
      if (!mixes[key]) {
        wait();
        await new Promise(r => setTimeout(r, 350));  // 막대를 끄는 동안에는 기다린다
        if (my !== turn) return;
        const ask = document.querySelector("#tt-mix-ask textarea, #tt-mix-ask input"), out = document.querySelector("#tt-mix-out textarea, #tt-mix-out input");
        if (!ask || !out) return fail("소리를 바꾸려면 새로고침해 주세요.");
        say(clip ? "반복할 구간을 만드는 중…" : on.some(plays) ? "악기로 연주해서 섞는 중…" : "바뀐 볼륨으로 섞는 중…");
        ask.value = JSON.stringify({ dir: conf.dir, set, key, clip, raw, grid, quick: matchMedia("(pointer: fine)").matches, n: Date.now() }); ask.dispatchEvent(new Event("input", { bubbles: true }));
        for (let i = 0; i < 1500 && !mixes[key]; i++) {
          await new Promise(r => setTimeout(r, 200));
          if (my !== turn || !root.isConnected) return;  // 그사이 또 바꿨다
          let r; try { r = JSON.parse(out.value); } catch (e) { continue; }
          if (r.dir === conf.dir && r.key === key) { if (r.error) return fail(r.error); mixes[key] = r.url; tops[key] = r.top; told = JSON.stringify(Object.fromEntries(Object.entries(voices))); }
        }
        if (!mixes[key]) return fail("섞지 못했어요. 다시 눌러 주세요.");
      }
      say(""); meter(tops[key], set, on); load(mixes[key]);
    };
    // 트랙마다 가장 큰 순간(dB). 0을 넘으면 그 트랙만으로도 넘친다
    const tops = {};
    const meter = (m, set, on) => {
      heads.forEach((x, i) => {
        const t = conf.tracks[i], v = !on.includes(t) ? null : m ? m.tracks[t] : (conf.tops || {})[t] === undefined ? null : conf.tops[t] + set[t][0];
        x.top.textContent = v === null || v === undefined ? "" : v < -60 ? "무음" : v.toFixed(1); x.top.classList.toggle("tt-hot", v > 0);
      });
      if (m && m.mix > 0) $(".tt-mix").textContent = `모두 더하면 ${m.mix.toFixed(1)}dB 넘쳐서 듣는 소리를 그만큼 줄였어요.`;
    };
    window.ttMix = refresh;
    // 오선 악보: 펼쳤을 때만 PC에 자료를 부탁하고 staff.js가 그린다. 트랙을 고르면 그 트랙만 다시 그린다
    const sheets = {}; let page = null, paging = 0;
    const sheet = async (again = false) => {
      const box = $(".tt-sheet"), my = ++paging, tell = s => { box.querySelector("p").textContent = s; };
      if (!box.open) { if (page) page.destroy(); page = null; return; }
      const tracks = chosen.size ? conf.tracks.filter(t => chosen.has(t)) : conf.tracks, key = JSON.stringify([conf.rev, tracks]);
      const stop = s => { if (page) page.destroy(); page = null; tell(s); };
      const mine = () => my === paging && root.isConnected && box.open;
      if (!sheets[key]) {
        tell("오선 악보를 만드는 중…");
        await new Promise(r => setTimeout(r, 300));  // 여러 트랙을 잇달아 고르는 동안에는 기다린다
        if (!mine()) return;
        const ask = document.querySelector("#tt-sheet-ask textarea, #tt-sheet-ask input"), out = document.querySelector("#tt-sheet-out textarea, #tt-sheet-out input");
        if (!ask || !out) return stop("오선 악보를 보려면 새로고침해 주세요.");
        const n = Date.now(); ask.value = JSON.stringify({ dir: conf.dir, key, tracks, n }); ask.dispatchEvent(new Event("input", { bubbles: true }));
        for (let i = 0; i < 300 && !sheets[key]; i++) {
          await new Promise(r => setTimeout(r, 200));
          if (!mine()) return;
          let r; try { r = JSON.parse(out.value); } catch (e) { continue; }
          if (r.dir === conf.dir && r.key === key && r.n === n) { if (r.error) return stop(r.error); sheets[key] = r.url; }
        }
        if (!sheets[key]) return stop("오선 악보를 만들지 못했어요. 닫았다가 다시 펼쳐 주세요.");
      }
      let model; try { const got = await fetch(sheets[key]); if (!got.ok) throw 0; model = await got.json(); } catch (e) {
        delete sheets[key];  // PC는 최근 악보만 남긴다. 지워진 것이면 한 번 다시 만든다
        return mine() && (again ? stop("오선 악보를 불러오지 못했어요. 다시 펼쳐 주세요.") : sheet(true));
      }
      if (!mine()) return;
      if (page) page.destroy();
      tell("음표를 박자에 맞춰 정리한 악보예요. 누르면 그 자리로 옮겨 가고, 재생하면 따라갑니다.");
      page = window.ttStaff.mount(box.querySelector("div"), model, { time: () => au.currentTime, seek, height: "min(70vh, 640px)" });
    };
    $(".tt-sheet").addEventListener("toggle", () => { sheet(); keep(); });
    // 왼쪽 트랙 칸: 이름을 누를 때마다 고르거나 푼다(여러 개 가능). 끄기·이것만 = 듣기
    const before = window.ttView && window.ttView.dir === conf.dir ? window.ttView : {};
    const chosen = new Set(before.fresh && conf.tracks.some(t => !before.fresh.includes(t)) ? conf.tracks.filter(t => !before.fresh.includes(t)) : (before.chosen || []).filter(t => conf.tracks.includes(t)));
    // 효과: [이름, 처음 값, 최소, 최대, 간격, 표시, 단위]
    const FX = [["음색 (EQ)", [["cut", "저음 자르기", 0, 0, 400, 10, "Hz"], ["low", "저음", 0, -15, 15, 0.5, "dB"], ["mid", "가운데", 0, -15, 15, 0.5, "dB"], ["midf", "가운데 자리", 1000, 200, 6000, 50, "Hz"], ["high", "고음", 0, -15, 15, 0.5, "dB"]]],
      ["컴프레서", [["thr", "누를 크기", 0, -60, 0, 1, "dB"], ["ratio", "비율", 4, 1, 20, 0.5, ":1"], ["attack", "누르기", 10, 1, 100, 1, "ms"], ["release", "풀기", 120, 20, 1000, 10, "ms"], ["make", "키우기", 0, 0, 24, 0.5, "dB"]]],
      ["메아리 (딜레이)", [["echo", "크기", 0, 0, 1, 0.05, ""], ["time", "간격", 0.35, 0.03, 2, 0.01, "초"], ["back", "되풀이", 0.35, 0, 0.9, 0.05, ""]]],
      ["울림 (리버브)", [["verb", "크기", 0, 0, 1, 0.05, ""], ["tail", "길이", 1.6, 0.2, 6, 0.1, "초"]]]];
    const plain = Object.fromEntries(FX.flatMap(([, ks]) => ks.map(k => [k[0], k[2]])));
    const LIVE = ["cut", "low", "mid", "high", "thr", "make", "echo", "verb"], lit = (t, ks) => ks.some(k => LIVE.includes(k[0]) && fx[t][k[0]]);
    let slot = before.slot || 0;  // 손잡이를 펴 둔 효과
    const setFx = put => { ids().forEach(i => { const f = fx[conf.tracks[i]]; Object.entries(put).forEach(([k, v]) => { if (v === plain[k]) delete f[k]; else f[k] = v; }); }); showFx(ids()); refresh(); };
    const eq = document.createElement("canvas"); eq.className = "tt-eq"; eq.tabIndex = -1; eq.setAttribute("aria-label", "EQ 곡선. 아래 손잡이로도 바꿀 수 있어요");
    const EQ_H = 170, EQ_DB = 18, eqX = f => Math.log(f / 20) / Math.log(1000) * eq.clientWidth, eqF = x => 20 * 1000 ** (x / eq.clientWidth), eqY = d => EQ_H / 2 - d / EQ_DB * (EQ_H / 2 - 8);
    const eqDots = f => [["cut", f.cut || 20, 0, "자르기"], ["low", 120, f.low || 0, "저음"], ["mid", f.midf || 1000, f.mid || 0, "가운데"], ["high", 8000, f.high || 0, "고음"]];
    const drawEq = () => {
      const t = conf.tracks[ids()[0]], w = eq.clientWidth; if (!t || !w) return;
      const r = window.devicePixelRatio || 1, q = eq.getContext("2d"), f = fx[t]; eq.width = w * r; eq.height = EQ_H * r; q.setTransform(r, 0, 0, r, 0, 0);
      q.fillStyle = "#111827"; q.fillRect(0, 0, w, EQ_H); q.font = "10px sans-serif";
      [50, 100, 200, 500, 1000, 2000, 5000, 10000].forEach(v => { q.fillStyle = "#1f2937"; q.fillRect(eqX(v), 0, 1, EQ_H); q.fillStyle = "#9ca3af"; q.fillText(v < 1000 ? v : v / 1000 + "k", eqX(v) + 3, EQ_H - 4); });
      [-12, 0, 12].forEach(d => { q.fillStyle = d ? "#1f2937" : "#4b5563"; q.fillRect(0, eqY(d), w, 1); q.fillStyle = "#9ca3af"; q.fillText((d > 0 ? "+" : "") + d, 3, eqY(d) - 3); });
      q.strokeStyle = "#f97316"; q.lineWidth = 2; q.beginPath(); for (let x = 0; x <= w; x += 2) q.lineTo(x, eqY(Math.max(Math.min(eqDb(f, eqF(x)), EQ_DB + 2), -EQ_DB - 2))); q.stroke();
      eqDots(f).forEach(([k, at, d, n]) => { const on = !!f[k]; q.beginPath(); q.arc(Math.max(eqX(at), 8), eqY(d), 7, 0, 7); q.fillStyle = on ? "#f97316" : "#374151"; q.fill(); q.strokeStyle = "#f9fafb"; q.lineWidth = 1.5; q.stroke(); q.fillStyle = "#f9fafb"; q.fillText(n, Math.max(eqX(at), 8) + 10, eqY(d) + (k === "cut" ? 18 : -8)); });
    };
    const eqSpot = e => { const r = eq.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const eqFind = e => { const [x, y] = eqSpot(e), t = conf.tracks[ids()[0]], pad = matchMedia("(pointer: coarse)").matches ? 28 : 14; let best = null, far = pad; if (t) eqDots(fx[t]).forEach(([k, at, d]) => { const g = Math.hypot(Math.max(eqX(at), 8) - x, eqY(d) - y); if (g < far) { far = g; best = k; } }); return best; };
    let pull = null;
    eq.addEventListener("pointerdown", e => { pull = e.isPrimary && !e.button ? eqFind(e) : null; if (pull) { e.preventDefault(); try { eq.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ } } });
    eq.addEventListener("pointermove", e => {
      if (!pull) { eq.style.cursor = eqFind(e) ? "grab" : ""; return; }
      const [x, y] = eqSpot(e), d = Math.min(Math.max(Math.round((EQ_H / 2 - y) / (EQ_H / 2 - 8) * EQ_DB * 2) / 2, -15), 15), at = eqF(Math.min(Math.max(x, 0), eq.clientWidth));
      setFx(pull === "cut" ? { cut: at < 25 ? 0 : Math.min(Math.round(at / 10) * 10, 400) } : pull === "mid" ? { mid: d, midf: Math.min(Math.max(Math.round(at / 50) * 50, 200), 6000) } : { [pull]: d });
    });
    ["pointerup", "pointercancel"].forEach(k => eq.addEventListener(k, () => { pull = null; }));
    eq.addEventListener("touchstart", e => { if (e.touches.length === 1 && eqFind(e.touches[0])) e.preventDefault(); }, { passive: false });  // 점을 잡은 손가락은 화면을 넘기지 않는다
    new ResizeObserver(drawEq).observe(eq);
    FX.forEach(([name, ks], at) => {
      const s = document.createElement("button"); s.onclick = () => { slot = at; showFx(ids()); keep(); }; $(".tt-slots").append(s);
      const box = document.createElement("div"); box.className = "tt-bar"; const b = document.createElement("b"); b.textContent = name; box.append(b);
      ks.forEach(([k, label, , lo, hi, step, unit]) => {
        const l = document.createElement("label"), r = document.createElement("input"), o = document.createElement("output"); l.append(label + " ", r, o);
        Object.assign(r, { type: "range", min: lo, max: hi, step }); r.dataset.f = k; r.dataset.u = unit; r.setAttribute("aria-label", name + " " + label);
        r.oninput = () => setFx({ [k]: +r.value }); box.append(l);
      });
      if (name.startsWith("메아리")) { const b = document.createElement("button"); b.textContent = "반 박에 맞추기"; b.onclick = () => { const g = D.beats.slice(1).map((t, i) => t - D.beats[i]).sort((x, y) => x - y)[D.beats.length >> 1]; if (g) { const r = $('[data-f="time"]'); r.value = (g / 2).toFixed(2); r.oninput(); } }; box.append(b); }
      const off = document.createElement("button"); off.textContent = "이 효과 끄기"; off.dataset.off = at; off.onclick = () => setFx(Object.fromEntries(ks.map(k => [k[0], plain[k[0]]]))); box.append(off);
      if (!at) $(".tt-knobs2").append(eq);
      $(".tt-knobs2").append(box);
    });
    const showFx = on => {
      const t = conf.tracks[on[0]]; if (t === undefined) return;
      root.querySelectorAll("[data-f]").forEach(r => { const v = fx[t][r.dataset.f] ?? plain[r.dataset.f]; r.value = v; r.nextSibling.textContent = " " + (r.dataset.f === "thr" && !v || r.dataset.f === "cut" && !v ? "꺼짐" : v + r.dataset.u); });
      const used = FX.filter(([, ks]) => lit(t, ks)).map(([n]) => n.split(" ")[0]);
      FX.forEach(([name, ks], i) => {
        const b = $(".tt-slots").children[i], mine = lit(t, ks); b.textContent = (mine ? "● " : "○ ") + name; b.setAttribute("aria-pressed", i === slot); b.classList.toggle("tt-lit", mine);
        b.title = mine ? "켜져 있어요. 누르면 손잡이가 나와요" : "누르면 손잡이가 나와요"; const box = root.querySelectorAll(".tt-knobs2 > .tt-bar")[i]; box.hidden = i !== slot; box.querySelector("[data-off]").disabled = !Object.keys(fx[t]).some(k => ks.some(x => x[0] === k));
      });
      eq.hidden = slot !== 0; drawEq();
      $(".tt-fx summary").textContent = "효과·자동화" + (used.length ? " — " + used.join(", ") + " 켜짐" : "") + (auto[t] ? " · 자동화 있음" : "");
      ["rgain", "rpan"].forEach(a => { $(`[data-a="${a}"]`).setAttribute("aria-pressed", riding === a.slice(1)); $(`[data-a="${a}"]`).disabled = on.length !== 1 || !conf.rev; });
      $('[data-a="rclear"]').hidden = !(riding && (auto[t] || {})[riding]);
      $(".tt-ride").textContent = !conf.rev ? "자동화는 노트를 만든 뒤에 그릴 수 있어요." : on.length !== 1 ? "자동화는 트랙 하나만 골랐을 때 그려요." : riding ? `악보의 이 트랙 줄을 누르면 점이 생기고, 점을 끌면 옮겨지고, 누르면 지워져요. ${riding === "gain" ? "위가 +12dB, 아래가 -36dB" : "위가 왼쪽, 아래가 오른쪽"}이에요.` : "";
    };
    const CAP = { gain: [-30, 12], pan: [-1, 1] };
    let base = null;  // 여러 트랙을 함께 바꿀 때의 출발값. 서로의 차이를 지키려고 바뀐 만큼만 더한다
    const ids = () => conf.tracks.map((t, i) => i).filter(i => chosen.has(conf.tracks[i]));
    const heads = lanes.map((l, i) => {
      const h = document.createElement("div"); h.className = "tt-head1"; h.style.cssText = `height:${l.h}px;--c:${l.c}`;
      h.innerHTML = '<button class="tt-nm" role="checkbox"></button><div><button data-k="mute">끄기</button><button data-k="solo">이것만</button></div><i class="tt-by" hidden></i><i class="tt-top1" title="가장 큰 순간의 크기(dB). 0을 넘으면 넘칩니다"></i>';
      const [nm, mute, solo] = h.querySelectorAll("button");
      nm.textContent = l.label; nm.title = (conf.titles || {})[l.t] || l.label;
      const toggle = () => { chosen.has(l.t) ? chosen.delete(l.t) : chosen.add(l.t); choose(); };
      nm.onclick = toggle;
      [mute, solo].forEach(b => { b.setAttribute("aria-label", l.label + " " + b.textContent); b.onclick = () => { knob(b.dataset.k, i)?.click(); setTimeout(refresh); }; });
      $(".tt-heads").append(h);
      return { h, nm, mute, solo, voice: h.querySelector(".tt-by"), top: h.querySelector(".tt-top1") };
    });
    $(".tt-corner").style.height = HEAD + "px";
    const inputs = k => root.querySelectorAll(`.tt-adjust input[data-k="${k}"]`);
    const show = soloed => {
      const on = ids(), at = { gain: 0, pan: 1 };
      heads.forEach((x, i) => {
        const v = setting(i), sel = chosen.has(conf.tracks[i]);
        x.h.classList.toggle("tt-on", sel); x.h.classList.toggle("tt-off", !heard.has(conf.tracks[i]));
        x.nm.setAttribute("aria-checked", sel);
        x.mute.setAttribute("aria-pressed", v[2]); x.solo.setAttribute("aria-pressed", v[3]);
      });
      $('[data-a="all"]').hidden = !soloed; $('[data-a="pickall"]').textContent = on.length === lanes.length ? "모두 풀기" : "모두 고르기";
      const name = i => (conf.titles || {})[conf.tracks[i]] || lanes[i].label;
      $(".tt-adjust b").textContent = !on.length ? "왼쪽에서 조정할 트랙을 고르세요 (여러 개 가능)" : on.length === 1 ? name(on[0]) : `${on.map(i => lanes[i].label).join(", ")} — ${on.length}개 함께`;
      root.querySelectorAll(".tt-adjust label, .tt-adjust button, .tt-own, .tt-fx").forEach(e => { e.hidden = !on.length; }); showFx(on); $('[data-a="merge"]').hidden = on.length < 2;
      const can = on.filter(i => (lanes[i].ns.length || lanes[i].made) && !lanes[i].drum), sel = $('[data-k="voice"]');
      $(".tt-voice").hidden = !can.length;
      if (can.length) sel.value = can.every(i => (voices[conf.tracks[i]] || "") === (voices[conf.tracks[can[0]]] || "")) ? voices[conf.tracks[can[0]]] || "" : "";
      const beat = on.filter(i => lanes[i].drum && lanes[i].ns.length), kinds = new Set(beat.flatMap(i => lanes[i].ns.filter(n => n.p !== 49).map(n => String(n.p))));  // 심벌은 소리를 바꾸지 않는다
      $(".tt-hits").hidden = !beat.length; $('[data-a="own"]').hidden = !can.length && !beat.length;
      root.querySelectorAll("[data-hit]").forEach(s => {
        const k = s.dataset.hit, got = [...new Set(beat.flatMap(i => { const h = hitsOf(conf.tracks[i]); return (k === "all" ? [...kinds] : [k]).filter(q => lanes[i].ns.some(n => String(n.p) === q)).map(q => h[q] || ""); }))];
        s.parentElement.hidden = k !== "all" && !kinds.has(k); s.options[1].hidden = got.length < 2; s.value = got.length > 1 ? "?" : got[0] || "";
      });
      const born = can.length && can.every(i => lanes[i].made), made = can.filter(i => voices[conf.tracks[i]] && !lanes[i].made);
      sel.options[0].hidden = sel.options[0].disabled = born;  // 새 악기 트랙에는 돌아갈 원래 소리가 없다
      sel.querySelectorAll('option[value^="kit"]').forEach(o => { o.hidden = o.disabled = !born; });
      $(".tt-name").hidden = on.length !== 1;
      if (on.length) { const n = $("[data-name]"), t = conf.tracks[on[0]]; if (n !== document.activeElement) n.value = conf.names[t] || ""; n.placeholder = lanes[on[0]].label; $("[data-color]").value = lanes[on[0]].c; }
      $(".tt-cover").textContent = made.length ? made.map(i => `${lanes[i].label}: 소리 나는 시간의 ${cover[i]}%에 음표가 있어요`).join(" · ") + ". 악기는 음표만 연주하고 원래 소리는 섞지 않아요. 음표가 없는 시간은 조용해요."
        : on.length && !can.length && !on.some(i => lanes[i].drum) ? "음표가 없는 트랙이라 악기로 바꿀 수 없어요." : "";
      if (on.length) Object.keys(at).forEach(k => inputs(k).forEach(n => { if (n !== document.activeElement || n.type === "range") n.value = setting(on[0])[at[k]]; }));
    };
    const choice = (box, v, n) => { const o = document.createElement("option"); o.value = v; o.textContent = n; box.append(o); };
    const hitsOf = t => (voices[t] || "").startsWith("hits:") ? Object.fromEntries(voices[t].slice(5).split(",").map(x => x.split("="))) : {};
    root.querySelectorAll("[data-hit]").forEach(s => {
      choice(s, "", "원래 소리"); choice(s, "?", "여러 가지"); s.options[1].disabled = true;
      s.setAttribute("aria-label", s.parentElement.firstChild.textContent.trim() + " 타격 소리");
      conf.kinds.filter(([n]) => n === "드럼" || n === "내 소리").forEach(([name, ks]) => { const b = document.createElement("optgroup"); b.label = name; Object.entries(ks).forEach(([v, n]) => choice(b, v, n)); s.append(b); });
      s.onchange = () => {
        ids().filter(i => lanes[i].drum && lanes[i].ns.length).forEach(i => {
          const t = conf.tracks[i], h = hitsOf(t);
          (s.dataset.hit === "all" ? ["36", "38", "42", "45"] : [s.dataset.hit]).forEach(k => { if (s.value) h[k] = s.value; else delete h[k]; });
          const v = Object.keys(h).filter(k => lanes[i].ns.some(n => String(n.p) === k)).sort().map(k => `${k}=${h[k]}`).join(","); if (v) voices[t] = "hits:" + v; else delete voices[t];
        });
        refresh();
      };
    });
    choice($('[data-k="voice"]'), "", "원래 소리 그대로");
    conf.kinds.forEach(([name, ks]) => { const b = document.createElement("optgroup"); b.label = name; Object.entries(ks).forEach(([v, n]) => choice(b, v, n)); $('[data-k="voice"]').append(b); });
    $("[data-name]").onchange = e => { const t = conf.tracks[ids()[0]]; if (t && e.target.value.trim() !== (conf.names[t] || "")) join("rename", [t], { value: e.target.value }); };
    $("[data-name]").onkeydown = e => { if (e.key === "Enter") e.target.blur(); };
    $("[data-color]").onchange = e => { const on = ids().map(i => conf.tracks[i]); if (on.length) join("color", on, { value: e.target.value }); };
    $('[data-k="voice"]').onchange = e => {
      if (e.target.value) raw = false;  // 방금 고른 악기를 바로 들려준다
      const kit = e.target.value.startsWith("kit"), mine = ids().filter(i => (lanes[i].ns.length || lanes[i].made) && !lanes[i].drum && (lanes[i].made ? e.target.value : !kit));
      mine.filter(i => lanes[i].made && lanes[i].kit !== kit).forEach(i => { const l = lanes[i]; l.kit = kit; if (kit) { l.lo = Math.min(l.lo, 35); l.hi = Math.max(l.hi, 57); } }); unfold(); draw();
      mine.forEach(i => { if (e.target.value) voices[conf.tracks[i]] = e.target.value; else delete voices[conf.tracks[i]]; });
      refresh();
    };
    // 트랙 하나만 고르면 그 줄을 크게 펼쳐 건반 한 칸씩 고칠 수 있게 한다
    const unfold = () => {
      const on = ids(), one = on.length === 1 && (lanes[on[0]].ns.length || lanes[on[0]].made) ? on[0] : -1;
      let same = true;
      lanes.forEach((l, i) => { const h = i === one ? Math.max(l.low, 22 + (l.hi - l.lo + 1) * (l.drum ? 14 : small ? 9 : 10)) : l.low; const vel = i === one && l.ns.length ? VEL : 0; if (h !== l.h || vel !== (l.vel || 0)) same = false; l.h = h; l.vel = vel; heads[i].h.style.height = h + vel + "px"; heads[i].h.classList.toggle("tt-vel", !!vel); });
      if (same) return;
      stack(); roll.style.height = H + 16 + "px"; size();
    };
    const choose = () => {
      if ($(".tt-sheet").open) sheet();
      range(); unfold(); base = null; show(conf.tracks.some((_, i) => setting(i)[3])); keep();
      const on = ids(), box = document.querySelector("#tt-pick-ask textarea, #tt-pick-ask input");  // 하나만 고르면 '나누기'·'곡 정보'의 대상도 이 트랙
      if (on.length === 1 && box) { box.value = conf.tracks[on[0]]; box.dispatchEvent(new Event("input", { bubbles: true })); }
    };
    const adjust = (k, v) => {
      const on = ids(), [lo, hi] = CAP[k], j = k === "gain" ? 0 : 1;
      if (!on.length || !Number.isFinite(v)) return;
      base = base || on.map(i => setting(i));
      const d = v - base[0][j];
      on.forEach((i, n) => { const x = knob(k, i); if (x) type(x, String(Math.round(Math.min(Math.max(base[n][j] + d, lo), hi) * 100) / 100)); });
      refresh();
    };
    root.querySelectorAll(".tt-adjust input[data-k]").forEach(n => {
      n.addEventListener("input", () => n.value !== "" && adjust(n.dataset.k, +n.value));
      n.addEventListener("change", () => { base = null; });
      n.addEventListener("blur", () => { base = null; show(conf.tracks.some((_, i) => setting(i)[3])); });
    });
    conf.to.forEach(k => { const o = document.createElement("option"); o.value = k; o.textContent = (conf.labels[k] || k) + "(으)로"; $(".tt-act select").append(o); });
    root.classList.toggle("tt-plain", !D.notes.length && !conf.made.length); root.classList.toggle("tt-bare", !conf.rev);  // 음표가 없으면 음표 단추를 감춘다
    $('[data-a="fixed"]').hidden = !fixed; buttons();
    let frame = 0;
    const run = () => {
      if (!root.isConnected || loop.node && !root.offsetParent) { au.pause(); frame = 0; return; }
      const x = au.currentTime * px, w = roll.clientWidth;
      if (scrub !== null) { draw(); now(); frame = au.paused ? 0 : requestAnimationFrame(run); return; }
      const seen = x >= roll.scrollLeft && x <= roll.scrollLeft + w * 0.8;
      if (seen) follow = true; else if (follow) roll.scrollLeft = x - w * 0.2;  // 듣는 중에 다른 곳을 보러 넘기면 끌고 오지 않는다
      draw(); now(); frame = au.paused ? 0 : requestAnimationFrame(run);
    };
    const began = () => { face(); document.querySelectorAll("audio").forEach(o => (o !== el || loop.on) && o.pause()); if (!frame) run(); };
    // 구간 반복을 켜고 끄거나 구간을 바꾼다. 듣는 중이었으면 준비된 뒤 이어서 재생한다
    const cycle = (on, s = loop.s, e = loop.e) => {
      if (on && e - s < 0.2) { s = Math.max(Math.min(s, D.seconds - 0.2), 0); e = Math.min(s + 0.2, D.seconds); }  // 0초짜리 구간은 되풀이할 수 없다
      const t = au.currentTime, was = !au.paused || hold; au.pause();
      Object.assign(loop, { on, s, e, buf: null, src: "", at: t >= s && t < e ? t : s }); if (on) ctx().resume(); else el.currentTime = t;
      hold = was; $('[data-a="loop"]').setAttribute("aria-pressed", on); refresh(); draw(); now(); keep(); range();
    };
    const near = t => D.beats.length > 1 ? D.beats.reduce((a, b) => Math.abs(b - t) < Math.abs(a - t) ? b : a) : t;
    const pickSpan = (a, b) => { let s = near(Math.min(a, b)), e = near(Math.max(a, b)); if (e - s < 0.2) { s = Math.min(a, b); e = Math.max(a, b); } if (e - s >= 0.2) cycle(true, s, Math.min(e, D.seconds)); else draw(); };
    el.onplay = began;
    el.onended = () => does.stop();
    // 다른 탭으로 가거나 다른 곡을 열면 멈춘다(그 화면에는 멈출 단추가 없다). 폰 화면을 끈 것은 해당하지 않는다
    el.ontimeupdate = () => { if (!root.isConnected || !root.offsetParent) el.pause(); };
    el.onpause = face;
    const zoom = (k, at = roll.clientWidth / 2) => {  // at: 그대로 둘 화면 위치
      const t = (roll.scrollLeft + at) / px;
      px = Math.min(Math.max(px * k, Math.min(roll.clientWidth / D.seconds, 6)), 400); size(); roll.scrollLeft = t * px - at; draw();
    };
    const seek = t => { au.currentTime = Math.min(Math.max(t, 0), D.seconds); follow = true; draw(); now(); };
    const type = (n, v) => { n.value = v; n.dispatchEvent(new Event("input", { bubbles: true })); n.dispatchEvent(new Event("blur")); };
    // 구간 편집: 노란 반복 구간이 곧 고칠 구간이다
    const barAt = t => { if (D.beats.length < 2) return ""; const i = D.beats.findLastIndex(b => b <= t + 0.03); return Math.floor((i - D.bar) / M) + 1; };
    let showing = null, held = before.held || null, lost = null, mark = -1;  // held: 복사하거나 오려 둔 구간 {s, e, move, tracks}
    const where = () => $("[data-where]").value === "some";
    const range = () => {
      const some = where(), on = ids();
      $(".tt-range").textContent = loop.on ? `${fine(loop.s)} ~ ${fine(loop.e)}${D.beats.length > 1 ? ` (마디 ${barAt(loop.s)}~${Math.max(barAt(loop.e - 0.05), barAt(loop.s))})` : ""}` : "⟲ 반복을 켜고 위쪽 마디 줄을 끌어 구간을 고르세요.";
      ["pcut", "prepeat", "pcopy", "pmove", "pblank"].forEach(a => { $(`[data-a="${a}"]`).disabled = !loop.on || some && !on.length; });
      $('[data-a="pcut"]').textContent = some ? "소리 비우기" : "빼고 당겨 붙이기"; $('[data-a="pblank"]').hidden = some; ["plonger", "pshorter"].forEach(a => { $(`[data-a="${a}"]`).hidden = !some; $(`[data-a="${a}"]`).disabled = !loop.on || !on.length; });
      $(".tt-clip").hidden = !held; if (showing) showing();
      if (held) $(".tt-clip span").textContent = `${held.move ? "옮길" : "복사한"} 구간 ${fine(held.s)} ~ ${fine(held.e)} · ${held.tracks ? held.tracks.map(t => conf.labels[t] || t).join(", ") + " (그 자리를 덮어써요)" : "곡 전체 (그 자리에 끼워 넣어요)"}`;
    };
    const part = (kind, more = {}) => {
      if (Date.now() - busy < 1500) return;
      const how = { kind, s: loop.s, e: loop.e, tracks: where() ? ids().map(i => conf.tracks[i]) : null, ...more };
      if (loop.on && !how.tracks && kind !== "repeat") { const t = au.currentTime; au.pause(); loop.on = false; el.currentTime = t; $('[data-a="loop"]').setAttribute("aria-pressed", false); }  // 길이가 바뀌면 반복 구간은 다른 자리를 가리킨다
      lost = held; held = null; act("part", null, how);  // 거절되면 복사해 둔 것을 되살린다
    };
    const hold1 = move => { held = { s: loop.s, e: loop.e, move, tracks: where() ? ids().map(i => conf.tracks[i]) : null }; cycle(false); range(); $(".tt-hint").textContent = "붙일 자리를 누른 뒤 '재생 위치에 붙이기'를 누르세요."; };
    const marks = () => {
      const box = $(".tt-marks"); box.replaceChildren();
      (D.marks || []).forEach((m, i) => { const b = document.createElement("button"); b.textContent = m.n; b.title = fine(m.s) + "부터"; b.setAttribute("aria-pressed", i === mark);
        b.onclick = () => { mark = mark === i ? -1 : i; const e = (D.marks[i + 1] || { s: D.seconds }).s; if (mark === i) { loop.on ? cycle(true, m.s, e) : (loop.s = m.s, loop.e = e, seek(m.s)); roll.scrollLeft = m.s * px - 40; } marks(); }; box.append(b); });
      $('[data-a="markdel"]').hidden = mark < 0;
    };
    const beatLen = () => { const g = D.beats.slice(1).map((t, i) => t - D.beats[i]).sort((x, y) => x - y); return g[g.length >> 1] || 0.5; };
    // 찾은 샘플을 넣을 자리(mobile.py의 FOUND_JS). fresh: 새로 생긴 트랙을 골라 펼쳐 준다
    window.ttPlace = fresh => {
      if (!root.isConnected) return null;
      if (fresh) { keep(); window.ttView.fresh = [...conf.tracks]; au.pause(); }
      return { dir: conf.dir, tracks: conf.tracks.filter(t => chosen.has(t)), loop: loop.on ? [+loop.s.toFixed(3), +loop.e.toFixed(3)] : null, now: au.currentTime, bars: loop.on ? Math.max(Math.round((loop.e - loop.s) / (beatLen() * M)), 1) : 8, speed: $("[data-loopspeed]").value, key: $("[data-loopkey]").checked };
    };
    const parts = {
      pcut() { part("cut"); }, prepeat() { part("repeat"); }, pblank() { part("blank"); }, pcopy() { hold1(false); }, pmove() { hold1(true); }, pdrop() { held = null; range(); keep(); },
      plonger() { part("stretch", { size: loop.e - loop.s + beatLen() }); }, pshorter() { part("stretch", { size: loop.e - loop.s - beatLen() }); },
      loopadd() {
        const box = document.querySelector("#tt-loop-ask textarea, #tt-loop-ask input"); if (!box) return;
        const bars = loop.on ? Math.max(Math.round((loop.e - loop.s) / (beatLen() * M)), 1) : 8;
        box.value = JSON.stringify({ at: loop.on ? loop.s : au.currentTime, bars, speed: $("[data-loopspeed]").value, key: $("[data-loopkey]").checked }); box.dispatchEvent(new Event("input", { bubbles: true }));
        keep(); window.ttView.fresh = [...conf.tracks]; document.querySelector("#tt-loop input[type=file]")?.click();
      },
      ppaste() { if (held) part(held.move ? "move" : "copy", { s: held.s, e: held.e, tracks: held.tracks, at: au.currentTime > D.seconds - 0.05 ? D.seconds : near(au.currentTime) }); },
      markadd() { const n = $("[data-mark]").value.trim() || "표시 " + ((D.marks || []).length + 1); act("marks", null, { marks: [...(D.marks || []), { s: near(au.currentTime), n }] }); },
      markdel() { if (mark >= 0) act("marks", null, { marks: D.marks.filter((_, i) => i !== mark) }); }, markfind() { act("marks"); },
    };
    $("[data-where]").onchange = range; marks();
    // 박자·화음 고치기: 소리는 그대로이고 박 자리·화음 이름만 바뀐다(화음에 맞추기는 음의 소리도 옮긴다)
    [2, 3, 4, 5, 6, 7].forEach(n => choice($("[data-meter]"), n, n + "박" + (n === 4 ? " (보통)" : n === 3 ? " (왈츠)" : "")));
    $("[data-meter]").value = M; $("[data-meter]").onchange = e => beat("meter", { at: au.currentTime, value: +e.target.value });
    [["", "메이저"], ["m", "마이너 (m)"], ["7", "7"], ["maj7", "maj7"], ["m7", "m7"], ["dim", "dim"], ["sus4", "sus4"], ["6", "6"], ["m6", "m6"], ["m7b5", "m7b5"], ["dim7", "dim7"], ["aug", "aug"], ["sus2", "sus2"], ["7sus4", "7sus4"]].forEach(([v, n]) => choice($("[data-shape]"), v, n));
    NAMES.forEach(n => choice($("[data-root]"), n, n));
    const FLATS = { Db: "C#", Eb: "D#", Gb: "F#", Ab: "G#", Bb: "A#" };
    const beat = (how, more = {}) => act("beats", null, { how, ...more });
    { const b = D.beats, gaps = b.slice(1).map((t, i) => t - b[i]).sort((x, y) => x - y), mid = gaps[gaps.length >> 1]; let n = 0; b.slice(1).forEach((t, i) => { n += Math.max(Math.round((t - b[i]) / mid), 1); });
      const bpm = b.length > 3 ? `${(60 * n / (b[b.length - 1] - b[0])).toFixed(1)} BPM` : ""; $(".tt-bpm").textContent = bpm || "박을 찾지 못했어요";
      $('[data-a="totempo"]').textContent = bpm || "박 없음"; $('[data-a="tometer"]').textContent = M + "/4"; $('[data-a="tometer"]').hidden = $(".tt-pos").hidden = !bpm;  // 악보(notation.py)와 같이 한 박을 4분음표로 적는다
      $(".tt-key").hidden = !(D.keys || []).length; $('[data-a="tochord"]').hidden = !D.chords.length;
      root.querySelectorAll(".tt-beats button[data-a^=b], [data-meter]").forEach(x => { x.disabled = b.length < 4; }); }
    $('[data-a="bfound"]').hidden = !D.found;
    const showChord = () => {
      $(".tt-chord").textContent = chord ? `${fine(chord.s)} ~ ${fine(chord.e)} ${chord.n}` : "악보 위쪽의 화음 칸을 누르거나, 반복 구간을 고르세요.";
      ["cset", "cnone"].forEach(a => { $(`[data-a="${a}"]`).disabled = !chord && !loop.on; });
      if (!chord) return;
      const m = /^([A-G][#b]?)(.*)$/.exec(chord.n); if (m) { $("[data-root]").value = FLATS[m[1]] || m[1]; $("[data-shape]").value = m[2]; }
    };
    showing = showChord;
    const chordAt = t => { const c = D.chords.find(c => c.s <= t && t < c.e); chord = c && chord && c.s === chord.s ? null : c || null; showChord(); draw(); };
    const putChord = name => { const c = chord || (loop.on ? loop : null); if (c) act("chord", null, { s: c.s, e: c.e, name }); };
    // 위 막대의 칸을 누르면 그것을 고치는 곳을 편다
    const toFix = s => { const d = $(".tt-beats"); d.open = true; keep(); const x = $(s); x.closest(".tt-bar").scrollIntoView({ block: "center" }); x.focus({ preventScroll: true }); };
    Object.assign(parts, {
      totempo() { toFix('[data-a="bdouble"]'); }, tometer() { toFix("[data-meter]"); },
      tochord() { const t = at0(), c = D.chords.find(c => c.s <= t && t < c.e); if (c) { chord = c; showChord(); draw(); } toFix("[data-root]"); },
      keys(b) { const x = $(".tt-shorts"); x.hidden = !x.hidden; b.setAttribute("aria-expanded", !x.hidden); },
      bdouble() { beat("double"); }, bhalf() { beat("half"); }, bsteady() { beat("steady"); }, bfirst() { beat("first", { at: au.currentTime }); }, bpull() { beat("pull", { at: au.currentTime }); },
      bback() { beat("shift", { value: -0.01 }); }, bahead() { beat("shift", { value: 0.01 }); }, bfine() { beat("fine"); }, bfound() { beat("found"); },
      cset() { putChord($("[data-root]").value + $("[data-shape]").value); }, cnone() { putChord(""); }, cfit() { if (picked.size) act("fit"); else say("화음에 맞출 음표를 먼저 고르세요."); },
    });
    const ride = kind => { riding = riding === kind ? null : kind; showFx(ids()); draw(); keep(); };
    const putRide = (l, pts) => act("auto", l.t, { kind: riding, points: pts });
    // 그리는 중인 트랙 줄에서 누른 자리: 가까운 점이 있으면 그 번호
    const onRide = e => { if (!riding) return null; const [x, y] = spot(e), l = lanes.find(l => y >= l.y && y < l.y + l.h); if (!l || !chosen.has(l.t) || chosen.size !== 1) return null;
      const pts = ((auto[l.t] || {})[riding] || []).map(p => [...p]), far = matchMedia("(pointer: coarse)").matches ? 18 : 10; return { l, pts, x, y, i: pts.findIndex(([t, v]) => Math.hypot(t * px - x, rideY(l, riding, v) - y) < far) }; };
    Object.assign(parts, { rgain() { ride("gain"); }, rpan() { ride("pan"); }, rclear() { const l = lanes[ids()[0]]; if (l) putRide(l, []); }, fxoff() { ids().forEach(i => { fx[conf.tracks[i]] = {}; }); showFx(ids()); refresh(); } });
    // 음표 하나 듣기. 트랙 소리: 그 음이 나는 동안의 실제 소리를 WAV에서 그 부분만 받아 낸다(같이 울리는 다른 음도 들린다). 그 음만: 적힌 높이를 맑은 소리로 낸다
    const clips = {}, hearBox = $("[data-hear]"); let sounding = null, hearing = 0;
    try { hearBox.value = localStorage.getItem("tt-hear") || "track"; } catch (_) { /* 저장을 막은 브라우저 */ }
    if (!hearBox.value) hearBox.value = "track";
    hearBox.onchange = () => { try { localStorage.setItem("tt-hear", hearBox.value); } catch (_) { /* 저장을 막은 브라우저 */ } if (hearBox.value === "off") hush(); else if (picked.size) sound([...picked].pop(), true); };
    const hush = () => { hearing++; if (sounding) { try { sounding.stop(); } catch (_) { /* 이미 끝남 */ } sounding = null; } };
    const ring = (node, len, loud) => {  // 툭 소리가 나지 않게 처음과 끝을 여닫는다
      const c = ctx(), v = c.createGain(), t = c.currentTime + 0.005, out = Math.min(0.04, len / 3);
      v.gain.setValueAtTime(0, t); v.gain.linearRampToValueAtTime(loud, t + 0.005); v.gain.setValueAtTime(loud, t + len - out); v.gain.linearRampToValueAtTime(0, t + len);
      node.connect(v); v.connect(c.destination); node.start(t); node.stop(t + len + 0.01); sounding = node;
    };
    const clipOf = async t => {  // 트랙마다 처음 한 번만 PC에 어느 파일인지 묻는다
      const played = raw && !conf.made.includes(t) ? "" : voices[t] || "", key = JSON.stringify(["note", t, played, played ? grid : 0]);
      if (clips[key]) return clips[key];
      const ask = document.querySelector("#tt-hear-ask textarea, #tt-hear-ask input"), out = document.querySelector("#tt-hear-out textarea, #tt-hear-out input"), n = Date.now(), my = hearing;
      if (!ask || !out) throw "소리를 들으려면 새로고침해 주세요.";
      ask.value = JSON.stringify({ dir: conf.dir, t, key, raw, grid, set: full() ? values() : undefined, n }); ask.dispatchEvent(new Event("input", { bubbles: true }));
      for (let i = 0; i < 1200; i++) {
        await new Promise(r => setTimeout(r, 50));
        if (!root.isConnected || my !== hearing) return null;  // 그사이 다른 음을 눌렀다
        if (i === 12) say("이 음의 소리를 준비하는 중…");
        let r; try { r = JSON.parse(out.value); } catch (e) { continue; }
        if (r.dir === conf.dir && r.key === key && r.n === n) { if (i >= 12) say(""); if (r.error) throw r.error; return clips[key] = r; }
      }
      throw "소리를 준비하지 못했어요. 다시 눌러 주세요.";
    };
    async function sound(id, again) {
      const n = D.notes[id], how = hearBox.value === "off" && again ? "track" : hearBox.value;
      if (!n || how === "off" || (!again && (!au.paused || hold))) return;  // 곡을 듣는 중에는 겹쳐 내지 않는다
      hush(); if (again && !au.paused) au.pause();
      const c = ctx(), my = hearing, ready = c.resume(), lane = lanes.find(l => l.t === n.t);  // 아이폰은 누른 바로 그때 소리를 켜야 한다
      try {
        if (how === "tone" && !lane.drum && !lane.kit) {
          await ready; if (my !== hearing) return;
          const o = c.createOscillator(); o.type = "triangle"; o.frequency.value = 440 * 2 ** ((n.p - 69) / 12);
          return ring(o, Math.min(Math.max(n.e - n.s, 0.3), 2), 0.35);
        }
        const k = await clipOf(n.t); if (!k || my !== hearing) return;
        // 악기 연주는 박자에 맞춰 옮겨 치므로, 연주에서 그 음이 있는 자리를 찾는다
        const near = (k.notes || []).filter(x => x[2] === n.p && Math.abs(x[0] - n.s) < 0.5).sort((a, b) => Math.abs(a[0] - n.s) - Math.abs(b[0] - n.s))[0], [s, e] = near || [n.s, n.e];
        const a = Math.min(Math.max(Math.round((s - 0.01) * k.sr), 0), k.frames - 1), m = Math.min(Math.round(Math.min(Math.max(e - s, lane.drum || lane.kit ? 0.3 : 0.15) + 0.06, 4) * k.sr), k.frames - a), size = k.ch * 4;
        const r = await fetch(k.url, { headers: { Range: `bytes=${k.at + a * size}-${k.at + (a + m) * size - 1}` } });
        if (!r.ok) throw "소리를 불러오지 못했어요. 다시 눌러 주세요.";
        let b = await r.arrayBuffer(); if (r.status === 200) b = b.slice(k.at + a * size, k.at + (a + m) * size);
        await ready; if (my !== hearing || !root.isConnected) return;
        const x = new Float32Array(b, 0, m * k.ch), buf = c.createBuffer(k.ch, m, k.sr); let top = 0;
        for (let j = 0; j < k.ch; j++) { const y = buf.getChannelData(j); for (let i = 0; i < m; i++) { y[i] = x[i * k.ch + j]; top = Math.max(top, Math.abs(y[i])); } }
        if (top < 1e-4) return say("이 자리에는 트랙 소리가 거의 없어요. '그 음만'으로 바꾸면 적힌 높이를 들을 수 있어요.");
        const node = c.createBufferSource(); node.buffer = buf; ring(node, m / k.sr, Math.min(Math.max(0.3 / top, 1), 8, 0.95 / top));  // 작은 음도 들리게 키운다
      } catch (e) { if (my === hearing) say(typeof e === "string" ? e : "소리를 내지 못했어요. 다시 눌러 주세요."); }
    }
    const hear = on => { if (raw === on || !swapped().length) return; raw = on; refresh(); keep(); };
    const does = {
      hearraw() { hear(true); }, hearplay() { hear(false); },
      note() { if (picked.size) sound([...picked].pop(), true); },
      play() { hush(); follow = true; if (mixing) { hold = !hold; face(); } else au.paused ? go() : au.pause(); },
      stop() { hold = false; au.pause(); face(); seek(loop.on ? loop.s : 0); roll.scrollLeft = loop.on ? loop.s * px - 40 : 0; keep(); },
      loop() {
        if (loop.on) return cycle(false);
        const t = au.currentTime, bars = D.beats.filter((_, i) => ((i - D.bar) % M + M) % M === 0); let i = Math.max(bars.findLastIndex(b => b <= t + 0.01), 0);
        if (loop.e <= loop.s || t < loop.s || t >= loop.e) { if (i && D.seconds - bars[i] < 0.5) i--; loop.s = bars.length > 1 ? bars[i] : Math.min(t, Math.max(D.seconds - 1, 0)); loop.e = Math.min(bars.length > 1 ? bars[i + 4] || D.seconds : loop.s + 8, D.seconds); }
        cycle(true); $(".tt-hint").textContent = "위쪽 마디 줄을 끌면 반복할 구간이 바뀌어요.";
      },
      in() { zoom(1.6); }, out() { zoom(1 / 1.6); }, fit() { px = roll.clientWidth / D.seconds; size(); roll.scrollLeft = 0; },
      box(b) { boxing = !boxing; b.setAttribute("aria-pressed", boxing); roll.classList.toggle("tt-boxing", boxing); },
      easy(b) { easy = !easy; b.textContent = easy ? "화음: 기본" : "화음: 자세히"; draw(); now(); },
      fixed() { D.notes.forEach((n, i) => n.f && picked.add(i)); tell(); },
      maybe(b) { hints = !hints; b.setAttribute("aria-pressed", hints); draw(); },
      clear() { picked.clear(); tell(); },
      pickall() { const every = chosen.size === lanes.length; chosen.clear(); if (!every) conf.tracks.forEach(t => chosen.add(t)); choose(); },
      all() { conf.tracks.forEach((_, i) => { const x = knob("solo", i); if (x && x.checked) x.click(); }); setTimeout(refresh); },
      zero() { ids().forEach(i => { ["gain", "pan"].forEach(k => knob(k, i) && type(knob(k, i), "0")); if (!lanes[i].made) delete voices[conf.tracks[i]]; fx[conf.tracks[i]] = {}; }); base = null; refresh(); },
      same() { const k = new Set([...picked].map(i => D.notes[i].t + "|" + D.notes[i].p)); D.notes.forEach((n, i) => k.has(n.t + "|" + n.p) && picked.add(i)); tell(); },
      move() { act("move", $(".tt-act select").value); }, erase() { act("erase"); }, back() { act("back"); },
      again(b) {
        if (!conf.rev) return; if (b.dataset.sure) { delete b.dataset.sure; b.textContent = "노트 새로 찾기"; return act("again"); }
        b.dataset.sure = 1; b.textContent = "편집한 음표가 사라져요 — 한 번 더 누르기"; setTimeout(() => { if (b.dataset.sure) { delete b.dataset.sure; b.textContent = "노트 새로 찾기"; } }, 6000);
      },
      undo() { step1("undo"); }, redo() { step1("redo"); }, clean() { act("clean"); },
      soft() {
        const by = {}; (picked.size > 1 ? [...picked] : D.notes.map((n, i) => i).filter(i => [...picked].some(j => D.notes[j].t === D.notes[i].t))).forEach(i => (by[D.notes[i].t] ??= []).push(i));
        const got = Object.values(by).flatMap(is => { const v = is.map(i => D.notes[i].v).sort((x, y) => x - y), mid = v[v.length >> 1]; return is.filter(i => D.notes[i].v < mid * 0.6); });
        if (!got.length) return say("여린 음이 없어요. 고른 음의 세기가 고른 편이에요.");
        picked.clear(); got.forEach(i => picked.add(i)); tell();
      },
      after() { const from = {}; picked.forEach(i => { const n = D.notes[i]; from[n.t] = Math.min(from[n.t] ?? 1e9, n.s); }); D.notes.forEach((n, i) => n.s >= from[n.t] && picked.add(i)); tell(); },
      legato() { edit({ legato: true }); },
      trackup() { join("up", ids().map(i => conf.tracks[i])); }, trackdown() { join("down", ids().map(i => conf.tracks[i])); },
      copy() { join("copy", ids().map(i => conf.tracks[i])); },
      drop(b) {  // 고른 트랙이 그대로일 때 두 번 눌러야 지운다
        const names = ids().map(i => conf.tracks[i]), sure = names.join("|"), plain = "트랙 지우기", ok = b.dataset.sure === sure;
        clearTimeout(b.timer); delete b.dataset.sure; b.textContent = plain;
        if (ok) return join("delete", names);
        b.dataset.sure = sure; b.textContent = names.length > 1 ? `${names.length}개를 지울까요? 한 번 더 누르기` : "정말 지울까요? 한 번 더 누르기";
        b.timer = setTimeout(() => { delete b.dataset.sure; b.textContent = plain; }, 6000);
      },
      newtrack() { join("new", []); },
      own() { document.querySelector("#tt-own input[type=file]")?.click(); },
      midi() { document.querySelector("#tt-midi input[type=file]")?.click(); },
      async merge() { if (saver) await tellPC(); join("merge", ids().map(i => conf.tracks[i])); },
      up() { edit({ up: 1 }); }, down() { edit({ up: -1 }); }, left() { edit({ later: -step() }); }, right() { edit({ later: step() }); },
      longer() { edit({ longer: step() }); }, shorter() { edit({ longer: -step() }); }, louder() { edit({ louder: 3 }); }, softer() { edit({ louder: -3 }); },
      snap() { const v = $("[data-snap]").value; edit({ snap: parseInt(v), swing: v.endsWith("s"), pull: +$("[data-pull]").value }); },
      tfit() { act("tune", null, { fit: true }); }, tup() { act("tune", null, { cents: 10 }); }, tdown() { act("tune", null, { cents: -10 }); }, tflat() { act("tune", null, { flat: 0.5 }); },
      flex() { const v = $("[data-snap]").value; act("flex", null, { snap: parseInt(v), swing: v.endsWith("s"), pull: +$("[data-pull]").value }); },
      ...parts,
      add(b) { adding = !adding; b.setAttribute("aria-pressed", adding); roll.classList.toggle("tt-adding", adding); $(".tt-hint").textContent = adding ? "넣을 자리를 누르세요. 그 트랙의 소리로 들어가요. 다 넣었으면 '음 넣기'를 다시 누르세요." : ""; keep(); },
      async span() { if (!loop.on) return say("먼저 ⟲ 반복을 켜고 구간을 고르세요."); await edge("#tt-start input", loop.s); await edge("#tt-end input", loop.e); },
      from() { edge("#tt-start input", au.currentTime); }, to() { edge("#tt-end input", au.currentTime); }, async whole() { await edge("#tt-start input", 0); await edge("#tt-end input", 0); },
      ex0() { exFrom = au.currentTime; $(".tt-ex").textContent = `${fine(exFrom)}부터 — 끝날 때 오른쪽 버튼을 누르세요`; draw(); },
      want() { example("want"); }, other() { example("other"); },
    };
    // 아직 열어 보지 않은 탭의 칸은 화면에 없으므로 그 탭을 연다
    const reach = async (find, tab) => {
      if (!find()) [...document.querySelectorAll("[role=tab]")].find(b => b.textContent.trim() === tab)?.click();
      for (let i = 0; i < 30 && !find(); i++) await new Promise(r => setTimeout(r, 100));
      return find();
    };
    const edge = async (q, t) => { const n = await reach(() => document.querySelector(q), "내보내기"); if (n) type(n, t.toFixed(2)); draw(); };
    const example = async k => {
      const t = au.currentTime, n = await reach(() => field(k), "나누기"), say = s => { $(".tt-ex").textContent = s; };
      if (exFrom === null || t <= exFrom) return say("먼저 '예시 시작'을 누르고 조금 뒤에 눌러 주세요.");
      if (!n) return say("아래 '나누기'에서 '예시를 들려주고 그 소리만 뽑기'를 고른 뒤 다시 눌러 주세요.");
      type(n, (n.value.trim() ? n.value.trim() + ", " : "") + fine(exFrom) + "-" + fine(t));
      say((k === "want" ? "뽑을 소리: " : "다른 소리: ") + fine(exFrom) + "-" + fine(t) + " — 아래 '나누기'에서 뽑으세요"); exFrom = null; draw();
    };
    // 오른쪽 클릭 메뉴. 단추와 같은 동작을 부른다
    const menu = $(".tt-menu"), shut = () => { clearTimeout(closing); menu.hidden = true; }; let closing = 0;
    const openMenu = (e, items) => {  // items: [단추 이름이나 함수, 보일 글]
      e.preventDefault();
      menu.replaceChildren(...items.map(([a, t]) => {
        const b = document.createElement("button"), key = typeof a === "string" && SHORTS.find(s => s[2] === does[a] || a === "erase" && s[4] === "Delete");
        b.setAttribute("role", "menuitem"); b.append(t); if (key) { const k = document.createElement("small"); k.textContent = key[4]; b.append(k); }
        if (typeof a === "string") b.dataset.a = a; else b.onclick = a;
        return b;
      }));
      clearTimeout(closing); menu.hidden = false; const r = root.getBoundingClientRect(), w = menu.offsetWidth, t = menu.offsetHeight;
      menu.style.left = Math.max(Math.min(e.clientX, innerWidth - w - 4) - r.left, 0) + "px"; menu.style.top = (e.clientY + t > innerHeight - 4 ? e.clientY - t : e.clientY) - r.top + "px"; menu.querySelector("button").focus({ preventScroll: true });
    };
    const noteMenu = e => {
      const h = !adding && !boxing && find(e); if (!h) return;
      if (!picked.has(h.n.id)) { picked.clear(); picked.add(h.n.id); tell(); }
      const beat = [...picked].every(i => isHit(D.notes[i]));
      openMenu(e, [["note", "듣기"], ["same", "같은 음 모두 고르기"], ["after", "뒤의 음 모두 고르기"], ...(beat ? [] : [["legato", "다음 음까지 늘이기"]]), ...(timed ? [["snap", "박자 맞추기"]] : []), ...([...picked].some(i => D.notes[i].f) ? [["back", "원래 자리로"]] : []), ["erase", "소리 지우기"]]);
    };
    // 트랙 이름의 오른쪽 클릭. 고른 트랙 가운데 하나면 고른 것 모두에, 아니면 그 트랙에만 쓴다
    const headMenu = (e, x, i) => {
      if (root.classList.contains("tt-busy")) return;
      const t = conf.tracks[i], at = { preventDefault() {}, clientX: e.clientX, clientY: e.clientY };
      if (!chosen.has(t)) { chosen.clear(); chosen.add(t); choose(); }
      const n = ids().length, many = n > 1 ? `고른 트랙 ${n}개 ` : "", on = b => b.getAttribute("aria-pressed") === "true";
      openMenu(e, [[() => x.solo.click(), on(x.solo) ? "'이것만' 풀기" : "이것만 듣기"], [() => x.mute.click(), on(x.mute) ? "다시 켜기" : "끄기"],
        ["copy", many + "복제"], ["trackup", many + "위로"], ["trackdown", many + "아래로"], ...(n > 1 ? [["merge", many + "하나로 합치기"]] : []),
        ...(lanes[i].made ? [] : [[() => { chosen.clear(); chosen.add(t); choose(); toCut(); }, "더 나누기·다시 분리…"]]),
        [() => { const names = ids().map(j => conf.tracks[j]); setTimeout(() => openMenu(at, [[() => join("delete", names), (many || `'${lanes[i].label}' `) + "지우기 (되돌릴 수 있음)"], [() => {}, "그만두기"]]), 50); }, many + "지우기…"]]);
    };
    const toCut = async () => {
      const n = await reach(() => { const c = document.querySelector("#tt-cut"); return c && c.offsetParent ? c : null; }, "나누기");
      n?.scrollIntoView({ block: "center" }); n?.querySelector("input")?.focus({ preventScroll: true });
    };
    // 위쪽 줄의 오른쪽 클릭: 화음 칸, 반복 구간 안, 그 밖의 마디 줄
    const lineMenu = e => {
      const y = e.clientY - cv.getBoundingClientRect().top, t = (e.clientX - roll.getBoundingClientRect().left + roll.scrollLeft) / px;
      if (y < 0 || y >= HEAD || t < 0 || t >= D.seconds || root.classList.contains("tt-busy")) return;
      const c = y >= 14 && y < 40 && (easy ? D.easy : D.chords).find(c => c.s <= t && t < c.e), m = (D.marks || []).findLastIndex(m => t >= m.s && t < m.s + 60 / px);
      if (c) {
        const real = D.chords.filter(x => x.s < c.e - 0.01 && x.e > c.s + 0.01);  // '기본'은 이웃한 화음을 한 칸으로 합쳐 보이기도 한다
        chord = real.length === 1 ? real[0] : c; showChord(); draw();
        return openMenu(e, [[() => toFix("[data-root]"), `${c.n} 화음 고치기`], ["cnone", "화음 없음으로"], [() => pickSpan(c.s, c.e), "이 화음 반복해 듣기"]]);
      }
      if (loop.on && t >= loop.s && t < loop.e) {
        const some = where(), to = some ? ` (고른 트랙 ${ids().length}개)` : " (곡 전체)", ok = !some || ids().length;
        return openMenu(e, [...(ok ? [["pcut", $('[data-a="pcut"]').textContent + to], ["prepeat", "바로 뒤에 한 번 더" + to], ["pcopy", "복사" + to], ["pmove", "오려 두기" + to]] : []), ["span", "이 구간만 내보내기로 정하기"], ["loop", "반복 끄기"]]);
      }
      const bars = D.beats.filter((_, i) => ((i - D.bar) % M + M) % M === 0), i = Math.max(bars.findLastIndex(b => b <= t + 0.01), 0);
      const to = () => { if (loop.on) cycle(false); seek(t); };  // 반복 중에는 구간 밖으로 갈 수 없다
      openMenu(e, [[() => { to(); if (au.paused) does.play(); }, "여기부터 재생"], ...(bars.length > 1 ? [[() => cycle(true, bars[i], bars[i + 4] || D.seconds), "이 마디부터 네 마디 반복"]] : []),
        ...(held ? [[() => { to(); does.ppaste(); }, "복사한 구간 여기에 붙이기"]] : []), [() => { to(); does.markadd(); }, "여기에 표시 달기"], ...(m >= 0 ? [[() => { mark = m; does.markdel(); }, `'${D.marks[m].n}' 표시 지우기`]] : [])]);
    };
    // 마우스와 펜은 오른쪽 클릭, 손가락은 0.5초 누르고 있기. 아이폰·아이패드는 길게 눌러도 contextmenu가 오지 않아 직접 잰다
    const menus = (el, open) => {
      let timer = 0, x = 0, y = 0;
      el.addEventListener("contextmenu", e => { if (e.pointerType === "touch") e.preventDefault(); else open(e); });
      el.addEventListener("touchstart", e => {
        clearTimeout(timer); pressed = false; if (e.touches.length !== 1) return;
        const t = e.touches[0], target = e.target; x = t.clientX; y = t.clientY;
        timer = setTimeout(() => {
          if (dragged && (curve || force || grab) || rect) return;  // 벌써 끄는 중
          open({ clientX: x, clientY: y, target, preventDefault() { pressed = true; } });
          if (pressed) { down = grab = force = curve = null; dragged = true; draw(); }  // 떼어도 누른 것이나 끈 것으로 치지 않는다
        }, 500);
      }, { passive: true });
      el.addEventListener("touchmove", e => { if (e.touches.length !== 1 || Math.hypot(e.touches[0].clientX - x, e.touches[0].clientY - y) > 8) clearTimeout(timer); }, { passive: true });
      el.addEventListener("touchend", e => { clearTimeout(timer); if (pressed) e.preventDefault(); }); el.addEventListener("touchcancel", () => clearTimeout(timer));
    };
    menus(roll, e => e.target === cv && find(e) ? noteMenu(e) : lineMenu(e)); heads.forEach((x, i) => menus(x.h, e => headMenu(e, x, i)));
    root.addEventListener("pointerdown", e => { if (!menu.hidden && !menu.contains(e.target)) shut(); }, true);
    menu.addEventListener("click", () => setTimeout(shut)); menu.addEventListener("focusout", e => { if (!menu.hidden && !menu.contains(e.relatedTarget)) closing = setTimeout(shut, 150); });
    menu.addEventListener("keydown", e => { const all = [...menu.children], i = all.indexOf(document.activeElement), d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (d) { e.preventDefault(); all[(i + d + all.length) % all.length].focus(); } else if (e.key === "Escape") { shut(); roll.focus({ preventScroll: true }); } });
    root.addEventListener("click", e => { const b = e.target.closest("[data-a]"); if (b && does[b.dataset.a]) does[b.dataset.a](b); });
    // 단축키: [누르는 키들, 하는 일, 동작, Shift를 가리는가, 보이는 이름]. 처리와 안내가 이 표 하나를 쓴다
    const pickAll = () => { const on = ids().map(i => conf.tracks[i]); D.notes.forEach((n, i) => (!on.length || on.includes(n.t)) && picked.add(i)); tell(); };
    const SHORTS = [[[" "], "재생 · 멈춤", does.play, 0, "Space"], [["c"], "구간 반복", does.loop, 0, "C"], [["a"], "원본 · 악기 바꿔 듣기", () => hear(!raw), 0, "A"],
      [["Home"], "처음으로", () => seek(0), 0, "Home"], [["ArrowLeft"], "2초 되감기", () => seek(au.currentTime - 2), 0, "←"], [["ArrowRight"], "2초 건너뛰기", () => seek(au.currentTime + 2), 0, "→"],
      [["+", "="], "확대", does.in, 0, "+"], [["-"], "축소", does.out, 0, "−"], [["Ctrl+a"], "음표 모두 고르기", pickAll, 0, "Ctrl+A"], [["Escape"], "고르기 풀기", does.clear, 0, "Esc"],
      [["ArrowUp"], "고른 음 반음 위로", () => picked.size && does.up(), 0, "↑"], [["ArrowDown"], "고른 음 반음 아래로", () => picked.size && does.down(), 0, "↓"], [["Delete"], "고른 음 지우기", () => picked.size && does.erase(), 0, "Delete"],
      [["Ctrl+z"], "되돌리기", does.undo, 1, "Ctrl+Z"], [["Ctrl+y", "Ctrl+Shift+z"], "다시 하기", does.redo, 0, "Ctrl+Y"]];
    roll.addEventListener("keydown", e => {
      const cmd = e.ctrlKey || e.metaKey, k = e.key.length === 1 ? e.key.toLowerCase() : e.key, name = cmd ? "Ctrl+" + (e.shiftKey ? "Shift+" : "") + k : e.altKey ? "" : k;
      const s = SHORTS.find(s => s[0].includes(name) || cmd && s[0].includes("Ctrl+" + k) && !s[3]);
      if (s) { e.preventDefault(); s[2](); }
    });
    const HANDS = [["누르기", "음표 고르기, 빈 곳은 그 자리로 이동"], ["길게 누르기", "메뉴 열기: 트랙 이름, 음표, 화음, 마디 줄"], ["두 손가락", "벌리면 확대, 오므리면 축소"], ["고른 음 끌기", "옮기기. 오른쪽 끝을 끌면 길이"],
      ["마디 줄 끌기", "재생 위치 옮기기. 반복 중에는 구간 고르기"], ["끌어서 고르기", "켜고 끌면 네모 안의 음표 모두 고르기"]];
    if (finger) { const b = $('[data-a="keys"]'); b.textContent = "?"; b.title = "손동작 보기"; b.setAttribute("aria-label", "손동작"); }
    $(".tt-shorts").innerHTML = (finger ? "<b>손동작</b><dl class='tt-hands'>" + HANDS.map(h => `<div><dt>${h[0]}</dt><dd>${h[1]}</dd></div>`).join("") + "</dl>" : "") + "<div class='tt-kb'><b>단축키</b><small>악보를 한 번 누른 뒤에 쓸 수 있어요.</small><dl>" + SHORTS.map(s => `<div><dt>${s[4]}</dt><dd>${s[1]}</dd></div>`).join("") + "</dl></div>";
    // 마우스는 그냥 끌면, 손가락은 '끌어서 고르기'를 켜고 끌면 네모 안의 음표가 모두 골라진다. 그냥 누르면 음표 하나 또는 재생 위치
    let down = null, dragged = false, grab = null, pressed = false;  // grab: 끌고 있는 음 {n, l, edge, x, y, dx, dy}
    const spot = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left + roll.scrollLeft, e.clientY - r.top]; };
    cv.addEventListener("pointerdown", e => {
      dragged = false; down = null;
      const q = e.isPrimary && e.button === 0 && onRide(e);
      if (q) { if (q.i >= 0) { curve = q; try { cv.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ } } return; }
      const s = e.isPrimary && e.button === 0 && !adding && !boxing && onVel(e);
      if (s) { force = { ...s, v: s.n.v, y: spot(e)[1] }; try { cv.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ } return; }
      const h = e.isPrimary && e.button === 0 && !adding && !boxing && find(e);
      // 마우스는 음을 바로 끌고, 손가락은 먼저 고른 음만 끈다(화면 넘기기와 섞이지 않게)
      if (h && (e.pointerType === "mouse" || picked.has(h.n.id))) {
        const p = spot(e), b = noteBox(h.l, h.n, 0);
        grab = { ...h, edge: !h.l.drum && p[0] > b[0] + b[2] - Math.min(8, b[2] / 3), x: p[0], y: p[1], dx: 0, dy: 0, touch: e.pointerType !== "mouse" };
        try { cv.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ }
        return;
      }
      if (e.isPrimary && e.button === 0 && (boxing || e.pointerType === "mouse")) { down = spot(e); try { cv.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ } }
    });
    cv.addEventListener("pointermove", e => {
      if (curve) {
        const p = spot(e); if (!dragged && Math.hypot(p[0] - curve.x, p[1] - curve.y) < 4) return;
        dragged = true; const lo = curve.i ? curve.pts[curve.i - 1][0] + 0.01 : 0, hi = curve.i + 1 < curve.pts.length ? curve.pts[curve.i + 1][0] - 0.01 : D.seconds;
        curve.pts[curve.i] = [Math.min(Math.max(p[0] / px, lo), hi), rideV(curve.l, riding, p[1])]; $(".tt-ride").textContent = `${fine(curve.pts[curve.i][0])} · ${curve.pts[curve.i][1]}${riding === "gain" ? "dB" : ""}`; draw(); return;
      }
      if (force) {
        const p = spot(e); if (!dragged && Math.abs(p[1] - force.y) < 3) return;
        if (!dragged) { dragged = true; if (!picked.has(force.n.id)) { picked.clear(); picked.add(force.n.id); } }
        force.v = Math.min(Math.max((force.l.y + force.l.h + VEL - 4 - p[1]) / (VEL - 14), LOUD[0]), LOUD[1]);
        $(".tt-picked").textContent = `세기 ${Math.round(force.v * 127)}`; $(".tt-pick").hidden = false; draw(); return;
      }
      if (grab) {
        const p = spot(e);
        if (!dragged && Math.hypot(p[0] - grab.x, p[1] - grab.y) < 5) return;
        if (!dragged) { dragged = true; if (!picked.has(grab.n.id)) { picked.clear(); picked.add(grab.n.id); } }
        const u = (grab.l.h - 22) / (grab.l.hi - grab.l.lo + 1);
        grab.dx = (p[0] - grab.x) / px; grab.dy = grab.edge || grab.l.drum ? 0 : Math.round((grab.y - p[1]) / u);
        $(".tt-picked").textContent = grab.edge ? `길이 ${grab.dx >= 0 ? "+" : ""}${grab.dx.toFixed(2)}초` : `${called(grab.l.t, grab.l.drum ? grab.n.p : Math.min(Math.max(grab.n.p + grab.dy, 0), 127))} · ${grab.dx >= 0 ? "+" : ""}${grab.dx.toFixed(2)}초`;
        $(".tt-pick").hidden = false; draw(); return;
      }
      if (!down) { if (e.pointerType === "mouse") { const h = !adding && find(e), b = h && noteBox(h.l, h.n, 0); cv.style.cursor = !h ? !adding && !boxing && onVel(e) ? "ns-resize" : "" : spot(e)[0] > b[0] + b[2] - Math.min(8, b[2] / 3) ? "ew-resize" : "grab"; } return; }
      const p = spot(e);
      if (!dragged && Math.hypot(p[0] - down[0], p[1] - down[1]) < 6) return;
      dragged = true; rect = [Math.min(down[0], p[0]), Math.min(down[1], p[1]), Math.max(down[0], p[0]), Math.max(down[1], p[1])]; draw();
    });
    const drop = ok => {
      if (ok && rect) lanes.forEach(l => l.ns.forEach(n => { const [x, ny, w, h] = noteBox(l, n, 0); if (x < rect[2] && x + w > rect[0] && ny < rect[3] && ny + h > rect[1]) picked.add(n.id); }));
      const had = rect; down = rect = null; if (had) tell();
    };
    const put = (ok, e) => {
      const q = grab; grab = null;
      if (!dragged) { if (ok && q.touch) { hit(e); dragged = true; } return; }
      const how = q.edge ? { longer: q.dx } : { later: Math.abs(q.dx) * px < 3 ? 0 : q.dx, up: q.dy };
      if (ok && (how.longer || how.later || how.up)) edit(how); 
      tell();
    };
    const strike = ok => {  // 세기 막대를 놓았다. 누르기만 했으면 그 음을 고른다
      const q = force; force = null;
      if (!dragged) { if (ok) { if (picked.has(q.n.id)) picked.delete(q.n.id); else { picked.add(q.n.id); sound(q.n.id); } tell(); dragged = true; } return; }
      if (ok && Math.abs(q.v - q.n.v) > 0.004) edit({ louder: 20 * Math.log10(q.v / q.n.v) });
      tell();
    };
    const settle = ok => { const q = curve; curve = null; if (ok && dragged) putRide(q.l, q.pts); draw(); };
    cv.addEventListener("pointerup", e => force ? strike(true) : curve ? settle(true) : grab ? put(true, e) : drop(true)); cv.addEventListener("pointercancel", e => force ? strike(false) : curve ? settle(false) : grab ? put(false, e) : drop(false));
    // 고른 음 위에서 시작한 손가락은 화면을 넘기지 않는다
    cv.addEventListener("touchstart", e => { const t = e.touches[0]; if (e.touches.length === 1 && ((onRide(t) || {}).i >= 0 || !boxing && !adding && onVel(t))) return e.preventDefault(); if (e.touches.length === 1 && !boxing && !adding) { const h = find(t); if (h && picked.has(h.n.id)) e.preventDefault(); } }, { passive: false });
    // 재생 바나 위쪽 마디 줄을 끌면 재생 위치가 따라온다. 끌지 않고 누르기만 하면 그 자리를 누른 것과 같다
    [$(".tt-ruler"), $(".tt-line")].forEach(b => {
      let from = null, moved = false, side = 0;
      const when = e => Math.min(Math.max((e.clientX - roll.getBoundingClientRect().left + roll.scrollLeft) / px, 0), D.seconds);
      const spanning = () => loop.on && b.classList.contains("tt-ruler");  // 반복 중에는 마디 줄을 끌어 구간을 고른다
      const place = e => { if (spanning()) { sel[1] = when(e); draw(); return; } scrub = when(e); draw(); now(); };
      const slide = e => {  // 화면 끝에 대고 있으면 그쪽으로 넘긴다
        clearInterval(side); const r = roll.getBoundingClientRect(), d = e.clientX > r.right - 28 ? 1 : e.clientX < r.left + 28 ? -1 : 0;
        if (d) side = setInterval(() => { if ((scrub === null && !sel) || !root.isConnected) return clearInterval(side); roll.scrollLeft += d * 10; place(e); }, 30);
      };
      b.addEventListener("pointerdown", e => {
        if (!e.isPrimary || e.button) return;
        e.stopPropagation(); from = e.clientX; moved = false; try { b.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ }
      });
      b.addEventListener("pointermove", e => {
        if (pressed || from === null || (!moved && Math.abs(e.clientX - from) < 4)) return;
        if (!moved && spanning()) sel = [when({ clientX: from }), 0];
        moved = true; place(e); slide(e);
      });
      const end = ok => e => {
        if (from === null) return;
        clearInterval(side); from = null; const t = scrub, q = sel; scrub = sel = null;
        if (pressed) return draw();
        if (!moved) { if (ok) hit(e); return; }
        if (q) return ok ? pickSpan(...q) : draw();
        if (ok && t !== null) seek(t); else { draw(); now(); }
        keep();
      };
      b.addEventListener("pointerup", end(true)); b.addEventListener("pointercancel", end(false));
    });
    cv.addEventListener("click", e => { if (dragged) { dragged = false; return; } hit(e); });
    function find(e) {
      const [x, cy] = spot(e), l = lanes.find(l => cy >= l.y && cy < l.y + l.h), pad = matchMedia("(pointer: coarse)").matches ? 9 : 3;
      let best = null, far = 1e9;
      if (l) l.ns.forEach(n => {
        const [nx, ny, nw, nh] = noteBox(l, n, 0), dx = Math.max(nx - x, 0, x - nx - nw), dy = Math.max(ny - cy, 0, cy - ny - nh);
        if (dx <= pad && dy <= pad && dx + dy < far) { far = dx + dy; best = n; }
      });
      return best ? { n: best, l } : null;
    }
    // 세기 막대의 머리 가까이를 눌렀나. 겹친 막대에서는 고른 음이 먼저다
    function onVel(e) {
      const [x, cy] = spot(e), l = lanes.find(l => l.vel && cy >= l.y + l.h && cy < l.y + l.h + l.vel), pad = matchMedia("(pointer: coarse)").matches ? 16 : 6;
      let best = null, far = 1e9;
      if (l) l.ns.forEach(n => { const d = Math.hypot(n.s * px + 1 - x, velY(l, n.v) - cy) - (picked.has(n.id) ? 2 : 0); if (d <= pad && d < far) { far = d; best = n; } });
      return best ? { l, n: best } : null;
    }
    function hit(e) {
      const [x, cy] = spot(e), q = onRide(e);
      if (q) { if (q.i >= 0) q.pts.splice(q.i, 1); else q.pts.push([x / px, rideV(q.l, riding, cy)]); return putRide(q.l, q.pts.sort((a, b) => a[0] - b[0])); }
      if (adding) {
        const l = lanes.find(l => cy >= l.y && cy < l.y + l.h);
        if (!l || !l.ns.length && !l.made) { $(".tt-hint").textContent = "음표가 있는 트랙이나 새 악기 트랙에만 넣을 수 있어요."; return; }
        const u = (l.h - 22) / (l.hi - l.lo + 1), p = Math.min(Math.max(Math.round(l.hi - (cy - l.y - 18) / u + 0.5), l.lo), l.hi), i = D.beats.findIndex(t => t > x / px);
        const part = i > 0 ? (D.beats[i] - D.beats[i - 1]) / 4 : 0, at = part ? D.beats[i - 1] + Math.floor((x / px - D.beats[i - 1]) / part) * part : x / px;
        act("add", l.t, { at: Math.max(at, 0), p, len: part ? part * 2 : 0.4 }); return;
      }
      const got = find(e), best = got && got.n;
      if (best) { if (picked.has(best.id)) picked.delete(best.id); else { picked.add(best.id); sound(best.id); } tell(); }
      else { seek(x / px); if ($(".tt-beats").open && cy >= 13 && cy < HEAD - 4) chordAt(x / px); }
    }
    // 사용자가 직접 넘기면 재생 위치를 따라가지 않는다
    roll.addEventListener("wheel", e => {
      if (e.ctrlKey) { e.preventDefault(); zoom(Math.exp(-e.deltaY / 300), e.clientX - roll.getBoundingClientRect().left); }
      else if (e.deltaX || e.shiftKey) follow = false;
    }, { passive: false });
    roll.addEventListener("pointerdown", e => { if (e.target === roll) follow = false; });  // 가로 스크롤 막대
    let pinch = 0;
    const gap = e => Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
    roll.addEventListener("touchstart", e => { pinch = e.touches.length === 2 ? gap(e) : 0; if (pinch) { down = rect = null; dragged = true; } }, { passive: true });
    roll.addEventListener("touchmove", e => {
      if (e.touches.length !== 2 || !pinch) { if (!boxing) follow = false; return; }
      e.preventDefault();
      const d = gap(e), mid = (e.touches[0].clientX + e.touches[1].clientX) / 2 - roll.getBoundingClientRect().left;
      if (d > 0) { zoom(d / pinch, mid); pinch = d; }
    }, { passive: false });
    roll.addEventListener("scroll", () => requestAnimationFrame(draw));
    const eye = new ResizeObserver(() => root.isConnected ? size() : eye.disconnect()); eye.observe(roll);
    const old = window.ttView;  // 음표를 옮겨 다시 그려도 보던 자리를 지킨다
    if (old && old.dir === conf.dir) { px = old.px; easy = old.easy; }
    $('[data-a="easy"]').textContent = easy ? "화음: 기본" : "화음: 자세히";
    el.src = conf.mix;
    if (old && old.dir === conf.dir && old.loop) { Object.assign(loop, old.loop, { at: old.t }); $('[data-a="loop"]').setAttribute("aria-pressed", loop.on); }
    if (old && old.dir === conf.dir) { $(".tt-parts").open = !!old.opened; $(".tt-sheet").open = !!old.sheet; $(".tt-beats").open = !!old.beating; $(".tt-fx").open = !!old.shaping; riding = old.riding || null; raw = !!old.raw; showFx(ids()); $("[data-where]").value = old.some || "all"; }
    unfold(); size(); range(); showChord(); refresh();
    if (old && old.dir === conf.dir) {
      roll.scrollLeft = old.x; au.currentTime = old.t;
      if (old.picked && old.from !== conf.rev) { old.picked.forEach(i => D.notes[i] && picked.add(i)); if (old.play) { if (mixing) hold = true; else go(); } else if (picked.size) sound([...picked].pop()); }
    }
    root.addEventListener("pointerup", () => setTimeout(keep)); roll.addEventListener("scroll", keep);
    function keep() { const o = window.ttView, go = o && o.from === conf.rev ? { picked: o.picked, from: o.from, play: o.play, fresh: o.fresh } : {}; if (root.isConnected) window.ttView = { ...go, dir: conf.dir, px, easy, x: roll.scrollLeft, t: au.currentTime, chosen: [...chosen], adding, held, opened: $(".tt-parts").open, sheet: $(".tt-sheet").open, beating: $(".tt-beats").open, shaping: $(".tt-fx").open, slot, riding, raw, some: $("[data-where]").value, loop: { on: loop.on, s: loop.s, e: loop.e } }; }
    now(); tell();
    if (adding) { adding = false; does.add($('[data-a="add"]')); }
  }
  const scan = () => document.querySelectorAll(".tt-score[data-conf]:not([data-on])").forEach(r => { r.dataset.on = 1; start(r); });
  new MutationObserver(scan).observe(document.documentElement, { childList: true, subtree: true });
  scan();
})();
