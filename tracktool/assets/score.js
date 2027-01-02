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

  // 단추 그림(24x24, 선). 모두 새로 그린 것이다
  const ICONS = { play: '<path d="M8 5.5v13l10.5-6.5z" fill="currentColor"/>', pause: '<path d="M8 6v12M16 6v12" stroke-width="3.4"/>', stop: '<rect x="6.5" y="6.5" width="11" height="11" rx="1" fill="currentColor"/>', loop: '<path d="M7 7h9a4 4 0 0 1 4 4v1M17 17H8a4 4 0 0 1-4-4v-1M9.5 4 6.5 7l3 3M14.5 14l3 3-3 3"/>',
    back: '<path d="M14.5 5.5 8 12l6.5 6.5"/>', menu: '<path d="M4 7h16M4 12h16M4 17h16"/>', info: '<path d="M6 4v9M6 17v3M12 4v3M12 11v9M18 4v11M18 19v1M3.5 15h5M9.5 9h5M15.5 17h5"/>', undo: '<path d="M8 5 4 9l4 4M4 9h10a5.5 5.5 0 0 1 0 11H9"/>', redo: '<path d="m16 5 4 4-4 4M20 9H10a5.5 5.5 0 0 0 0 11h5"/>',
    minus: '<path d="M6 12h12"/>', plus: '<path d="M6 12h12M12 6v12"/>', wide: '<path d="M4 6v12M20 6v12M7 12h10M9.5 9.5 7 12l2.5 2.5M14.5 9.5 17 12l-2.5 2.5"/>', cut: '<path d="M4 6h5v12H4M20 6h-5v12h5M12 3v18" stroke-dasharray="none"/>', beat: '<path d="M8.500 4h7L19 20H5zM12 15l5-9M7 15h10"/>',
    work: '<rect x="4" y="5" width="16" height="14" rx="1.5"/><path d="M14 5v14M16.5 9h1M16.5 12h1"/>', chat: '<path d="M4 5.5h16v10.5h-9L7 19.5V16H4z"/>', help: '<path d="M9 9a3 3 0 1 1 4.5 2.6c-1 .6-1.5 1.2-1.5 2.4M12 17.5v.5"/><circle cx="12" cy="12" r="9"/>', up: '<path d="m6 14 6-6 6 6"/>', down: '<path d="m6 10 6 6 6-6"/>', box: '<rect x="4.5" y="5.5" width="15" height="13" stroke-dasharray="3 2.5"/>',
    pen: '<path d="m5 19 1-4L16 5l3 3L9 18z"/>', shut: '<path d="m7 7 10 10M17 7 7 17"/>', tracks: '<path d="M4 6h10M4 12h16M4 18h7" stroke-width="3.2"/>', notes: '<path d="M4 17h5M8 12h6M13 7h7" stroke-width="3.2"/>' };
  const icon = k => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[k]}</svg>`;
  // 기기별 배치: pc 마우스와 넓은 화면 / pad 아이패드 가로 / tall 폴드 펼침·아이패드 세로·좁은 창 / slim 폴드 접힘·폰
  const flat = () => matchMedia("(pointer: coarse)").matches && innerHeight < 600 && innerWidth > innerHeight;  // 옆으로 눕힌 폰·접은 폴드: 탭을 왼쪽 세로 줄로
  const fitOf = () => { const w = innerWidth, touch = matchMedia("(pointer: coarse)").matches; return w < 700 || flat() ? "slim" : w >= 1000 && w > innerHeight ? touch ? "pad" : "pc" : w >= 1100 && !touch ? "pc" : "tall"; };
  const remember = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (_) { /* 저장을 막은 브라우저 */ } return null; };

  // Gradio는 새 내용을 그릴 때 바깥 상자(host)를 다시 쓴다. 상자에 동작을 걸면 다시 그릴 때마다 쌓이므로 안에 새 칸을 만들어 쓴다
  async function start(host) {
    const conf = JSON.parse(host.dataset.conf), voices = Object.fromEntries(Object.entries(conf.voices).filter(([t]) => conf.tracks.includes(t)));  // 악기로 연주하는 트랙 {트랙: 악기}
    const root = document.createElement("div");
    root.className = "tt-score tt-daw"; root.dataset.fit = fitOf(); host.replaceChildren(root);
    root.textContent = "노트를 불러오는 중…";
    let D;
    try { D = await (await fetch(conf.data)).json(); } catch (e) { root.textContent = "노트를 불러오지 못했어요. 새로고침해 주세요."; root.classList.remove("tt-daw"); studio(); return; }
    if (!root.isConnected) return;  // 받는 사이에 또 새로 그렸다
    // 메뉴 막대 / 조작 막대 / 왼쪽 트랙 설정 · 가운데 트랙과 아래 편집 칸 · 오른쪽 옆 칸 / 좁은 화면의 아래 탭. 배치는 studio.css
    root.innerHTML = window.ttFrame;  // assets/studio_frame.html
    root.querySelectorAll("i[data-i]").forEach(x => { x.innerHTML = icon(x.dataset.i); x.setAttribute("aria-hidden", "true"); });
    const finger = matchMedia("(pointer: coarse)").matches, M = D.meter || 4;  // 한 마디의 박 수
    let heard = new Set(conf.tracks);
    const $ = s => root.querySelector(s), roll = $(".tt-roll"), cv = $(".tt-roll canvas"), g0 = cv.getContext("2d"), el = $("audio");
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
      return { t, ns: drum ? ns.filter(n => n.p >= lo && n.p <= hi) : ns, drum, made, kit, may: may.filter(n => n.p >= lo && n.p <= hi), lo, hi, h: 84, c: conf.colors[t] || COLORS[i % COLORS.length], label: conf.labels[t] || t };
    });
    // 트랙 줄의 y는 마디 줄 아래부터, 아래 편집 칸의 줄 e는 ED부터 센다. 그래서 누른 자리 하나로 어느 칸의 어느 줄인지 안다
    const ED = 1e5, $$ = q => root.querySelectorAll(q), press = (a, v) => $$(`[data-a="${a}"]`).forEach(b => b.setAttribute("aria-pressed", v));
    const roll2 = $(".tt-edroll"), cv2 = roll2.querySelector("canvas"), g2 = cv2.getContext("2d"), keysCv = $(".tt-keys");
    let H = HEAD, e1 = null;  // e1: 편집 칸에 편 트랙(트랙 줄과 같은 음표를 쓰고 자리와 높이만 다르다)
    const stack = () => { H = HEAD; lanes.forEach(l => { l.y = H; H += l.h; }); }, rows = () => e1 ? [...lanes, e1] : lanes;
    const shown = () => root.getClientRects().length > 0;  // 화면에 고정된 칸은 offsetParent가 없다
    stack();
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
    const size = () => {
      if (!$(".tt-space")) return;  // 새 노트로 바뀌어 지워진 화면
      const r = window.devicePixelRatio || 1, wide = Math.max(D.seconds * px, roll.clientWidth) + "px";
      const fit = (c, box, q) => { const w = box.clientWidth, h = box.clientHeight; if (c.width !== Math.round(w * r) || c.height !== Math.round(h * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); } c.style.width = w + "px"; c.style.height = h + "px"; q.setTransform(r, 0, 0, r, 0, 0); };
      fit(cv, roll, g); fit(cv2, roll2, g2);
      Object.assign($(".tt-space").style, { width: wide, height: H + 40 + "px" }); $(".tt-ruler").style.width = wide;
      if (e1) spread();
      Object.assign($(".tt-edspace").style, { width: wide, height: (e1 ? e1.h + e1.vel : 0) + "px" });
      draw();
    };
    const noteBox = (l, n, x0) => {
      const u = (l.h - 22) / (l.hi - l.lo + 1);
      return [n.s * px - x0, l.y + 18 + (l.hi - n.p) * u, Math.max((n.e - n.s) * px - 1, 3), Math.max(u - 0.5, 3)];
    };
    let g = g0;
    function draw() {
      const w = roll.clientWidth, h = roll.clientHeight, x0 = roll.scrollLeft, a = x0 / px, b = (x0 + w) / px, sy = roll.scrollTop;
      if (!w || !h) return;
      g = g0; g.fillStyle = "#1d1e21"; g.fillRect(0, 0, w, h);
      // 트랙 영역: 마디 줄 아래를 위아래로 넘긴다
      const top = (H0, draws) => { g.save(); g.beginPath(); g.rect(0, H0, w, h - H0); g.clip(); draws(); g.restore(); };
      const grid = (y, tall) => D.beats.forEach((t, i) => {
        if (t < a || t > b) return;
        const k = ((i - D.bar) % M + M) % M === 0; if (!k && px < 24) return;
        g.fillStyle = k ? "#3d3f45" : "#292b2f"; g.fillRect(Math.round(t * px - x0), y, 1, tall);
      });
      top(HEAD, () => { grid(HEAD, h); g.translate(0, -sy); lanes.forEach(l => { if (l.y + l.h > sy + HEAD - 20 && l.y < sy + h) region(l, w, x0, a, b); }); over(w, x0, Math.max(H, sy + h)); });
      ruler(w, x0, a, b);
      playhead(w, x0, h, true);
      if (!e1 || !roll2.clientWidth) return;
      // 아래 편집 칸: 시간 자리는 위와 같다
      const h2 = roll2.clientHeight, s2 = roll2.scrollTop, vel = e1.vel; g = g2; g.fillStyle = "#232529"; g.fillRect(0, 0, w, h2);
      g.save(); g.beginPath(); g.rect(0, 0, w, h2 - vel); g.clip(); g.translate(0, -ED - s2); lane(e1, w, x0, a, b, () => grid(ED + s2, h2)); over(w, x0, ED + e1.h, ED); g.restore();
      if (vel) { g.save(); g.translate(0, h2 - vel - ED - e1.h); force1(e1, w, x0, a, b); g.restore(); }
      playhead(w, x0, h2); keyboard(s2, h2);
    }
    const round = (x, y, w, h, r) => { g.beginPath(); if (g.roundRect) g.roundRect(x, y, w, h, r); else g.rect(x, y, w, h); };
    // 트랙 줄: 곡 길이만 한 구간 하나. 위에 이름 띠, 안에 파형과 음표
    function region(l, w, x0, a, b) {
      const dim = heard.has(l.t) ? 1 : 0.35, x = Math.max(-x0, -8), r = Math.min(D.seconds * px - x0, w + 8), y = l.y + 2, t = l.h - 4;
      g.fillStyle = chosen.has(l.t) ? "#ffffff0d" : "#00000022"; g.fillRect(0, l.y, w, l.h); g.fillStyle = "#101113"; g.fillRect(0, l.y + l.h - 1, w, 1);
      if (r <= x) return;
      g.save(); round(x, y, r - x, t, 5); g.clip(); g.globalAlpha = 0.26 * dim; g.fillStyle = l.c; g.fillRect(x, y, r - x, t); g.globalAlpha = (chosen.has(l.t) ? 1 : 0.6) * dim; g.fillRect(x, y, r - x, 14);
      g.globalAlpha = dim < 1 ? .8 : 1; g.fillStyle = dim < 1 ? "#d5d8de" : "#0b0c0e"; g.font = "600 10px sans-serif"; g.fillText(l.label, Math.max(x, 0) + 7, y + 11); g.restore(); g.globalAlpha = 1;
      lane(l, w, x0, a, b);
      if (chosen.has(l.t)) { g.strokeStyle = "#ffffffcc"; g.lineWidth = 1; round(x + .5, y + .5, r - x - 1, t - 1, 5); g.stroke(); }
    }
    function lane(l, w, x0, a, b, under) {
        const dim = heard.has(l.t) ? 1 : 0.35, open = l === e1;  // 지금 안 들리는 트랙은 흐리게
        const pk = D.peaks[l.t] || [0], step = D.seconds / pk.length, m = l.y + 9 + l.h / 2;
        g.fillStyle = l.c; g.globalAlpha = (open ? 0.08 : l.ns.length ? 0.18 : 0.6) * dim;
        for (let i = Math.max(Math.floor(a / step), 0); i < pk.length && i * step < b; i++) {
          const v = pk[i] / 100 * (l.h - 22); g.fillRect(i * step * px - x0, m - v / 2, Math.max(step * px - 0.5, 1), Math.max(v, 0.5));
        }
        if (open) {  // 편집 칸: 검은건반 자리를 어둡게, 도(C)마다 줄
          const u = (l.h - 22) / (l.hi - l.lo + 1);
          for (let p = l.lo; p <= l.hi; p++) {
            const ny = l.y + 18 + (l.hi - p) * u; g.globalAlpha = 1;
            if (l.drum || l.kit ? p % 2 : [1, 3, 6, 8, 10].includes(p % 12)) { g.fillStyle = "#00000040"; g.fillRect(0, ny, w, u); }
            if (p % 12 === 0 && !l.drum && !l.kit) { g.fillStyle = "#4b4e55"; g.fillRect(0, Math.round(ny + u) - 1, w, 1); }
          }
          under();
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
        ["gain", "pan"].forEach(kind => {
          const mine = curve && curve.l.t === l.t && kind === riding, pts = mine ? curve.pts : (auto[l.t] || {})[kind], hot = riding === kind && chosen.has(l.t);
          if (hot) { g.fillStyle = "#ffffff40"; g.fillRect(0, rideY(l, kind, 0), w, 1); }
          if (!pts || !pts.length) return;
          g.globalAlpha = hot ? 1 : 0.5; g.strokeStyle = kind === "gain" ? "#fde047" : "#67e8f9"; g.lineWidth = hot ? 2 : 1; g.beginPath(); g.moveTo(0, rideY(l, kind, pts[0][1]));
          pts.forEach(([t, v]) => g.lineTo(t * px - x0, rideY(l, kind, v))); g.lineTo(w, rideY(l, kind, pts[pts.length - 1][1])); g.stroke();
          if (hot) pts.forEach(([t, v]) => { g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(t * px - x0, rideY(l, kind, v), 5, 0, 7); g.fill(); });
          g.globalAlpha = 1;
        });
    }
    // 세기 막대 줄: 편집 칸 맨 아래에 늘 보인다
    function force1(l, w, x0, a, b) {
          const y0 = l.y + l.h; g.fillStyle = "#1a1b1e"; g.fillRect(0, y0, w, l.vel); g.fillStyle = "#3d3f45"; g.fillRect(0, y0, w, 1); g.fillRect(0, velY(l, 0.5), w, 1);
          [false, true].forEach(on => l.ns.forEach(n => {  // 고른 음을 나중에 그려 맨 위에 둔다
            if (n.s < a - 1 || n.s > b + 1 || picked.has(n.id) !== on) return;
            const v = force && on ? loud(n, force.v / force.n.v) : n.v, x = n.s * px - x0, y = velY(l, v);
            g.fillStyle = on ? "#ffffff" : l.c; g.fillRect(x, y, 2, y0 + VEL - 4 - y); g.beginPath(); g.arc(x + 1, y, 4, 0, 7); g.fill();
          }));
    }
    // 줄 위에 덮는 것: 내보내지 않는 구간, 예시, 끌어서 고르는 네모, 반복 구간, 표시
    function over(w, x0, end, y = 0) {
      const a = x0 / px, b = (x0 + w) / px, tall = end - y, num = s => parseFloat((document.querySelector(s + " input") || {}).value) || 0, s0 = num("#tt-start"), e0 = num("#tt-end");
      g.fillStyle = "#000000a0";
      if (s0 > a) g.fillRect(0, y, s0 * px - x0, tall);
      if (e0 > 0 && e0 < b) g.fillRect(Math.max(e0 * px - x0, 0), y, w, tall);
      [["want", "#22c55e55"], ["other", "#ef444455"]].forEach(([k, c]) => { g.fillStyle = c; spans(k).forEach(([s, e]) => g.fillRect(s * px - x0, y, (e - s) * px, tall)); });
      if (exFrom !== null) { g.fillStyle = "#22c55e"; g.fillRect(exFrom * px - x0, y, 2, tall); }
      const band = cycled(); if (band) { const p = band[0] * px - x0, q = (band[1] - band[0]) * px; g.fillStyle = "#facc1512"; g.fillRect(p, y, q, tall); g.fillStyle = "#facc1588"; g.fillRect(p, y, 1, tall); g.fillRect(p + q - 1, y, 1, tall); }
      g.fillStyle = "#c084fc"; (D.marks || []).forEach(m => { if (m.s <= b && m.s >= a) g.fillRect(m.s * px - x0, y, 1, tall); });
      if (rect) { g.fillStyle = "#ffffff22"; g.strokeStyle = "#ffffff"; g.lineWidth = 1; const q = [rect[0] - x0, rect[1], rect[2] - rect[0], rect[3] - rect[1]]; g.fillRect(...q); g.strokeRect(...q); }
    }
    const cycled = () => sel ? [Math.min(...sel), Math.max(...sel)] : loop.on ? [loop.s, loop.e] : null;
    // 마디 줄: 위는 마디 번호와 반복 띠·표시, 아래는 화음
    function ruler(w, x0, a, b) {
      g.fillStyle = "#2a2c30"; g.fillRect(0, 0, w, HEAD); g.fillStyle = "#101113"; g.fillRect(0, HEAD - 1, w, 1);
      const band = cycled(); if (band) { g.fillStyle = "#e3b341"; round(band[0] * px - x0, 1, Math.max((band[1] - band[0]) * px, 2), 13, 3); g.fill(); }
      const bars = D.beats.filter((_, i) => ((i - D.bar) % M + M) % M === 0), gap = bars.length > 1 ? (bars[bars.length - 1] - bars[0]) / (bars.length - 1) * px : 99, every = [1, 2, 4, 8, 16, 32].find(k => gap * k >= 30) || 64;
      D.beats.forEach((t, i) => {
        if (t < a - 1 || t > b + 1 || ((i - D.bar) % M + M) % M) return;
        const x = t * px - x0, n = Math.floor((i - D.bar) / M) + 1, on = band && t >= band[0] - .01 && t < band[1];
        if ((n - 1) % every) return;
        g.fillStyle = on ? "#3a2c05" : "#8b8e96"; g.fillRect(Math.round(x), 2, 1, 12); g.fillStyle = on ? "#1f1703" : "#c9ccd3"; g.font = "10px sans-serif"; g.fillText(n, x + 4, 11);
      });
      (easy ? D.easy : D.chords).forEach(c => {
        if (c.e < a || c.s > b) return;
        const x = c.s * px - x0, cw = (c.e - c.s) * px - 2, hot = chord && Math.abs(c.s - chord.s) < 0.01;
        g.fillStyle = hot ? "#f97316" : "#3b4150"; round(x, 17, cw, 24, 3); g.fill();
        g.fillStyle = hot ? "#111317" : "#e6ebf5"; g.font = "600 13px sans-serif";
        g.save(); g.beginPath(); g.rect(x, 17, cw, 24); g.clip(); g.fillText(c.n, Math.max(x, 0) + 6, 34); g.restore();
      });
      (D.marks || []).forEach(m => {
        if (m.s > b || m.s < a - 200 / px) return;
        const x = m.s * px - x0; g.font = "bold 10px sans-serif"; const mw = g.measureText(m.n).width + 10;
        g.fillStyle = "#c084fc"; round(x, 1, mw, 13, 3); g.fill(); g.fillStyle = "#1e1b2e"; g.fillText(m.n, x + 5, 11);
      });
    }
    function playhead(w, x0, h, grip) {
      const x = Math.round(at0() * px - x0); g.fillStyle = "#f4f5f7"; g.fillRect(x, 0, scrub === null ? 1 : 2, h);
      if (!grip) return;
      g.beginPath(); g.moveTo(x - 7, 1); g.lineTo(x + 8, 1); g.lineTo(x + .5, 12); g.fill();  // 잡는 곳
      $(".tt-line").style.left = at0() * px - 11 + "px";
    }
    // 편집 칸 왼쪽의 건반(드럼은 타격 이름). 누르면 그 높이를 들려준다
    function keyboard(sy, h) {
      const w = keysCv.parentElement ? keysCv.clientWidth : 0, r = window.devicePixelRatio || 1; if (!w) return;
      if (keysCv.width !== Math.round(w * r) || keysCv.height !== Math.round(h * r)) { keysCv.width = Math.round(w * r); keysCv.height = Math.round(h * r); }
      const q = keysCv.getContext("2d"), u = (e1.h - 22) / (e1.hi - e1.lo + 1), named = e1.drum ? HITS : e1.kit ? KIT : null, k0 = Math.max(w - 54, 0), low = h - e1.vel; q.setTransform(r, 0, 0, r, 0, 0);
      q.fillStyle = "#232529"; q.fillRect(0, 0, w, h); q.save(); q.beginPath(); q.rect(0, 0, w, low); q.clip();
      if (!named) { q.fillStyle = "#e9eaec"; q.fillRect(k0, 0, w - k0, low); }
      for (let p = e1.lo; p <= e1.hi; p++) {
        const y = 18 + (e1.hi - p) * u - sy; if (y > low || y + u < 0) continue;
        if (named) { if (!named[p]) continue; q.fillStyle = p === ringing ? "#f97316" : "#34363b"; q.fillRect(0, y, w, u - 1); q.fillStyle = "#e6e7ea"; q.font = "11px sans-serif"; q.fillText(named[p], 8, y + u / 2 + 4); continue; }
        const black = [1, 3, 6, 8, 10].includes(p % 12);
        if (p === ringing) { q.fillStyle = "#f97316"; q.fillRect(k0, y, w - k0, u); }
        if (black) { q.fillStyle = p === ringing ? "#f97316" : "#26272b"; q.fillRect(k0, y, 32, u); } else if (p % 12 === 0 || p % 12 === 5) { q.fillStyle = "#9a9da5"; q.fillRect(k0, y + u - .5, w - k0, 1); }
        if (p % 12 === 0) { q.fillStyle = "#4b4e55"; q.font = "9px sans-serif"; q.fillText(pitch(p), w - 19, y + u - 2); }
      }
      q.restore();
      if (e1.vel) { q.fillStyle = "#1a1b1e"; q.fillRect(0, low, w, e1.vel); q.fillStyle = "#3d3f45"; q.fillRect(0, low, w, 1); q.fillStyle = "#b9bcc4"; q.font = "11px sans-serif"; q.textAlign = "right"; q.fillText("세기", w - 8, low + e1.vel / 2 + 4); q.textAlign = "left"; }
    }
    let ringing = -1;
    keysCv.addEventListener("pointerdown", e => {
      if (!e1 || !e.isPrimary) return;
      const u = (e1.h - 22) / (e1.hi - e1.lo + 1), p = e1.hi - Math.floor((e.clientY - keysCv.getBoundingClientRect().top + roll2.scrollTop - 18) / u); if (p < e1.lo || p > e1.hi || e1.drum || e1.kit) return;
      hush(); const c = ctx(); c.resume(); const o = c.createOscillator(); o.type = "triangle"; o.frequency.value = 440 * 2 ** ((p - 69) / 12); ring(o, .5, .3); ringing = p; draw(); setTimeout(() => { ringing = -1; draw(); }, 300);
    });
    // 편집 칸에 보일 높이의 범위와 한 칸의 크기. 칸이 남으면 위아래로 음을 더 보인다
    const spread = () => {
      const l = lanes.find(l => l.t === e1.t), room = roll2.clientHeight - e1.vel - 22, named = l.drum || l.kit, u = named || finger ? 18 : 13; if (room <= 0) return;
      let { lo, hi } = l; for (const n = Math.floor(room / u); !named && hi - lo + 1 < n && (lo > 0 || hi < 127);) { if (hi < 127) hi++; if (hi - lo + 1 < n && lo > 0) lo--; }
      Object.assign(e1, { lo, hi, h: 22 + (hi - lo + 1) * (named ? Math.max(u, room / (hi - lo + 1)) : u) });
    };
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
      $(".tt-hint").textContent = ids.length ? (ids.some(i => isHit(D.notes[i]) && D.notes[i].p === 42) ? "하이햇은 겹쳐 울린 다른 소리가 조금 남을 수 있어요." : "") : (conf.ear === "edited" ? "이 노트는 예전 방식으로 찾은 것이에요. 트랙 메뉴의 '노트 새로 찾기'를 누르면 더 정확하게 다시 찾아요(몇 분에서 십여 분). " : "") + (fixed ? `틀린 자리의 음표 ${fixed}개를 제 트랙으로 옮겨 뒀어요(왼쪽 끝 색 = 원래 트랙). ` : "") + (D.notes.length ? "음표를 누르면 고를 수 있어요." : "");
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
    const face = () => { const b = $('[data-a="play"]'), on = !au.paused || hold; if (b.dataset.on === String(on)) return; b.dataset.on = on; b.innerHTML = icon(on ? "pause" : "play"); b.setAttribute("aria-label", on ? "일시정지" : "재생"); };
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
        if (was && au.paused && shown()) go();
        return face();
      }
      const was = !au.paused || hold; mixing = hold = false;
      if (el.getAttribute("src") !== url) { const t = el.currentTime; el.src = url; el.currentTime = t; }
      if (was && au.paused && shown()) go();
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
    const buttons = () => ["undo", "redo"].forEach(a => $$(`[data-a="${a}"]`).forEach(b => { b.disabled = !conf[a]; }));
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
      page = window.ttStaff.mount(box.querySelector("div"), model, { time: () => au.currentTime, seek, height: "100%" });
    };
    
    // 왼쪽 트랙 칸: 이름을 누를 때마다 고르거나 푼다(여러 개 가능). 끄기·이것만 = 듣기
    const before = window.ttView && window.ttView.dir === conf.dir ? window.ttView : {};
    const chosen = new Set(before.fresh && conf.tracks.some(t => !before.fresh.includes(t)) ? conf.tracks.filter(t => !before.fresh.includes(t)) : (before.chosen || []).filter(t => conf.tracks.includes(t)));
    // 노브: 위로 끌면 커지고 아래로 끌면 작아진다. Shift는 잘게, 두 번 누르면 처음 값. 값은 옆에 숨은 막대(input)가 가진다
    const dials = [];
    const dial = (n, zero) => {
      const d = document.createElement("span"), lo = +n.min, hi = +n.max, st = +n.step; d.className = "tt-dial"; d.title = (n.title || n.getAttribute("aria-label") || "") + " — 위아래로 끌기, 두 번 눌러 처음 값"; d.setAttribute("aria-hidden", "true"); n.classList.add("tt-slim"); n.after(d);
      const face = () => { const z = Math.min(Math.max((0 - lo) / (hi - lo), 0), 1), f = (+n.value - lo) / (hi - lo); d.style.setProperty("--a", -135 + 270 * Math.min(z, f) + "deg"); d.style.setProperty("--b", 270 * Math.abs(f - z) + "deg"); d.style.setProperty("--t", -135 + 270 * f + "deg"); };
      const put = v => { const x = +(lo + Math.round((Math.min(Math.max(v, lo), hi) - lo) / st) * st).toFixed(4); if (x !== +n.value) { n.value = x; n.dispatchEvent(new Event("input", { bubbles: true })); } face(); };
      let at = null;
      d.addEventListener("pointerdown", e => { if (e.button) return; e.preventDefault(); e.stopPropagation(); at = [e.clientY, +n.value]; try { d.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ } });
      d.addEventListener("pointermove", e => { if (!at) return; at[1] = Math.min(Math.max(at[1] + (at[0] - e.clientY) / (e.shiftKey ? 1500 : 150) * (hi - lo), lo), hi); at[0] = e.clientY; put(at[1]); });
      ["pointerup", "pointercancel"].forEach(k => d.addEventListener(k, () => { if (at) n.dispatchEvent(new Event("change", { bubbles: true })); at = null; }));
      d.addEventListener("dblclick", e => { e.stopPropagation(); put(zero); n.dispatchEvent(new Event("change", { bubbles: true })); });
      n.addEventListener("input", face); dials.push(face); face();
    };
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
      q.fillStyle = "#17181a"; q.fillRect(0, 0, w, EQ_H); q.font = "10px sans-serif";
      [50, 100, 200, 500, 1000, 2000, 5000, 10000].forEach(v => { q.fillStyle = "#2f3237"; q.fillRect(eqX(v), 0, 1, EQ_H); q.fillStyle = "#9ca3af"; q.fillText(v < 1000 ? v : v / 1000 + "k", eqX(v) + 3, EQ_H - 4); });
      [-12, 0, 12].forEach(d => { q.fillStyle = d ? "#2f3237" : "#565a63"; q.fillRect(0, eqY(d), w, 1); q.fillStyle = "#9ca3af"; q.fillText((d > 0 ? "+" : "") + d, 3, eqY(d) - 3); });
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
      const s = document.createElement("button"); s.onclick = () => { slot = at; showFx(ids()); low === "fx" ? keep() : setLow("fx"); }; $(".tt-slots").append(s);
      const box = document.createElement("div"); box.className = "tt-bar"; const b = document.createElement("b"); b.textContent = name; box.append(b);
      ks.forEach(([k, label, , lo, hi, step, unit]) => {
        const l = document.createElement("label"), r = document.createElement("input"), o = document.createElement("output"); l.append(label + " ", r, o);
        Object.assign(r, { type: "range", min: lo, max: hi, step }); r.dataset.f = k; r.dataset.u = unit; r.setAttribute("aria-label", name + " " + label);
        r.oninput = () => setFx({ [k]: +r.value }); dial(r, plain[k]); box.append(l);
      });
      if (name.startsWith("메아리")) { const b = document.createElement("button"); b.textContent = "반 박에 맞추기"; b.onclick = () => { const g = D.beats.slice(1).map((t, i) => t - D.beats[i]).sort((x, y) => x - y)[D.beats.length >> 1]; if (g) { const r = $('[data-f="time"]'); r.value = (g / 2).toFixed(2); r.oninput(); } }; box.append(b); }
      const off = document.createElement("button"); off.textContent = "이 효과 끄기"; off.dataset.off = at; off.onclick = () => setFx(Object.fromEntries(ks.map(k => [k[0], plain[k[0]]]))); box.append(off);
      if (!at) $(".tt-knobs2").append(eq);
      $(".tt-knobs2").append(box);
    });
    const showFx = on => {
      const t = conf.tracks[on[0]]; if (t === undefined) return;
      root.querySelectorAll("[data-f]").forEach(r => { const v = fx[t][r.dataset.f] ?? plain[r.dataset.f]; r.value = v; r.parentElement.querySelector("output").textContent = " " + (r.dataset.f === "thr" && !v || r.dataset.f === "cut" && !v ? "꺼짐" : v + r.dataset.u); });
      const used = FX.filter(([, ks]) => lit(t, ks)).map(([n]) => n.split(" ")[0]);
      FX.forEach(([name, ks], i) => {
        const b = $(".tt-slots").children[i], mine = lit(t, ks); b.textContent = (mine ? "● " : "○ ") + name; b.setAttribute("aria-pressed", i === slot); b.classList.toggle("tt-lit", mine);
        b.title = mine ? "켜져 있어요. 누르면 손잡이가 나와요" : "누르면 손잡이가 나와요"; const box = root.querySelectorAll(".tt-knobs2 > .tt-bar")[i]; box.hidden = i !== slot; box.querySelector("[data-off]").disabled = !Object.keys(fx[t]).some(k => ks.some(x => x[0] === k));
      });
      eq.hidden = slot !== 0; drawEq(); dials.forEach(f => f());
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
      h.innerHTML = '<button class="tt-nm" role="checkbox"></button><div><button data-k="mute" title="끄기">M</button><button data-k="solo" title="이것만 듣기">S</button></div><span class="tt-hv"><input type="range" data-hk="gain" min="-30" max="12" step="0.5" title="볼륨"><input type="range" data-hk="pan" min="-1" max="1" step="0.05" title="좌우"></span><i class="tt-by" hidden></i><i class="tt-top1" title="가장 큰 순간의 크기(dB). 0을 넘으면 넘칩니다"></i>';
      const [nm, mute, solo] = h.querySelectorAll("button");
      nm.textContent = l.label; nm.title = (conf.titles || {})[l.t] || l.label;
      // 마우스는 누른 트랙만 고르고(Ctrl·Shift와 함께면 더하기), 손가락은 누를 때마다 더하거나 뺀다
      nm.onclick = e => {
        const many = e.pointerType !== "mouse" || e.ctrlKey || e.metaKey || e.shiftKey, was = chosen.has(l.t), only = was && chosen.size === 1;
        if (!many) chosen.clear();
        if (many ? was : only) chosen.delete(l.t); else chosen.add(l.t); choose();
      };
      h.ondblclick = e => { if (!e.target.closest("button[data-k], input")) { chosen.clear(); chosen.add(l.t); choose(); setLow("notes"); } };
      const hv = Object.fromEntries([...h.querySelectorAll("[data-hk]")].map(n => { const k = n.dataset.hk; n.setAttribute("aria-label", l.label + (k === "gain" ? " 볼륨" : " 좌우")); n.oninput = () => { const x = knob(k, i); if (x) { type(x, n.value); refresh(); } }; return [k, n]; }));
      dial(hv.pan, 0); hv.gain.ondblclick = () => { hv.gain.value = 0; hv.gain.oninput(); };
      [mute, solo].forEach(b => { b.setAttribute("aria-label", l.label + (b === mute ? " 끄기" : " 이것만")); b.onclick = () => { knob(b.dataset.k, i)?.click(); setTimeout(refresh); }; });
      $(".tt-heads").append(h);
      return { h, nm, mute, solo, hv, voice: h.querySelector(".tt-by"), top: h.querySelector(".tt-top1") };
    });
    $(".tt-corner").style.height = HEAD + "px";
    const inputs = k => root.querySelectorAll(`.tt-adjust input[data-k="${k}"]`);
    const show = soloed => {
      const on = ids(), at = { gain: 0, pan: 1 };
      heads.forEach((x, i) => {
        const v = setting(i), sel = chosen.has(conf.tracks[i]);
        x.h.classList.toggle("tt-on", sel); x.h.classList.toggle("tt-off", !heard.has(conf.tracks[i]));
        x.nm.setAttribute("aria-checked", sel);
        x.mute.setAttribute("aria-pressed", v[2]); x.solo.setAttribute("aria-pressed", v[3]); x.hv.gain.value = v[0]; x.hv.pan.value = v[1];
      });
      $('[data-a="all"]').hidden = !soloed; $('[data-a="pickall"]').textContent = on.length === lanes.length ? "모두 풀기" : "모두 고르기";
      const name = i => (conf.titles || {})[conf.tracks[i]] || lanes[i].label;
      $(".tt-adjust b").textContent = !on.length ? "트랙을 고르면 여기서 소리를 조정해요" : on.length === 1 ? name(on[0]) : `${on.map(i => lanes[i].label).join(", ")} — ${on.length}개 함께`;
      root.classList.toggle("tt-none", !on.length); showFx(on); $(".tt-lowname").textContent = !on.length ? "" : on.length === 1 ? name(on[0]) : on.length + "개 트랙";
      ["copy", "trackup", "trackdown", "zero", "drop"].forEach(a => $$(`[data-a="${a}"]`).forEach(b => { b.disabled = !on.length; })); $('[data-a="merge"]').disabled = on.length < 2;
      const can = on.filter(i => (lanes[i].ns.length || lanes[i].made) && !lanes[i].drum), sel = $('[data-k="voice"]');
      $(".tt-voice").hidden = !can.length;
      if (can.length) sel.value = can.every(i => (voices[conf.tracks[i]] || "") === (voices[conf.tracks[can[0]]] || "")) ? voices[conf.tracks[can[0]]] || "" : "";
      const beat = on.filter(i => lanes[i].drum && lanes[i].ns.length), kinds = new Set(beat.flatMap(i => lanes[i].ns.filter(n => n.p !== 49).map(n => String(n.p))));  // 심벌은 소리를 바꾸지 않는다
      $(".tt-hits").hidden = !beat.length; $$('[data-a="own"]').forEach(b => { b.disabled = !can.length && !beat.length; });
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
      dials.forEach(f => f());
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
      mine.filter(i => lanes[i].made && lanes[i].kit !== kit).forEach(i => { const l = lanes[i]; l.kit = kit; if (kit) { l.lo = Math.min(l.lo, 35); l.hi = Math.max(l.hi, 57); } }); unfold();
      mine.forEach(i => { if (e.target.value) voices[conf.tracks[i]] = e.target.value; else delete voices[conf.tracks[i]]; });
      refresh();
    };
    // 트랙 하나만 고르면 아래 편집 칸에 그 트랙을 편다
    const unfold = () => {
      const on = ids(), one = on.length === 1 && (lanes[on[0]].ns.length || lanes[on[0]].made) ? lanes[on[0]] : null, was = e1 && e1.t;
      e1 = low === "notes" && one ? Object.assign(Object.create(one), { y: ED, h: 200, vel: one.ns.length ? VEL : 0 }) : null;
      $(".tt-edsay").textContent = e1 ? "" : on.length > 1 ? "트랙을 하나만 고르면 음표를 여기서 크게 고칠 수 있어요." : on.length ? "이 트랙에는 음표가 없어요." : "트랙을 고르면 음표가 여기에 크게 나와요.";
      root.classList.toggle("tt-edon", !!e1); root.classList.toggle("tt-none", !on.length); size();
      if (e1 && e1.t !== was) {  // 지금 자리에서 가까운 음표가 가운데 오게
        const t = at0(), near = [...e1.ns].sort((a, b) => Math.abs(a.s - t) - Math.abs(b.s - t)).slice(0, 24).map(n => n.p).sort((a, b) => a - b), mid = near.length ? near[near.length >> 1] : 60, u = (e1.h - 22) / (e1.hi - e1.lo + 1);
        roll2.scrollTop = 18 + (e1.hi - mid + .5) * u - (roll2.clientHeight - e1.vel) / 2;
      }
      roll2.scrollLeft = roll.scrollLeft;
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
    dial($('.tt-adjust input[type=range][data-k="pan"]'), 0);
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
      if (!root.isConnected || loop.node && !shown()) { au.pause(); frame = 0; return; }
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
      hold = was; press("loop", on); refresh(); draw(); now(); keep(); range();
    };
    const near = t => D.beats.length > 1 ? D.beats.reduce((a, b) => Math.abs(b - t) < Math.abs(a - t) ? b : a) : t;
    const pickSpan = (a, b) => { let s = near(Math.min(a, b)), e = near(Math.max(a, b)); if (e - s < 0.2) { s = Math.min(a, b); e = Math.max(a, b); } if (e - s >= 0.2) cycle(true, s, Math.min(e, D.seconds)); else draw(); };
    el.onplay = began;
    el.onended = () => does.stop();
    // 다른 탭으로 가거나 다른 곡을 열면 멈춘다(그 화면에는 멈출 단추가 없다). 폰 화면을 끈 것은 해당하지 않는다
    el.ontimeupdate = () => { if (!root.isConnected || !shown()) el.pause(); };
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
      if (loop.on && !how.tracks && kind !== "repeat") { const t = au.currentTime; au.pause(); loop.on = false; el.currentTime = t; press("loop", false); }  // 길이가 바뀌면 반복 구간은 다른 자리를 가리킨다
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
    const toFix = s => { setSide("beats"); const x = $(s); x.closest(".tt-sec").scrollIntoView({ block: "center" }); x.focus({ preventScroll: true }); };
    // 화면 칸: side 오른쪽 옆 칸(좁은 화면에서는 아래에서 올라오는 판), low 아래 편집 칸, insp 왼쪽 트랙 설정(PC만. 다른 기기에서는 옆 칸에 나온다)
    const view0 = window.ttView && window.ttView.dir === conf.dir ? window.ttView : {}, fit = () => root.dataset.fit;
    let side = view0.side || "", low = view0.low ?? (fit() === "slim" || innerHeight < 560 ? "" : "notes"), insp = (view0.insp ?? remember("tt-insp")) !== "0", tool = "parts", lowH = +remember("tt-low") || 0;
    const FOLDS = { parts: ".tt-parts", beats: ".tt-beats" };
    function layout() {
      const tall = finger && fit() !== "pad" ? 104 : 84;  // 이름과 M·S를 두 줄로 두는 좁은 칸에서는 줄을 높인다
      if (lanes.length && lanes[0].h !== tall) { lanes.forEach((l, i) => { l.h = tall; heads[i].h.style.height = tall + "px"; }); stack(); }
      const pc = fit() === "pc"; if (pc && side === "track") side = "";
      Object.assign(root.dataset, { side, low, insp: pc && insp ? "1" : "0", flat: flat() ? "1" : "" }); document.documentElement.dataset.ttSide = side;
      Object.entries(FOLDS).forEach(([k, q]) => { $(q).open = side === k; }); $(".tt-shorts").hidden = side !== "keys"; $(".tt-sheet").open = low === "sheet"; $(".tt-fx").open = low === "fx";
      [["sparts", "parts"], ["sbeats", "beats"], ["swork", "work"], ["schat", "chat"], ["keys", "keys"]].forEach(([a, k]) => press(a, side === k)); [["lownotes", "notes"], ["lowsheet", "sheet"], ["lowfx", "fx"]].forEach(([a, k]) => press(a, low === k));
      press("insp", pc ? insp : side === "track"); press("vtracks", !side && !low); press("vnotes", !side && !!low); press("vtools", ["parts", "beats", "work", "keys"].includes(side));
      const left = pc && insp; (left ? $(".tt-left") : $(".tt-mid"))[left ? "prepend" : "append"]($(".tt-pick")); left || side === "track" ? $(".tt-slotbox").append($(".tt-slots")) : $(".tt-fx summary").after($(".tt-slots"));
      (fit() === "pad" || pc && innerWidth < 1380 ? $(".tt-menubar") : $(".tt-right")).append($(".tt-sides"));  // 좁으면 옆 칸 단추를 위 메뉴 막대로 올린다
      if (side === "chat") { const b = document.querySelector("#tt-ai .label-wrap"); if (b && !b.classList.contains("open")) b.click(); }
      if (shown()) { crease(); unfold(); frameSide(); }
    }
    const crease = () => {  // 반쯤 접은 폴드: 접히는 선에 칸의 경계를 맞춘다
      const segs = (window.viewport && window.viewport.segments) || [], q = segs.length === 2 ? segs[1] : null, set = (k, v) => { if (root.style.getPropertyValue(k) !== v) root.style.setProperty(k, v); };
      set("--side", q && q.left > 0 ? innerWidth - q.left + "px" : ""); set("--low", q && q.top > 0 ? Math.round($(".tt-mid").getBoundingClientRect().bottom - q.top) + "px" : lowH ? lowH + "px" : "");
    };
    const frameSide = () => {  // Gradio가 그리는 칸(AI 대화, 나누기·정보·샘플·내보내기)을 옆 칸 자리에 맞춘다
      const a = $(".tt-side").getBoundingClientRect(), b = $(".tt-sidebar").getBoundingClientRect(), v = { x: a.left, y: b.bottom, w: a.width, h: a.bottom - b.bottom };
      Object.entries(v).forEach(([k, n]) => document.documentElement.style.setProperty("--tt-" + k, Math.max(n, 0) + "px"));
    };
    const setSide = s => { side = s; if (FOLDS[s] || s === "work") tool = s; layout(); keep(); }, flip = s => setSide(side === s ? "" : s);
    const setLow = s => { const was = low; low = s; if (fit() === "slim") side = ""; layout(); if (s === "sheet" || was === "sheet") sheet(); keep(); };
    Object.entries(FOLDS).forEach(([k, q]) => $(q).addEventListener("toggle", () => { if ($(q).open !== (side === k)) setSide($(q).open ? k : ""); }));
    [["sheet", ".tt-sheet"], ["fx", ".tt-fx"]].forEach(([k, q]) => $(q).addEventListener("toggle", () => { if ($(q).open !== (low === k)) setLow($(q).open ? k : "notes"); }));
    let sizing = false;  // 아래 칸 높이를 끄는 중
    { const bar = $(".tt-split"); let from = null;
      bar.addEventListener("pointerdown", e => { sizing = true; from = [e.clientY, $(".tt-low").offsetHeight]; bar.setPointerCapture(e.pointerId); });
      bar.addEventListener("pointermove", e => { if (!from) return; lowH = Math.round(Math.min(Math.max(from[1] + from[0] - e.clientY, 140), $(".tt-mid").clientHeight - 130)); root.style.setProperty("--low", lowH + "px"); });
      ["pointerup", "pointercancel"].forEach(k => bar.addEventListener(k, () => { if (from) remember("tt-low", lowH); from = null; sizing = false; })); }
    $(".tt-title").textContent = (conf.dir || "").split(/[\\/]/).filter(Boolean).pop()?.replace(/_\d{8}_\d{6}$/, "") || "";
    const tabOf = t => [...document.querySelectorAll("[role=tab]")].find(b => b.textContent.trim() === t || b.textContent.trim().startsWith(t));
    // 펼침 메뉴: 하나가 열려 있으면 옆 이름으로 옮겨 가기만 해도 바뀐다. 밖을 누르거나 고르면 닫힌다
    const dds = [...$$(".tt-dd")], shutAll = () => { dds.forEach(d => { d.open = false; }); root.classList.remove("tt-burger"); $('[data-a="menus"]').setAttribute("aria-expanded", false); };
    dds.forEach(d => { d.addEventListener("pointerenter", e => { if (e.pointerType === "mouse" && !root.classList.contains("tt-burger") && dds.some(o => o.open && o !== d)) { dds.forEach(o => { o.open = o === d; }); } });
      d.addEventListener("toggle", () => { if (d.open) dds.forEach(o => { if (o !== d) o.open = false; }); });
      d.addEventListener("click", e => { const b = e.target.closest("[data-a]"); if (b) setTimeout(() => { if (!b.dataset.sure) shutAll(); }); });
      d.addEventListener("keydown", e => { const all = [...d.querySelectorAll("div button:not(:disabled)")].filter(b => b.offsetParent), i = all.indexOf(document.activeElement), k = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (k && d.open) { e.preventDefault(); all[(i + k + all.length) % all.length]?.focus(); } else if (e.key === "Escape") { shutAll(); d.querySelector("summary").focus(); } }); });
    root.addEventListener("pointerdown", e => { if (!e.target.closest(".tt-menus, [data-a=menus]")) shutAll(); }, true);
    Object.assign(parts, {
      home() { au.pause(); tabOf("1.")?.click(); }, menus(b) { const on = root.classList.toggle("tt-burger"); b.setAttribute("aria-expanded", on); },
      insp() { if (fit() === "pc") { insp = !insp; remember("tt-insp", insp ? "1" : "0"); layout(); keep(); } else flip("track"); },
      lownotes() { setLow(low === "notes" && fit() !== "slim" ? "" : "notes"); }, lowsheet() { setLow(low === "sheet" ? "" : "sheet"); }, lowfx() { setLow(low === "fx" ? "" : "fx"); }, lowshut() { setLow(""); },
      sparts() { flip("parts"); }, sbeats() { flip("beats"); }, swork() { flip("work"); }, schat() { flip("chat"); }, keys() { flip("keys"); }, sideshut() { setSide(""); },
      vtracks() { side = ""; setLow(""); }, vnotes() { side = ""; setLow(low || "notes"); }, vtools() { ["parts", "beats", "work", "keys"].includes(side) ? setSide("") : setSide(tool); },
      async export() { setSide("work"); tabOf("내보내기")?.click(); }, tocut() { toCut(); }, allnotes() { pickAll(); },
      totempo() { toFix('[data-a="bdouble"]'); }, tometer() { toFix("[data-meter]"); },
      tochord() { const t = at0(), c = D.chords.find(c => c.s <= t && t < c.e); if (c) { chord = c; showChord(); draw(); } toFix("[data-root]"); },
      
      bdouble() { beat("double"); }, bhalf() { beat("half"); }, bsteady() { beat("steady"); }, bfirst() { beat("first", { at: au.currentTime }); }, bpull() { beat("pull", { at: au.currentTime }); },
      bback() { beat("shift", { value: -0.01 }); }, bahead() { beat("shift", { value: 0.01 }); }, bfine() { beat("fine"); }, bfound() { beat("found"); },
      cset() { putChord($("[data-root]").value + $("[data-shape]").value); }, cnone() { putChord(""); }, cfit() { if (picked.size) act("fit"); else say("화음에 맞출 음표를 먼저 고르세요."); },
    });
    const ride = kind => { riding = riding === kind ? null : kind; showFx(ids()); draw(); keep(); };
    const putRide = (l, pts) => act("auto", l.t, { kind: riding, points: pts });
    // 그리는 중인 트랙 줄에서 누른 자리: 가까운 점이 있으면 그 번호
    const onRide = e => { if (!riding) return null; const [x, y] = spot(e), l = rows().find(l => y >= l.y && y < l.y + l.h); if (!l || !chosen.has(l.t) || chosen.size !== 1) return null;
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
      box() { boxing = !boxing; press("box", boxing); [roll, roll2].forEach(r => r.classList.toggle("tt-boxing", boxing)); if (boxing && adding) does.add(); },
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
      undo() { step1("undo"); }, redo() { step1("redo"); }, clean() { act("clean"); }, give(b) { const r = (b?.closest("details")?.querySelector("summary") || b || root).getBoundingClientRect(); setTimeout(() => giveMenu({ preventDefault() {}, clientX: r.left, clientY: r.bottom }), 50); },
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
      add() { adding = !adding; press("add", adding); [roll, roll2].forEach(r => r.classList.toggle("tt-adding", adding)); if (adding && boxing) does.box(); $(".tt-hint").textContent = adding ? "넣을 자리를 누르세요. 그 트랙의 소리로 들어가요. 다 넣었으면 '음 넣기'를 다시 누르세요." : ""; keep(); },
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
      if (!n) return say("'작업'의 '나누기'에서 '예시를 들려주고 그 소리만 뽑기'를 고른 뒤 다시 눌러 주세요.");
      type(n, (n.value.trim() ? n.value.trim() + ", " : "") + fine(exFrom) + "-" + fine(t));
      say((k === "want" ? "뽑을 소리: " : "다른 소리: ") + fine(exFrom) + "-" + fine(t) + " — '작업'의 '나누기'에서 뽑으세요"); exFrom = null; draw();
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
        ...(lanes[i].made ? [] : [[() => { chosen.clear(); chosen.add(t); choose(); toCut(); }, "더 나누기·다시 분리…"], [() => setTimeout(() => giveMenu(at), 50), "섞인 소리 옮기기…"]]),
        [() => { const names = ids().map(j => conf.tracks[j]); setTimeout(() => openMenu(at, [[() => join("delete", names), (many || `'${lanes[i].label}' `) + "지우기 (되돌릴 수 있음)"], [() => {}, "그만두기"]]), 50); }, many + "지우기…"]]);
    };
    // 섞인 소리 옮기기: 어디에서(고른 트랙이 있으면 그것, 빈 목록은 모든 트랙) → 어느 트랙으로
    const giveMenu = (at, from) => {
      const real = conf.tracks.filter((t, j) => !lanes[j].made), name = t => lanes[conf.tracks.indexOf(t)].label;
      if (!from && chosen.size) {
        from = [...chosen].filter(t => real.includes(t));
        if (!from.length) return say("새 악기 트랙은 음표로 연주하는 트랙이라 섞인 소리가 없어요. 녹음된 트랙을 골라 주세요.");
        if (from.length === real.length) from = [];   // 모두 골랐으면 모든 트랙에서
      }
      if (real.length < 2) return say("녹음된 트랙이 둘 이상 있어야 해요.");
      if (!from) return openMenu(at, [[() => setTimeout(() => giveMenu(at, []), 50), "모든 트랙에서 찾기"], ...real.map(t => [() => setTimeout(() => giveMenu(at, [t]), 50), `'${name(t)}'에서 찾기`])]);
      openMenu(at, real.filter(t => !from.includes(t)).map(t => [() => act("give", t, { from }), `섞인 '${name(t)}' 소리를 '${name(t)}' 트랙으로`]));
    };
    const toCut = async () => {
      setSide("work");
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
    menus(roll, e => e.target === cv && find(e) ? noteMenu(e) : lineMenu(e)); menus(roll2, noteMenu); heads.forEach((x, i) => menus(x.h, e => headMenu(e, x, i)));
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
      [["Ctrl+z"], "되돌리기", does.undo, 1, "Ctrl+Z"], [["Ctrl+y", "Ctrl+Shift+z"], "다시 하기", does.redo, 0, "Ctrl+Y"],
      [["i"], "트랙 설정 칸", does.insp, 0, "I"], [["e"], "음표 편집 칸", does.lownotes, 0, "E"]];
    $$(".tt-menus [data-a]").forEach(b => { const s = SHORTS.find(s => s[2] === does[b.dataset.a]); if (s) { const k = document.createElement("small"); k.textContent = s[4]; b.append(k); } });
    const typing = x => x && x.closest && x.closest("input:not([type=range]):not([type=checkbox]):not([type=radio]), textarea, select, [contenteditable=true], [role=listbox], .tt-menu, .tt-dd");
    const keydown = e => {
      if (!root.isConnected) return document.removeEventListener("keydown", keydown);
      if (!shown() || e.defaultPrevented || typing(e.target)) return;
      if ((e.key === " " || e.key === "Enter") && e.target.closest?.("button, summary, a, [role=tab]") || e.target.matches?.("input") && /^Arrow|^Home/.test(e.key)) return;  // 단추와 막대는 제 일을 한다
      const cmd = e.ctrlKey || e.metaKey, k = e.key.length === 1 ? e.key.toLowerCase() : e.key, name = cmd ? "Ctrl+" + (e.shiftKey ? "Shift+" : "") + k : e.altKey ? "" : k;
      const s = SHORTS.find(s => s[0].includes(name) || cmd && s[0].includes("Ctrl+" + k) && !s[3]);
      if (s) { e.preventDefault(); s[2](); }
    };
    document.addEventListener("keydown", keydown);
    const HANDS = [["누르기", "음표 고르기, 빈 곳은 그 자리로 이동"], ["길게 누르기", "메뉴 열기: 트랙 이름, 음표, 화음, 마디 줄"], ["두 손가락", "벌리면 확대, 오므리면 축소"], ["고른 음 끌기", "옮기기. 오른쪽 끝을 끌면 길이"],
      ["마디 줄 끌기", "재생 위치 옮기기. 반복 중에는 구간 고르기"], ["노브 끌기", "위로 크게, 아래로 작게. 두 번 누르면 처음 값"], ["끌어서 고르기", "켜고 끌면 네모 안의 음표 모두 고르기"]];
    if (finger) { $$('[data-a="keys"]').forEach(b => { b.title = "손동작 보기"; b.setAttribute("aria-label", "손동작"); }); $('.tt-menus [data-a="keys"]').textContent = "손동작"; }
    $(".tt-shorts").innerHTML = (finger ? "<b>손동작</b><dl class='tt-hands'>" + HANDS.map(h => `<div><dt>${h[0]}</dt><dd>${h[1]}</dd></div>`).join("") + "</dl>" : "") + "<div class='tt-kb'><b>단축키</b><dl>" + SHORTS.map(s => `<div><dt>${s[4]}</dt><dd>${s[1]}</dd></div>`).join("") + "</dl></div>";
    // 마우스는 그냥 끌면, 손가락은 '끌어서 고르기'를 켜고 끌면 네모 안의 음표가 모두 골라진다. 그냥 누르면 음표 하나 또는 재생 위치
    let down = null, dragged = false, grab = null, pressed = false;  // grab: 끌고 있는 음 {n, l, edge, x, y, dx, dy}
    const spot = e => {  // 누른 자리: 시간 쪽 자리와, 줄의 y와 같은 셈의 세로 자리
      const low = e.target === cv2, r = (low ? cv2 : cv).getBoundingClientRect(), x = e.clientX - r.left + roll.scrollLeft, y = e.clientY - r.top;
      if (!low) return [x, y < HEAD && !down && !grab ? y : y + roll.scrollTop];
      const edge = roll2.clientHeight - (e1 ? e1.vel : 0); return [x, e1 && (force || y >= edge && !down && !grab) ? ED + e1.h + y - edge : ED + y + roll2.scrollTop];
    };
    const on2 = (k, f, o) => [cv, cv2].forEach(c => c.addEventListener(k, f, o)), over2 = (k, f, o) => [roll, roll2].forEach(c => c.addEventListener(k, f, o));
    on2("pointerdown", e => {
      dragged = false; down = null;
      const q = e.isPrimary && e.button === 0 && onRide(e);
      if (q) { if (q.i >= 0) { curve = q; try { e.target.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ } } return; }
      const s = e.isPrimary && e.button === 0 && !adding && !boxing && onVel(e);
      if (s) { force = { ...s, v: s.n.v, y: spot(e)[1] }; try { e.target.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ } return; }
      const h = e.isPrimary && e.button === 0 && !adding && !boxing && find(e);
      // 마우스는 음을 바로 끌고, 손가락은 먼저 고른 음만 끈다(화면 넘기기와 섞이지 않게)
      if (h && (e.pointerType === "mouse" || picked.has(h.n.id))) {
        const p = spot(e), b = noteBox(h.l, h.n, 0);
        grab = { ...h, edge: !h.l.drum && p[0] > b[0] + b[2] - Math.min(8, b[2] / 3), x: p[0], y: p[1], dx: 0, dy: 0, touch: e.pointerType !== "mouse" };
        try { e.target.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ }
        return;
      }
      if (e.isPrimary && e.button === 0 && (boxing || e.pointerType === "mouse")) { down = spot(e); try { e.target.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ } }
    });
    on2("pointermove", e => {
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
      if (!down) { if (e.pointerType === "mouse") { const h = !adding && find(e), b = h && noteBox(h.l, h.n, 0); e.target.style.cursor = !h ? !adding && !boxing && onVel(e) ? "ns-resize" : "" : spot(e)[0] > b[0] + b[2] - Math.min(8, b[2] / 3) ? "ew-resize" : "grab"; } return; }
      const p = spot(e);
      if (!dragged && Math.hypot(p[0] - down[0], p[1] - down[1]) < 6) return;
      dragged = true; rect = [Math.min(down[0], p[0]), Math.min(down[1], p[1]), Math.max(down[0], p[0]), Math.max(down[1], p[1])]; draw();
    });
    const drop = ok => {
      if (ok && rect) rows().forEach(l => l.ns.forEach(n => { const [x, ny, w, h] = noteBox(l, n, 0); if (x < rect[2] && x + w > rect[0] && ny < rect[3] && ny + h > rect[1]) picked.add(n.id); }));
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
    on2("pointerup", e => force ? strike(true) : curve ? settle(true) : grab ? put(true, e) : drop(true)); on2("pointercancel", e => force ? strike(false) : curve ? settle(false) : grab ? put(false, e) : drop(false));
    // 고른 음 위에서 시작한 손가락은 화면을 넘기지 않는다
    on2("touchstart", e => { const t = e.touches[0]; if (e.touches.length === 1 && ((onRide(t) || {}).i >= 0 || !boxing && !adding && onVel(t))) return e.preventDefault(); if (e.touches.length === 1 && !boxing && !adding) { const h = find(t); if (h && picked.has(h.n.id)) e.preventDefault(); } }, { passive: false });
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
    on2("click", e => { if (dragged) { dragged = false; return; } hit(e); });
    function find(e) {
      const [x, cy] = spot(e), l = rows().find(l => cy >= l.y && cy < l.y + l.h), pad = matchMedia("(pointer: coarse)").matches ? 9 : 3;
      let best = null, far = 1e9;
      if (l) l.ns.forEach(n => {
        const [nx, ny, nw, nh] = noteBox(l, n, 0), dx = Math.max(nx - x, 0, x - nx - nw), dy = Math.max(ny - cy, 0, cy - ny - nh);
        if (dx <= pad && dy <= pad && dx + dy < far) { far = dx + dy; best = n; }
      });
      return best ? { n: best, l } : null;
    }
    // 세기 막대의 머리 가까이를 눌렀나. 겹친 막대에서는 고른 음이 먼저다
    function onVel(e) {
      const [x, cy] = spot(e), l = e1 && e1.vel && cy >= e1.y + e1.h && cy < e1.y + e1.h + e1.vel ? e1 : null, pad = matchMedia("(pointer: coarse)").matches ? 16 : 6;
      let best = null, far = 1e9;
      if (l) l.ns.forEach(n => { const d = Math.hypot(n.s * px + 1 - x, velY(l, n.v) - cy) - (picked.has(n.id) ? 2 : 0); if (d <= pad && d < far) { far = d; best = n; } });
      return best ? { l, n: best } : null;
    }
    function hit(e) {
      const [x, cy] = spot(e), q = onRide(e);
      if (q) { if (q.i >= 0) q.pts.splice(q.i, 1); else q.pts.push([x / px, rideV(q.l, riding, cy)]); return putRide(q.l, q.pts.sort((a, b) => a[0] - b[0])); }
      if (adding) {
        const l = rows().find(l => cy >= l.y && cy < l.y + l.h);
        if (!l || !l.ns.length && !l.made) { $(".tt-hint").textContent = "음표가 있는 트랙이나 새 악기 트랙에만 넣을 수 있어요."; return; }
        const u = (l.h - 22) / (l.hi - l.lo + 1), p = Math.min(Math.max(Math.round(l.hi - (cy - l.y - 18) / u + 0.5), l.lo), l.hi), i = D.beats.findIndex(t => t > x / px);
        const part = i > 0 ? (D.beats[i] - D.beats[i - 1]) / 4 : 0, at = part ? D.beats[i - 1] + Math.floor((x / px - D.beats[i - 1]) / part) * part : x / px;
        act("add", l.t, { at: Math.max(at, 0), p, len: part ? part * 2 : 0.4 }); return;
      }
      const got = find(e), best = got && got.n;
      if (best) { if (picked.has(best.id)) picked.delete(best.id); else { picked.add(best.id); sound(best.id); } tell(); }
      else { seek(x / px); if (side === "beats" && cy >= 13 && cy < HEAD - 4) chordAt(x / px); }
    }
    // 사용자가 직접 넘기면 재생 위치를 따라가지 않는다
    over2("wheel", e => {
      if (e.ctrlKey) { e.preventDefault(); zoom(Math.exp(-e.deltaY / 300), e.clientX - roll.getBoundingClientRect().left); }
      else if (e.deltaX || e.shiftKey) follow = false;
    }, { passive: false });
    roll.addEventListener("pointerdown", e => { if (e.target === roll) follow = false; });  // 가로 스크롤 막대
    let pinch = 0;
    const gap = e => Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
    over2("touchstart", e => { pinch = e.touches.length === 2 ? gap(e) : 0; if (pinch) { down = rect = null; dragged = true; } }, { passive: true });
    over2("touchmove", e => {
      if (e.touches.length !== 2 || !pinch) { if (!boxing) follow = false; return; }
      e.preventDefault();
      const d = gap(e), mid = (e.touches[0].clientX + e.touches[1].clientX) / 2 - roll.getBoundingClientRect().left;
      if (d > 0) { zoom(d / pinch, mid); pinch = d; }
    }, { passive: false });
    // 위아래 칸의 시간 자리와, 트랙 이름과 줄의 세로 자리를 늘 맞춘다
    const list = $(".tt-heads"), tie = (a, b, k) => { if (Math.abs(a[k] - b[k]) > .5) a[k] = b[k]; };
    roll.addEventListener("scroll", () => { tie(roll2, roll, "scrollLeft"); tie(list, roll, "scrollTop"); $(".tt-ruler").style.top = roll.scrollTop + "px"; requestAnimationFrame(draw); });
    roll2.addEventListener("scroll", () => { tie(roll, roll2, "scrollLeft"); requestAnimationFrame(draw); });
    list.addEventListener("scroll", () => tie(roll, list, "scrollTop"));
    let wide0 = innerWidth;
    const eye = new ResizeObserver(() => { if (!root.isConnected) return eye.disconnect(); studio(); if (!shown()) return; if (root.dataset.fit !== fitOf() || wide0 !== innerWidth) { wide0 = innerWidth; root.dataset.fit = fitOf(); layout(); } if (!sizing) crease(); size(); frameSide(); });
    [root, roll, roll2, $(".tt-side")].forEach(x => eye.observe(x));
    // 접는 각도만 바뀌면 화면 크기는 그대로라 따로 듣는다
    ["horizontal", "vertical"].forEach(k => { const m = matchMedia(`(${k}-viewport-segments: 2)`), f = () => root.isConnected ? shown() && layout() : m.removeEventListener("change", f); m.addEventListener("change", f); });
    const old = window.ttView;  // 음표를 옮겨 다시 그려도 보던 자리를 지킨다
    if (old && old.dir === conf.dir) { px = old.px; easy = old.easy; }
    $('[data-a="easy"]').textContent = easy ? "화음: 기본" : "화음: 자세히";
    el.src = conf.mix;
    if (old && old.dir === conf.dir && old.loop) { Object.assign(loop, old.loop, { at: old.t }); press("loop", loop.on); }
    if (old && old.dir === conf.dir) { riding = old.riding || null; raw = !!old.raw; showFx(ids()); $("[data-where]").value = old.some || "all"; }
    layout(); size(); range(); showChord(); refresh(); if (low === "sheet") sheet();
    if (old && old.dir === conf.dir) {
      roll.scrollLeft = old.x; au.currentTime = old.t;
      if (old.picked && old.from !== conf.rev) { old.picked.forEach(i => D.notes[i] && picked.add(i)); if (old.play) { if (mixing) hold = true; else go(); } else if (picked.size) sound([...picked].pop()); }
    }
    root.addEventListener("pointerup", () => setTimeout(keep)); roll.addEventListener("scroll", keep);
    function keep() { const o = window.ttView, go = o && o.from === conf.rev ? { picked: o.picked, from: o.from, play: o.play, fresh: o.fresh } : {}; if (root.isConnected) window.ttView = { ...go, dir: conf.dir, px, easy, x: roll.scrollLeft, t: au.currentTime, chosen: [...chosen], adding, held, side, low, insp: insp ? "1" : "0", slot, riding, raw, some: $("[data-where]").value, loop: { on: loop.on, s: loop.s, e: loop.e } }; }
    now(); tell();
    if (adding) { adding = false; does.add(); }
    // AI 대화가 시킨 일(ai_app.py의 명령). 단추와 같은 함수를 부르므로 되돌리기와 막는 조건이 같다. 못 하면 까닭을 던진다
    const barTime = n => { if (D.beats.length < 4) throw "박자를 찾지 못한 곡이라 마디로 고를 수 없어요. 몇 초부터 몇 초까지인지 말해 주세요."; return Math.max(D.beats[Math.max(D.bar + (n - 1) * M, 0)] ?? D.seconds, 0); };
    const spanOf = s => {  // 말한 구간(초). 말하지 않았으면 null
      const bar = "from_bar" in s, a = bar ? barTime(s.from_bar) : s.from_sec; if (a === undefined) return null;
      if (a >= D.seconds - 0.05) throw `곡이 ${clock(D.seconds)}에서 끝나요${bar ? ` (${barAt(D.seconds - 0.05)}마디까지)` : ""}.`;
      return [a, Math.min(bar ? ("to_bar" in s ? barTime(s.to_bar + 1) : D.seconds) : s.to_sec ?? D.seconds, D.seconds)];
    };
    const tab = async (name, q) => { setSide("work"); tabOf(name)?.click(); if (q) { const b = await reach(() => { const x = document.querySelector(q); return x && x.offsetParent ? x : null; }, name); if (!b) throw "그 칸을 열지 못했어요."; (b.matches("button") ? b : b.querySelector("button") || b).click(); } };
    const noted = () => { if (!conf.rev) throw "음표가 만들어진 뒤에 할 수 있어요."; };
    const jobs1 = {
      fx(s) { Object.entries(s.sets).forEach(([t, put]) => Object.entries(put).forEach(([k, v]) => { if (v === plain[k]) delete fx[t][k]; else fx[t][k] = v; })); showFx(ids()); refresh(); },
      voice(s) {
        const on = ids(), ok = on.filter(i => (lanes[i].ns.length || lanes[i].made) && !lanes[i].drum), sel = $('[data-k="voice"]');
        if (ok.length < on.length) throw on.some(i => lanes[i].drum) ? "드럼은 설정 칸에서 킥·스네어마다 소리를 바꿔 주세요." : "음표가 없는 트랙은 악기로 바꿀 수 없어요.";
        if (!s.voice && ok.some(i => lanes[i].made)) throw "새 악기 트랙에는 돌아갈 원래 소리가 없어요.";
        if (s.voice.startsWith("kit") && ok.some(i => !lanes[i].made)) throw "드럼 세트는 새 악기 트랙에만 쓸 수 있어요.";
        sel.value = s.voice; sel.onchange({ target: sel });
      },
      mix(s) {
        Object.entries(s.set).forEach(([t, v]) => { const i = conf.tracks.indexOf(t); if (i < 0) return;
          [["gain", v.gain_db], ["pan", v.pan]].forEach(([k, x]) => { if (x !== undefined) type(knob(k, i), String(x)); });
          ["mute", "solo"].forEach(k => { const b = knob(k, i); if (v[k] !== undefined && b.checked !== v[k]) b.click(); }); });
        setTimeout(refresh);
      },
      beats(s) { noted(); beat(...({ earlier: ["shift", { value: -0.01 }], later: ["shift", { value: 0.01 }], meter: ["meter", { at: au.currentTime, value: s.value }], first: ["first", { at: au.currentTime }] }[s.how] || [s.how])); },
      chord(s) {
        noted(); const q = spanOf(s), t = au.currentTime, c = q ? { s: q[0], e: q[1] } : chord || (loop.on ? loop : D.chords.find(c => c.s <= t && t < c.e)); if (!c) throw "어느 자리의 화음인지 마디나 시간을 말해 주세요.";
        act("chord", null, { s: c.s, e: c.e, name: s.name });
      },
      part(s) {
        noted(); const q = spanOf(s) || (loop.on ? [loop.s, loop.e] : null); if (!q) throw "어느 구간인지 말해 주세요. 예: 5마디부터 8마디까지 빼 줘";
        const kind = { silence: "cut" }[s.how] || s.how, tracks = s.how === "silence" ? s.tracks || [...conf.tracks] : s.tracks || null, t = au.currentTime;
        const at = "at_bar" in s ? barTime(s.at_bar) : "at_sec" in s ? Math.min(s.at_sec, D.seconds) : near(t);
        if (loop.on && !tracks && kind !== "repeat") { au.pause(); loop.on = false; el.currentTime = t; press("loop", false); }
        act("part", null, { kind, s: q[0], e: q[1], tracks, times: s.times, at });
      },
      notes(s) {
        noted(); const q = spanOf(s), mine = s.tracks || (q || !picked.size ? ids().map(i => conf.tracks[i]) : null);
        if (q || s.tracks || !picked.size) {
          if (!mine.length && !q) throw "어느 트랙의 음인지 말해 주세요. 예: 베이스 음을 박자에 맞춰 줘";
          picked.clear(); D.notes.forEach((n, i) => { if ((!mine.length || mine.includes(n.t)) && (!q || n.s >= q[0] - 0.03 && n.s < q[1] - 0.03)) picked.add(i); });
        }
        const only = (ok, why) => { [...picked].forEach(i => { if (!ok(D.notes[i])) picked.delete(i); }); if (!picked.size) throw why; };
        if (!picked.size) throw "그 자리에는 음표가 없어요.";
        if (["pitch", "length", "move", "chord", "legato"].includes(s.how)) only(n => !isHit(n), "드럼 음은 높이·길이·트랙을 바꿀 수 없어요.");
        if (["tune", "vibrato"].includes(s.how)) only(n => !isHit(n) && !conf.made.includes(n.t), "드럼과 새 악기 트랙은 음정을 고칠 수 없어요.");
        if (s.how === "move") only(n => n.t !== s.to, "이미 그 트랙에 있는 음이에요.");
        tell();
        ({ snap: does.snap, chord: () => act("fit"), tune: does.tfit, vibrato: does.tflat, legato: does.legato, erase: does.erase, select() {}, move: () => act("move", s.to), pitch: () => edit({ up: s.value }),
          shift: () => edit({ later: s.value * beatLen() }), length: () => edit({ longer: s.value * beatLen() }), loud: () => edit({ louder: s.value }) })[s.how]();
        return `음표 ${picked.size}개`;
      },
      async track(s) {
        noted(); if (s.how === "merge" && saver) await tellPC();
        join(s.how, s.tracks || [], s.name ? { value: s.name } : undefined);
      },
      play(s) {
        const q = spanOf(s), start = () => { if (mixing) { hold = true; face(); } else if (au.paused) go(); }, off = () => { if (loop.on) cycle(false); };
        if (["original", "instrument"].includes(s.how)) { if (!swapped().length) throw "악기로 바꾼 트랙이 없어서 모두 원본 소리예요."; hear(s.how === "original"); return start(); }
        if (s.how === "stop") return does.stop(); if (s.how === "pause") { hold = false; au.pause(); return face(); } if (s.how === "unloop") return off();
        if (s.how === "loop") { if (q) cycle(true, q[0], q[1]); else if (!loop.on) does.loop(); return start(); }
        if (q) { off(); seek(q[0]); } if (s.how === "play") { hush(); start(); }
      },
      async history(s) { if (!conf[s.how]) throw s.how === "undo" ? "되돌릴 일이 없어요." : "다시 할 일이 없어요."; await step1(s.how); },
      async open(s) {
        if (s.where === "tracks") { side = ""; setLow(""); } else if (["notes", "sheet", "fx"].includes(s.where)) setLow(s.where);
        else if (s.where === "track") { if (fit() === "pc") { insp = true; layout(); keep(); } else setSide("track"); } else if (["parts", "beats", "keys"].includes(s.where)) setSide(s.where);
        else await tab({ split: "나누기", info: "곡 정보", samples: "샘플", export: "내보내기" }[s.where]);
      },
      async make(s) {
        if (s.how === "export") return tab("내보내기", "#tt-export"); if (s.how === "similar") return tab("샘플", "#tt-smp-search"); if (s.how === "suggest") return tab("샘플", "#tt-smp-recommend");
        noted(); if (s.how === "mark") act("marks", null, { marks: [...(D.marks || []), { s: near(au.currentTime), n: s.name || "표시 " + ((D.marks || []).length + 1) }] }); else act(s.how);
      },
    };
    window.ttApp = { root, conf, sent: () => busy, working: () => root.classList.contains("tt-busy") || stepping || Date.now() - busy < 1600,
      async run(s) {
        const gone = [...(s.tracks || []), ...(s.to ? [s.to] : [])].filter(t => !conf.tracks.includes(t)); if (gone.length) throw "그 트랙이 이제 없어요.";
        if (s.tracks && s.cmd !== "part") { chosen.clear(); s.tracks.forEach(t => chosen.add(t)); choose(); }
        return jobs1[s.cmd](s);
      } };
  }
  // AI가 시킨 일을 차례로 한다. 편집은 화면이 새로 그려지므로, 끝난 뒤 새 화면에서 다음 일을 잇는다. 하나가 안 되면 거기서 멈추고 결과를 대화에 적는다
  let didAI = 0;
  window.ttDo = async text => {
    let q; try { q = JSON.parse(text); } catch (e) { return; }
    if (!q.n || q.n === didAI) return; didAI = q.n;
    const nap = ms => new Promise(r => setTimeout(r, ms)), making = () => (document.querySelector("#tt-jobs")?.textContent || "").includes("⏳"), toast = () => [...document.querySelectorAll(".toast-body")].filter(x => /error|warning/.test(x.className)).map(x => (x.querySelector("[data-testid=toast-text]") || x).textContent.trim());
    const ready = async () => { for (let i = 0; i < 2400; i++) { const a = window.ttApp; if (a && a.root.isConnected && !a.working() && !making()) return a; await nap(250); } return null; };
    const done = []; let bad = false;
    for (const [i, s] of q.steps.entries()) for (let k = s.cmd === "history" ? s.times : 1; k > 0; k--) {
      const row = { line: q.lines[i] || s.cmd, err: "" };
      if (bad) { if (k === 1 && done[done.length - 1].line !== row.line) done.push({ ...row, err: "앞의 일이 되지 않아 하지 않았어요." }); continue; }
      try {
        const a = await ready(); if (!a) throw "다른 일이 끝나지 않아 하지 못했어요."; if (a.conf.dir !== q.dir) throw "그사이 다른 곡을 열어서 하지 않았어요.";
        const was = a.sent(), old = toast(), note = await a.run(s); if (note) row.line += ` (${note})`;
        if (a.sent() !== was) {  // PC가 하는 일: 끝나면 PC가 그 번호로 됐는지 알린다. 됐으면 화면이 새로 그려진다
          const n = a.sent(), end = () => { try { const r = JSON.parse(document.querySelector("#tt-ai-end textarea, #tt-ai-end input").value); return r.n === n ? r : null; } catch (_) { return null; } };
          let r = null; for (let i = 0; !(r = end()) && i < 14400; i++) await nap(250);
          if (r && r.ok) for (let i = 0; window.ttApp === a && i < 240; i++) await nap(250); else await nap(300);
          const said = toast().filter(x => !old.includes(x)); if (!r || !r.ok || window.ttApp === a) throw said[said.length - 1] || "앱이 이 일을 하지 못했어요.";
          if (said.length) row.line += ` (${said[said.length - 1]})`;
        }
      } catch (e) { row.err = typeof e === "string" ? e : "앱이 이 일을 하지 못했어요."; bad = true; if (typeof e !== "string") console.error(e); }
      if (k === 1 || bad) done.push(row);
    }
    const box = document.querySelector("#tt-ai-said textarea, #tt-ai-said input"); if (box) { box.value = JSON.stringify({ n: q.n, done }); box.dispatchEvent(new Event("input", { bubbles: true })); }
  };
  // 편집 화면이 보이는 동안에는 화면 전체를 쓴다(html.tt-studio). 어두운 바탕이므로 Gradio 칸도 어두운 색으로 맞춘다
  let wasDark = null;
  const studio = () => {
    const h = document.documentElement, on = [...document.querySelectorAll(".tt-daw")].some(x => x.getClientRects().length); if (h.classList.contains("tt-studio") === on) return;
    h.classList.toggle("tt-studio", on);
    if (on) { wasDark = document.body.classList.contains("dark"); document.body.classList.add("dark"); scrollTo(0, 0); } else if (wasDark === false) document.body.classList.remove("dark");
  };
  const scan = () => { studio(); return document.querySelectorAll(".tt-score[data-conf]:not([data-on])").forEach(r => { r.dataset.on = 1; start(r); }); };
  new MutationObserver(scan).observe(document.documentElement, { childList: true, subtree: true });
  scan();
})();
