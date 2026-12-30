// 노트 보기: 화음 줄 + 트랙별 음표·파형을 한 시간축에 그린다. 보이는 부분만 그려서 긴 곡도 폰에서 가볍다.
(() => {
  const COLORS = ["#f97316", "#38bdf8", "#a3e635", "#f472b6", "#facc15", "#a78bfa", "#34d399", "#fb7185", "#60a5fa", "#fbbf24",
    "#4ade80", "#e879f9", "#2dd4bf", "#fca5a5", "#93c5fd", "#d9f99d"];
  const HEAD = 46, NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const clock = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  const HITS = { 36: "킥", 38: "스네어", 42: "하이햇", 45: "탐" };
  const pitch = p => NAMES[p % 12] + (Math.floor(p / 12) - 1);

  // Gradio는 새 내용을 그릴 때 바깥 상자(host)를 다시 쓴다. 상자에 동작을 걸면 다시 그릴 때마다 쌓이므로 안에 새 칸을 만들어 쓴다
  async function start(host) {
    const conf = JSON.parse(host.dataset.conf), root = document.createElement("div");
    root.className = "tt-score"; host.replaceChildren(root);
    root.textContent = "노트를 불러오는 중…";
    let D;
    try { D = await (await fetch(conf.data)).json(); } catch (e) { root.textContent = "노트를 불러오지 못했어요. 새로고침해 주세요."; return; }
    if (!root.isConnected) return;  // 받는 사이에 또 새로 그렸다
    // 위: 듣기와 재생(넘겨도 화면에 붙어 있다) / 가운데: 악보 / 아래: 음표를 고르면 나오는 편집 줄
    root.innerHTML = `<div class="tt-top"><div class="tt-bar"><button data-a="play" class="tt-go">▶ 재생</button><button data-a="stop" title="멈추고 처음으로">■ 정지</button><span class="tt-now"></span>
        <span class="tt-right"><button data-a="out" aria-label="축소" title="축소 (-)">−</button><button data-a="in" aria-label="확대" title="확대 (+)">+</button><button
        data-a="fit" aria-label="곡 전체를 한 화면에" title="곡 전체를 한 화면에">⤢</button></span></div>
      <div class="tt-mix" role="status"></div></div>
      <div class="tt-body"><div class="tt-heads" role="group" aria-label="트랙"><div class="tt-corner"><button data-a="pickall"></button><button data-a="all" hidden>모두 듣기</button></div></div>
        <div class="tt-roll" tabindex="0" aria-label="화음과 트랙별 음표"><canvas></canvas><div class="tt-space"></div><div class="tt-ruler" title="끌어서 재생 위치 옮기기"></div><div class="tt-line" title="끌어서 재생 위치 옮기기"></div></div></div>
      <div class="tt-adjust"><b></b><label>볼륨 <input type="range" data-k="gain" min="-30" max="12" step="0.5" aria-label="볼륨"><input
        type="number" data-k="gain" min="-30" max="12" step="0.5" aria-label="볼륨 숫자"> dB</label><label>좌우 <input type="range" data-k="pan" min="-1" max="1" step="0.05" aria-label="좌우"><input
        type="number" data-k="pan" min="-1" max="1" step="0.05" aria-label="좌우 숫자"></label><label class="tt-voice">소리 <select data-k="voice" aria-label="소리"></select></label><button data-a="zero">처음 값으로</button><button data-a="merge" title="한 악기가 두 트랙으로 갈라졌을 때 하나로 더합니다">고른 트랙 합치기</button><small class="tt-cover"></small></div>
      <div class="tt-tools"><button data-a="box" aria-pressed="false">⬚ 끌어서 고르기</button><button data-a="fixed">옮긴 음표 고르기</button><button
        data-a="undo">↶ 되돌리기</button><button data-a="redo">↷ 다시 하기</button><button data-a="add" aria-pressed="false">＋ 음 넣기</button><span class="tt-hint"></span></div>
      <details class="tt-more"><summary>더보기 — 화음·놓친 음·구간·소리 예시</summary>
        <div class="tt-bar"><b>보기</b><button data-a="easy"></button><button data-a="maybe" aria-pressed="false">놓친 음 후보</button></div>
        <div class="tt-bar"><b>분리 보정</b><button data-a="clean" title="쉬는 트랙에 남은 다른 악기 소리를 제 트랙으로 옮깁니다. 모두 더한 소리는 그대로입니다">새어 든 소리 치우기</button></div>
        <div class="tt-bar"><b>내보낼 구간</b><button data-a="from">재생 위치부터</button><button data-a="to">재생 위치까지</button><button data-a="whole">곡 전체</button></div>
        <div class="tt-bar"><b>소리 뽑기 예시</b><button data-a="ex0">예시 시작</button><button data-a="want">여기까지 뽑을 소리</button><button
          data-a="other">여기까지 다른 소리</button><span class="tt-ex" role="status"></span></div></details>
      <div class="tt-pick" hidden><span class="tt-picked" role="status"></span><button data-a="same">같은 음 모두</button><button data-a="clear">선택 풀기</button>
        <span class="tt-act"><select aria-label="옮길 트랙"></select><button data-a="move" class="tt-go">옮기기</button><button data-a="back">원래 자리로</button><button
        data-a="erase">소리 지우기</button></span>
        <div class="tt-edit"><span>높이 <button data-a="down" aria-label="반음 내리기">♭ −</button><button data-a="up" aria-label="반음 올리기">♯ ＋</button></span>
        <span>위치 <button data-a="left" aria-label="앞으로 조금">◀</button><button data-a="right" aria-label="뒤로 조금">▶</button></span>
        <span>길이 <button data-a="shorter" aria-label="짧게">−</button><button data-a="longer" aria-label="길게">＋</button></span>
        <span>세기 <button data-a="softer" aria-label="작게">−</button><button data-a="louder" aria-label="크게">＋</button></span>
        <span><select data-snap aria-label="맞출 박자"><option value="1">1박</option><option value="2">반 박</option><option value="4" selected>1/4박</option><option value="3">셋잇단</option></select><button data-a="snap">박자 맞추기</button></span></div></div>
      <audio preload="none"></audio>`;
    const small = root.clientWidth < 600;
    let heard = new Set(conf.tracks);
    const $ = s => root.querySelector(s), roll = $(".tt-roll"), cv = $("canvas"), g = cv.getContext("2d"), au = $("audio");
    const lanes = conf.tracks.map((t, i) => {
      const ns = D.notes.map((n, id) => ({ ...n, id })).filter(n => n.t === t), ps = ns.map(n => n.p), may = (D.maybe || []).filter(n => n.t === t);
      let lo = Math.min(...ps, 200) - 1, hi = Math.max(...ps, 0) + 1;
      if (!ps.length) { lo = 60; hi = 72; }
      while (hi - lo < 14) { hi++; lo--; }
      const drum = conf.drums.includes(t);
      if (drum) { lo = 35; hi = 46; }
      return { t, ns, drum, may: may.filter(n => n.p >= lo && n.p <= hi), lo, hi, h: ns.length ? (small ? 72 : 92) : 64, c: COLORS[i % COLORS.length], label: conf.labels[t] || t };
    });
    let H = HEAD;
    const stack = () => { H = HEAD; lanes.forEach(l => { l.y = H; H += l.h; }); };
    lanes.forEach(l => { l.low = l.h; }); stack();
    const picked = new Set();
    const fixed = D.notes.filter(n => n.f).length;
    let hints = false, exFrom = null;  // 예시를 시작한 때
    const field = k => document.querySelector(`#tt-ex-${k} textarea, #tt-ex-${k} input`);
    const at = s => { const m = /^\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*$/.exec(s); return m ? (+m[1] || 0) * 60 + +m[2] : NaN; };
    const spans = k => ((field(k) || {}).value || "").split(/[,\n]/).map(p => p.split(/[-~]/).map(at)).filter(p => p.length === 2 && p[1] > p[0]);
    const fine = t => Math.floor(t / 60) + ":" + (t % 60).toFixed(1).padStart(4, "0");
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
        const x = t * px - x0, k = ((i - D.bar) % 4 + 4) % 4 === 0;
        g.fillStyle = k ? "#4b5563" : "#1f2937"; g.fillRect(x, k ? 0 : HEAD, 1, H);
        if (k) { g.fillStyle = "#9ca3af"; g.font = "10px sans-serif"; g.fillText(Math.floor((i - D.bar) / 4) + 1, x + 3, 10); }
      });
      (easy ? D.easy : D.chords).forEach((c, i) => {
        if (c.e < a || c.s > b) return;
        const x = c.s * px - x0, cw = (c.e - c.s) * px - 2;
        g.fillStyle = "#1e3a5f"; g.fillRect(x, 14, cw, 26);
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
      });
      const num = s => parseFloat((document.querySelector(s + " input") || {}).value) || 0, s0 = num("#tt-start"), e0 = num("#tt-end");
      g.fillStyle = "#000000a0";  // 내보내지 않는 구간은 어둡게
      if (s0 > a) g.fillRect(0, 0, s0 * px - x0, H);
      if (e0 > 0 && e0 < b) g.fillRect(Math.max(e0 * px - x0, 0), 0, w, H);
      [["want", "#22c55e55"], ["other", "#ef444455"]].forEach(([k, c]) => { g.fillStyle = c; spans(k).forEach(([s, e]) => g.fillRect(s * px - x0, 0, (e - s) * px, H)); });
      if (exFrom !== null) { g.fillStyle = "#22c55e"; g.fillRect(exFrom * px - x0, 0, 2, H); }
      if (rect) { g.fillStyle = "#ffffff22"; g.strokeStyle = "#ffffff"; g.lineWidth = 1; const q = [rect[0] - x0, rect[1], rect[2] - rect[0], rect[3] - rect[1]]; g.fillRect(...q); g.strokeRect(...q); }
      const x = at0() * px - x0; g.fillStyle = "#f87171"; g.fillRect(x, 0, scrub === null ? 2 : 3, H);
      g.beginPath(); g.moveTo(x - 7, 0); g.lineTo(x + 9, 0); g.lineTo(x + 1, 12); g.fill();  // 잡는 곳
      $(".tt-line").style.left = at0() * px - 11 + "px";
    }
    const now = () => {
      const t = at0(), c = (easy ? D.easy : D.chords).find(c => c.s <= t && t < c.e);
      $(".tt-now").textContent = clock(t) + " / " + clock(D.seconds) + (c ? " · " + c.n : "");
    };
    const isHit = n => conf.drums.includes(n.t);
    const tell = () => {
      const ids = [...picked], n = ids.length && D.notes[ids[ids.length - 1]];
      $(".tt-pick").hidden = !ids.length;
      if (n) $(".tt-picked").textContent = `음표 ${ids.length}개 · ${conf.labels[n.t] || n.t} ${isHit(n) ? HITS[n.p] || "" : pitch(n.p)} (${clock(n.s)})${n.f ? ` · 원래 ${conf.labels[n.f] || n.f}` : ""}`;
      const beat = ids.length && ids.every(i => isHit(D.notes[i]));  // 드럼 타격은 높이·길이·트랙을 바꾸지 않는다
      root.querySelectorAll('.tt-pick [data-a="up"], .tt-pick [data-a="shorter"]').forEach(b => { b.parentElement.hidden = beat; });
      $(".tt-act select").hidden = $('[data-a="move"]').hidden = beat;
      $('[data-a="back"]').hidden = !ids.some(i => D.notes[i].f);
      $(".tt-hint").textContent = ids.length ? (ids.some(i => isHit(D.notes[i]) && D.notes[i].p === 42) ? "하이햇은 겹쳐 울린 다른 소리가 조금 남을 수 있어요." : "") : (fixed ? `틀린 자리의 음표 ${fixed}개를 제 트랙으로 옮겨 뒀어요(왼쪽 끝 색 = 원래 트랙). ` : "") + (D.notes.length ? "음표를 누르면 고를 수 있어요." : "");
      draw();
    };
    // 편집은 PC에 맡긴다. rev가 다르면(다른 기기에서 먼저 고침) PC가 거절해 엉뚱한 음표가 바뀌지 않는다
    const act = (op, to, more) => {
      const box = document.querySelector("#tt-note-ask textarea, #tt-note-ask input");
      if (!box || Date.now() - busy < 1500) return;
      busy = Date.now();
      const was = !au.paused || hold; hold = false; au.pause();  // 듣는 중이었으면 반영된 뒤 이어서 재생한다
      keep(); Object.assign(window.ttView, { picked: op === "edit" ? [...picked] : [], from: conf.rev, play: was });  // 이어서 또 고칠 수 있게 고른 음을 지킨다
      root.classList.add("tt-busy");  // 끝나면 화면이 새로 그려진다. 실패하면 진행 막대가 사라질 때 푼다
      const wait = setInterval(() => { if (!root.isConnected) clearInterval(wait); else if (Date.now() - busy > 2500 && !(document.querySelector("#tt-jobs")?.textContent || "").includes("⏳")) { clearInterval(wait); root.classList.remove("tt-busy"); if (was) go(); } }, 500);
      box.value = JSON.stringify({ ...more, op, to, ids: [...picked], rev: conf.rev, dir: conf.dir, n: busy }); box.dispatchEvent(new Event("input", { bubbles: true }));
    };
    // 고른 음 고치기: 한 번에 움직이는 크기는 1/4박(박자를 못 찾은 곡은 0.1초)
    const step = () => { const n = picked.size ? D.notes[[...picked][0]].s : 0, i = D.beats.findIndex(t => t > n); return i > 0 ? (D.beats[i] - D.beats[i - 1]) / 4 : 0.1; };
    const edit = how => { if (picked.size) act("edit", null, how); };
    let adding = false;
    // 트랙 수가 바뀌는 일은 화면 전체를 새로 맞춰야 해서 따로 보낸다
    const join = (op, names) => {
      const box = document.querySelector("#tt-merge-ask textarea, #tt-merge-ask input");
      if (!box || Date.now() - busy < 1500) return;
      busy = Date.now(); au.pause(); chosen.clear(); keep();
      box.value = JSON.stringify({ op, names, dir: conf.dir, rev: conf.rev, n: busy }); box.dispatchEvent(new Event("input", { bubbles: true }));
    };
    const go = () => au.play().catch(e => { if (e.name !== "AbortError") say("재생하지 못했어요. 새로고침해 주세요."); });
    // 듣는 중에 트랙이나 볼륨을 바꾸면 새 소리가 준비될 때까지 멈췄다가 그 자리부터 이어 재생한다
    let mixing = false, hold = false;  // hold: 준비되면 이어서 재생할지
    const face = () => { $('[data-a="play"]').textContent = !au.paused || hold ? "⏸ 일시정지" : "▶ 재생"; };
    const wait = () => { mixing = true; if (!au.paused) { hold = true; au.pause(); } face(); };
    const load = url => {
      const was = !au.paused || hold; mixing = hold = false;
      if (au.getAttribute("src") !== url) { const t = au.currentTime; au.src = url; au.currentTime = t; }
      if (was && au.paused && root.offsetParent) go();
      face();
    };
    const fail = s => { mixing = hold = false; face(); say(s); };
    const say = s => { $(".tt-mix").textContent = s; };
    // 숨은 조절값(#tt-knobs)이 곧 재생·내보내기 소리다. 왼쪽 트랙 칸과 조정 칸, AI 대화가 모두 이 값을 바꾼다
    const knob = (k, i) => document.querySelector(`#tt-${k}-${i} input[type=${k === "gain" || k === "pan" ? "number" : "checkbox"}]`);
    const setting = i => { const n = k => +(knob(k, i) || {}).value || 0, b = k => !!(knob(k, i) || {}).checked; return [n("gain"), n("pan"), b("mute"), b("solo")]; };
    const voices = Object.fromEntries(Object.entries(conf.voices).filter(([t]) => conf.tracks.includes(t)));  // 악기로 다시 연주하는 트랙 {트랙: 악기}
    let told = JSON.stringify(voices);  // PC가 알고 있는 값
    // 소리 나는 시간 가운데 음표가 있는 비율. 나머지 시간에는 원래 소리가 나온다
    const cover = lanes.map(l => {
      const pk = D.peaks[l.t] || [], step = D.seconds / pk.length; let all = 0, hit = 0;
      pk.forEach((v, i) => { if (v < 1) return; all++; const t = (i + 0.5) * step; if (l.ns.some(n => n.s <= t && t <= n.e)) hit++; });
      return all ? Math.round(100 * hit / all) : 0;
    });
    const mixes = {};
    let turn = 0;
    const refresh = async () => {
      if (!root.isConnected) return;
      const set = Object.fromEntries(conf.tracks.map((t, i) => [t, [...setting(i), voices[t] || ""]])), key = JSON.stringify(conf.tracks.map(t => set[t])), my = ++turn;
      const solo = conf.tracks.filter(t => set[t][3]), on = solo.length ? solo : conf.tracks.filter(t => !set[t][2]);
      heard = new Set(on);
      show(solo.length);
      draw(); say("");
      if (!on.length) { au.pause(); return fail("모든 트랙이 꺼져 있어요."); }
      if (on.length === conf.tracks.length && on.every(t => !set[t][0] && !set[t][1] && !set[t][4]) && told === JSON.stringify(voices)) return load(conf.mix);
      if (!mixes[key]) {
        wait();
        await new Promise(r => setTimeout(r, 350));  // 막대를 끄는 동안에는 기다린다
        if (my !== turn) return;
        const ask = document.querySelector("#tt-mix-ask textarea, #tt-mix-ask input"), out = document.querySelector("#tt-mix-out textarea, #tt-mix-out input");
        if (!ask || !out) return fail("소리를 바꾸려면 새로고침해 주세요.");
        say(on.some(t => set[t][4]) ? "악기로 연주해서 섞는 중…" : "바뀐 볼륨으로 섞는 중…");
        ask.value = JSON.stringify({ dir: conf.dir, set, key, n: Date.now() }); ask.dispatchEvent(new Event("input", { bubbles: true }));
        for (let i = 0; i < 300 && !mixes[key]; i++) {
          await new Promise(r => setTimeout(r, 200));
          if (my !== turn || !root.isConnected) return;  // 그사이 또 바꿨다
          let r; try { r = JSON.parse(out.value); } catch (e) { continue; }
          if (r.dir === conf.dir && r.key === key) { if (r.error) return fail(r.error); mixes[key] = r.url; told = JSON.stringify(Object.fromEntries(Object.entries(voices))); }
        }
        if (!mixes[key]) return fail("섞지 못했어요. 다시 눌러 주세요.");
      }
      say(""); load(mixes[key]);
    };
    window.ttMix = refresh;
    // 왼쪽 트랙 칸: 이름을 누를 때마다 고르거나 푼다(여러 개 가능). 끄기·이것만 = 듣기
    const chosen = new Set((window.ttView && window.ttView.dir === conf.dir && window.ttView.chosen || []).filter(t => conf.tracks.includes(t)));
    const CAP = { gain: [-30, 12], pan: [-1, 1] };
    let base = null;  // 여러 트랙을 함께 바꿀 때의 출발값. 서로의 차이를 지키려고 바뀐 만큼만 더한다
    const ids = () => conf.tracks.map((t, i) => i).filter(i => chosen.has(conf.tracks[i]));
    const heads = lanes.map((l, i) => {
      const h = document.createElement("div"); h.className = "tt-head1"; h.style.cssText = `height:${l.h}px;--c:${l.c}`;
      h.innerHTML = '<button class="tt-nm" role="checkbox"></button><div><button data-k="mute">끄기</button><button data-k="solo">이것만</button></div>';
      const [nm, mute, solo] = h.querySelectorAll("button");
      nm.textContent = l.label; nm.title = (conf.titles || {})[l.t] || l.label;
      const toggle = () => { chosen.has(l.t) ? chosen.delete(l.t) : chosen.add(l.t); choose(); };
      nm.onclick = toggle;
      [mute, solo].forEach(b => { b.setAttribute("aria-label", l.label + " " + b.textContent); b.onclick = () => { knob(b.dataset.k, i)?.click(); setTimeout(refresh); }; });
      $(".tt-heads").append(h);
      return { h, nm, mute, solo };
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
      root.querySelectorAll(".tt-adjust label, .tt-adjust button").forEach(e => { e.hidden = !on.length; }); $('[data-a="merge"]').hidden = on.length < 2;
      const can = on.filter(i => lanes[i].ns.length && !lanes[i].drum), sel = $('[data-k="voice"]');
      $(".tt-voice").hidden = !can.length;
      if (can.length) sel.value = can.every(i => (voices[conf.tracks[i]] || "") === (voices[conf.tracks[can[0]]] || "")) ? voices[conf.tracks[can[0]]] || "" : "";
      const made = can.filter(i => voices[conf.tracks[i]]);
      $(".tt-cover").textContent = made.length ? made.map(i => `${lanes[i].label}: 소리 나는 시간의 ${cover[i]}%에 음표가 있어요`).join(" · ") + ". 음표가 없는 시간에는 원래 소리가 나와요."
        : on.length && !can.length && !on.some(i => lanes[i].drum) ? "음표가 없는 트랙이라 악기로 바꿀 수 없어요." : "";
      if (on.length) Object.keys(at).forEach(k => inputs(k).forEach(n => { if (n !== document.activeElement || n.type === "range") n.value = setting(on[0])[at[k]]; }));
    };
    [["", "원래 소리 그대로"], ...Object.entries(conf.kinds)].forEach(([v, n]) => { const o = document.createElement("option"); o.value = v; o.textContent = n; $('[data-k="voice"]').append(o); });
    $('[data-k="voice"]').onchange = e => {
      ids().filter(i => lanes[i].ns.length && !lanes[i].drum).forEach(i => { if (e.target.value) voices[conf.tracks[i]] = e.target.value; else delete voices[conf.tracks[i]]; });
      refresh();
    };
    // 트랙 하나만 고르면 그 줄을 크게 펼쳐 건반 한 칸씩 고칠 수 있게 한다
    const unfold = () => {
      const on = ids(), one = on.length === 1 && lanes[on[0]].ns.length ? on[0] : -1;
      let same = true;
      lanes.forEach((l, i) => { const h = i === one ? Math.max(l.low, 22 + (l.hi - l.lo + 1) * (l.drum ? 14 : small ? 9 : 10)) : l.low; if (h !== l.h) same = false; l.h = h; heads[i].h.style.height = h + "px"; });
      if (same) return;
      stack(); roll.style.height = H + 16 + "px"; size();
    };
    const choose = () => {
      unfold(); base = null; show(conf.tracks.some((_, i) => setting(i)[3])); keep();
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
    root.querySelectorAll(".tt-adjust input").forEach(n => {
      n.addEventListener("input", () => n.value !== "" && adjust(n.dataset.k, +n.value));
      n.addEventListener("change", () => { base = null; });
      n.addEventListener("blur", () => { base = null; show(conf.tracks.some((_, i) => setting(i)[3])); });
    });
    conf.to.forEach(k => { const o = document.createElement("option"); o.value = k; o.textContent = (conf.labels[k] || k) + "(으)로"; $(".tt-pick select").append(o); });
    root.classList.toggle("tt-plain", !D.notes.length);  // 음표가 없으면 음표 단추를 감춘다
    $('[data-a="fixed"]').hidden = !fixed; $('[data-a="undo"]').hidden = !conf.undo; $('[data-a="redo"]').hidden = !conf.redo;
    let frame = 0;
    const run = () => {
      if (!root.isConnected) { au.pause(); return; }
      const x = au.currentTime * px, w = roll.clientWidth;
      if (scrub !== null) { draw(); now(); frame = au.paused ? 0 : requestAnimationFrame(run); return; }
      const seen = x >= roll.scrollLeft && x <= roll.scrollLeft + w * 0.8;
      if (seen) follow = true; else if (follow) roll.scrollLeft = x - w * 0.2;  // 듣는 중에 다른 곳을 보러 넘기면 끌고 오지 않는다
      draw(); now(); frame = au.paused ? 0 : requestAnimationFrame(run);
    };
    au.onplay = () => { face(); document.querySelectorAll("audio").forEach(o => o !== au && o.pause()); if (!frame) run(); };
    au.onended = () => does.stop();
    // 다른 탭으로 가거나 다른 곡을 열면 멈춘다(그 화면에는 멈출 단추가 없다). 폰 화면을 끈 것은 해당하지 않는다
    au.ontimeupdate = () => { if (!root.isConnected || !root.offsetParent) au.pause(); };
    au.onpause = face;
    const zoom = (k, at = roll.clientWidth / 2) => {  // at: 그대로 둘 화면 위치
      const t = (roll.scrollLeft + at) / px;
      px = Math.min(Math.max(px * k, Math.min(roll.clientWidth / D.seconds, 6)), 400); size(); roll.scrollLeft = t * px - at; draw();
    };
    const seek = t => { au.currentTime = Math.min(Math.max(t, 0), D.seconds); follow = true; draw(); now(); };
    const type = (n, v) => { n.value = v; n.dispatchEvent(new Event("input", { bubbles: true })); n.dispatchEvent(new Event("blur")); };
    const does = {
      play() { follow = true; if (mixing) { hold = !hold; face(); } else au.paused ? go() : au.pause(); },
      stop() { hold = false; au.pause(); face(); seek(0); roll.scrollLeft = 0; keep(); },
      in() { zoom(1.6); }, out() { zoom(1 / 1.6); }, fit() { px = roll.clientWidth / D.seconds; size(); roll.scrollLeft = 0; },
      box(b) { boxing = !boxing; b.setAttribute("aria-pressed", boxing); roll.classList.toggle("tt-boxing", boxing); },
      easy(b) { easy = !easy; b.textContent = easy ? "화음: 기본" : "화음: 자세히"; draw(); now(); },
      fixed() { D.notes.forEach((n, i) => n.f && picked.add(i)); tell(); },
      maybe(b) { hints = !hints; b.setAttribute("aria-pressed", hints); draw(); },
      clear() { picked.clear(); tell(); },
      pickall() { const every = chosen.size === lanes.length; chosen.clear(); if (!every) conf.tracks.forEach(t => chosen.add(t)); choose(); },
      all() { conf.tracks.forEach((_, i) => { const x = knob("solo", i); if (x && x.checked) x.click(); }); setTimeout(refresh); },
      zero() { ids().forEach(i => { ["gain", "pan"].forEach(k => knob(k, i) && type(knob(k, i), "0")); delete voices[conf.tracks[i]]; }); base = null; refresh(); },
      same() { const k = new Set([...picked].map(i => D.notes[i].t + "|" + D.notes[i].p)); D.notes.forEach((n, i) => k.has(n.t + "|" + n.p) && picked.add(i)); tell(); },
      move() { act("move", $(".tt-pick select").value); }, erase() { act("erase"); }, back() { act("back"); },
      undo() { if (conf.undo === "merge") join("undo"); else if (conf.undo) act("undo"); }, redo() { if (conf.redo) act("redo"); }, clean() { act("clean"); },
      merge() { join("merge", ids().map(i => conf.tracks[i])); },
      up() { edit({ up: 1 }); }, down() { edit({ up: -1 }); }, left() { edit({ later: -step() }); }, right() { edit({ later: step() }); },
      longer() { edit({ longer: step() }); }, shorter() { edit({ longer: -step() }); }, louder() { edit({ louder: 3 }); }, softer() { edit({ louder: -3 }); },
      snap() { edit({ snap: +$("[data-snap]").value }); },
      add(b) { adding = !adding; b.setAttribute("aria-pressed", adding); roll.classList.toggle("tt-adding", adding); $(".tt-hint").textContent = adding ? "넣을 자리를 누르세요. 그 트랙에서 뽑은 소리로 넣어요." : ""; },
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
    root.addEventListener("click", e => { const b = e.target.closest("[data-a]"); if (b && does[b.dataset.a]) does[b.dataset.a](b); });
    roll.addEventListener("keydown", e => {
      const k = e.key, cmd = e.ctrlKey || e.metaKey, z = cmd && !e.shiftKey && k.toLowerCase() === "z", y = cmd && (k.toLowerCase() === "y" || e.shiftKey && k.toLowerCase() === "z");
      const f = z ? does.undo : y ? does.redo : e.ctrlKey || e.metaKey || e.altKey ? null : { " ": does.play, Escape: does.clear, "+": does.in, "=": does.in, "-": does.out,
        ArrowLeft: () => seek(au.currentTime - 2), ArrowRight: () => seek(au.currentTime + 2), Home: () => seek(0),
        ArrowUp: () => picked.size && does.up(), ArrowDown: () => picked.size && does.down(), Delete: () => picked.size && does.erase() }[k];
      if (f) { e.preventDefault(); f(); }
    });
    // 마우스는 그냥 끌면, 손가락은 '끌어서 고르기'를 켜고 끌면 네모 안의 음표가 모두 골라진다. 그냥 누르면 음표 하나 또는 재생 위치
    let down = null, dragged = false, grab = null;  // grab: 끌고 있는 음 {n, l, edge, x, y, dx, dy}
    const spot = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left + roll.scrollLeft, e.clientY - r.top]; };
    cv.addEventListener("pointerdown", e => {
      dragged = false; down = null;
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
      if (grab) {
        const p = spot(e);
        if (!dragged && Math.hypot(p[0] - grab.x, p[1] - grab.y) < 5) return;
        if (!dragged) { dragged = true; if (!picked.has(grab.n.id)) { picked.clear(); picked.add(grab.n.id); } }
        const u = (grab.l.h - 22) / (grab.l.hi - grab.l.lo + 1);
        grab.dx = (p[0] - grab.x) / px; grab.dy = grab.edge || grab.l.drum ? 0 : Math.round((grab.y - p[1]) / u);
        $(".tt-picked").textContent = grab.edge ? `길이 ${grab.dx >= 0 ? "+" : ""}${grab.dx.toFixed(2)}초` : `${grab.l.drum ? HITS[grab.n.p] : pitch(Math.min(Math.max(grab.n.p + grab.dy, 21), 108))} · ${grab.dx >= 0 ? "+" : ""}${grab.dx.toFixed(2)}초`;
        $(".tt-pick").hidden = false; draw(); return;
      }
      if (!down) { if (e.pointerType === "mouse") { const h = !adding && find(e), b = h && noteBox(h.l, h.n, 0); cv.style.cursor = !h ? "" : spot(e)[0] > b[0] + b[2] - Math.min(8, b[2] / 3) ? "ew-resize" : "grab"; } return; }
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
    cv.addEventListener("pointerup", e => grab ? put(true, e) : drop(true)); cv.addEventListener("pointercancel", e => grab ? put(false, e) : drop(false));
    // 고른 음 위에서 시작한 손가락은 화면을 넘기지 않는다
    cv.addEventListener("touchstart", e => { const t = e.touches[0]; if (e.touches.length === 1 && !boxing && !adding) { const h = find(t); if (h && picked.has(h.n.id)) e.preventDefault(); } }, { passive: false });
    // 재생 바나 위쪽 마디 줄을 끌면 재생 위치가 따라온다. 끌지 않고 누르기만 하면 그 자리를 누른 것과 같다
    [$(".tt-ruler"), $(".tt-line")].forEach(b => {
      let from = null, moved = false, side = 0;
      const place = e => { const r = roll.getBoundingClientRect(); scrub = Math.min(Math.max((e.clientX - r.left + roll.scrollLeft) / px, 0), D.seconds); draw(); now(); };
      const slide = e => {  // 화면 끝에 대고 있으면 그쪽으로 넘긴다
        clearInterval(side); const r = roll.getBoundingClientRect(), d = e.clientX > r.right - 28 ? 1 : e.clientX < r.left + 28 ? -1 : 0;
        if (d) side = setInterval(() => { if (scrub === null || !root.isConnected) return clearInterval(side); roll.scrollLeft += d * 10; place(e); }, 30);
      };
      b.addEventListener("pointerdown", e => {
        if (!e.isPrimary || e.button) return;
        e.stopPropagation(); from = e.clientX; moved = false; try { b.setPointerCapture(e.pointerId); } catch (_) { /* 이미 뗀 손가락 */ }
      });
      b.addEventListener("pointermove", e => {
        if (from === null || (!moved && Math.abs(e.clientX - from) < 4)) return;
        moved = true; place(e); slide(e);
      });
      const end = ok => e => {
        if (from === null) return;
        clearInterval(side); from = null; const t = scrub; scrub = null;
        if (!moved) { if (ok) hit(e); return; }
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
    function hit(e) {
      const [x, cy] = spot(e);
      if (adding) {
        const l = lanes.find(l => cy >= l.y && cy < l.y + l.h);
        if (!l || !l.ns.length) { $(".tt-hint").textContent = "음표가 있는 트랙에만 넣을 수 있어요."; return; }
        const u = (l.h - 22) / (l.hi - l.lo + 1), p = Math.min(Math.max(Math.round(l.hi - (cy - l.y - 18) / u + 0.5), l.lo), l.hi), i = D.beats.findIndex(t => t > x / px);
        const part = i > 0 ? (D.beats[i] - D.beats[i - 1]) / 4 : 0, at = part ? D.beats[i - 1] + Math.floor((x / px - D.beats[i - 1]) / part) * part : x / px;
        does.add($('[data-a="add"]')); act("add", l.t, { at: Math.max(at, 0), p, len: part ? part * 2 : 0.4 }); return;
      }
      const got = find(e), best = got && got.n;
      if (best) { picked.has(best.id) ? picked.delete(best.id) : picked.add(best.id); tell(); }
      else seek(x / px);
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
    au.src = conf.mix; unfold(); size(); refresh();
    if (old && old.dir === conf.dir) {
      roll.scrollLeft = old.x; au.currentTime = old.t;
      if (old.picked && old.from !== conf.rev) { old.picked.forEach(i => D.notes[i] && picked.add(i)); if (old.play) { if (mixing) hold = true; else go(); } }
    }
    root.addEventListener("pointerup", () => setTimeout(keep)); roll.addEventListener("scroll", keep);
    function keep() { const o = window.ttView, go = o && o.from === conf.rev ? { picked: o.picked, from: o.from, play: o.play } : {}; if (root.isConnected) window.ttView = { ...go, dir: conf.dir, px, easy, x: roll.scrollLeft, t: au.currentTime, chosen: [...chosen] }; }
    now(); tell();
  }
  const scan = () => document.querySelectorAll(".tt-score[data-conf]:not([data-on])").forEach(r => { r.dataset.on = 1; start(r); });
  new MutationObserver(scan).observe(document.documentElement, { childList: true, subtree: true });
  scan();
})();
