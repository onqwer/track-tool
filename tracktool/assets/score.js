// 노트 보기: 화음 줄 + 트랙별 음표·파형을 한 시간축에 그린다. 보이는 부분만 그려서 긴 곡도 폰에서 가볍다.
(() => {
  const COLORS = ["#f97316", "#38bdf8", "#a3e635", "#f472b6", "#facc15", "#a78bfa", "#34d399", "#fb7185", "#60a5fa", "#fbbf24",
    "#4ade80", "#e879f9", "#2dd4bf", "#fca5a5", "#93c5fd", "#d9f99d"];
  const HEAD = 46, NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const clock = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  const pitch = p => NAMES[p % 12] + (Math.floor(p / 12) - 1);

  async function start(root) {
    const conf = JSON.parse(root.dataset.conf);
    root.textContent = "노트를 불러오는 중…";
    let D;
    try { D = await (await fetch(conf.data)).json(); } catch (e) { root.textContent = "노트를 불러오지 못했어요. 새로고침해 주세요."; return; }
    root.innerHTML = '<div class="tt-chips"></div><div class="tt-mix" role="status"></div><div class="tt-bar"><button data-a="play">▶ 재생</button><button data-a="in">확대</button>' +
      '<button data-a="out">축소</button><button data-a="easy">화음: 기본</button><span class="tt-now"></span></div>' +
      '<div class="tt-roll" tabindex="0" aria-label="화음과 트랙별 음표"><canvas></canvas><div class="tt-space"></div></div>' +
      '<div class="tt-bar"><span class="tt-picked"></span><button data-a="same">같은 음 모두</button><button data-a="fixed">옮긴 음표 고르기</button><button data-a="maybe" aria-pressed="false">놓친 음 후보</button><button data-a="clear">선택 풀기</button>' +
      '<button data-a="from">여기부터 쓰기</button><button data-a="to">여기까지 쓰기</button></div>' +
      '<div class="tt-bar"><span class="tt-ex">🎯 소리 뽑기 예시:</span><button data-a="ex0">예시 시작</button>' +
      '<button data-a="want">여기까지 뽑을 소리</button><button data-a="other">여기까지 다른 소리</button></div>' +
      '<audio preload="none"></audio>';
    const $ = s => root.querySelector(s), roll = $(".tt-roll"), cv = $("canvas"), g = cv.getContext("2d"), au = $("audio");
    const lanes = D.tracks.map((t, i) => {
      const ns = D.notes.map((n, id) => ({ ...n, id })).filter(n => n.t === t), ps = ns.map(n => n.p), may = (D.maybe || []).filter(n => n.t === t);
      let lo = Math.min(...ps, 200) - 1, hi = Math.max(...ps, 0) + 1;
      if (!ps.length) { lo = 60; hi = 72; }
      while (hi - lo < 14) { hi++; lo--; }
      return { t, ns, may: may.filter(n => n.p >= lo && n.p <= hi), lo, hi, h: ns.length ? 92 : 44, c: COLORS[i % COLORS.length], label: conf.labels[t] || t };
    });
    let y = HEAD;
    lanes.forEach(l => { l.y = y; y += l.h; });
    const H = y, picked = new Set();
    const fixed = D.notes.filter(n => n.f).length;
    let hints = false, exFrom = null;  // 예시를 시작한 때
    const field = k => document.querySelector(`#tt-ex-${k} textarea, #tt-ex-${k} input`);
    const at = s => { const m = /^\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*$/.exec(s); return m ? (+m[1] || 0) * 60 + +m[2] : NaN; };
    const spans = k => ((field(k) || {}).value || "").split(/[,\n]/).map(p => p.split(/[-~]/).map(at)).filter(p => p.length === 2 && p[1] > p[0]);
    const fine = t => Math.floor(t / 60) + ":" + (t % 60).toFixed(1).padStart(4, "0");
    let px = root.clientWidth < 600 ? 50 : 70, easy = true, playing = [];
    $(".tt-space").style.height = "0";
    roll.style.height = H + 16 + "px";

    const size = () => {
      if (!$(".tt-space")) return;  // 새 노트로 바뀌어 지워진 화면
      const w = roll.clientWidth, r = window.devicePixelRatio || 1;
      cv.width = w * r; cv.height = H * r; cv.style.width = w + "px"; cv.style.height = H + "px";
      $(".tt-space").style.width = Math.max(D.seconds * px, w) + "px";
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
        g.fillStyle = "#374151"; g.fillRect(0, l.y, w, 1);
        const pk = D.peaks[l.t], step = D.seconds / pk.length, m = l.y + 9 + l.h / 2;
        g.fillStyle = l.c; g.globalAlpha = l.ns.length ? 0.18 : 0.6;
        for (let i = Math.max(Math.floor(a / step), 0); i < pk.length && i * step < b; i++) {
          const v = pk[i] / 100 * (l.h - 22); g.fillRect(i * step * px - x0, m - v / 2, Math.max(step * px - 0.5, 1), Math.max(v, 0.5));
        }
        g.globalAlpha = 0.6; g.strokeStyle = "#e5e7eb"; g.lineWidth = 1;
        if (hints) l.may.forEach(n => { if (n.e >= a && n.s <= b) g.strokeRect(...noteBox(l, n, x0)); });
        g.globalAlpha = 1;
        l.ns.forEach(n => {
          if (n.e < a || n.s > b) return;
          const [x, ny, nw, nh] = noteBox(l, n, x0), on = picked.has(n.id);
          g.globalAlpha = on ? 1 : 0.55 + 0.45 * Math.min(n.v, 1); g.fillStyle = on ? "#ffffff" : l.c; g.fillRect(x, ny, nw, nh);
          if (n.f) { g.globalAlpha = 1; g.fillStyle = lanes.find(o => o.t === n.f)?.c || "#ffffff"; g.fillRect(x, ny - 1, 3, nh + 2); }  // 왼쪽 끝에 원래 트랙의 색
          if (on) { g.strokeStyle = l.c; g.lineWidth = 2; g.strokeRect(x - 1, ny - 1, nw + 2, nh + 2); }
        });
        g.globalAlpha = 1; g.font = "11px sans-serif";
        const tw = g.measureText(l.label).width;
        g.fillStyle = "#111827cc"; g.fillRect(0, l.y + 1, tw + 10, 16); g.fillStyle = l.c; g.fillText(l.label, 5, l.y + 13);
      });
      const num = s => parseFloat((document.querySelector(s + " input") || {}).value) || 0, s0 = num("#tt-start"), e0 = num("#tt-end");
      g.fillStyle = "#000000a0";  // 내보내지 않는 구간은 어둡게
      if (s0 > a) g.fillRect(0, 0, s0 * px - x0, H);
      if (e0 > 0 && e0 < b) g.fillRect(Math.max(e0 * px - x0, 0), 0, w, H);
      [["want", "#22c55e55"], ["other", "#ef444455"]].forEach(([k, c]) => { g.fillStyle = c; spans(k).forEach(([s, e]) => g.fillRect(s * px - x0, 0, (e - s) * px, H)); });
      if (exFrom !== null) { g.fillStyle = "#22c55e"; g.fillRect(exFrom * px - x0, 0, 2, H); }
      const x = au.currentTime * px - x0; g.fillStyle = "#f87171"; g.fillRect(x, 0, 2, H);
    }
    const now = () => {
      const t = au.currentTime, c = (easy ? D.easy : D.chords).find(c => c.s <= t && t < c.e);
      $(".tt-now").textContent = clock(t) + " / " + clock(D.seconds) + (c ? " · " + c.n : "");
    };
    const tell = () => {
      const ids = [...picked], n = ids.length && D.notes[ids[ids.length - 1]];
      $(".tt-picked").textContent = n ? `음표 ${ids.length}개 고름 · ${conf.labels[n.t] || n.t} ${pitch(n.p)} (${clock(n.s)})${n.f ? ` · 원래 ${conf.labels[n.f] || n.f}에 있던 음` : ""}` :
        "음표를 누르면 골라져요. 여러 개도 됩니다." + (fixed ? ` 틀린 자리에 있던 음표 ${fixed}개를 제 트랙으로 옮겼어요(왼쪽 끝 색 = 원래 트랙).` : "");
      const box = document.querySelector("#tt-note-sel textarea, #tt-note-sel input");
      if (box) { box.value = JSON.stringify(ids); box.dispatchEvent(new Event("input", { bubbles: true })); }
      draw();
    };
    const load = url => { const t = au.currentTime, was = !au.paused; au.src = url; au.currentTime = t; if (was) au.play(); };
    const mixes = {}, say = s => { $(".tt-mix").textContent = s; };
    let sel = new Set(), turn = 0;
    // 여러 트랙을 고르면 PC가 하나로 섞어 준다. 재생기 여러 개를 함께 돌리면 폰에서 서로 어긋나기 때문
    const listen = async keys => {
      sel = new Set(keys.filter(k => D.tracks.includes(k)));
      if (sel.size === D.tracks.length) sel.clear();
      const list = D.tracks.filter(k => sel.has(k)), key = JSON.stringify(list), my = ++turn;
      playing = list;
      root.querySelectorAll(".tt-chips button").forEach(b => b.setAttribute("aria-pressed", b.dataset.k ? sel.has(b.dataset.k) : !sel.size));
      say("");
      if (list.length < 2) return load(conf.audio[list[0] || ""]);
      if (!mixes[key]) {
        const ask = document.querySelector("#tt-mix-ask textarea, #tt-mix-ask input"), out = document.querySelector("#tt-mix-out textarea, #tt-mix-out input");
        if (!ask || !out) return say("여러 트랙을 함께 들으려면 새로고침해 주세요.");
        say(`${list.length}개 트랙을 섞는 중…`);
        ask.value = JSON.stringify({ dir: conf.dir, keys: list, n: Date.now() }); ask.dispatchEvent(new Event("input", { bubbles: true }));
        for (let i = 0; i < 150 && !mixes[key]; i++) {
          await new Promise(r => setTimeout(r, 200));
          if (my !== turn) return;  // 그사이 다른 트랙을 골랐다
          let r; try { r = JSON.parse(out.value); } catch (e) { continue; }
          if (r.dir === conf.dir && JSON.stringify(r.keys) === key) { if (r.error) return say(r.error); mixes[key] = r.url; }
        }
        if (!mixes[key]) return say("섞지 못했어요. 다시 눌러 주세요.");
      }
      say(""); load(mixes[key]);
    };
    [["", "전체"], ...lanes.map(l => [l.t, l.label])].forEach(([k, label]) => {
      const b = document.createElement("button"); b.dataset.k = k; b.textContent = "🔊 " + label; b.onclick = () => listen(!k ? [] : sel.has(k) ? [...sel].filter(x => x !== k) : [...sel, k]);
      $(".tt-chips").append(b);
    });
    let frame = 0;
    const run = () => {
      if (!root.isConnected) { au.pause(); return; }
      const x = au.currentTime * px, w = roll.clientWidth;
      if (x < roll.scrollLeft || x > roll.scrollLeft + w * 0.8) roll.scrollLeft = x - w * 0.2;
      draw(); now(); frame = au.paused ? 0 : requestAnimationFrame(run);
    };
    au.onplay = () => { $('[data-a="play"]').textContent = "⏸ 멈춤"; document.querySelectorAll("audio").forEach(o => o !== au && o.pause()); if (!frame) run(); };
    au.onpause = () => { $('[data-a="play"]').textContent = "▶ 재생"; };
    root.addEventListener("click", e => {
      const a = e.target.dataset && e.target.dataset.a;
      if (a === "play") au.paused ? au.play() : au.pause();
      if (a === "in" || a === "out") {
        const mid = (roll.scrollLeft + roll.clientWidth / 2) / px;
        px = Math.min(Math.max(px * (a === "in" ? 1.6 : 1 / 1.6), 6), 400); size(); roll.scrollLeft = mid * px - roll.clientWidth / 2; draw();
      }
      if (a === "easy") { easy = !easy; e.target.textContent = easy ? "화음: 기본" : "화음: 자세히"; draw(); now(); }
      if (a === "fixed") { D.notes.forEach((n, i) => n.f && picked.add(i)); tell(); }
      if (a === "maybe") { hints = !hints; e.target.setAttribute("aria-pressed", hints); draw(); }
      if (a === "clear") { picked.clear(); tell(); }
      if (a === "from" || a === "to") {  // 지금 재생 위치를 '구간'의 시작·끝으로
        const n = document.querySelector(a === "from" ? "#tt-start input" : "#tt-end input");
        if (n) { n.value = au.currentTime.toFixed(2); n.dispatchEvent(new Event("input", { bubbles: true })); n.dispatchEvent(new Event("blur")); }
        draw();
      }
      if (a === "ex0") { exFrom = au.currentTime; $(".tt-ex").textContent = `🎯 ${fine(exFrom)}부터 — 끝날 때 오른쪽 버튼을 누르세요`; draw(); }
      if (a === "want" || a === "other") {
        const n = field(a), t = au.currentTime;
        if (exFrom === null || t <= exFrom) { $(".tt-ex").textContent = "🎯 먼저 '예시 시작'을 누르고 조금 뒤에 눌러 주세요."; return; }
        if (!n) { $(".tt-ex").textContent = "🎯 아래 '이 소리만 뽑기'를 펼친 뒤 눌러 주세요."; return; }
        { n.value = (n.value.trim() ? n.value.trim() + ", " : "") + fine(exFrom) + "-" + fine(t); n.dispatchEvent(new Event("input", { bubbles: true })); }
        $(".tt-ex").textContent = (a === "want" ? "🎯 뽑을 소리: " : "🎯 다른 소리: ") + fine(exFrom) + "-" + fine(t); exFrom = null; draw();
      }
      if (a === "same") { const k = new Set([...picked].map(i => D.notes[i].t + D.notes[i].p)); D.notes.forEach((n, i) => k.has(n.t + n.p) && picked.add(i)); tell(); }
    });
    cv.addEventListener("click", e => {
      const r = cv.getBoundingClientRect(), x = e.clientX - r.left, cy = e.clientY - r.top, x0 = roll.scrollLeft;
      const l = lanes.find(l => cy >= l.y && cy < l.y + l.h), pad = matchMedia("(pointer: coarse)").matches ? 9 : 3;
      let best = null, far = 1e9;
      if (l) l.ns.forEach(n => {
        const [nx, ny, nw, nh] = noteBox(l, n, x0), dx = Math.max(nx - x, 0, x - nx - nw), dy = Math.max(ny - cy, 0, cy - ny - nh);
        if (dx <= pad && dy <= pad && dx + dy < far) { far = dx + dy; best = n; }
      });
      if (best) { picked.has(best.id) ? picked.delete(best.id) : picked.add(best.id); tell(); }
      else { au.currentTime = (x + x0) / px; draw(); now(); }
    });
    roll.addEventListener("scroll", () => requestAnimationFrame(draw));
    new ResizeObserver(size).observe(roll);
    const old = window.ttView;  // 음표를 옮겨 다시 그려도 보던 자리를 지킨다
    if (old && old.dir === conf.dir) { px = old.px; easy = old.easy; }
    $('[data-a="easy"]').textContent = easy ? "화음: 기본" : "화음: 자세히";
    listen(old && old.dir === conf.dir ? old.k : []); size();
    if (old && old.dir === conf.dir) { roll.scrollLeft = old.x; au.currentTime = old.t; }
    root.addEventListener("pointerup", () => setTimeout(keep)); roll.addEventListener("scroll", keep);
    function keep() { if (root.isConnected) window.ttView = { dir: conf.dir, px, easy, x: roll.scrollLeft, t: au.currentTime, k: playing }; }
    now(); tell();
  }
  const scan = () => document.querySelectorAll(".tt-score[data-conf]:not([data-on])").forEach(r => { r.dataset.on = 1; start(r); });
  new MutationObserver(scan).observe(document.documentElement, { childList: true, subtree: true });
  scan();
})();
