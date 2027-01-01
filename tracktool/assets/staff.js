// 오선 악보 보기 (docs/CLOUD_TASKS.md F3): notation.build()의 결과(JSON)를 SVG로 그린다. 라이브러리 없음.
// 보이는 줄(시스템)만 그려서 6,500음 곡도 폰에서 멈추지 않는다. 마디는 화면 너비에 맞춰 줄을 바꾼다.
// 쓰는 법: ttStaff.mount(상자, 모델, {time: () => 재생 초, seek: 초 => 옮기기, height: "70vh"})  — score.js의 "오선 악보"가 쓴다
// 재생 위치에 빨간 줄을 긋고 따라간다. 마디를 누르면 그 자리의 초로 seek를 부른다.
(() => {
  const SP = 8;  // 오선 한 칸(px). 모든 크기의 기준
  const INK = "#e5e7eb", DIM = "#9ca3af", HEADC = "#f9fafb";
  // notation.VALUES와 같은 값: [칸 수, 종류, 점 수, 셋잇단]
  const VALUES = [[96, "whole", 0, 0], [72, "half", 1, 0], [48, "half", 0, 0], [36, "quarter", 1, 0], [24, "quarter", 0, 0],
    [18, "eighth", 1, 0], [16, "quarter", 0, 1], [12, "eighth", 0, 0], [9, "16th", 1, 0], [8, "eighth", 0, 1],
    [6, "16th", 0, 0], [4, "16th", 0, 1], [3, "32nd", 0, 0], [2, "32nd", 0, 1]];
  const FLAGS = { eighth: 1, "16th": 2, "32nd": 3 };
  const SHARP = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"], SHARP_ALT = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0];
  const FLAT = ["C", "D", "D", "E", "E", "F", "G", "G", "A", "A", "B", "B"], FLAT_ALT = [0, -1, 0, -1, 0, 0, -1, 0, -1, 0, -1, 0];
  const STEPI = { C: 0, D: 1, E: 2, F: 3, G: 4, A: 5, B: 6 };
  // notation.GM_DRUMS의 (적는 음, 옥타브, 머리, 손1/발2)
  const DRUM = { 35: ["E", 4, "normal", 2], 36: ["F", 4, "normal", 2], 37: ["C", 5, "x", 1], 38: ["C", 5, "normal", 1], 39: ["C", 5, "x", 1],
    40: ["C", 5, "normal", 1], 41: ["G", 4, "normal", 1], 42: ["G", 5, "x", 1], 43: ["A", 4, "normal", 1], 44: ["D", 4, "x", 2],
    45: ["D", 5, "normal", 1], 46: ["G", 5, "circle-x", 1], 47: ["D", 5, "normal", 1], 48: ["E", 5, "normal", 1], 49: ["A", 5, "x", 1],
    50: ["E", 5, "normal", 1], 51: ["F", 5, "x", 1], 52: ["B", 5, "x", 1], 53: ["F", 5, "diamond", 1], 54: ["E", 5, "x", 1],
    55: ["B", 5, "x", 1], 56: ["E", 5, "triangle", 1], 57: ["B", 5, "x", 1], 59: ["F", 5, "x", 1] };
  const OTHER = ["C", 5, "normal", 1];
  // 조표 자리(높은음자리표의 단 위치. 낮은음자리표는 14를 뺀다)
  const KEY_SHARPS = [38, 35, 39, 36, 33, 37, 34], KEY_FLATS = [34, 37, 33, 36, 32, 35, 31];
  const SHARP_ORDER = "FCGDAEB", FLAT_ORDER = "BEADGCF";

  const memo = new Map();
  function split(n) {  // notation.split_value와 같다: 가장 적은 개수, 같으면 셋잇단이 적은 쪽
    if (n <= 0) return [];
    if (memo.has(n)) return memo.get(n);
    let best = null, bs = null;
    for (const v of VALUES) {
      if (v[0] > n) continue;
      const rest = split(n - v[0]);
      if (n - v[0] && !rest.length) continue;
      const cand = [v, ...rest], sc = [cand.length, cand.reduce((a, x) => a + x[3], 0)];
      if (!best || sc[0] < bs[0] || (sc[0] === bs[0] && sc[1] < bs[1])) { best = cand; bs = sc; }
    }
    memo.set(n, best || []);
    return best || [];
  }
  function splitAt(t, n) {  // notation.split_at와 같다: 셋잇단 자리에서 시작하거나 끝나면 박과 반 박에서 끊는다
    const e = t + n, off = x => x % 3 !== 0;
    if (n <= 0 || !(off(t) || off(e))) return split(n);
    const cut = off(t) ? (Math.floor(t / 24) + 1) * 24 : Math.floor(e / 24) * 24;
    if (t < cut && cut < e) return [...splitAt(t, cut - t), ...splitAt(cut, e - cut)];
    if (t % 8 || e % 8) {
      const h = (Math.floor(t / 12) + 1) * 12;
      if (h < e) return [...splitAt(t, h - t), ...splitAt(h, e - h)];
    }
    return split(n);
  }
  const clefsOf = kind => kind === "keys" ? ["G", "F"] : kind === "bass" || kind === "low" ? ["F"] : kind === "drums" ? ["perc"] : ["G"];
  const shiftOf = kind => kind === "guitar" || kind === "bass" ? 12 : 0;
  // 높은음자리표: 아래 줄 E4(=30) ~ 위 줄 F5(=38). 낮은음자리표: G2(=18) ~ A3(=26). 타악기는 높은음자리표와 같은 자리
  const bottomOf = clef => clef === "F" ? 18 : 30;

  // ---------------------------------------------------------------- 1. 준비: 마디마다 성부별 사건(한 번만, O(음 수))
  function prep(model, only) {
    const M = model.measure, total = model.measures, DIV = model.divisions || 24;
    const fifths = (model.key && model.key[0]) || 0;
    const parts = model.parts.filter(p => p.notes.length && (!only || only.includes(p.track)));
    const bars = Array.from({ length: total }, () => ({ voices: [], cols: null }));
    parts.forEach((part, pi) => {
      const kind = part.kind, clefs = clefsOf(kind), shift = shiftOf(kind);
      part.clefs = clefs;
      const lanes = new Map();  // "단|성부" → [마디마다 [사건]]
      const chords = new Map();
      for (const n of part.notes) {
        const k = n.staff + "|" + n.voice + "|" + n.start + "|" + n.dur;
        if (!chords.has(k)) chords.set(k, { staff: n.staff, voice: n.voice, s: n.start, d: n.dur, ps: [] });
        chords.get(k).ps.push(n.p);
      }
      for (const c of chords.values()) {
        const lk = c.staff + "|" + c.voice;
        if (!lanes.has(lk)) lanes.set(lk, new Map());
        const lane = lanes.get(lk);
        let a = c.s; const e = c.s + c.d;
        while (a < e) {
          const m = Math.floor(a / M), b = Math.min(e, (m + 1) * M);
          if (m >= total) break;
          if (!lane.has(m)) lane.set(m, []);
          lane.get(m).push({ t: a - m * M, d: b - a, ps: c.ps, tieOut: b < e, tieIn: a > c.s });
          a = b;
        }
      }
      const staves = clefs.length;
      for (let m = 0; m < total; m++) {
        for (let st = 1; st <= staves; st++) {
          const mine = [...lanes.keys()].filter(k => +k.split("|")[0] === st).sort((x, y) => +x.split("|")[1] - +y.split("|")[1]);
          const busy = mine.filter(k => lanes.get(k).has(m));
          if (!busy.length) { bars[m].voices.push({ pi, staff: st, voice: 0, full: true, evs: [] }); continue; }
          busy.forEach((k, vi) => {
            const evs = lanes.get(k).get(m).sort((x, y) => x.t - y.t), out = [];
            let cur = 0;
            const push = (t, d, ps, tieIn, tieOut) => {
              const pieces = splitAt(t, d);
              let at = t;
              pieces.forEach((v, i) => {
                out.push({ t: at, d: v[0], type: v[1], dots: v[2], trip: v[3], ps, tieIn: ps && (tieIn || i > 0), tieOut: ps && (tieOut || i < pieces.length - 1) });
                at += v[0];
              });
            };
            for (const ev of evs) {
              if (ev.t > cur) push(cur, ev.t - cur, null);
              if (ev.t < cur) continue;  // 같은 성부 안에서 겹치는 음(정상이면 없다)은 건너뛴다
              push(ev.t, ev.d, ev.ps, ev.tieIn, ev.tieOut);
              cur = ev.t + ev.d;
            }
            if (cur < M) push(cur, M - cur, null);
            // 한 단에 성부가 둘 이상이면 첫 성부는 기둥 위, 나머지는 아래. 드럼은 손(1~4) 위, 발(5~) 아래
            const v = +k.split("|")[1];
            const dir = kind === "drums" ? (v < 5 ? -1 : 1) : busy.length > 1 ? (vi === 0 ? -1 : 1) : 0;
            bars[m].voices.push({ pi, staff: st, voice: v, dir, extra: vi > 0 && kind !== "drums", evs: out });
          });
        }
      }
      part.shift = shift;
    });
    // 음 자리 계산과 임시표: 마디 안에서 같은 단·같은 자리의 바뀐 표를 기억한다
    const keyAlt = {};
    if (fifths > 0) for (let i = 0; i < fifths; i++) keyAlt[SHARP_ORDER[i]] = 1;
    if (fifths < 0) for (let i = 0; i < -fifths; i++) keyAlt[FLAT_ORDER[i]] = -1;
    bars.forEach(bar => {
      const state = new Map(), colSet = new Set([0]);
      const evs = [];
      bar.voices.forEach(vc => vc.evs.forEach(ev => { ev.vc = vc; evs.push(ev); colSet.add(ev.t); }));
      evs.sort((a, b) => a.t - b.t);
      for (const ev of evs) {
        if (!ev.ps) continue;
        const part = parts[ev.vc.pi], drums = part.kind === "drums";
        ev.heads = ev.ps.map(p => {
          if (drums) { const g = DRUM[p] || OTHER; return { pos: g[1] * 7 + STEPI[g[0]], acc: null, head: g[2] }; }
          const w = p + part.shift, pc = ((w % 12) + 12) % 12, oct = Math.floor(w / 12) - 1;
          const [step, alt] = fifths < 0 ? [FLAT[pc], FLAT_ALT[pc]] : [SHARP[pc], SHARP_ALT[pc]];
          const pos = oct * 7 + STEPI[step], sk = ev.vc.staff + "|" + pos;
          const want = state.has(sk) ? state.get(sk) : (keyAlt[step] || 0);
          let acc = null;
          if (alt !== want && !ev.tieIn) acc = alt === 1 ? "sharp" : alt === -1 ? "flat" : "natural";
          if (!ev.tieIn) state.set(sk, alt);
          return { pos, acc, head: "normal" };
        }).sort((a, b) => a.pos - b.pos);
      }
      bar.cols = [...colSet].sort((a, b) => a - b);
      // 칸마다 최소 너비: 다음 칸까지의 길이(로그)와 임시표 자리
      const accAt = new Set(evs.filter(e => e.heads && e.heads.some(h => h.acc)).map(e => e.t));
      bar.colPad = bar.cols.map(t => accAt.has(t) ? SP * 1.2 : 0);
      bar.colW = bar.cols.map((t, i) => {
        const dn = (i + 1 < bar.cols.length ? bar.cols[i + 1] : M) - t;
        return SP * (1.3 + 1.1 * Math.log2(1 + dn / 6)) + bar.colPad[i];
      });
      bar.minW = SP * 1.4 + bar.colW.reduce((a, b) => a + b, 0);
    });
    // 단의 세로 자리(줄 하나 안에서). 기본은 덧줄 자리로 위아래 4칸 남짓. 곡에 아주 높거나 낮은 음이 있으면
    // 그 음(덧줄·머리)이 위아래 단이나 트랙 이름 줄에 닿지 않을 만큼 넓힌다. 모든 줄이 같은 높이라 곡 전체에서 가장 먼 음을 본다
    const ext = parts.map(p => p.clefs.map(() => ({ lo: 99, hi: -99 })));
    bars.forEach(bar => bar.voices.forEach(vc => vc.evs.forEach(ev => (ev.heads || []).forEach(h => {
      const e = ext[vc.pi][vc.staff - 1]; e.lo = Math.min(e.lo, h.pos); e.hi = Math.max(e.hi, h.pos);
    }))));
    const above = (pi, si) => { const e = ext[pi][si], b = bottomOf(parts[pi].clefs[si]); return e.hi > -99 ? Math.max(0, (e.hi - b - 8) * SP / 2 + SP) : 0; };
    const below = (pi, si) => { const e = ext[pi][si], b = bottomOf(parts[pi].clefs[si]); return e.lo < 99 ? Math.max(0, (b - e.lo) * SP / 2 + SP) : 0; };
    let y = 0, under = 0;
    const staffY = [];
    parts.forEach((part, pi) => {
      staffY[pi] = [];
      part.clefs.forEach((c, si) => {
        const usual = !pi && !si ? SP * 7 : si ? SP * 6.5 : SP * 8;
        y += Math.max(usual, under + above(pi, si) + (si ? 0 : SP * 3.8) + SP * 0.5);  // 3.8칸: 트랙 이름 줄
        staffY[pi][si] = y;
        y += SP * 4;
        under = below(pi, si);
      });
    });
    return { model, parts, bars, M, DIV, fifths, staffY, sysH: y + Math.max(SP * 4.5, under + SP * 0.5), total };
  }

  // ---------------------------------------------------------------- 2. 줄 바꿈(너비가 바뀔 때마다, O(마디 수))
  const LEFT = SP * 1.5;
  function headW(P, first) { return SP * 3.6 + Math.abs(P.fifths) * SP * 1.0 + (first ? SP * 3.0 : 0) + SP * 0.8; }
  function layout(P, width) {
    const W = Math.max(width, SP * 30) - SP * 1.5, systems = [];
    let m = 0;
    while (m < P.total) {
      const hw = headW(P, m === 0), list = [];
      let used = LEFT + hw;
      while (m < P.total && (!list.length || used + P.bars[m].minW <= W)) { used += P.bars[m].minW; list.push(m); m++; }
      systems.push({ ms: list, head: hw, used });
    }
    systems.forEach((s, i) => {
      const room = W - LEFT - s.head, need = s.used - LEFT - s.head;
      const last = i === systems.length - 1;
      const k = last && need < room * 0.7 ? 1 : room / need;  // 마지막 줄이 짧으면 늘이지 않는다
      let x = LEFT + s.head;
      s.x = []; s.w = [];
      s.ms.forEach(m => { const w = P.bars[m].minW * k; s.x.push(x); s.w.push(w); P.bars[m].sys = i; P.bars[m].k = k; P.bars[m].x0 = x; x += w; });
      s.end = x;
    });
    return systems;
  }
  // 마디 안의 칸 → x (선형 보간)
  function colXs(P, m) {
    const b = P.bars[m], xs = [];
    let x = b.x0 + SP * 0.6 * b.k;
    b.cols.forEach((t, i) => { xs.push(x + (b.colPad[i] + SP * 0.6) * b.k); x += b.colW[i] * b.k; });
    return xs;
  }

  // ---------------------------------------------------------------- 3. 초 ↔ 악보 자리(notation._beat_pos / _seconds와 같은 식)
  function beatPos(t, B) {
    if (B.length < 2) return t / 0.5;
    if (t < B[0]) return (t - B[0]) / (B[1] - B[0]);
    const n = B.length;
    if (t > B[n - 1]) return n - 1 + (t - B[n - 1]) / (B[n - 1] - B[n - 2]);
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (B[mid] <= t) lo = mid; else hi = mid; }
    return lo + (t - B[lo]) / ((B[hi] - B[lo]) || 1);
  }
  function seconds(pos, B) {
    if (B.length < 2) return pos * 0.5;
    const n = B.length;
    if (pos < 0) return B[0] + pos * (B[1] - B[0]);
    if (pos > n - 1) return B[n - 1] + (pos - n + 1) * (B[n - 1] - B[n - 2]);
    const i = Math.min(Math.floor(pos), n - 2);
    return B[i] + (pos - i) * (B[i + 1] - B[i]);
  }
  const tickOf = (P, t) => (beatPos(t, P.model.beats || []) - P.model.origin) * P.DIV;
  const secOf = (P, tick) => seconds(P.model.origin + tick / P.DIV, P.model.beats || []);
  // 재생 초 → {줄, x}. 마디 안에서는 칸 자리 사이를 선형으로
  function where(P, systems, t) {
    const tick = tickOf(P, t), m = Math.floor(tick / P.M);
    if (m < 0 || m >= P.total || P.bars[m].sys === undefined) return null;
    const b = P.bars[m], rel = tick - m * P.M, xs = colXs(P, m), ts = b.cols.concat([P.M]);
    const ends = xs.concat([b.x0 + systems[b.sys].w[systems[b.sys].ms.indexOf(m)]]);
    let i = 0;
    while (i + 1 < ts.length && ts[i + 1] <= rel) i++;
    const f = i + 1 < ts.length ? (rel - ts[i]) / (ts[i + 1] - ts[i]) : 0;
    return { sys: b.sys, x: ends[i] + f * (ends[Math.min(i + 1, ends.length - 1)] - ends[i]), m };
  }

  // ---------------------------------------------------------------- 4. 그리기(줄 하나 → SVG 문자열)
  const f1 = v => Math.round(v * 10) / 10;
  const line = (x1, y1, x2, y2, w = 1, c = INK) => `<line x1="${f1(x1)}" y1="${f1(y1)}" x2="${f1(x2)}" y2="${f1(y2)}" stroke="${c}" stroke-width="${w}"/>`;
  const path = (d, fill = "none", w = 0) => `<path d="${d}" fill="${fill}"${w ? ` stroke="${INK}" stroke-width="${w}"` : ""}/>`;
  const P2 = (x, y, pts) => pts.map((p, i) => (typeof p === "string" ? p : f1(x + p[0] * SP) + " " + f1(y + p[1] * SP)) + (i < pts.length - 1 ? " " : "")).join("");
  function clef(kind, x, top) {
    if (kind === "G") {  // 둘째 줄(G4)을 감는 모양 — 단순한 그림
      const y = top + SP * 3;
      return path(P2(x + SP * 1.2, y, ["M", [0.15, 0.9], "C", [-1.2, 0.9], [-1.1, -1.0], [0.25, -1.1], "C", [1.5, -1.2], [1.4, 0.7], [0.1, 0.6],
        "C", [-0.5, 0.55], [-0.5, -0.3], [0, -0.35], "M", [0.15, 0.9], "C", [1.0, -0.6], [-1.3, -1.6], [-0.9, -3.2], "C", [-0.7, -4.4], [0.5, -4.9], [0.5, -4.0],
        "C", [0.5, -3.0], [-0.6, -2.6], [-0.4, -1.2], "L", [0.4, 2.6], "C", [0.5, 3.4], [-0.5, 3.5], [-0.6, 2.9]]), "none", SP * 0.2);
    }
    if (kind === "F") {  // 넷째 줄(F3)에서 시작하는 갈고리와 두 점
      const y = top + SP;
      return `<circle cx="${f1(x + SP * 0.6)}" cy="${f1(y)}" r="${SP * 0.35}" fill="${INK}"/>` +
        path(P2(x, y, ["M", [0.4, 0], "C", [0.4, -1.1], [2.2, -1.3], [2.3, -0.1], "C", [2.4, 1.3], [1.2, 2.3], [0.2, 2.8]]), "none", SP * 0.25) +
        `<circle cx="${f1(x + SP * 2.9)}" cy="${f1(y - SP * 0.5)}" r="${SP * 0.18}" fill="${INK}"/><circle cx="${f1(x + SP * 2.9)}" cy="${f1(y + SP * 0.5)}" r="${SP * 0.18}" fill="${INK}"/>`;
    }
    return `<rect x="${f1(x + SP * 0.8)}" y="${f1(top + SP)}" width="${SP * 0.45}" height="${SP * 2}" fill="${INK}"/><rect x="${f1(x + SP * 1.6)}" y="${f1(top + SP)}" width="${SP * 0.45}" height="${SP * 2}" fill="${INK}"/>`;
  }
  function accidental(kind, x, y) {
    if (kind === "sharp") return line(x - SP * 0.25, y - SP * 1.1, x - SP * 0.25, y + SP * 1.2, 1) + line(x + SP * 0.25, y - SP * 1.2, x + SP * 0.25, y + SP * 1.1, 1) +
      line(x - SP * 0.55, y - SP * 0.25, x + SP * 0.55, y - SP * 0.45, SP * 0.28) + line(x - SP * 0.55, y + SP * 0.45, x + SP * 0.55, y + SP * 0.25, SP * 0.28);
    if (kind === "flat") return line(x - SP * 0.35, y - SP * 1.7, x - SP * 0.35, y + SP * 0.5, 1) +
      path(P2(x, y, ["M", [-0.35, 0.5], "C", [0.7, -0.1], [0.5, -0.8], [-0.35, -0.2]]), "none", SP * 0.2);
    return line(x - SP * 0.3, y - SP * 1.2, x - SP * 0.3, y + SP * 0.5, 1) + line(x + SP * 0.3, y - SP * 0.5, x + SP * 0.3, y + SP * 1.2, 1) +
      line(x - SP * 0.3, y + SP * 0.4, x + SP * 0.3, y + SP * 0.25, SP * 0.25) + line(x - SP * 0.3, y - SP * 0.25, x + SP * 0.3, y - SP * 0.4, SP * 0.25);
  }
  function head(kind, open, x, y) {
    const r = SP * 0.58;
    if (kind === "x" || kind === "circle-x") return line(x - r, y - r * 0.8, x + r, y + r * 0.8, 1.4) + line(x - r, y + r * 0.8, x + r, y - r * 0.8, 1.4) +
      (kind === "circle-x" ? `<circle cx="${f1(x)}" cy="${f1(y)}" r="${f1(r * 1.1)}" fill="none" stroke="${INK}"/>` : "");
    if (kind === "diamond") return path(`M${f1(x - r)} ${f1(y)}L${f1(x)} ${f1(y - r)}L${f1(x + r)} ${f1(y)}L${f1(x)} ${f1(y + r)}Z`, INK);
    if (kind === "triangle") return path(`M${f1(x - r)} ${f1(y + r * 0.8)}L${f1(x)} ${f1(y - r * 0.8)}L${f1(x + r)} ${f1(y + r * 0.8)}Z`, INK);
    return `<ellipse cx="${f1(x)}" cy="${f1(y)}" rx="${f1(r)}" ry="${f1(SP * 0.42)}" transform="rotate(-20 ${f1(x)} ${f1(y)})" ${open ? `fill="none" stroke="${HEADC}" stroke-width="1.3"` : `fill="${HEADC}"`}/>`;
  }
  function rest(type, x, top, full) {
    const mid = top + SP * 2;
    if (full || type === "whole") return `<rect x="${f1(x - SP * 0.6)}" y="${f1(top + SP)}" width="${SP * 1.2}" height="${SP * 0.5}" fill="${INK}"/>`;
    if (type === "half") return `<rect x="${f1(x - SP * 0.6)}" y="${f1(mid - SP * 0.5)}" width="${SP * 1.2}" height="${SP * 0.5}" fill="${INK}"/>`;
    if (type === "quarter") return path(P2(x, mid, ["M", [-0.3, -1.5], "L", [0.4, -0.6], "L", [-0.2, 0.1], "L", [0.4, 0.9], "C", [-0.3, 0.6], [-0.5, 1.2], [0, 1.5]]), "none", SP * 0.28);
    const n = FLAGS[type] || 1;
    let s = line(x + SP * 0.5, mid - SP, x - SP * 0.2, mid + SP * (0.4 + n * 0.5), 1.2);
    for (let i = 0; i < n; i++) s += `<circle cx="${f1(x - SP * 0.2 + i * SP * 0.15)}" cy="${f1(mid - SP * 0.7 + i * SP)}" r="${SP * 0.3}" fill="${INK}"/>`;
    return s;
  }

  function drawSystem(P, systems, si) {
    const S = systems[si], width = S.end + SP * 0.5, out = [];
    const firstStaff = P.staffY[0][0], lastPi = P.parts.length - 1;
    const lastStaff = P.staffY[lastPi][P.staffY[lastPi].length - 1] + SP * 4;
    // 오선, 이름, 머리(음자리표·조표·박자표)
    P.parts.forEach((part, pi) => {
      out.push(`<text x="${LEFT}" y="${f1(P.staffY[pi][0] - SP * 2.6)}" fill="${DIM}" font-size="${SP * 1.25}">${esc(part.name || part.track)}</text>`);
      part.clefs.forEach((c, k) => {
        const top = P.staffY[pi][k];
        for (let i = 0; i < 5; i++) out.push(line(LEFT, top + i * SP, S.end, top + i * SP, 0.8, DIM));
        out.push(clef(c, LEFT + SP * 0.4, top));
        let x = LEFT + SP * 3.8;
        if (c !== "perc" && P.fifths) {
          const ps = P.fifths > 0 ? KEY_SHARPS : KEY_FLATS, low = c === "F" ? 14 : 0;
          for (let i = 0; i < Math.abs(P.fifths); i++) { out.push(accidental(P.fifths > 0 ? "sharp" : "flat", x, top + (bottomOf(c) + 8 - ps[i] + low) * SP / 2)); x += SP; }
        }
        if (si === 0) {
          x += P.fifths ? SP * 0.6 : 0;
          const mt = P.model.meter;
          out.push(`<text x="${f1(x + SP * 0.9)}" y="${f1(top + SP * 1.85)}" fill="${INK}" font-size="${SP * 2.5}" font-weight="700" text-anchor="middle" font-family="serif">${mt}</text>`);
          out.push(`<text x="${f1(x + SP * 0.9)}" y="${f1(top + SP * 3.85)}" fill="${INK}" font-size="${SP * 2.5}" font-weight="700" text-anchor="middle" font-family="serif">4</text>`);
        }
      });
      if (part.clefs.length === 2) {  // 큰보표: 왼쪽 묶음 괄호
        const a = P.staffY[pi][0], b = P.staffY[pi][1] + SP * 4;
        out.push(path(`M${f1(LEFT - 2)} ${f1(a)}C${f1(LEFT - SP)} ${f1(a + SP)} ${f1(LEFT)} ${f1((a + b) / 2 - SP)} ${f1(LEFT - SP)} ${f1((a + b) / 2)}C${f1(LEFT)} ${f1((a + b) / 2 + SP)} ${f1(LEFT - SP)} ${f1(b - SP)} ${f1(LEFT - 2)} ${f1(b)}`, "none", 1.5));
      }
    });
    out.push(line(LEFT, firstStaff, LEFT, lastStaff, 1.2));
    out.push(`<text x="${LEFT}" y="${f1(SP * 1.3)}" fill="${DIM}" font-size="${SP * 1.2}">${S.ms[0] + 1}</text>`);
    // 마디
    S.ms.forEach((m, mi) => {
      const bar = P.bars[m], xs = colXs(P, m), endX = S.x[mi] + S.w[mi], at = new Map(bar.cols.map((t, i) => [t, xs[i]]));
      out.push(`<rect class="tt-m" data-m="${m}" x="${f1(S.x[mi])}" y="0" width="${f1(S.w[mi])}" height="${f1(P.sysH)}" fill="transparent"/>`);
      P.parts.forEach((part, pi) => {
        const a = P.staffY[pi][0], b = P.staffY[pi][part.clefs.length - 1] + SP * 4;
        const fin = m === P.total - 1;
        out.push(line(endX - (fin ? SP * 0.6 : 0), a, endX - (fin ? SP * 0.6 : 0), b, 1));
        if (fin) out.push(line(endX - SP * 0.2, a, endX - SP * 0.2, b, SP * 0.4));
      });
      for (const vc of bar.voices) {
        const part = P.parts[vc.pi], c = part.clefs[vc.staff - 1], top = P.staffY[vc.pi][vc.staff - 1], bot = bottomOf(c);
        const yOf = pos => top + (bot + 8 - pos) * SP / 2;
        if (vc.full) { out.push(rest("whole", S.x[mi] + S.w[mi] / 2, top, true)); continue; }
        const beams = [];  // 같은 박 안의 깃발 음표를 묶는다
        let group = [];
        const flush = () => { if (group.length > 1) beams.push(group); else if (group.length) group[0].flag = true; group = []; };
        for (const ev of vc.evs) {
          const x = at.get(ev.t);
          if (!ev.ps) {
            flush();
            if (vc.extra) continue;  // 같은 단의 둘째 성부부터는 쉼표를 그리지 않는다. 첫 성부의 음표 위에 겹쳐 읽을 수 없게 된다
            const ry = vc.dir < 0 ? top - SP : vc.dir > 0 ? top + SP : top;
            out.push(rest(ev.type, x, ry, false));
            if (ev.dots) out.push(`<circle cx="${f1(x + SP * 1.0)}" cy="${f1(ry + SP * 1.5)}" r="${SP * 0.2}" fill="${INK}"/>`);
            continue;
          }
          const hs = ev.heads, lo = hs[0].pos, hi = hs[hs.length - 1].pos;
          const dir = vc.dir || ((lo + hi) / 2 >= bot + 4 ? 1 : -1);  // -1 = 기둥 위
          ev.x = x; ev.dir = dir;
          // 덧줄
          for (let p = bot - 2; p >= lo; p -= 2) out.push(line(x - SP * 0.95, yOf(p), x + SP * 0.95, yOf(p), 1, DIM));
          for (let p = bot + 10; p <= hi; p += 2) out.push(line(x - SP * 0.95, yOf(p), x + SP * 0.95, yOf(p), 1, DIM));
          const open = ev.type === "whole" || ev.type === "half";
          // 점은 머리 오른쪽에. 2도로 붙은 머리가 오른쪽에 하나 더 있으면 그 너머에
          const dotX = x + SP * (dir < 0 && hs.some((h, i) => i && h.pos - hs[i - 1].pos === 1) ? 2.35 : 1.3);
          let prev = -99, side = false, accX = x - SP * 1.4;
          for (const h of hs) {
            side = h.pos - prev === 1 ? !side : false; prev = h.pos;  // 2도 붙은 음은 기둥 반대쪽으로
            const hx = x + (side ? (dir < 0 ? SP * 1.15 : -SP * 1.15) : 0), hy = yOf(h.pos);
            out.push(head(h.head, open, hx, hy));
            if (h.acc) { out.push(accidental(h.acc, accX, hy)); accX -= SP * 0.3; }
            if (ev.dots) out.push(`<circle cx="${f1(dotX)}" cy="${f1(hy - (h.pos % 2 === 0 ? SP / 2 : 0))}" r="${SP * 0.2}" fill="${HEADC}"/>`);
          }
          if (ev.type !== "whole") {
            const sx = x + (dir < 0 ? SP * 0.55 : -SP * 0.55);
            ev.sx = sx; ev.y0 = yOf(dir < 0 ? lo : hi); ev.y1 = yOf(dir < 0 ? hi : lo) + dir * SP * 3.5;
          }
          // 붙임줄: 다음 사건으로(줄 끝이면 오른쪽 끝까지)
          if (ev.tieOut) ev.tie = true;
          if (FLAGS[ev.type]) {
            const beat = Math.floor(ev.t / (ev.trip ? P.DIV : P.DIV));
            if (group.length && (Math.floor(group[0].t / P.DIV) !== beat || group[0].dir !== dir)) flush();
            group.push(ev);
          } else flush();
        }
        flush();
        // 기둥과 깃발
        for (const ev of vc.evs) {
          if (ev.sx === undefined) continue;
          if (ev.flag) {
            out.push(line(ev.sx, ev.y0, ev.sx, ev.y1, 1.1, HEADC));
            for (let i = 0; i < FLAGS[ev.type]; i++) {
              const y = ev.y1 - ev.dir * i * SP * 0.8;
              out.push(path(P2(ev.sx, y, ["M", [0, 0], "C", [0.2, -ev.dir * 1.0], [1.4, -ev.dir * 1.2], [0.9, -ev.dir * 2.4]]), "none", 1.2));
            }
          } else if (!beams.some(g => g.includes(ev))) out.push(line(ev.sx, ev.y0, ev.sx, ev.y1, 1.1, HEADC));
        }
        for (const g of beams) {  // 묶음: 처음과 끝 기둥 끝을 잇고, 사이 기둥을 그 선까지
          const d = g[0].dir, a = g[0], z = g[g.length - 1];
          const ext = d < 0 ? Math.min(...g.map(e => e.y1)) : Math.max(...g.map(e => e.y1));
          const slope = Math.max(-SP, Math.min(SP, (z.y1 - a.y1) / 2)), ya = ext - (d < 0 ? Math.max(0, slope) : Math.min(0, slope)), yz = ya + slope;
          const yAt = x => ya + (yz - ya) * (z.sx === a.sx ? 0 : (x - a.sx) / (z.sx - a.sx));
          for (const e of g) out.push(line(e.sx, e.y0, e.sx, yAt(e.sx), 1.1, HEADC));
          out.push(line(a.sx, ya, z.sx, yz, SP * 0.45, HEADC));
          for (let lev = 1; lev < 3; lev++) {  // 16분·32분의 둘째·셋째 묶음줄
            const off = -d * lev * SP * 0.75;
            g.forEach((e, i) => {
              if ((FLAGS[e.type] || 0) <= lev) return;
              const n = g[i + 1] && (FLAGS[g[i + 1].type] || 0) > lev ? g[i + 1] : null, p = g[i - 1] && (FLAGS[g[i - 1].type] || 0) > lev;
              if (n) out.push(line(e.sx, yAt(e.sx) + off, n.sx, yAt(n.sx) + off, SP * 0.45, HEADC));
              else if (!p) { const x2 = e.sx + (i ? -SP : SP); out.push(line(e.sx, yAt(e.sx) + off, x2, yAt(x2) + off, SP * 0.45, HEADC)); }
            });
          }
          g.forEach(e => { e.y1 = yAt(e.sx); });
        }
        // 셋잇단 표시 3: 이어지는 셋잇단 음표와 쉼표를 반 박이나 한 박씩 묶는다. 묶음줄이 그대로 그 셋이 아니면 괄호로 어디까지인지 보인다
        for (let i = 0; i < vc.evs.length; i++) {
          if (!vc.evs[i].trip) continue;
          const run = [];
          for (; i < vc.evs.length && vc.evs[i].trip; i++) {
            run.push(vc.evs[i]);
            if ((vc.evs[i].t + vc.evs[i].d) % (P.DIV / 2) === 0) break;
          }
          const ns = run.filter(e => e.sx !== undefined);
          if (!ns.length) continue;
          const xa = at.get(run[0].t), xz = at.get(run[run.length - 1].t), d = ns[0].dir, mid = (xa + xz) / 2, quiet = ns.length < run.length;  // 쉼표가 끼면 오선 밖에
          const y = d < 0 ? Math.min(...ns.map(e => e.y1), quiet ? top : 1e9) - SP * 0.7 : Math.max(...ns.map(e => e.y1), quiet ? top + SP * 4 : -1e9) + SP * 1.6;
          out.push(`<text x="${f1(mid)}" y="${f1(y)}" fill="${INK}" font-size="${SP * 1.3}" text-anchor="middle" font-style="italic">3</text>`);
          if (run.length > 1 && !beams.some(g => g.length === run.length && g[0] === run[0])) {
            const l = y - SP * 0.45, k = -d * SP * 0.5, x1 = xa - SP * 0.7, x2 = xz + SP * 0.9;
            out.push(path(`M${f1(x1)} ${f1(l + k)}V${f1(l)}H${f1(mid - SP * 0.7)}M${f1(mid + SP * 0.7)} ${f1(l)}H${f1(x2)}V${f1(l + k)}`, "none", 0.8));
          }
        }
        // 붙임줄
        vc.evs.forEach((ev, i) => {
          if (!ev.tie) return;
          const nx = vc.evs[i + 1] && vc.evs[i + 1].x !== undefined ? vc.evs[i + 1].x : endX + SP * 0.6;
          for (const h of ev.heads) {
            const y = yOf(h.pos) + (ev.dir < 0 ? SP * 0.7 : -SP * 0.7), dy = ev.dir < 0 ? SP * 0.8 : -SP * 0.8;
            out.push(path(`M${f1(ev.x + SP * 0.6)} ${f1(y)}Q${f1((ev.x + nx) / 2)} ${f1(y + dy)} ${f1(nx - SP * 0.6)} ${f1(y)}`, "none", 1));
          }
        });
        for (const ev of vc.evs) delete ev.sx, delete ev.flag, delete ev.x, delete ev.tie;
      }
    });
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${f1(width)}" height="${f1(P.sysH)}" viewBox="0 0 ${f1(width)} ${f1(P.sysH)}" style="display:block;overflow:visible">${out.join("")}</svg>`;
  }
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // ---------------------------------------------------------------- 5. 화면: 보이는 줄만 붙이고, 재생 위치를 따라간다
  function mount(host, model, opts = {}) {
    const P = prep(model, opts.parts);
    const box = document.createElement("div");
    box.className = "tt-staff-view";
    box.style.cssText = `position:relative;overflow-y:auto;overflow-x:hidden;height:${opts.height || "70vh"};background:#111827;border-radius:6px;touch-action:pan-y`;
    const space = document.createElement("div"), head = document.createElement("div");
    space.style.cssText = "position:relative;width:100%";
    head.style.cssText = "position:absolute;width:2px;background:#ef4444;pointer-events:none;display:none;z-index:2";
    space.appendChild(head); box.appendChild(space); host.replaceChildren(box);
    let systems = [], shown = new Map(), width = 0, follow = true, idle = 0, lastT = -1, frame = 0;
    const clock = opts.time || (() => 0);
    function relayout() {
      const w = box.clientWidth;
      if (!w || w === width) return;
      width = w; systems = layout(P, w);
      shown.forEach(n => n.remove()); shown = new Map();
      space.style.height = systems.length * P.sysH + "px";
      paint(); lastT = -1;
    }
    function paint() {
      const a = Math.max(0, Math.floor(box.scrollTop / P.sysH) - 1), b = Math.min(systems.length - 1, Math.floor((box.scrollTop + box.clientHeight) / P.sysH) + 1);
      shown.forEach((n, i) => { if (i < a || i > b) { n.remove(); shown.delete(i); } });
      for (let i = a; i <= b; i++) {
        if (shown.has(i)) continue;
        const n = document.createElement("div");
        n.style.cssText = `position:absolute;left:0;top:${i * P.sysH}px`;
        n.innerHTML = drawSystem(P, systems, i);
        space.appendChild(n); shown.set(i, n);
      }
    }
    function tick() {
      if (!box.isConnected) return;
      frame = requestAnimationFrame(tick);
      const t = +clock() || 0;
      if (t === lastT || !systems.length) return;
      lastT = t;
      const w = where(P, systems, t);
      if (!w) { head.style.display = "none"; return; }
      Object.assign(head.style, { display: "block", left: f1(w.x) + "px", top: w.sys * P.sysH + SP + "px", height: P.sysH - SP * 2 + "px" });
      if (follow && Date.now() > idle) {
        const y = w.sys * P.sysH;
        if (y < box.scrollTop || y + P.sysH > box.scrollTop + box.clientHeight) box.scrollTop = y - SP;
      }
    }
    box.addEventListener("scroll", () => { requestAnimationFrame(paint); }, { passive: true });
    ["wheel", "touchmove"].forEach(e => box.addEventListener(e, () => { idle = Date.now() + 3000; }, { passive: true }));  // 손으로 넘기면 3초 동안 따라가지 않는다
    box.addEventListener("click", e => {
      const r = e.target.closest && e.target.closest(".tt-m");
      if (!r) return;
      const m = +r.dataset.m, rect = box.getBoundingClientRect(), x = e.clientX - rect.left, b = P.bars[m];
      const xs = colXs(P, m), i = Math.max(0, xs.findIndex((v, j) => j === xs.length - 1 || xs[j + 1] > x));
      const t = secOf(P, m * P.M + b.cols[i]);
      idle = 0; follow = true;
      if (opts.seek) opts.seek(Math.max(t, 0));
    });
    const eye = new ResizeObserver(() => box.isConnected ? relayout() : eye.disconnect());
    eye.observe(box); relayout(); tick();
    return { prep: P, get systems() { return systems; }, relayout, destroy() { cancelAnimationFrame(frame); eye.disconnect(); host.replaceChildren(); } };
  }

  const api = { prep, layout, drawSystem, where, secOf, tickOf, split, mount };
  if (typeof module !== "undefined" && module.exports) { module.exports = api; return; }
  window.ttStaff = api;
})();
