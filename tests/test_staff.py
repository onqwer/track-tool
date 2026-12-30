"""F3 오선 악보(assets/staff.js) 시험: node로 staff.js의 계산과 그리기를 돌린다(브라우저 없이).

    python tests/test_staff.py

- 6,500음 곡: 준비(prep)·줄 바꿈(layout)·줄 하나 그리기 시간을 잰다. 화면에는 보이는 줄 2~4개만 붙으므로
  "줄 하나 그리기 × 4"가 한 번에 멈추는 시간의 위쪽 끝이다.
- 마디마다 성부별 길이 합 = 박자, 음 머리 수 = 음 조각 수, 폰(360px)에서 줄이 화면을 넘지 않음,
  재생 위치(초 → 줄·x)가 시간 순서대로 앞으로만 감, SVG가 잘 짜인 XML인지 본다.
- notation.py(F2, PR #13)가 있으면 그 build()로 만든 모델을 쓰고, 없으면 같은 모양의 모델을 여기서 만든다.
node가 없으면 건너뛴다.
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
JS = ROOT / "tracktool" / "assets" / "staff.js"

RUN = r"""
const S = require(process.argv[2]);
const model = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const now = () => Number(process.hrtime.bigint()) / 1e6;
const out = { timing: {}, checks: {} };
let t = now(); const P = S.prep(model); out.timing.prep_ms = now() - t;
const res = {};
for (const w of [360, 1280]) {
  t = now(); const sys = S.layout(P, w); const lay = now() - t;
  let worst = 0, sum = 0, maxW = 0; const svgs = [];
  for (let i = 0; i < sys.length; i++) {
    const a = now(); const s = S.drawSystem(P, sys, i); const d = now() - a;
    worst = Math.max(worst, d); sum += d; maxW = Math.max(maxW, sys[i].end);
    if (i < 3 || i === sys.length - 1) svgs.push(s);
  }
  // 재생 위치: 0.05초마다, 앞으로만 가야 한다
  const B = model.beats, end = B[B.length - 1];
  let back = 0, prev = null, hits = 0;
  for (let x = B[0]; x < end; x += 0.05) {
    const p = S.where(P, sys, x); if (!p) continue; hits++;
    if (prev && (p.sys < prev.sys || (p.sys === prev.sys && p.x < prev.x - 0.01))) back++;
    prev = p;
  }
  res[w] = { systems: sys.length, layout_ms: lay, draw_worst_ms: worst, draw_mean_ms: sum / sys.length, max_x: maxW, back, hits, svgs, sysH: P.sysH };
}
out.res = res;
// 마디마다 성부별 길이 합, 음 조각 수
let bad = 0, heads = 0, pieces = 0;
for (const bar of P.bars) for (const vc of bar.voices) {
  if (vc.full) continue;
  const s = vc.evs.reduce((a, e) => a + e.d, 0); if (s !== P.M) bad++;
  for (const e of vc.evs) if (e.ps) { pieces += e.ps.length; heads += e.heads.length; }
}
out.checks = { bad_measures: bad, heads, pieces, measures: P.total, parts: P.parts.length };
// 초 ↔ 칸 왕복
let worstRt = 0;
for (let k = 0; k < 200; k++) { const tick = k * 37; const sec = S.secOf(P, tick); worstRt = Math.max(worstRt, Math.abs(S.tickOf(P, sec) - tick)); }
out.checks.roundtrip_ticks = worstRt;
console.log(JSON.stringify(out));
"""


def song(n_target=6500, seed=1):
    """흔들리는 빠르기(약 116~124bpm), 8분 남짓. 건반(두 손)·기타·베이스·드럼·보컬, 셋잇단 구간도 조금."""
    rnd = random.Random(seed)
    beats, t = [], 0.3
    for i in range(1000):
        beats.append(round(t, 4))
        t += 60 / (120 + 8 * ((i // 32) % 2 * 2 - 1) * 0.5) + rnd.uniform(-0.012, 0.012)
    notes = []
    b = lambda x: beats[0] + x * (beats[1] - beats[0]) if x < 1 else beats[min(int(x), len(beats) - 2)] + (x - int(x)) * (beats[min(int(x), len(beats) - 2) + 1] - beats[min(int(x), len(beats) - 2)])
    for beat in range(0, 990):
        trip = (beat // 16) % 9 == 4
        for k in range(3 if trip else 2):  # 드럼: 하이햇 8분(셋잇단 구간은 셋잇단), 킥·스네어
            notes.append({"t": "drums", "s": b(beat + k / (3 if trip else 2)), "e": b(beat + k / (3 if trip else 2)) + 0.05, "p": 42, "v": 0.6})
        notes.append({"t": "drums", "s": b(beat), "e": b(beat) + 0.05, "p": 36 if beat % 2 == 0 else 38, "v": 0.9})
        root = [48, 53, 55, 50][(beat // 4) % 4]
        if beat % 2 == 0:
            notes.append({"t": "bass", "s": b(beat), "e": b(beat + 1.9), "p": root - 12, "v": 0.8})
        if beat % 4 == 0:
            for p in (root + 12, root + 16, root + 19):
                notes.append({"t": "piano", "s": b(beat), "e": b(beat + 3.9), "p": p, "v": 0.7})
            notes.append({"t": "piano", "s": b(beat), "e": b(beat + 3.9), "p": root, "v": 0.7})
        for k in range(2):
            notes.append({"t": "guitar", "s": b(beat + k / 2), "e": b(beat + k / 2 + 0.45), "p": root + 12 + rnd.choice([0, 4, 7, 12]), "v": 0.6})
        if (beat // 8) % 2 == 0:
            notes.append({"t": "vocals", "s": b(beat), "e": b(beat + rnd.choice([0.5, 1, 1.5])), "p": root + 24 + rnd.choice([0, 2, 3, 5, 7, 8, 10]), "v": 0.7})
    notes = notes[:n_target]
    return notes, beats


def model_for(notes, beats):
    try:
        from tracktool import notation  # F2(PR #13)
    except Exception:
        notation = None
    if notation is not None:
        return notation.build(notes, beats, bar=0, meter=4), "notation.build"
    # notation.py가 없을 때: 같은 모양의 아주 단순한 모델(16분 격자, 겹치면 다음 성부)
    DIV = 24
    order = []
    for n in notes:
        if n["t"] not in order:
            order.append(n["t"])

    def pos(t):
        i = max(0, min(len(beats) - 2, sum(1 for x in beats if x <= t) - 1))
        return i + (t - beats[i]) / (beats[i + 1] - beats[i])

    kinds = {"piano": "keys", "guitar": "guitar", "bass": "bass", "drums": "drums"}
    parts, last = [], 0
    for i, tr in enumerate(order):
        kind = kinds.get(tr, "treble")
        free, out = {}, []
        for n in sorted((n for n in notes if n["t"] == tr), key=lambda n: n["s"]):
            s = round(pos(n["s"]) * 4) * 6
            d = 6 if kind == "drums" else max(6, round(pos(n["e"]) * 4) * 6 - s)
            staff = (1 if n["p"] >= 60 else 2) if kind == "keys" else 1
            limb = (2 if n["p"] in (35, 36, 44) else 1) if kind == "drums" else 0
            lanes = free.setdefault((staff, limb), [])
            same = [o for o in out if o["start"] == s and o["dur"] == d and o["staff"] == staff and o["limb"] == limb]
            if same:
                v = same[0]["voice"]
            else:
                lane = next((k for k, f in enumerate(lanes) if f <= s), None)
                if lane is None:
                    lanes.append(0)
                    lane = len(lanes) - 1
                lanes[lane] = s + d
                v = (5 if (staff == 2 or limb == 2) else 1) + lane
            out.append({"p": n["p"], "start": s, "dur": d, "staff": staff, "voice": v, "v": n["v"], "limb": limb})
            last = max(last, s + d)
        parts.append({"id": f"P{i + 1}", "track": tr, "name": tr, "kind": kind, "notes": out})
    m = 4 * DIV
    return {"title": "test", "divisions": DIV, "meter": 4, "measure": m, "measures": -(-last // m), "origin": 0, "grid": 4,
            "key": [0, "major"], "tempo": 120.0, "beats": beats, "parts": parts}, "fallback"


def main():
    node = shutil.which("node")
    if not node:
        print("건너뜀: node가 없습니다. 브라우저 확인 방법은 PR 글을 보세요.")
        return
    notes, beats = song()
    assert len(notes) == 6500, len(notes)
    model, src = model_for(notes, beats)
    n_model = sum(len(p["notes"]) for p in model["parts"])
    with tempfile.TemporaryDirectory() as d:
        mp = Path(d) / "model.json"
        mp.write_text(json.dumps(model, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
        rp = Path(d) / "run.js"
        rp.write_text(RUN, encoding="utf-8")
        r = subprocess.run([node, str(rp), str(JS), str(mp)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    c = out["checks"]
    print(f"모델: {src}, 음 {n_model}개, 마디 {c['measures']}, 트랙 {c['parts']}")
    print(f"준비 {out['timing']['prep_ms']:.0f}ms")
    for w, x in out["res"].items():
        print(f"너비 {w}px: 줄 {x['systems']}개(줄 높이 {x['sysH']:.0f}px), 줄 바꿈 {x['layout_ms']:.1f}ms, "
              f"줄 하나 그리기 평균 {x['draw_mean_ms']:.2f}ms·최대 {x['draw_worst_ms']:.2f}ms, 가장 오른쪽 {x['max_x']:.0f}px, "
              f"재생 위치 {x['hits']}점 중 뒤로 간 것 {x['back']}")
        for s in x["svgs"]:
            ET.fromstring(s)  # 잘 짜인 XML
        assert x["max_x"] <= int(w), "줄이 화면 너비를 넘음"
        assert x["back"] == 0, "재생 위치가 뒤로 감"
        assert x["draw_worst_ms"] * 4 + x["layout_ms"] < 200, "한 화면 그리기가 0.2초를 넘음"
    print(f"마디 길이 틀림 {c['bad_measures']}, 음 머리 {c['heads']} / 음 조각 {c['pieces']}, 초↔칸 왕복 오차 {c['roundtrip_ticks']:.2e}칸")
    assert c["bad_measures"] == 0
    assert c["heads"] == c["pieces"]
    assert c["roundtrip_ticks"] < 1e-6
    assert out["timing"]["prep_ms"] < 1000
    print("통과")


if __name__ == "__main__":
    main()
