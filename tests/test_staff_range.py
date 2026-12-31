"""오선 악보(assets/staff.js)에서 아주 낮거나 높은 음이 다른 트랙·단의 오선과 겹치지 않는지(0.23.0에서 찾은 결함).

    python tests/test_staff_range.py   (node가 없으면 건너뜀, 1초 안)

prep이 정한 음 머리의 자리(가장 높은·낮은 음)를 staff.js와 같은 셈(yOf)으로 세로 자리로 바꿔, 위아래 단과 트랙 이름 줄에 닿지 않는지 본다.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
JS = ROOT / "tracktool" / "assets" / "staff.js"
from tracktool import notation  # noqa: E402

RUN = r"""
const S = require(process.argv[2]);
const model = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const P = S.prep(model);
const ext = P.parts.map(p => p.clefs.map(() => ({ lo: 99, hi: -99 })));
for (const bar of P.bars) for (const vc of bar.voices) for (const ev of vc.evs) for (const h of ev.heads || []) {
  const e = ext[vc.pi][vc.staff - 1]; e.lo = Math.min(e.lo, h.pos); e.hi = Math.max(e.hi, h.pos);
}
const sys = S.layout(P, 1280);
const svg = S.drawSystem(P, sys, 0);
console.log(JSON.stringify({ staffY: P.staffY, sysH: P.sysH, clefs: P.parts.map(p => p.clefs), names: P.parts.map(p => p.track), ext, svgOk: svg.startsWith("<svg") }));
"""
SP = 8
BOTTOM = {"F": 18}   # staff.js의 bottomOf: 낮은음자리표 18, 그 밖 30(오선 맨 아래 줄의 자리)
NAME = SP * 3.8      # 트랙 이름 줄이 차지하는 높이(오선 위 2.6칸에 글자 1.25칸)


def run(model):
    with tempfile.TemporaryDirectory() as d:
        f, js = Path(d) / "m.json", Path(d) / "run.js"
        f.write_text(json.dumps(model), encoding="utf-8")
        js.write_text(RUN, encoding="utf-8")
        r = subprocess.run([shutil.which("node"), str(js), str(JS), str(f)], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr[-2000:]
        return json.loads(r.stdout)


def song(low=True):
    """보컬(아주 높은 음 C7), 피아노(왼손 A0, 오른손 C8), 베이스(C1), 기타(E2). 앞뒤로 보통 음도 둔다. low=False는 보통 음만."""
    beats = [i * 0.5 for i in range(80)]
    notes = []
    for bar in range(8):
        t, odd = bar * 2.0, bar % 2 and low
        notes += [{"t": "vocals", "s": t, "e": t + 1, "p": 96 if odd else 72, "v": .7},
                  {"t": "piano", "s": t, "e": t + 1, "p": 21 if odd else 48, "v": .7},
                  {"t": "piano", "s": t, "e": t + 1, "p": 108 if odd else 72, "v": .7},
                  {"t": "bass", "s": t, "e": t + 1, "p": 24 if odd else 40, "v": .7},
                  {"t": "guitar", "s": t, "e": t + 1, "p": 40 if odd else 64, "v": .7}]
    return notation.build(notes, beats, 0, 4, ["vocals", "piano", "bass", "guitar"])


def check(got):
    staves = []  # 위에서 아래로: (이름, 오선 위 y, 그린 것의 위 끝, 아래 끝, 트랙의 첫 단인지)
    for pi, name in enumerate(got["names"]):
        for si, c in enumerate(got["clefs"][pi]):
            top, bot, e = got["staffY"][pi][si], BOTTOM.get(c, 30), got["ext"][pi][si]
            y = lambda pos: top + (bot + 8 - pos) * SP / 2  # noqa: E731 - staff.js의 yOf
            up = min(top, y(e["hi"]) - SP) if e["hi"] > -99 else top
            down = max(top + SP * 4, y(e["lo"]) + SP) if e["lo"] < 99 else top + SP * 4
            staves.append((f"{name}{si + 1}", up - (NAME if si == 0 else 0), down))
    bad = []
    for (a, _, a_down), (b, b_up, _) in zip(staves, staves[1:]):
        ok = a_down <= b_up
        print(f"    {a} 아래 끝 {a_down:.0f} / {b} 위 끝 {b_up:.0f}{'' if ok else '  ← 겹침'}")
        if not ok:
            bad.append(f"{a}↔{b}")
    if staves[0][1] < 0:
        bad.append(f"줄 위↔{staves[0][0]}")
    if staves[-1][2] > got["sysH"]:
        bad.append(f"{staves[-1][0]}↔줄 아래")
    return bad


def main():
    if not shutil.which("node"):
        print("건너뜀: node가 없습니다.")
        return 0
    fails = 0
    for name, low in (("아주 낮고 높은 음", True), ("보통 음만", False)):
        print(name)
        got = run(song(low))
        bad = check(got)
        print(f"  {'통과' if not bad else '실패: ' + ', '.join(bad)} (줄 높이 {got['sysH']:.0f}px)")
        fails += bool(bad) or not got["svgOk"]
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
