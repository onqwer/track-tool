"""드럼 시각 늦추기를 IDMT-SMT-Drums(44.1kHz, 킥·스네어·하이햇, 정답 시각 있음)에서 한 번만 확인한다.

방법(2027-01-02에 이미 잠금, 바꾸지 않음): 앱이 지금 찾는 타점을 합성 드럼에서 잰 만큼만 늦춘다: 킥 5ms, 스네어 9ms, 하이햇 9.5ms.
고르는 방법은 지금 앱 그대로다(평균 안 빼기는 불합격). 드럼만 있는 녹음이라 나누지 않고 바로 듣는다.
합격(자료를 받기 전에 적음): 20ms 전체 F1 차이의 95% 아래끝(곡 단위 다시 뽑기)이 0보다 크고, 50ms 전체가 0.5점 넘게 떨어지지 않는다.
참고로만 적는 것: 녹음 묶음(RealDrum·TechnoDrum·WaveDrum)마다의 차이, 갈래마다 정답과의 시각 차이 가운데값.

python tests/measure_drum_late.py <IDMT 폴더>"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
import measure_drum_peaks as P  # noqa: E402

PART = {"KD": "kick", "SD": "snare", "HH": "hh"}


def truth(f: Path) -> dict:
    out: dict = {}
    for e in ET.parse(f).getroot().iter("event"):
        name = e.findtext("instrument")
        out.setdefault(PART[name], []).append(float(e.findtext("onsetSec")))
    return {k: sorted(v) for k, v in out.items()}


def main() -> None:
    root, rows, gaps = Path(ARGS[0]), {}, {}
    for f in sorted(root.rglob("*.xml")):
        wav = next((w for w in root.rglob(f.stem + ".wav")), None)
        if wav is None:
            print("소리가 없어 뺌:", f.name)
            continue
        true, old = truth(f), P.both(wav)[0]
        old = {g: v for g, v in old.items() if g in true or g in PART.values()}  # 탐·심벌은 이 자료에 없다
        rows[f.stem] = (true, old, {g: [x + P.LATE.get(g, 0) for x in v] for g, v in old.items()})
        for g, v in true.items():
            got = np.array(old.get(g, []))
            gaps.setdefault(g, []).extend(float(got[np.abs(got - t).argmin()] - t) for t in v if len(got) and np.abs(got - t).min() <= .05)
    print("찾은 시각 - 정답(ms, 가운데값):", {g: (round(1000 * float(np.median(v)), 1), len(v)) for g, v in gaps.items()})
    for kind in sorted({re.split(r"\d|_", s)[0] for s in rows}):
        P.report("참고 " + kind, {s: r for s, r in rows.items() if s.startswith(kind)}, .02)
    a, b = P.report("20ms", rows, .02), P.report("50ms", rows, .05)
    print("합격" if a[1] > 0 and b[0] >= -.5 else "불합격")


if __name__ == "__main__":
    main()
