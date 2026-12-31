"""0.22.1 점검에서 찾은 결함을 되살리는 시험(클라우드, 2026-12-31). 고치기 전에는 실패한다.

python tests/test_qa_0221.py   (10초 안)
1) score._same의 기억(_looked)을 _fits의 스레드 넷이 함께 고친다. 2,000개를 넘으면 한 스레드가 넣은 열쇠를 다른 스레드가
   지워 KeyError가 나고, load_score가 그것을 삼켜 '트랙이 바뀌었음(None)'으로 읽는다. 노트를 잃은 것처럼 보인다.
2) test.bat이 test_qa_0220(0.22.1의 결함 고침을 지키는 시험)을 돌리지 않는다."""
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracktool import score as S  # noqa: E402


def test_looked_threads():
    """시각만 바뀐 트랙 200개를 40번 견준다(옮긴 작업을 여러 번 열 때와 같다). 오류도, 다른 답도 없어야 한다."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # 스레드가 자주 바뀌게 해서 겹침을 드러낸다
    try:
        with tempfile.TemporaryDirectory() as d:
            files = {}
            for i in range(200):
                p = Path(d) / f"t{i}.wav"
                sf.write(p, np.zeros((64, 2), np.float32), 44100)
                files[f"t{i}"] = str(p)
            score = {"sig": [0] + [[k, 1] for k in files], "sums": {k: "다른 지문" for k in files}, "peaks": {}}
            bad = []
            for r in range(40):
                for p in files.values():
                    os.utime(p, ns=(r + 10, r + 10))
                try:
                    if S._fits(score, files):
                        bad.append(f"{r}: 내용이 다른데 같다고 함")
                except Exception as e:  # noqa: BLE001
                    bad.append(f"{r}: {e!r}")
            assert not bad, bad[:3]
            assert len(S._looked) <= 2001, len(S._looked)
    finally:
        sys.setswitchinterval(old)
        S._looked.clear()


def test_bat_runs_qa():
    bat = (ROOT / "test.bat").read_text(encoding="utf-8", errors="replace")
    for t in ("test_qa_0150", "test_qa_0180", "test_qa_0220", "test_qa_0221"):
        assert t in bat, f"test.bat에 {t} 없음"


if __name__ == "__main__":
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("통과", name)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                bad += 1
    print("모든 테스트 통과." if not bad else f"{bad}개 실패")
    sys.exit(bool(bad))
