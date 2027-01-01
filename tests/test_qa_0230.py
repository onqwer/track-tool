"""0.23.0 점검에서 찾은 결함을 되살리는 시험(클라우드, 2026-12-31). 고치기 전에는 실패한다.

python tests/test_qa_0230.py   (1초 안)
1) 0.23.0부터 화음 모델(SheetSage2)은 박 수와 상관없이 화음을 낸다. 그런데 build_score는 그 뒤에 바로
   bar_offset(chords, beats)를 부른다. 박 찾기는 3초 넘는 곡에서만 돌므로 1~3초 곡에서는 beats가 비고,
   bar_offset이 빈 목록에서 argmin을 불러 ValueError로 노트 만들기 전체가 멈춘다. 박을 거의 못 찾은 곡도 같다.
   예전(0.22)에는 박이 3개 이상일 때만 화음을 찾아서 이 길로 오지 않았다."""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import os  # noqa: E402
os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
sys.path.insert(0, str(ROOT))
from tracktool.chords import bar_offset  # noqa: E402

CHORDS = [{"start": 0.0, "end": 0.9, "root": 0, "shape": ""}, {"start": 0.9, "end": 2.0, "root": 9, "shape": "m"}]


def test_no_beats():
    """짧은 곡: 박은 없고 화음 모델이 화음 두 개를 냈다. 멈추지 않고 0(첫 박이 마디 첫 박)이어야 한다."""
    assert bar_offset(CHORDS, []) == 0


def test_few_beats():
    """박이 1~2개뿐인 곡. 마디 첫 박을 가릴 근거가 없으니 0이어야 한다(예전 기준: 박 3개 이상일 때만 정함)."""
    for beats in ([0.5], [0.5, 1.0]):
        assert bar_offset(CHORDS, beats) == 0, beats


def test_still_votes():
    """박이 넉넉하면 예전처럼 화음이 바뀌는 자리로 정한다(고친 것이 원래 일을 망치지 않는지)."""
    beats = [i * 0.5 for i in range(16)]
    changes = [{"start": t} for t in (0.0, 0.5, 2.5, 4.5, 6.5)]  # 첫 화음 뒤 바뀜이 1, 5, 9, 13번째 박 → 1
    assert bar_offset(changes, beats) == 1


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception:
                bad += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if bad else 0)
