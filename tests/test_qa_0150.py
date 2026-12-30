"""0.13.0~0.15.0 적대적 점검(docs/CLOUD_TASKS.md C1)에서 찾은 결함을 되살리는 시험. 고치기 전에는 실패하는 것이 정상이다.

python tests/test_qa_0150.py   (모델 없이 합성 곡으로 돈다. 1분 안)
"""
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_flex as F  # noqa: E402  같은 합성 곡(노래·뜯는 소리·드럼 잡음, 9초)을 쓴다
from tracktool import arrange as A, score as S, sounds  # noqa: E402
from tracktool.audio_io import load_audio  # noqa: E402

SR = F.SR


def _ids(stems, d, track):
    return [i for i, n in enumerate(S.load_score(stems, d)["notes"]) if n["t"] == track]


def test_flex_last_note_toward_end():
    """마지막 음을 곡 끝 가까이(0.2초 안)로 옮기면 numpy 오류("operands could not be broadcast")로 멈춘다.
    원인(코드 근거): flex._wsola가 많이 줄일 때(남은 소리를 3배 넘게 줄임) 찾는 자리 at이 덧댄 길이(2N+tol)를 넘어
    zone이 짧아지고, flex.py:172의 c / sqrt(...) 두 배열 길이가 달라진다. 0.5초 옮기기는 되고 0.8초부터 멈춘다."""
    d, stems = F.song("qa_flex_end")
    last = _ids(stems, d, "guitar")[-1]          # 8.0초. 곡은 9.0초
    s = S.flex_notes(stems, d, [last], later=0.8)  # 지금은 ValueError(numpy 문장)
    assert abs(s["notes"][last]["s"] - 8.8) < 0.002


def test_stretch_part_moves_automation():
    """구간 늘이기(arrange.stretch_part)는 음표만 옮기고 그 트랙의 볼륨 자동화 점은 그대로 둔다.
    구간 편집(edit_part)은 effects.move_points로 자동화를 함께 옮기는데, 늘이기에는 그 처리가 없다.
    2~4초를 3초로 늘이면 3초에 있던 점은 3.5초로 가야 소리와 맞는다."""
    d, stems = F.song("qa_stretch_auto")
    sc = S.load_score(stems, d)
    sc["auto"] = {"guitar": {"gain": [[2.0, 0.0], [3.0, -20.0], [4.0, 0.0]]}}
    S._save(sc, stems, d)
    s = A.stretch_part(stems, d, 2, 4, 3.0, ["guitar"])
    pts = s["auto"]["guitar"]["gain"]
    assert any(abs(t - 3.5) < 0.01 and abs(v + 20) < 0.01 for t, v in pts), pts


def test_stretch_part_moves_maybe():
    """구간 늘이기는 score["notes"]만 고치고 score["maybe"](확실하지 않은 음 후보)는 옛 자리에 둔다(코드 근거: arrange.stretch_part).
    edit_part는 notes와 maybe를 함께 옮긴다."""
    d, stems = F.song("qa_stretch_maybe")
    sc = S.load_score(stems, d)
    sc["maybe"] = [{"t": "guitar", "s": 3.0, "e": 3.3, "p": 50, "v": 0.3}]
    S._save(sc, stems, d)
    s = A.stretch_part(stems, d, 2, 4, 3.0, ["guitar"])
    assert abs(s["maybe"][0]["s"] - 3.5) < 0.002, s["maybe"]


def test_dress_keeps_untouched_end():
    """sounds.dress는 바꿀 타격이 하나도 없어도 트랙 끝 10ms를 항상 줄여(fade) 돌려준다(sounds.py 마지막 세 줄).
    '고치지 않은 곳은 비트까지 같다'는 약속과 어긋나고, 곡 끝에서 울리던 소리가 잘린다."""
    y = (np.random.default_rng(2).standard_normal((2, SR)) * 0.1).astype(np.float32)
    out = sounds.dress({}, "/tmp", "drums", y, SR, [], {36: "x"})
    assert np.array_equal(out, y), float(np.abs(out - y).max())


if __name__ == "__main__":
    bad = []
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn()
            print("통과:", name)
        except Exception as e:  # noqa: BLE001  모든 결함을 한 번에 보이게
            bad.append(name)
            traceback.print_exc()
            print("실패:", name, type(e).__name__, str(e)[:200])
    if bad:
        sys.exit(f"\n실패 {len(bad)}개: {', '.join(bad)}")
    print("\n모든 테스트 통과.")
