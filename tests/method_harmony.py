"""E4 방법 파일: python tests/measure_real.py score 저장폴더 --part 짝 --method tests/method_harmony.py

모델 출력(raw) 사이에서 화음·이웃 음에 맞지 않는 소리를 주인에게 옮긴 뒤 앱의 보정(finish)으로 넘긴다.
환경 변수: TRACKTOOL_E4_NOTES=bp(Basic Pitch, 없으면 추정으로)|est(배음 합 추정만), TRACKTOOL_E4_CHORDS=0(화음 안 씀)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import harmony as H  # noqa: E402
from tracktool.notes import NotesUnavailable  # noqa: E402

SR = 44100
LAST = {}  # measure_harmony.py가 옮긴 소리를 보려고 쓴다


def notes_for(tracks):
    if os.environ.get("TRACKTOOL_E4_NOTES", "bp") != "bp":
        return None
    try:
        return H.basic_pitch_notes(tracks, SR)
    except NotesUnavailable:
        if not LAST.get("warned"):
            print("Basic Pitch가 없어 배음 합 추정으로 합니다", file=sys.stderr)
            LAST["warned"] = True
        return None


def raw(tracks, mix):
    chords = False if os.environ.get("TRACKTOOL_E4_CHORDS", "1") == "0" else None
    new, rep = H.move(tracks, SR, notes=notes_for(tracks), chords=chords)
    LAST["rep"] = rep
    return new
