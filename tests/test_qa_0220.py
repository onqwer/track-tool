"""0.22.0 적대적 전수 점검에서 찾은 결함을 되살리는 시험. 고치기 전에는 실패하는 것이 정상이다. 앱 코드는 바꾸지 않는다.

python tests/test_qa_0220.py   (모델 없이 합성 곡으로 돈다. 30초 안)
"""
import errno
import os
import shutil
import sys
import traceback
from pathlib import Path

os.environ.setdefault("TRACKTOOL_OUTPUT", str(Path(__file__).resolve().parent / "_qa0220_out"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_flex as F  # noqa: E402  같은 합성 곡(노래·뜯는 소리·드럼 잡음, 9초)
from tracktool import app, arrange as A, score as S  # noqa: E402


def _ids(stems, d, track):
    return [i for i, n in enumerate(S.load_score(stems, d)["notes"]) if n["t"] == track]


def _moved(d, name, keep_time: bool):
    """작업 폴더를 다른 곳(다른 PC)으로 복사한다. keep_time=False면 zip·클라우드 동기화처럼 수정 시각이 2초 단위로 바뀐다."""
    new = d.parent / name
    shutil.copytree(d, new)
    stems = {p.stem: str(p) for p in (new / "stems").glob("*.wav")}
    if not keep_time:
        for p in stems.values():
            m = os.stat(p).st_mtime_ns
            os.utime(p, ns=(m, m // 2_000_000_000 * 2_000_000_000))
    return new, stems


def test_score_survives_move_to_other_pc():
    """[P1] 작업 폴더를 zip이나 시각을 지키지 않는 복사로 옮기면 소리·score.json은 그대로인데 노트를 못 연다.
    load_score가 트랙 파일의 수정 시각(st_mtime_ns)만으로 '트랙이 바뀌었다'고 보기 때문이다(score._signature).
    앱은 이때 build_score로 노트를 새로 만들며 undo·redo를 지운다. 음표 편집과 되돌리기 기록이 사라지고,
    _carry는 수정 시각이 같은 트랙의 runs만 넘기므로 구간 편집 뒤 원자료(raw)와의 대응도 버려진다."""
    d, stems = F.song("qa22_move")
    S.change_notes(stems, d, _ids(stems, d, "guitar")[:2], up=2)
    new, moved = _moved(d, "qa22_move_copy", keep_time=False)
    assert S.load_score(moved, new) is not None, "내용이 같은데 노트를 못 엶"
    assert S.can_undo(moved, new), "되돌리기 기록을 못 씀"


def test_full_disk_after_swap_keeps_undo():
    """[P1] 소리를 바꾼 뒤 score.json을 쓰다 디스크가 가득 차면(또는 윈도우에서 다른 화면이 읽고 있어 바꾸기 실패),
    트랙 소리는 이미 바뀌었는데 노트는 못 열고 되돌리기도 안 된다. 원래 소리는 undo 폴더에만 남는다.
    _swap이 소리를 먼저 바꾸고, _save(score.json)는 그 뒤 따로 하기 때문이다(score.py _swap·_save).
    앱은 이때 '디스크가 가득 찼어요'나 '바뀐 것은 없어요'라고 안내한다(app.job)."""
    d, stems = F.song("qa22_full")
    first = F.raw(stems)
    real = S._save

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")
    S._save = full
    try:
        try:
            S.change_notes(stems, d, _ids(stems, d, "guitar")[:2], up=2)
        except OSError:
            pass
    finally:
        S._save = real
    ok = F.raw(stems) == first or (S.can_undo(stems, d) and (S.undo(stems, d) or True) and F.raw(stems) == first)
    assert ok, "소리는 바뀌었고 되돌릴 수 없음"
    assert S.load_score(stems, d) is not None, "노트를 못 엶"


def _lock_seen(name, call):
    """name을 가짜로 바꿔 부르는 순간 _note_lock이 잡혀 있었는지."""
    seen, real = [], getattr(app, name)

    def spy(*a, **k):
        seen.append(app._note_lock.locked())
        raise RuntimeError("시험: 여기서 멈춤")
    setattr(app, name, spy)
    try:
        try:
            call()
        except Exception:  # noqa: BLE001
            pass
    finally:
        setattr(app, name, real)
    return seen


def test_cut_holds_note_lock():
    """[P2] 트랙 더 나누기(do_cut)는 _note_lock 없이 트랙 파일을 바꾼다. 음표 편집·합치기·루프는 이 잠금 안에서 하므로,
    폰과 PC 두 화면에서 나누기와 음표 편집이 겹치면 한쪽 결과가 덮이거나 노트가 트랙과 어긋날 수 있다(코드 근거)."""
    d, stems = F.song("qa22_cut")
    state = {"dir": str(d), "stems": dict(stems)}
    seen = _lock_seen("split_voices", lambda: app.do_cut(state, app._label("guitar", app._names(state)), app.CUT_WAYS[1]))
    assert seen and all(seen), seen


def test_score_build_holds_note_lock():
    """[P2] 노트 만들기(do_score → build_score)도 _note_lock 없이 score.json과 undo·redo를 다시 쓴다. 다른 화면의 음표 편집과 겹치면
    그 편집이 사라지거나 되돌리기 기록이 지워진다(코드 근거)."""
    d, stems = F.song("qa22_score")
    state = {"dir": str(d), "stems": dict(stems)}
    seen = _lock_seen("build_score", lambda: app.do_score(state, again=True))
    assert seen and all(seen), seen


def test_rename_with_control_char_keeps_daw_valid():
    """[P3] 트랙 이름에 눈에 안 보이는 제어 문자(\\x01 등, 복사해 붙인 글에 섞여 옴)가 있으면 DAWproject 내보내기 XML이 깨진다.
    session.describe는 공백만 정리하고 제어 문자는 남긴다. check_dawproject도 ParseError로 멈춘다(dawproject.py 155)."""
    from tracktool import dawproject as D, session
    from tracktool.edit import Session
    d, stems = F.song("qa22_daw")
    session.describe(d, "names", {"guitar": "기타\x01솔로"})
    out = D.export_dawproject(Session(stems), d / "x.dawproject", names=session.load(d)["names"])
    assert D.check_dawproject(out) == []


if __name__ == "__main__":
    bad = []
    try:
        for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
            try:
                fn()
                print("통과:", name)
            except Exception as e:  # noqa: BLE001  모든 결함을 한 번에 보이게
                bad.append(name)
                traceback.print_exc()
                print("실패:", name, type(e).__name__, str(e)[:200])
    finally:
        shutil.rmtree(os.environ["TRACKTOOL_OUTPUT"], ignore_errors=True)
    if bad:
        sys.exit(f"\n실패 {len(bad)}개: {', '.join(bad)}")
    print("\n모든 테스트 통과.")
