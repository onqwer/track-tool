"""0.22.0 적대적 전수 점검에서 찾은 결함을 되살리는 시험과, 고친 뒤 지켜야 할 것(0.22.1). 0.22.0에서는 실패한다.

python tests/test_qa_0220.py   (모델 없이 합성 곡으로 돈다. 30초 안)
"""
import errno
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("TRACKTOOL_OUTPUT", str(Path(__file__).resolve().parent / "_qa0220_out"))
os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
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


def _old_style(d, stems):
    """0.22.0까지의 노트처럼 지문 없이, 파형은 실제 소리에서 잰 값으로."""
    from tracktool.audio_io import load_audio
    for f in [d / S.FILE, *(x / S.FILE for x in S._undo_dirs(d))]:
        s = json.loads(f.read_text(encoding="utf-8"))
        s.pop("sums", None)
        for k, p in stems.items():
            old = next((q for x in S._undo_dirs(d) if f.parent == x for i, n in enumerate(json.loads((x / "tracks.json").read_text(encoding="utf-8"))) if n == k and (q := x / f"{i}.wav").is_file()), p)
            y, sr = load_audio(old)
            s["peaks"][k] = S._peaks(y.mean(0), sr)
        f.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")


def _age(folder, by=86400):
    """폴더 안 모든 소리의 시각을 저마다 다르게 바꾼다."""
    for i, p in enumerate(sorted([*folder.rglob("*.wav"), *folder.rglob("*.now")])):
        t = time.time_ns() - (by + i * 7) * 10 ** 9
        os.utime(p, ns=(t, t))


def test_old_job_opens_and_undoes_after_move():
    """지문이 없는 예전 작업도 옮긴 뒤 노트가 열리고, 되돌리기·다시 하기가 비트까지 맞는다."""
    d, stems = F.song("qa22_old")
    first = F.raw(stems)
    S.change_notes(stems, d, _ids(stems, d, "guitar")[:2], up=2)
    after = F.raw(stems)
    _old_style(d, stems)
    assert S.load_score(stems, d) and S.can_undo(stems, d), "옮기지 않은 예전 작업"
    new, moved = _moved(d, "qa22_old_copy", keep_time=True)
    _age(new)
    assert S.load_score(moved, new) and S.can_undo(moved, new) == "note"
    S.undo(moved, new)
    assert F.raw(moved) == first and S.can_redo(moved, new)
    _age(new)
    S.redo(moved, new)
    assert F.raw(moved) == after and S.load_score(moved, new)


def test_changed_sound_is_not_taken_for_the_same():
    """시각과 함께 소리도 바뀐 트랙은 예전 노트로 열지 않는다(지문이 있든 없든). 길이가 같고 가운데만 조금 달라도 가려낸다."""
    from tracktool.audio_io import load_audio, save_audio
    for old in (False, True):
        d, stems = F.song(f"qa22_changed{old}")
        if old:
            _old_style(d, stems)
        y, sr = load_audio(stems["guitar"])
        a, b = (0, y.shape[1]) if old else (4 * sr, 4 * sr + 50)
        y[:, a:b] = y[:, a:b][:, ::-1] + (0 if old else 1e-3)
        save_audio(y, sr, stems["guitar"], "float")
        assert S.load_score(stems, d) is None, old


def test_packed_then_moved():
    """줄였다 푼 작업은 소리 끝자리가 달라 지문이 어긋난다. 그래도 옮긴 뒤 열린다."""
    from tracktool import pack
    d, stems = F.song("qa22_pack")
    S.change_notes(stems, d, _ids(stems, d, "guitar")[:2], up=2)
    s = S.load_score(stems, d)
    from tracktool.audio_io import load_audio
    for k, p in stems.items():
        y, sr = load_audio(p)
        s["peaks"][k] = S._peaks(y.mean(0), sr)
    S._save(s, stems, d)
    small, pack.SMALL = pack.SMALL, 1000
    try:
        assert pack.pack(d, idle=0) > 0
        pack.wake(d)
    finally:
        pack.SMALL = small
    _age(d / "stems")
    assert S.load_score(stems, d) is not None


def test_edit_fails_whole():
    """음표 편집·트랙 지우기·더하기·복제·구간 편집 어디서든 노트를 쓰거나 놓다가 실패하면 소리·노트·트랙 목록·되돌리기가 모두 그대로다."""
    d, stems = F.song("qa22_whole")
    S.change_notes(stems, d, _ids(stems, d, "guitar")[:1], up=1)
    was = (F.raw(stems), dict(stems), (d / S.FILE).read_bytes(), sorted(p.name for p in (d / "stems").iterdir()), [x.name for x in S._undo_dirs(d)])
    ids = _ids(stems, d, "guitar")
    acts = {"높이": lambda: S.change_notes(stems, d, ids[:2], up=2), "지우기": lambda: S.move_notes(stems, d, ids[:1], None), "트랙 지우기": lambda: S.drop_tracks(stems, d, ["drums"]),
            "복제": lambda: S.copy_tracks(stems, d, ["guitar"]), "새 트랙": lambda: S.make_tracks(stems, d, [[(0, 1, 60, .8)]]), "구간": lambda: A.edit_part(stems, d, "cut", 1, 3),
            "표시": lambda: A.set_marks(stems, d, [{"s": 1, "n": "후렴"}])}
    fsync, move = os.fsync, os.replace

    def full(*a):
        raise OSError(errno.ENOSPC, "No space left on device")

    def held(a, b):
        if Path(b).name == S.FILE and Path(b).parent == d and Path(a).suffix == ".part":
            raise OSError(errno.EIO, "held")
        return move(a, b)
    for way in ("fsync", "replace"):
        for name, act in acts.items():
            setattr(os, way, full if way == "fsync" else held)
            try:
                act()
                raise AssertionError(f"실패해야 함: {name}")
            except OSError:
                pass
            finally:
                os.fsync, os.replace = fsync, move
            now = (F.raw(stems), dict(stems), (d / S.FILE).read_bytes(), sorted(p.name for p in (d / "stems").iterdir()), [x.name for x in S._undo_dirs(d)])
            assert now == was, (way, name)
            assert S.can_undo(stems, d) == "note" and not (d / "score.part").exists()
    for name, act in acts.items():
        act()
        assert S.load_score(stems, d), name


def test_dropped_track_can_come_back():
    """지운 트랙의 소리는 되돌리기 자료에만 있다. 그 뒤의 편집이 크기·횟수 한도를 넘겨도 되살릴 수 있다."""
    d, stems = F.song("qa22_drop")
    first = F.raw(stems)
    was, S.UNDO_MB, S.UNDO_MOST = (S.UNDO_MB, S.UNDO_MOST), 1, 2
    free, S.UNDO_FREE = S.UNDO_FREE, 0
    try:
        S.drop_tracks(stems, d, ["drums"])
        for i in range(12):
            S.change_notes(stems, d, _ids(stems, d, "guitar")[:1], up=1 if i % 2 else -1)
        while S.can_undo(stems, d):
            S.undo(stems, d)
    finally:
        (S.UNDO_MB, S.UNDO_MOST), S.UNDO_FREE = was, free
    assert F.raw(stems) == first


def test_replan_forgets_notes():
    """원자료에서 다시 만든 트랙은 소리가 같아도 새로 찾게 한다. 예전 음표 편집과 어긋난다."""
    d, stems = F.song("qa22_forget")
    S.forget(d, ["guitar"])
    assert S.load_score(stems, d) is None
    assert "voice" not in S._carry(stems, d)[1]


def test_settings_do_not_wait_for_long_work():
    """노트를 만드는 몇 분 동안 볼륨 저장은 기다리지 않고, 음표 편집은 기다린다. 다른 곡은 서로 기다리지 않는다."""
    a, b, got = {"dir": "a"}, {"dir": "b"}, []

    def go(name, how, state):
        with how(state):
            got.append(name)
    with app._note_lock(a), app._note_lock.long(a):
        ts = [threading.Thread(target=go, args=x) for x in (("볼륨", app._note_lock.quick, a), ("편집", app._note_lock, a), ("다른 곡", app._note_lock, b))]
        [t.start() for t in ts]
        time.sleep(0.5)
        assert sorted(got) == ["다른 곡", "볼륨"], got
    [t.join(5) for t in ts]
    assert "편집" in got and not app._note_lock.locked()


def test_stale_screen_is_told():
    """다른 화면에서 트랙을 나눠 파일이 없어졌으면 나누기·합치기가 까닭을 알려 준다."""
    d, stems = F.song("qa22_stale")
    state = {"dir": str(d), "stems": dict(stems)}
    which = app._label("guitar", app._names(state))
    S.drop_tracks(stems, d, ["guitar"])
    for call in (lambda: app.do_cut(state, which, app.CUT_WAYS[1]), lambda: app.do_score(state)):
        try:
            call()
            raise AssertionError("알려야 함")
        except app.gr.Error as e:
            assert "다시 열어" in e.message, e.message


def test_bad_note_commands():
    """모양이 틀린 편집 명령은 아무것도 바꾸지 않고 '알 수 없는 편집 명령'이라고 알려 준다."""
    d, stems = F.song("qa22_ask")
    state = {"dir": str(d), "stems": dict(stems)}
    nan, inf = float("nan"), float("inf")
    bad = [{"op": "part"}, {"op": "part", "kind": "cut"}, {"op": "part", "kind": "cut", "s": 1, "e": nan}, {"op": "part", "kind": "stretch", "s": 1, "e": 2}, {"op": "part", "kind": "cut", "s": "x", "e": 2},
           {"op": "part", "kind": "cut", "s": 1, "e": 2, "tracks": 3}, {"op": "beats"}, {"op": "beats", "how": "shift", "value": nan}, {"op": "beats", "how": "shift", "value": []}, {"op": "chord"},
           {"op": "chord", "s": 0, "e": 1}, {"op": "chord", "s": None, "e": 1, "name": "C"}, {"op": "auto", "to": "guitar"}, {"op": "auto", "to": "guitar", "kind": "gain"},
           {"op": "auto", "to": "guitar", "kind": "gain", "points": [1]}, {"op": "auto", "to": "guitar", "kind": "gain", "points": 5}, {"op": "marks", "marks": [{}]}, {"op": "marks", "marks": [{"s": 1}]},
           {"op": "marks", "marks": [3]}, {"op": "marks", "marks": 3}, {"op": "add", "to": "guitar"}, {"op": "add", "to": "guitar", "at": 1, "p": inf, "len": 1}, {"op": "edit", "up": {}}, {"op": "edit", "up": inf},
           {"op": "edit", "later": nan}, {"op": "tune", "cents": "a"}, {"op": "flex", "later": [1]}, {"op": "flex", "snap": inf}, {"op": "edit", "ids": [inf]}, {"op": "edit", "ids": 3}, {"op": "edit", "set": {"guitar": [1]}},
           {"op": "edit", "set": {"guitar": 1}}, {"op": "없음"}, {"op": ["part"]}, {}]
    was = (F.raw(stems), (d / S.FILE).read_bytes())
    for q in bad:
        try:
            app.do_note_cmd(state, json.dumps({"ids": [0], "dir": d.name, "rev": app.score_rev(d)} | q))
            raise AssertionError(f"막아야 함: {q}")
        except app.gr.Error as e:
            assert "알 수 없는 편집 명령" in e.message, (q, e.message)
    for q in ("null", "[]", "3", "{"):
        try:
            app.do_note_cmd(state, q)
            raise AssertionError(q)
        except app.gr.Error as e:
            assert "알 수 없는 편집 명령" in e.message
    assert was == (F.raw(stems), (d / S.FILE).read_bytes())
    app.do_note_cmd(state, json.dumps({"op": "edit", "ids": _ids(stems, d, "guitar")[:1], "dir": d.name, "rev": app.score_rev(d), "up": 1, "later": None}))  # 바른 명령은 그대로 된다
    assert was[0] != F.raw(stems)


def test_not_a_number_and_short_loop():
    import numpy as np
    from tracktool import loops
    from tracktool.tidy import tidy_notes
    n = {"t": "bass", "p": 40, "v": .8}
    out = tidy_notes([{**n, "s": 1.02, "e": 1.4}, {**n, "s": float("nan"), "e": 2.0}, {**n, "s": 3.0, "e": float("inf")}], [i * .5 for i in range(12)] + [float("nan")])["notes"]
    assert len(out) == 1 and abs(out[0]["s"] - 1) < .02
    try:
        loops.measure(np.ones((2, 100), "f4"), 44100)
        raise AssertionError("너무 짧음")
    except ValueError as e:
        assert "짧아요" in str(e)


def test_same_title_download_keeps_first():
    """제목이 같은 다른 곡을 받아도 먼저 받은 파일은 그대로다. 같은 곡을 다시 받으면 그 파일을 쓴다."""
    import numpy as np
    from tracktool import fetch as G
    from tracktool.audio_io import save_audio
    home, tone, real = Path(os.environ["TRACKTOOL_OUTPUT"]) / "downloads", [220], G._download

    def fake(url, out, most, progress):
        t = np.arange(44100) / 44100
        return save_audio(np.stack([np.sin(2 * np.pi * tone[0] * t)] * 2).astype("f4") * .3, 44100, out / "x.wav", "wav"), "노래"
    G._download = fake
    try:
        a, title = G.fetch("https://example.com/1", home)
        was = a.read_bytes()
        again = G.fetch("https://example.com/1", home)[0]
        tone[0] = 330
        b = G.fetch("https://example.com/2", home)[0]
    finally:
        G._download = real
    assert (a.name, title, again, b.name) == ("노래.wav", "노래", a, "노래 (2).wav")
    assert a.read_bytes() == was != b.read_bytes() and sorted(p.name for p in home.iterdir()) == ["노래 (2).wav", "노래.wav"]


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
