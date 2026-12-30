"""E7: 0.17.0~0.19.0 적대적 점검. 무엇보다 작업을 줄이고 푸는 pack.py에서 사용자의 소리를 잃는 경우를 찾는다.

[결함] 시험은 고쳐야 할 동작을 단정하므로 지금 main에서는 실패한다(재현). [지킴] 시험은 지금 통과하며, 고친 뒤에도
깨지지 않는지 지키려고 둔다. 제품 코드는 고치지 않는다. `python tests/test_qa_0180.py` (1분 안, 실패가 있으면 1로 끝남)

이 기계는 root로 돌아 읽기 전용 잠금이 듣지 않으므로, '쓰는 중인 파일'은 지우기가 실패하는 것으로 흉내 낸다."""
import errno
import json
import os
import pathlib
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import pack  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR = 44100
N = SR * 6  # 두 채널 32비트 WAV 2.1MB: pack.SMALL(1MB)보다 커야 줄인다
TMP = Path(tempfile.mkdtemp(prefix="qa0180_"))


def make_job(name, extra=None):
    """작은 작업 폴더: stems/{drums,bass,synth}.wav (+ extra) → (폴더, {이름: 소리})"""
    d, r = TMP / name, np.random.default_rng(len(name))
    t = np.arange(N) / SR
    x = {"drums": (1.7 * r.standard_normal(N) * np.exp(-(t % .5) * 30) * .4).astype(np.float32),
         "bass": (.4 * np.sin(2 * np.pi * 110 * t)).astype(np.float32),
         "synth": (.2 * np.sin(2 * np.pi * 440 * t) * (t % 2 < 1.5)).astype(np.float32)}
    x["drums"][5000] = 1.9  # 1을 넘는 값
    got = {k: np.stack([v, v * .7]) for k, v in x.items()} | (extra or {})
    for k, a in got.items():
        save_audio(a, SR, d / "stems" / f"{k}.wav", "float")
    return d, got


def read(d, k):
    return load_audio(d / "stems" / f"{k}.wav")[0]


def close(a, b, tol=1e-6):
    top = max(float(np.abs(a).max(initial=0)), 1.0)
    return a.shape == b.shape and float(np.abs(a - b).max(initial=0)) <= tol * top


def left_over(d, k):
    """WAV나 FLAC 가운데 하나라도 남았는가"""
    p = d / "stems" / f"{k}.wav"
    return p.is_file() or pack._flac(p).is_file()


class patch:
    """obj.name을 잠시 바꾼다"""
    def __init__(self, obj, name, value):
        self.obj, self.name, self.value = obj, name, value

    def __enter__(self):
        self.old = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.value)

    def __exit__(self, *a):
        setattr(self.obj, self.name, self.old)


# ───────────────────────── 결함(지금 실패) ─────────────────────────

def defect_two_processes_pack_loses_all():
    """앱 두 개(--port 다르게) 또는 앱과 명령줄이 같은 output 폴더를 줄이면, 늦게 끝난 쪽이 실패 처리로 FLAC을 모두 지운다.
    잠금(_locks)은 프로세스 안에서만 듣는다. 다른 프로세스는 잠금을 새로 만드는 것으로 흉내 낸다."""
    d, was = make_job("두프로세스")
    orig, n, lk, total = pack._press, [0], threading.Lock(), len(pack._targets(d))

    def press(p):
        r = orig(p)
        with lk:
            n[0] += 1
            last = n[0] == total
        if last:  # 이쪽(B)이 FLAC을 다 만든 뒤, 다른 프로세스(A)가 같은 작업을 끝까지 줄인다
            pack._press = orig
            pack.pack(d, 0)
        return r
    with patch(pack, "_lock", lambda folder: threading.RLock()), patch(pack, "_press", press):
        try:
            pack.pack(d, 0)
        except Exception:  # noqa: BLE001 — B는 지워진 WAV의 크기를 재다 실패한다
            pass
    lost = [k for k in was if not left_over(d, k)]
    assert not lost, f"WAV도 FLAC도 남지 않은 트랙: {lost} (목록 _packed.json만 남음: {pack.is_packed(d)})"


def defect_edit_during_pack_is_lost():
    """다른 화면에서 작업을 열고 고치는 사이에 줄이기가 돌면 고친 소리가 지워지고 고치기 전 소리로 풀린다.
    wake는 아직 목록이 없으면 잠금을 기다리지 않고 돌아가고, pack은 지우기 전에 파일이 바뀌었는지 보지 않는다."""
    d, was = make_job("고치는중")
    orig, first = pack._press, [True]
    edited = (was["bass"] * 0 + np.float32(.25)).astype(np.float32)
    target = d / "stems" / "bass.wav"
    worker = []

    def other_tab():
        pack.wake(d)  # 앱의 모든 손잡이가 쓰기 전에 부른다(app._wake)
        tmp = target.with_name("bass.wav.part")
        save_audio(edited, SR, tmp, "float")
        os.replace(tmp, target)  # score._swap / swap_files처럼 새 파일을 제자리에 놓는다

    def press(p):
        r = orig(p)
        if p == target and first[0]:
            first[0] = False
            t = threading.Thread(target=other_tab)
            worker.append(t)
            t.start()
            t.join(2)  # 고친 뒤라면 wake가 줄이기 끝까지 기다려야 한다
        return r
    with patch(pack, "_press", press):
        pack.pack(d, 0)
    for t in worker:
        t.join(30)
    pack.wake(d)
    got = read(d, "bass")
    assert close(got, edited), f"고친 소리가 사라지고 고치기 전 소리로 풀림 (최대 차이 {np.abs(got - edited).max():.3f})"


def defect_fresh_job_is_packed():
    """방금 만든 작업도 줄인다. '쓰지 않은 시간'을 이 프로세스에서 wake를 부른 시각으로만 재서, 분리가 막 끝났거나
    분리 중인 새 작업(_new_dir), 다른 프로세스(명령줄)가 쓰는 작업, 앱을 다시 켠 직후의 모든 작업이 바로 줄어든다.
    분리 중이면 다음 단계가 지워진 WAV를 읽다 실패하고, 리눅스에서는 열어 둔 채 쓰던 파일의 나머지가 사라진다."""
    d, _ = make_job("방금분리")
    pack._used.pop(pack._key(d), None)
    age = time.time() - (d / "stems" / "bass.wav").stat().st_mtime
    saved = pack.pack(d)  # 기본값 IDLE(3시간)
    assert saved == 0, f"{age:.0f}초 전에 쓴 작업을 줄임({saved / 2**20:.1f}MB 줄임, WAV 지움)"


def defect_broken_list_locks_job():
    """목록(_packed.json)이 깨지면(전원이 나가 빈 파일 등) wake가 늘 실패해 작업을 열 수 없다. 1을 넘던 트랙의 배율은
    이 목록에만 있어서 FLAC만으로는 원래 크기로 되돌릴 수도 없다."""
    d, was = make_job("목록깨짐")
    pack.pack(d, 0)
    (d / "stems" / pack.LIST).write_text("", encoding="utf-8")
    try:
        pack.wake(d)
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"wake가 실패해 작업이 열리지 않음: {type(e).__name__}: {e}")
    assert close(read(d, "drums"), was["drums"]), "1을 넘던 드럼이 원래 크기로 돌아오지 않음"


def defect_no_fsync():
    """FLAC과 목록을 디스크에 확실히 쓰기(fsync) 전에 WAV를 지운다. 쓰는 도중 전원이 나가면 지운 것만 남고 FLAC은
    비거나 깨져 있을 수 있다(NTFS·ext4 모두 파일 내용보다 지우기가 먼저 기록될 수 있음). 정전은 흉내 내지 못해 근사값."""
    d, _ = make_job("동기화")
    calls = []
    real = os.fsync
    with patch(os, "fsync", lambda fd: (calls.append(fd), real(fd))[1]):
        pack.pack(d, 0)
    pack.wake(d)
    assert calls, "pack이 os.fsync를 한 번도 부르지 않음"


def defect_quiet_track_precision():
    """작은 트랙(가장 큰 값 1e-4, -80dB)은 24비트의 한 칸이 자기 크기의 1천만분의 1보다 훨씬 커서 오차가 -64dB까지 난다.
    배율을 1보다 큰 쪽으로는 쓰지 않기 때문이다. 들리지는 않지만 '가장 큰 값의 1천만분의 1' 약속과 다르다(낮음)."""
    t = np.arange(N) / SR
    q = (1e-4 * np.sin(2 * np.pi * 330 * t) * np.exp(-t)).astype(np.float32)
    d, was = make_job("작은트랙", {"quiet": np.stack([q, q])})
    pack.pack(d, 0)
    pack.wake(d)
    got, top = read(d, "quiet"), float(np.abs(q).max())
    err = float(np.abs(got - was["quiet"]).max())
    assert err <= 1e-6 * top, f"자기 크기 대비 오차 {20 * np.log10(err / top):.0f}dB (약속 -120dB), 0이 된 표본 {int(((got == 0) & (was['quiet'] != 0)).sum())}개"


# ───────────────────────── 지킴(지금 통과) ─────────────────────────

def guard_kill_while_pressing():
    """FLAC을 만드는 도중 꺼짐(KeyboardInterrupt) → 원래 WAV가 그대로, FLAC·목록 없음"""
    d, was = make_job("만드는중꺼짐")
    orig, n = pack._press, [0]

    def press(p):
        n[0] += 1
        if n[0] == 2:
            raise KeyboardInterrupt
        return orig(p)
    with patch(pack, "_press", press):
        try:
            pack.pack(d, 0)
        except KeyboardInterrupt:
            pass
    assert not pack.is_packed(d) and not list(d.rglob("*.flac"))
    assert all(close(read(d, k), v) for k, v in was.items())


def guard_disk_full_while_packing():
    """FLAC을 쓰다 디스크가 가득 참(ENOSPC) → 원래대로"""
    d, was = make_job("가득참")
    real, n = sf.SoundFile.write, [0]

    def write(*a, **k):
        n[0] += 1
        if n[0] == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(*a, **k)
    failed = False
    with patch(sf.SoundFile, "write", write):
        try:
            pack.pack(d, 0)
        except OSError:
            failed = True
    assert failed  # 고장이 정말 났는가
    assert not pack.is_packed(d) and not list(d.rglob("*.flac"))
    assert all(close(read(d, k), v) for k, v in was.items())


def guard_disk_full_while_waking():
    """푸는 도중 디스크 가득 → 목록·FLAC이 남고, 다시 풀면 모두 원래대로"""
    d, was = make_job("풀다가득")
    pack.pack(d, 0)
    real, n = sf.write, [0]

    def write(*a, **k):
        n[0] += 1
        if n[0] == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(*a, **k)
    with patch(sf, "write", write):
        try:
            pack.wake(d)
        except OSError:
            pass
    assert pack.is_packed(d) and all(left_over(d, k) for k in was)
    assert not list(d.rglob("*.tmp"))
    pack.wake(d)
    assert all(close(read(d, k), v) for k, v in was.items())


def guard_kill_while_deleting():
    """목록을 저장한 뒤 WAV를 지우다 꺼짐, 또는 듣는 중이라 지우지 못함 → 풀면 원래대로"""
    for mode in ("꺼짐", "쓰는중"):
        d, was = make_job("지우다" + mode)
        real = pathlib.Path.unlink

        def unlink(self, *a, **k):
            if self.suffix == ".wav" and self.parent.name == "stems" and d in self.parents:
                if mode == "꺼짐":
                    raise KeyboardInterrupt
                raise PermissionError(errno.EACCES, "used by another process")
            return real(self, *a, **k)
        with patch(pathlib.Path, "unlink", unlink):
            try:
                pack.pack(d, 0)
            except KeyboardInterrupt:
                pass
        assert pack.is_packed(d)
        pack.wake(d)
        assert all(close(read(d, k), v) for k, v in was.items()), mode


def guard_odd_files():
    """한 채널·여섯 채널·1을 넘는 값·한글 경로는 원래대로, 깨진 값(NaN)·작은 파일은 건드리지 않음"""
    r = np.random.default_rng(7)
    extra = {"모노": (r.standard_normal((1, N)) * .3).astype(np.float32),
             "여섯": (r.standard_normal((6, N // 3)) * .3).astype(np.float32),
             "큰값": (r.standard_normal((2, N)) * 3).astype(np.float32),
             "작은": (r.standard_normal((2, 1000)) * .3).astype(np.float32)}
    d, was = make_job("곡_한글 경로_20261230_120000", extra)
    pack.pack(d, 0)
    assert not (d / "stems" / "작은.wav.flac").exists() and (d / "stems" / "작은.wav").is_file()
    pack.wake(d)
    bad = [k for k, v in was.items() if not close(read(d, k), v)]
    assert not bad, bad
    nan = was["bass"].copy()
    nan[0, 100] = np.nan
    save_audio(nan, SR, d / "stems" / "bass.wav", "float")
    try:
        pack.pack(d, 0)
    except ValueError:
        pass
    assert not pack.is_packed(d) and not list(d.rglob("*.flac"))
    assert np.isnan(sf.read(str(d / "stems" / "bass.wav"), always_2d=True)[0][100, 0])  # load_audio는 NaN을 지우므로 직접 읽는다


def guard_repeat_drift():
    """줄이고 풀기를 20번 되풀이해도 1을 넘는 트랙이 원래에서 멀어지지 않음"""
    d, was = make_job("되풀이")
    for _ in range(20):
        pack.pack(d, 0)
        pack.wake(d)
    bad = {k: float(np.abs(read(d, k) - v).max()) for k, v in was.items() if not close(read(d, k), v)}
    assert not bad, bad


def guard_two_wakes():
    """같은 프로세스의 두 화면이 동시에 풀기 → 둘 다 성공하고 원래대로"""
    d, was = make_job("동시풀기")
    pack.pack(d, 0)
    errs = []

    def go():
        try:
            pack.wake(d)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert not errs and not pack.is_packed(d) and all(close(read(d, k), v) for k, v in was.items()), errs


def guard_match_tone_and_sections():
    """play.match_tone: 짧은·한 채널·무음 원래 트랙에서도 길이 그대로, 깨진 값 없음. sections: 무음 곡에서도 터지지 않음"""
    from tracktool import play, sections
    r = np.random.default_rng(3)
    notes = [(0.0, 5.0, 60, .8)]
    for new, old in ((r.standard_normal((2, 1000)), r.standard_normal((2, 1000))),
                     (r.standard_normal((1, SR * 2)), r.standard_normal((1, SR * 2))),
                     (r.standard_normal((2, SR * 2)), np.zeros((2, SR * 2)))):
        out = play.match_tone(new.astype(np.float32), old.astype(np.float32), notes, sr=SR)
        assert out.shape == new.shape and np.isfinite(out).all()
    z = np.zeros(sections.SR * 40, np.float32)
    marks = sections.find_sections(z, z, np.arange(0, 40, .5))
    assert isinstance(marks, list)


CHECKS = [
    ("결함", "치명", "두 프로세스가 같이 줄이면 FLAC까지 지워 소리를 모두 잃음", defect_two_processes_pack_loses_all),
    ("결함", "높음", "줄이는 도중 다른 화면에서 고친 소리가 지워짐", defect_edit_during_pack_is_lost),
    ("결함", "중간", "방금 만든(분리 중인) 작업도 바로 줄임", defect_fresh_job_is_packed),
    ("결함", "중간", "목록이 깨지면 작업이 열리지 않고 배율도 잃음", defect_broken_list_locks_job),
    ("결함", "중간(근사)", "fsync 없이 WAV를 지움(정전 때 잃을 수 있음)", defect_no_fsync),
    ("결함", "낮음", "작은 트랙은 자기 크기 대비 정밀도가 약속보다 낮음", defect_quiet_track_precision),
    ("지킴", "", "FLAC 만드는 도중 꺼짐", guard_kill_while_pressing),
    ("지킴", "", "줄이다 디스크 가득", guard_disk_full_while_packing),
    ("지킴", "", "풀다 디스크 가득", guard_disk_full_while_waking),
    ("지킴", "", "WAV 지우다 꺼짐·쓰는 중", guard_kill_while_deleting),
    ("지킴", "", "모노·6채널·큰 값·한글 경로·NaN·작은 파일", guard_odd_files),
    ("지킴", "", "20번 되풀이", guard_repeat_drift),
    ("지킴", "", "같은 프로세스 두 화면 동시 풀기", guard_two_wakes),
    ("지킴", "", "match_tone·sections 가장자리", guard_match_tone_and_sections),
]


if __name__ == "__main__":
    start, rows = time.time(), []
    try:
        for kind, level, title, fn in CHECKS:
            try:
                fn()
                rows.append((kind, level, title, fn.__name__, True, ""))
            except Exception as e:  # noqa: BLE001
                why = str(e) if isinstance(e, AssertionError) else "".join(traceback.format_exception_only(type(e), e)).strip()
                rows.append((kind, level, title, fn.__name__, False, why))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n== E7 점검 결과 ({time.time() - start:.0f}초) ==")
    for kind, level, title, name, ok, why in rows:
        mark = "통과" if ok else "실패"
        print(f"[{kind}{'·' + level if level else ''}] {mark} {name}: {title}" + (f"\n    → {why}" if why else ""))
    bad = [r for r in rows if not r[4]]
    print(f"\n실패 {len(bad)}개 / 전체 {len(rows)}개. [결함]의 실패는 재현된 결함, [지킴]의 실패는 새로 깨진 것.")
    if not bad:
        print("모든 테스트 통과")
    sys.exit(1 if bad else 0)
