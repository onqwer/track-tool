"""쓰지 않는 작업을 FLAC으로 줄여 둔다.

편집 중인 트랙은 32비트 WAV라 4분 30초 곡 하나에 1.2GB쯤 쓴다. 한동안 쓰지 않은 작업의 WAV를 24비트 FLAC으로 바꾸고,
다시 쓸 때 같은 이름의 WAV로 푼다. 오차는 가장 큰 값의 1천만분의 1보다 작다(-138dB). MP3는 트랙을 모두 더해도 원곡이
되지 않아(차이 -39dB, 드럼의 높은 소리는 -20dB) 쓰지 않는다.

순서: 모두 FLAC으로 쓰고 다시 읽어 확인 → 디스크에 확실히 쓰기 → 목록 저장 → WAV 지움. 어디서 멈춰도 둘 중 하나는 온전하다.
앱이 두 개 켜져 있어도 한 작업은 한 번에 하나만 줄이거나 푼다(잠금 파일). 줄이는 도중에 누가 작업을 쓰려 하면 줄이기를 그만둔다."""
from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

MARK = "_pack.lock"         # stems 폴더에 둔다. 프로세스 사이의 잠금이고, 고친 시각은 마지막으로 쓴 때다
LIST = "_packed.json"       # stems 폴더에 둔다. {파일(작업 폴더 기준): [줄인 배율, 고친 시각]}
IDLE = 3 * 3600             # 이만큼(초) 쓰지 않은 작업만 줄인다
SMALL = 1 << 20             # 이보다 작은 파일은 줄여도 이득이 없다
LEAVE = {"export", "listen"}  # 내보낸 파일은 사용자의 것이라 건드리지 않는다
ERROR = 1e-6                # 다시 읽은 값이 가장 큰 값의 이만큼보다 다르면 줄이지 않는다
_used: dict[str, float] = {}
_locks: dict[str, "_Lock"] = {}
_guard = threading.Lock()


class _Busy(Exception):
    """줄이는 도중에 누가 작업을 쓰기 시작했다"""


class _Lock:
    """작업 하나의 잠금. 같은 프로세스에서는 RLock, 다른 프로세스와는 잠금 파일로 막는다(프로세스가 죽으면 저절로 풀린다)."""

    def __init__(self, mark: Path):
        self.mark, self.own, self.depth, self.file = mark, threading.RLock(), 0, None

    def __enter__(self):
        self.own.acquire()
        self.depth += 1
        if self.depth > 1:
            return self
        try:
            self.file = open(self.mark, "a+b") if self.mark.parent.is_dir() else None
            while self.file and not _hold(self.file, True):
                time.sleep(.05)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.depth -= 1
        if not self.depth and self.file:
            _hold(self.file, False)
            self.file.close()
            self.file = None
        self.own.release()


def _hold(f, on: bool) -> bool:
    """f의 첫 바이트를 잠그거나 푼다. 다른 프로세스가 잡고 있으면 False"""
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB if on else fcntl.LOCK_UN)
        return True
    except OSError:
        return False


def _key(folder) -> str:
    return os.path.normcase(os.path.abspath(folder))


def _lock(folder) -> _Lock:
    with _guard:
        return _locks.setdefault(_key(folder), _Lock(_mark(folder)))


def _mark(folder) -> Path:
    return Path(folder) / "stems" / MARK


def _touch(folder) -> None:
    """이 작업을 지금 쓴다고 남긴다. 앱을 껐다 켜도, 다른 프로세스에서도 보인다."""
    _used[_key(folder)] = time.monotonic()
    try:
        if _mark(folder).parent.is_dir():
            _mark(folder).touch()
    except OSError:
        pass


def _stamp(folder) -> tuple:
    try:
        return _used.get(_key(folder)), _mark(folder).stat().st_mtime_ns
    except OSError:
        return _used.get(_key(folder)), 0


def _last(folder: Path) -> float:
    """작업 폴더에서 가장 최근에 고친 파일의 시각. 분리 중이거나 방금 끝난 작업을 가려낸다."""
    last = 0.0
    for p in folder.rglob("*"):
        try:
            last = max(last, p.stat().st_mtime)
        except OSError:  # 그사이 사라진 임시 파일
            last = time.time()
    return last


def _sync(p: Path) -> None:
    """파일 내용을 디스크에 확실히 쓴다. 전원이 나가도 지운 것만 남지 않게 지우기 전에 부른다."""
    with open(p, "r+b") as f:
        os.fsync(f.fileno())


def _list(folder) -> Path:
    return Path(folder) / "stems" / LIST


def is_packed(folder) -> bool:
    return _list(folder).is_file()


def _flac(p: Path) -> Path:
    return p.with_name(p.name + ".flac")


def _targets(folder: Path) -> list[Path]:
    out = []
    for p in folder.rglob("*"):
        if p.suffix in (".wav", ".now") and not LEAVE & set(p.relative_to(folder).parts[:-1]) and p.is_file() and p.stat().st_size > SMALL:
            i = sf.info(str(p))
            if (i.format, i.subtype) == ("WAV", "FLOAT") and i.channels <= 8:
                out.append(p)
    return out


def _press(p: Path) -> tuple[float, int]:
    """p 옆에 FLAC을 만들고 다시 읽어 확인한다 → (배율, 고친 시각)"""
    at = p.stat().st_mtime_ns
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    top = float(np.abs(x).max(initial=0))
    if not np.isfinite(top):
        raise ValueError(f"깨진 값이 있는 파일: {p.name}")
    # 2의 거듭제곱이라 곱하고 나눠도 값이 그대로다. FLAC은 1을 넘는 값을 담지 못하고, 작은 소리는 그대로 두면 정밀도를 잃는다
    gain = 2.0 ** -max(math.frexp(top)[1], -100) if top else 1.0
    with sf.SoundFile(str(_flac(p)), "w", sr, x.shape[1], format="FLAC", subtype="PCM_24") as f:
        f.comment = json.dumps([gain, at])  # 목록이 깨져도 이것으로 되살린다
        f.write(x * np.float32(gain))
    _sync(_flac(p))
    y, rate = _open(p, gain)
    if rate != sr or y.shape != x.shape or np.abs(y - x).max(initial=0) > ERROR * top:
        raise ValueError(f"줄인 파일이 원래와 다름: {p.name}")
    return gain, at


def _open(p: Path, gain: float) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(_flac(p)), dtype="float32", always_2d=True)
    return (y / np.float32(gain) if gain != 1 else y), sr


def _same(p: Path, size: int, at: int) -> bool:
    """줄이기 시작한 뒤로 고치지 않은 파일인가"""
    try:
        i = p.stat()
        return (i.st_size, i.st_mtime_ns) == (size, at)
    except OSError:
        return False


def pack(folder, idle: float = IDLE) -> int:
    """작업 폴더를 줄인다 → 줄어든 바이트 수. 최근에 썼거나 이미 줄였으면 0. 실패하면 원래대로 둔다."""
    folder = Path(folder)
    if is_packed(folder) or not (folder / "stems").is_dir() or time.monotonic() - _used.get(_key(folder), -1e12) < idle \
            or idle and time.time() - _last(folder) < idle:
        return 0
    seen, when = _stamp(folder), folder.stat()
    with _lock(folder):
        start = _stamp(folder)  # 잠금 파일은 잠글 때 처음 생기기도 한다
        if is_packed(folder) or start[0] != seen[0] or seen[1] and start[1] != seen[1]:
            return 0
        files = _targets(folder)
        if not files:
            return 0
        tmp = _list(folder).with_suffix(".part")

        def press(p):
            if _stamp(folder) != start:
                raise _Busy
            return p.stat().st_size, *_press(p)
        try:
            with ThreadPoolExecutor(2) as ex:
                got = list(ex.map(press, files))
            tmp.write_text(json.dumps({p.relative_to(folder).as_posix(): g[1:] for p, g in zip(files, got)}, ensure_ascii=False), encoding="utf-8")
            _sync(tmp)
            saved = sum(p.stat().st_size - _flac(p).stat().st_size for p in files)
            if _stamp(folder) != start or not all(_same(p, size, at) for p, (size, _, at) in zip(files, got)):
                raise _Busy
            os.replace(tmp, _list(folder))
        except BaseException as e:
            if not is_packed(folder):  # 목록이 있으면 FLAC이 하나뿐인 소리일 수 있다
                for p in files:
                    _flac(p).unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
            if isinstance(e, _Busy):
                return 0
            raise
        for p, (size, _, at) in zip(files, got):
            try:
                if _same(p, size, at):  # 그사이 고친 파일은 남긴다. 풀 때 그대로 쓴다
                    p.unlink()
            except OSError:  # 듣는 중이면 남는다. 풀 때 그대로 쓴다
                pass
        os.utime(folder, ns=(when.st_atime_ns, when.st_mtime_ns))  # 최근 작업 순서가 바뀌지 않게
        return saved


def _read_list(folder: Path) -> dict[Path, tuple[float, int]]:
    """줄인 파일들 {원래 경로: (배율, 고친 시각)}. 목록이 깨졌으면 FLAC에 적어 둔 값으로 되살린다."""
    try:
        return {folder / k: (float(g), int(at)) for k, (g, at) in json.loads(_list(folder).read_text(encoding="utf-8")).items()}
    except (ValueError, TypeError, AttributeError):
        pass
    out = {}
    for f in folder.rglob("*.flac"):
        p = f.with_suffix("")
        if p.suffix not in (".wav", ".now") or LEAVE & set(f.relative_to(folder).parts[:-1]):
            continue
        try:
            with sf.SoundFile(str(f)) as i:
                gain, at = json.loads(i.comment)
            out[p] = float(gain), int(at)
        except (ValueError, TypeError):  # 0.19.0까지는 적어 두지 않았다. 1을 넘던 트랙은 조금 작게 풀린다
            out[p] = 1.0, f.stat().st_mtime_ns
    return out


def wake(folder) -> None:
    """작업을 쓰기 전에 부른다. 줄여 둔 작업이면 풀고, 줄이는 중이면 그만두게 하고 기다린다."""
    folder = Path(folder)
    _touch(folder)
    if not (folder / "stems").is_dir():
        return
    with _lock(folder):
        if not is_packed(folder):
            return
        when, files = folder.stat(), _read_list(folder)

        def back(item):
            p, (gain, at) = item
            if p.is_file() or p.parent.name == "raw" and not _flac(p).is_file():  # raw는 사용자가 지워도 되는 폴더다(README)
                return
            y, sr = _open(p, gain)
            tmp = p.with_name(p.name + ".tmp")
            try:
                sf.write(str(tmp), y, sr, format="WAV", subtype="FLOAT")
                _sync(tmp)
                os.utime(tmp, ns=(at, at))  # 음표 파일이 고친 시각으로 트랙이 그대로인지 확인한다
                os.replace(tmp, p)
            finally:
                tmp.unlink(missing_ok=True)

        with ThreadPoolExecutor(4) as ex:
            list(ex.map(back, files.items()))
        _list(folder).unlink()
        for p in files:
            _flac(p).unlink(missing_ok=True)
        os.utime(folder, ns=(when.st_atime_ns, when.st_mtime_ns))
        _touch(folder)


def pack_idle(root, idle: float = IDLE) -> int:
    """root 안의 쓰지 않는 작업을 모두 줄인다. 하나가 안 되면 넘어간다."""
    saved = 0
    for d in list(Path(root).iterdir()) if Path(root).is_dir() else []:
        try:
            saved += pack(d, idle) if d.is_dir() else 0
        except Exception as e:
            print(f"작업을 줄이지 못함({d.name}): {e}")
    return saved


def keep_small(root) -> None:
    """앱이 켜져 있는 동안 30분마다 쓰지 않는 작업을 줄인다."""
    def run():
        time.sleep(60)
        while True:
            pack_idle(root)
            time.sleep(1800)
    threading.Thread(target=run, daemon=True).start()
