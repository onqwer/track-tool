"""쓰지 않는 작업을 FLAC으로 줄여 둔다.

편집 중인 트랙은 32비트 WAV라 4분 30초 곡 하나에 1.2GB쯤 쓴다. 한동안 쓰지 않은 작업의 WAV를 24비트 FLAC으로 바꾸고,
다시 쓸 때 같은 이름의 WAV로 푼다. 오차는 가장 큰 값의 1천만분의 1보다 작다(-138dB). MP3는 트랙을 모두 더해도 원곡이
되지 않아(차이 -39dB, 드럼의 높은 소리는 -20dB) 쓰지 않는다.

순서: 모두 FLAC으로 쓰고 다시 읽어 확인 → 목록 저장 → WAV 지움. 어디서 멈춰도 둘 중 하나는 온전하다."""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

LIST = "_packed.json"       # stems 폴더에 둔다. {파일(작업 폴더 기준): [줄인 배율, 고친 시각]}
IDLE = 3 * 3600             # 이만큼(초) 쓰지 않은 작업만 줄인다
SMALL = 1 << 20             # 이보다 작은 파일은 줄여도 이득이 없다
LEAVE = {"export", "listen"}  # 내보낸 파일은 사용자의 것이라 건드리지 않는다
ERROR = 1e-6                # 다시 읽은 값이 가장 큰 값의 이만큼보다 다르면 줄이지 않는다
_used: dict[str, float] = {}
_locks: dict[str, threading.RLock] = {}
_guard = threading.Lock()


def _key(folder) -> str:
    return os.path.normcase(os.path.abspath(folder))


def _lock(folder) -> threading.RLock:
    with _guard:
        return _locks.setdefault(_key(folder), threading.RLock())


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
    gain = 1.0 if top < 1 else 1 / (top * 1.0001)  # FLAC은 1을 넘는 값을 담지 못한다
    sf.write(str(_flac(p)), x * np.float32(gain) if gain != 1 else x, sr, format="FLAC", subtype="PCM_24")
    y, rate = _open(p, gain)
    if rate != sr or y.shape != x.shape or np.abs(y - x).max(initial=0) > ERROR * max(top, 1.0):
        raise ValueError(f"줄인 파일이 원래와 다름: {p.name}")
    return gain, at


def _open(p: Path, gain: float) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(_flac(p)), dtype="float32", always_2d=True)
    return (y / np.float32(gain) if gain != 1 else y), sr


def pack(folder, idle: float = IDLE) -> int:
    """작업 폴더를 줄인다 → 줄어든 바이트 수. 최근에 썼거나 이미 줄였으면 0. 실패하면 원래대로 둔다."""
    folder = Path(folder)
    with _lock(folder):
        if is_packed(folder) or time.monotonic() - _used.get(_key(folder), -1e12) < idle or not (folder / "stems").is_dir():
            return 0
        when, files = folder.stat(), _targets(folder)
        if not files:
            return 0
        tmp = _list(folder).with_suffix(".part")
        try:
            with ThreadPoolExecutor(2) as ex:
                got = list(ex.map(_press, files))
            tmp.write_text(json.dumps({p.relative_to(folder).as_posix(): g for p, g in zip(files, got)}, ensure_ascii=False), encoding="utf-8")
            saved = sum(p.stat().st_size - _flac(p).stat().st_size for p in files)
            os.replace(tmp, _list(folder))
        except BaseException:
            for p in files:
                _flac(p).unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
            raise
        for p in files:
            try:
                p.unlink()
            except OSError:  # 듣는 중이면 남는다. 풀 때 그대로 쓴다
                pass
        os.utime(folder, ns=(when.st_atime_ns, when.st_mtime_ns))  # 최근 작업 순서가 바뀌지 않게
        return saved


def wake(folder) -> None:
    """작업을 쓰기 전에 부른다. 줄여 둔 작업이면 푼다."""
    folder = Path(folder)
    _used[_key(folder)] = time.monotonic()
    if not is_packed(folder):
        return
    with _lock(folder):
        if not is_packed(folder):
            return
        when = folder.stat()
        files = {folder / k: v for k, v in json.loads(_list(folder).read_text(encoding="utf-8")).items()}

        def back(item):
            p, (gain, at) = item
            if p.is_file():
                return
            y, sr = _open(p, gain)
            tmp = p.with_name(p.name + ".tmp")
            try:
                sf.write(str(tmp), y, sr, format="WAV", subtype="FLOAT")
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
        _used[_key(folder)] = time.monotonic()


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
