"""Pedalboard(Spotify, GPLv3)로 VST3 악기 연주(클라우드 G2, docs/CLOUD_PR22.md 판정 반영). 설치돼 있을 때만 쓰고, 앱의 기본 동작은 바꾸지 않는다.

render_vst(notes, seconds, sr, 플러그인 경로) → (2, 샘플). 무료 VST3 악기(예: Surge XT, Vital, Spitfire LABS, Decent Sampler)를
사용자가 받아 둔 것으로 쓴다.
- 윈도우의 `악기.vst3`는 폴더(묶음)다. 그 안의 `Contents/x86_64-win/*.vst3`를 찾아 부른다(resolve).
- 악기는 따로 띄운 프로세스의 주 스레드에서 부르고 연주한다. VST3는 처음 부를 때 주 스레드를 요구하고, 앱은 요청을 다른 스레드에서
  처리하기 때문이다. 악기가 멈추거나 죽어도 앱은 살고, 프로세스를 살려 두어 두 번째부터는 부르는 시간이 들지 않는다.
- 연주마다 악기를 처음 불렀을 때의 상태로 되돌린 뒤 params를 넣는다. 앞 연주의 설정이 남지 않는다.
  Surge XT처럼 통째 상태(raw_state)를 다음 소리를 만들 때에야 적용하는 악기가 있어, 되돌린 뒤 빈 소리를 짧게(FLUSH초) 한 번
  만들어 상태를 먼저 적용시키고 params를 넣는다. 안 그러면 바로 뒤에 넣은 params를 상태가 덮어쓴다(새 PC에서 잼).
  또 통째 상태로 소리는 처음으로 돌아가도 pedalboard가 기억하는 매개변수 값은 앞 연주의 값으로 남아, 같은 값을 다시 넣으면
  악기에 전해지지 않는다. 그래서 앞 연주에서 바꾼 매개변수는 처음 raw_value로 직접 되돌린 뒤 params를 넣는다(새 PC에서 잼).
- 크기는 악기가 낸 그대로다(음이 많으면 1을 넘을 수 있다). 저장하는 쪽에서 잘리지 않게 맞춘다.

설치: pip install pedalboard  (윈도우·맥·리눅스 휠 있음). GPLv3라 앱에 넣어 배포하면 THIRD_PARTY.md에 적는다.
"""
from __future__ import annotations

import importlib
import importlib.util
import multiprocessing as mp
import threading
from pathlib import Path

import numpy as np

FLUSH = 0.05       # 되돌린 상태를 적용시키려고 만드는 빈 소리의 길이(초). 새 PC의 Surge XT에서 0.05초로 됨
TAIL = 2.0          # 악기의 여운을 위해 더 만드는 시간(초). 곡 길이에서 자른다
LOAD_WAIT = 120.0   # 악기를 처음 부를 때 기다리는 시간(초)
PLAY_WAIT = 60.0    # 연주를 기다리는 시간(초). 곡 길이의 절반을 더한다
LOADER = "pedalboard:load_plugin"
ARCHES = ("x86_64-win", "arm64x-win", "arm64ec-win", "arm64-win", "x86-win")


def available() -> bool:
    return importlib.util.find_spec("pedalboard") is not None


def resolve(path: str | Path) -> Path:
    """VST3 경로 → 부를 파일. 윈도우 묶음 폴더는 안의 Contents/<아키텍처>/*.vst3, 맥의 묶음 폴더와 파일은 그대로."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"VST3 악기를 찾지 못했어요: {p}")
    if p.is_dir():
        for arch in ARCHES:
            hits = sorted((p / "Contents" / arch).glob("*.vst3"))
            if hits:
                return hits[0]
    return p


def note_messages(notes, channel: int = 0) -> list[tuple[bytes, float]]:
    """(시작, 끝, 음높이, 세기 0~1) → Pedalboard가 받는 (MIDI 바이트, 초) 목록. 같은 때는 끄기가 켜기보다 먼저."""
    ev = []
    for s, e, p, v in notes:
        if e <= s or not 0 <= int(p) <= 127:
            continue
        vel = int(min(max(round(float(v) * 127), 1), 127))
        ev.append((float(s), 1, bytes([0x90 | channel, int(p), vel])))
        ev.append((float(e), 0, bytes([0x80 | channel, int(p), 0])))
    ev.sort(key=lambda t: (t[0], t[1]))
    return [(m, t) for t, _, m in ev]


# ---------------------------------------------------------------- 한 프로세스 안에서 부르고 연주하기
class Player:
    """불러 둔 악기들. 처음 불렀을 때의 상태를 적어 두었다가 연주마다 되돌린다."""

    def __init__(self, loader: str = LOADER):
        mod, fn = loader.split(":")
        self._load = getattr(importlib.import_module(mod), fn)
        self._plugins: dict[str, tuple[object, object]] = {}
        self._first_raw: dict[str, dict[str, float]] = {}   # 악기마다 매개변수의 처음 raw_value
        self._changed: dict[str, set[str]] = {}             # 악기마다 앞 연주에서 바꾼 매개변수

    def load(self, path: str):
        if path not in self._plugins:
            plug = self._load(path)
            if not getattr(plug, "is_instrument", True):
                raise ValueError(f"악기가 아니라 효과 플러그인이에요: {path}")
            self._plugins[path] = (plug, _snapshot(plug))
            self._first_raw[path] = _raw_values(plug)
        return self._plugins[path]

    def render(self, path: str, notes, seconds: float, sr: int, params: dict | None = None) -> np.ndarray:
        plug, first = self.load(path)
        if _restore(plug, first) == "raw":
            _flush(plug, sr)
        first_raw = self._first_raw.get(path, {})
        for k in self._changed.pop(path, set()):
            _set_raw(plug, k, first_raw.get(k))
        self._changed[path] = set(params or {})  # 넣다가 오류가 나도 이미 들어간 것을 다음에 되돌리게 먼저 적는다
        for k, v in (params or {}).items():
            setattr(plug, k, v)
        return play(plug, notes, seconds, sr)


def _raw_values(plug) -> dict[str, float]:
    """매개변수마다의 처음 raw_value(0~1). 내주지 않는 악기는 빈 값."""
    out = {}
    try:
        for k, p in getattr(plug, "parameters", {}).items():
            try:
                out[k] = float(p.raw_value)
            except Exception:  # noqa: BLE001 - raw_value가 없는 매개변수
                pass
    except Exception:  # noqa: BLE001
        pass
    return out


def _set_raw(plug, name: str, value) -> None:
    if value is None:
        return
    try:
        plug.parameters[name].raw_value = value
    except Exception:  # noqa: BLE001 - 읽기만 되거나 사라진 매개변수
        pass


def _snapshot(plug):
    """악기의 처음 상태: 통째 상태(raw_state)가 있으면 그것, 없으면 매개변수 값들."""
    try:
        return ("raw", bytes(plug.raw_state))
    except Exception:  # noqa: BLE001 - 상태를 내주지 않는 악기
        pass
    try:
        return ("params", {k: getattr(plug, k) for k in getattr(plug, "parameters", {})})
    except Exception:  # noqa: BLE001
        return None


def _restore(plug, first) -> str | None:
    """처음 상태로 되돌리고, 무엇으로 되돌렸는지("raw" | "params")를 돌려준다."""
    if not first:
        return None
    kind, data = first
    if kind == "raw":
        try:
            plug.raw_state = data
            return "raw"
        except Exception:  # noqa: BLE001
            return None
    for k, v in data.items():
        try:
            setattr(plug, k, v)
        except Exception:  # noqa: BLE001 - 읽기만 되는 매개변수
            pass
    return "params"


def _flush(plug, sr: int) -> None:
    """음 없이 짧은 소리를 만들어, 넣어 둔 통째 상태를 악기가 적용하게 한다. 그 소리는 버리고 여운이 남지 않게 되돌린다."""
    try:
        plug([], duration=FLUSH, sample_rate=sr, num_channels=2)
    except Exception:  # noqa: BLE001 - 빈 소리를 못 만드는 악기는 그대로 둔다
        pass
    if hasattr(plug, "reset"):
        plug.reset()


def play(plug, notes, seconds: float, sr: int) -> np.ndarray:
    """불러 둔 악기(부를 수 있는 것)로 음표를 연주해 (2, 샘플) float32."""
    n = int(round(seconds * sr))
    msgs = note_messages([q for q in notes if q[0] < seconds])
    if hasattr(plug, "reset"):
        plug.reset()  # 앞 연주의 여운이 넘어오지 않게
    y = np.asarray(plug(msgs, duration=seconds + TAIL, sample_rate=sr, num_channels=2), np.float32)
    if y.ndim == 1:
        y = np.stack([y, y])
    y = y[:, :n] if y.shape[1] >= n else np.pad(y, ((0, 0), (0, n - y.shape[1])))
    x = min(int(0.01 * sr), n)
    if x:
        y[:, -x:] *= np.linspace(1, 0, x, dtype=np.float32)  # 곡 끝에서 뚝 끊기지 않게(play.perform과 같다)
    return y


def _serve(conn, loader):
    """따로 띄운 프로세스: 주 스레드에서 요청을 하나씩 받아 부르고 연주한다."""
    player = Player(loader)
    while True:
        try:
            ask = conn.recv()
        except (EOFError, OSError):
            return
        if ask is None:
            return
        try:
            conn.send(("ok", player.render(*ask)))
        except Exception as e:  # noqa: BLE001 - 악기의 오류는 앱에 글로 돌려준다
            conn.send(("error", str(e) or type(e).__name__))


# ---------------------------------------------------------------- 앱 쪽: 프로세스를 띄우고 기다리기
class _Host:
    def __init__(self):
        self.proc = self.conn = None
        self.loader = None
        self.loaded: set[str] = set()
        self.lock = threading.Lock()

    def _start(self, loader):
        self.close()
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, loader), daemon=True, name="tracktool-vst")
        self.proc.start()
        child.close()
        self.loader, self.loaded = loader, set()

    def close(self):
        if self.proc is not None:
            try:
                self.conn.send(None)
            except (OSError, BrokenPipeError):
                pass
            self.proc.join(2)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(2)
        self.proc = self.conn = None
        self.loaded = set()

    def render(self, path, notes, seconds, sr, params, loader, wait):
        with self.lock:
            if self.proc is None or not self.proc.is_alive() or self.loader != loader:
                self._start(loader)
            first = path not in self.loaded
            limit = wait if wait is not None else (LOAD_WAIT if first else 0) + PLAY_WAIT + seconds / 2
            self.conn.send((path, [tuple(map(float, q)) for q in notes], float(seconds), int(sr), dict(params or {})))
            if not self.conn.poll(limit):
                self.close()
                raise ValueError(f"VST3 악기가 {limit:.0f}초 안에 답하지 않아 멈췄어요. 다시 해 보거나 다른 악기를 골라 주세요.")
            try:
                kind, got = self.conn.recv()
            except (EOFError, OSError):
                self.close()
                raise ValueError("VST3 악기가 연주하다 멈췄어요. 앱은 그대로예요. 다른 악기를 골라 주세요.") from None
            if kind == "error":
                raise ValueError(f"VST3 악기를 쓰지 못했어요: {got}")
            self.loaded.add(path)
            return got


_host = _Host()


def render_vst(notes, seconds: float, sr: int, plugin, params: dict | None = None, wait: float | None = None,
               loader: str = LOADER) -> np.ndarray:
    """음표 [(시작, 끝, 음높이, 세기 0~1)]를 VST3 악기로 연주해 (2, 샘플) float32.
    plugin이 경로면 따로 띄운 프로세스에서(어느 스레드에서 불러도 된다), 이미 불러 둔 악기면 이 자리에서 연주한다.
    wait: 기다리는 시간(초), 없으면 처음 부를 때 LOAD_WAIT + PLAY_WAIT + 곡 길이/2."""
    if not isinstance(plugin, (str, Path)):
        return play(plugin, notes, seconds, sr)
    return _host.render(str(resolve(plugin)), notes, seconds, sr, params, loader, wait)


def close() -> None:
    """악기 프로세스를 닫는다(앱을 끝낼 때)."""
    _host.close()
