"""Pedalboard(Spotify, GPLv3)로 여는 선택 경로 둘 (클라우드 G2). 설치돼 있을 때만 쓰고, 앱의 기본 동작은 바꾸지 않는다.

1) VST3 악기로 음표 연주: render_vst(notes, seconds, sr, 플러그인 경로) → (2, 샘플).
   무료 VST3 악기(예: Spitfire LABS, Decent Sampler, Surge XT, Vital)를 그대로 쓸 수 있다. 플러그인은 사용자가 받아 둔 것을 쓴다.
2) Rubber Band R3로 음정 바꾸기: shift_pitch(x, sr, ratio) — flex.shift_pitch와 같은 모양의 입력(ratio는 STEP초마다의 배율).
   Pedalboard 안에 Rubber Band가 들어 있다. preserve_formants로 음색(포먼트)을 지킨다.
   켜는 법: 환경 변수 TRACKTOOL_PITCH=rubberband (flex.shift_pitch가 이쪽으로 넘긴다).

설치: pip install pedalboard  (윈도우·맥·리눅스 휠 있음). GPLv3이라 앱에 넣어 배포하면 THIRD_PARTY.md에 적는다.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

STEP = 0.005      # flex.STEP과 같다: ratio 한 칸의 길이(초)
EDGE = 0.012      # 고친 곳과 원본을 잇는 시간(초), flex.EDGE와 같다
PAD = 0.1         # 고칠 구간 앞뒤로 함께 넘기는 여유(초). Rubber Band가 앞뒤를 보고 다듬는다
TAIL = 2.0        # 악기의 여운을 위해 더 만드는 시간(초). 곡 길이에서 자른다
_plugins: dict[str, object] = {}


def available() -> bool:
    return importlib.util.find_spec("pedalboard") is not None


def shift_pitch(x: np.ndarray, sr: int, ratio, formants: bool = True) -> np.ndarray:
    """(채널, 샘플)의 높이를 ratio(STEP마다의 배율)만큼 바꾼다. 길이는 그대로, ratio가 1인 곳은 원본 그대로.
    바뀌는 곳마다 앞뒤 PAD를 붙여 Rubber Band에 넘기고, EDGE 동안 원본과 겹쳐 잇는다."""
    import pedalboard as PB
    x = np.asarray(x, np.float32)
    n = x.shape[1]
    ratio = np.asarray(ratio, float)
    semi = 12 * np.log2(np.maximum(ratio, 1e-3))
    on = np.abs(semi) > 1e-3
    out = x.copy()
    if not on.any():
        return out
    per = np.interp(np.arange(n) / sr, np.arange(len(semi)) * STEP, semi)  # 샘플마다의 반음
    edge, pad = int(EDGE * sr), int(PAD * sr)
    k = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    for a, b in zip(k[::2], k[1::2]):
        s, e = max(int(a * STEP * sr) - edge, 0), min(int(b * STEP * sr) + edge, n)
        lo, hi = max(s - pad, 0), min(e + pad, n)
        seg = x[:, lo:hi]
        curve = per[lo:hi].copy()
        curve[:s - lo] = 0
        curve[e - lo:] = 0
        y = PB.time_stretch(seg, sr, 1.0, curve.astype(np.float64), high_quality=True, preserve_formants=formants)
        y = y[:, :seg.shape[1]] if y.shape[1] >= seg.shape[1] else np.pad(y, ((0, 0), (0, seg.shape[1] - y.shape[1])))
        w = np.zeros(seg.shape[1], np.float32)  # 고친 쪽의 무게: s~e에서 1, 앞뒤 edge 동안 0으로
        w[s - lo:e - lo] = 1
        ramp = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2 if edge else np.zeros(0)
        w[max(s - lo - edge, 0):s - lo] = ramp[edge - (s - lo - max(s - lo - edge, 0)):]
        tail = w[e - lo:e - lo + edge]
        tail[:] = ramp[::-1][:len(tail)]
        out[:, lo:hi] = seg * (1 - w) + y * w
    return out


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


def load(path: str | Path, params: dict | None = None):
    """VST3 악기를 불러 둔다(같은 경로는 한 번만)."""
    path = str(path)
    if path not in _plugins:
        if not Path(path).exists():
            raise ValueError(f"VST3 악기를 찾지 못했어요: {path}")
        import pedalboard as PB
        plug = PB.load_plugin(path)
        if not getattr(plug, "is_instrument", True):
            raise ValueError(f"악기가 아니라 효과 플러그인이에요: {path}")
        _plugins[path] = plug
    plug = _plugins[path]
    for k, v in (params or {}).items():
        setattr(plug, k, v)
    return plug


def render_vst(notes, seconds: float, sr: int, plugin, params: dict | None = None) -> np.ndarray:
    """음표를 VST3 악기로 연주해 (2, 샘플) float32. plugin은 경로나 이미 불러 둔 플러그인(부를 수 있는 것)."""
    plug = load(plugin, params) if isinstance(plugin, (str, Path)) else plugin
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
