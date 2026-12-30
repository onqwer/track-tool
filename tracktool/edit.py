"""트랙 편집과 믹스다운: 볼륨·팬·뮤트·솔로, 구간 자르기, 페이드, 피치·템포 변경, 내보내기."""
from __future__ import annotations

import json
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import effects
from .audio_io import load_audio, save_audio, to_stereo

SHAPED_MB = 400  # 효과를 건 소리를 기억해 두는 한도


@dataclass
class TrackSettings:
    gain_db: float = 0.0
    pan: float = 0.0          # -1(왼쪽) ~ 0(가운데) ~ +1(오른쪽)
    mute: bool = False
    solo: bool = False


@dataclass
class EditOptions:
    start_sec: float = 0.0
    end_sec: float | None = None   # None이면 끝까지
    fade_in_sec: float = 0.0
    fade_out_sec: float = 0.0
    semitones: float = 0.0         # 피치 변경(반음)
    tempo: float = 1.0             # 템포 배율(1.0 = 원래 속도)
    normalize: bool = True         # 피크를 -1 dBFS로 맞춤(클리핑 방지)
    target_peak_db: float = -1.0


@dataclass
class Session:
    """분리된 트랙 묶음. stems: {이름: 파일 경로}"""
    stems: dict[str, Path]
    settings: dict[str, TrackSettings] = field(default_factory=dict)
    fx: dict[str, dict] = field(default_factory=dict)     # 트랙마다의 효과(effects.py)
    auto: dict[str, dict] = field(default_factory=dict)   # 볼륨·좌우 자동화

    def __post_init__(self):
        self.stems = {k: Path(v) for k, v in self.stems.items()}
        for k in self.stems:
            self.settings.setdefault(k, TrackSettings())

    def load(self) -> tuple[dict[str, np.ndarray], int]:
        arrays, sr = {}, None
        with ThreadPoolExecutor(3) as ex:
            read = dict(zip(self.stems, ex.map(load_audio, self.stems.values())))
        for name, p in self.stems.items():
            a, s = read.pop(name)
            sr = sr or s
            if s != sr:
                a, s = load_audio(p, sr=sr)
            arrays[name] = shaped(p, to_stereo(a), sr, self.fx.get(name), self.auto.get(name))
        # 길이 맞추기
        n = max(a.shape[1] for a in arrays.values())
        for k, a in arrays.items():
            if a.shape[1] < n:
                arrays[k] = np.pad(a, ((0, 0), (0, n - a.shape[1])))
        return arrays, sr


_shaped: dict = {}  # 효과를 건 소리. 볼륨만 바꿀 때 다시 계산하지 않는다
_shaped_lock = threading.Lock()


def shaped(path, audio: np.ndarray, sr: int, fx: dict | None, auto: dict | None) -> np.ndarray:
    """효과 → 자동화를 건 소리. 둘 다 없으면 받은 그대로."""
    if effects.active(effects.clean(fx)):
        key = (str(path), os.stat(path).st_mtime_ns, sr, json.dumps(effects.clean(fx), sort_keys=True))
        with _shaped_lock:
            got = _shaped.pop(key, None)
        if got is None:
            got = effects.apply(audio, sr, fx)
        with _shaped_lock:
            _shaped[key] = got
            while len(_shaped) > 1 and sum(a.nbytes for a in _shaped.values()) > SHAPED_MB * 2 ** 20:
                _shaped.pop(next(iter(_shaped)))
        audio = got
    return effects.ride(audio, sr, auto)


def active_tracks(settings: dict[str, TrackSettings]) -> list[str]:
    solos = [k for k, s in settings.items() if s.solo]
    if solos:
        return solos
    return [k for k, s in settings.items() if not s.mute]


def apply_track(audio: np.ndarray, s: TrackSettings) -> np.ndarray:
    g = 10 ** (s.gain_db / 20)
    pan = float(np.clip(s.pan, -1, 1))
    left = g * min(1.0, 1.0 - pan)
    right = g * min(1.0, 1.0 + pan)
    out = audio.copy()
    out[0] *= left
    out[1] *= right
    return out


def apply_edit(audio: np.ndarray, sr: int, opt: EditOptions, final: bool = True) -> np.ndarray:
    """구간 자르기 → 피치·템포 → 페이드 → (final이면) 노멀라이즈."""
    n = audio.shape[1]
    a = int(max(0.0, opt.start_sec) * sr)
    b = n if opt.end_sec is None or opt.end_sec <= 0 else min(n, int(opt.end_sec * sr))
    if b <= a:
        raise ValueError("구간 끝이 시작보다 앞에 있습니다.")
    out = audio[:, a:b].copy()

    if abs(opt.semitones) > 1e-3 or abs(opt.tempo - 1.0) > 1e-3:
        import librosa
        chans = []
        for ch in out:
            if abs(opt.tempo - 1.0) > 1e-3:
                ch = librosa.effects.time_stretch(ch, rate=opt.tempo)
            if abs(opt.semitones) > 1e-3:
                ch = librosa.effects.pitch_shift(ch, sr=sr, n_steps=opt.semitones)
            chans.append(ch)
        m = min(len(c) for c in chans)
        out = np.stack([c[:m] for c in chans]).astype(np.float32)

    m = out.shape[1]
    fi = min(m, int(opt.fade_in_sec * sr))
    fo = min(m, int(opt.fade_out_sec * sr))
    if fi > 0:
        out[:, :fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    if fo > 0:
        out[:, m - fo:] *= np.linspace(1, 0, fo, dtype=np.float32)

    if final and opt.normalize:
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 1e-6:
            out *= (10 ** (opt.target_peak_db / 20)) / peak
    return out


def mixdown(session: Session, opt: EditOptions | None = None) -> tuple[np.ndarray, int]:
    opt = opt or EditOptions()
    arrays, sr = session.load()
    names = active_tracks(session.settings)
    if not names:
        n = next(iter(arrays.values())).shape[1]
        mix = np.zeros((2, n), dtype=np.float32)
    else:
        mix = sum(apply_track(arrays[k], session.settings[k]) for k in names)
    return apply_edit(mix.astype(np.float32), sr, opt), sr


def export_all(session: Session, out_dir: str | os.PathLike, opt: EditOptions | None = None,
               fmt: str = "wav", basename: str = "mix", stems_too: bool = True,
               mix: tuple[np.ndarray, int] | None = None) -> dict[str, Path]:
    """믹스 파일과(선택) 편집된 개별 트랙들, 그리고 그 묶음 zip을 만든다. mix를 주면 그 소리를 믹스로 쓴다."""
    opt = opt or EditOptions()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "wav" if fmt.startswith("wav") else fmt
    mix, sr = mix or mixdown(session, opt)
    files = {"mix": save_audio(mix, sr, out_dir / f"{basename}.{ext}", fmt)}

    if stems_too:
        arrays, sr = session.load()
        stem_opt = EditOptions(**{**opt.__dict__, "normalize": False})
        active = active_tracks(session.settings)
        edited = {name: apply_edit(apply_track(arrays[name], session.settings[name]), sr, stem_opt, final=False)
                  for name in session.stems if name in active}
        # 하나라도 0 dBFS를 넘으면 저장할 때 잘려 찌그러지므로, 트랙끼리의 비율이 그대로이게 모두 같은 만큼 줄인다
        peak = max((float(np.max(np.abs(a))) for a in edited.values() if a.size), default=0.0)
        scale = 10 ** (opt.target_peak_db / 20) / peak if peak > 1.0 else 1.0
        for name, a in edited.items():
            files[name] = save_audio(a * scale, sr, out_dir / f"{basename}_{name}.{ext}", fmt)
        zpath = out_dir / f"{basename}_all.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for k, p in files.items():
                z.write(p, p.name)
        files["zip"] = zpath
    return files
