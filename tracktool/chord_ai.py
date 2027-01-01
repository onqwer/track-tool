"""노래 전체를 듣고 화음을 찾는 공개 모델 SheetSage2(m-a-p, CC BY-NC 4.0). 모델과 그 코드는 처음 쓸 때 PC에만 받는다.

정답 있는 실제 노래 10곡에서 chords.find_chords보다 모든 곡에서 나았다(밑음 68 → 89%, docs/MUSIC_KNOWLEDGE.md 5절).
곡 전체를 한 번에 들려주면 중간부터 시각이 밀려서 40초씩 듣고, 겹친 곳은 창의 가운데 쪽 답을 쓴다."""
from __future__ import annotations

import gc
import os
import re
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from .chords import FLAT, SHARP

MODEL, REVISION = "m-a-p/SheetSage2", "fc5537d158e6045d5f45b3410c831fce638ca4c1"   # 받은 코드를 실행하므로 살펴본 판만 쓴다
SR, LONG, STEP, EDGE = 24000, 40.0, 30.0, 5.0
FILL = 120.0  # 뒤를 조용하게 채워 이 길이로 들려준다. 채우지 않으면 박이 크게 틀린다
ASK = ["timestamp", "downbeat_meter", "key", "chord_full"]
# 모델의 화음 이름(베이스 음과 덧붙은 음은 뺀 것): 앱의 이름
KINDS = {"maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "dim": "dim", "sus4": "sus4", "sus2": "sus2", "maj6": "6", "min6": "m6",
         "hdim7": "m7b5", "dim7": "dim7", "aug": "aug", "9": "7", "11": "7", "13": "7", "maj9": "maj7", "min9": "m7", "min11": "m7", "minmaj7": "m", "": "", "5": "", "1": ""}


class ChordsUnavailable(Exception):
    pass


def _folder() -> Path:
    from .mega import default_folder
    return default_folder() / "sheetsage2"


def load(device: str = "auto"):
    """모델을 불러온다. 없으면 받는다(2.8GB, 처음 한 번)."""
    from .separate import pick_device
    if os.environ.get("TRACKTOOL_BASIC_CHORDS"):  # 테스트가 큰 모델을 받거나 부르지 않게
        raise ChordsUnavailable("화음 모델을 꺼 두었습니다(TRACKTOOL_BASIC_CHORDS).")
    try:
        import mir_eval  # noqa: F401  (모델의 코드가 쓴다)
        import pretty_midi  # noqa: F401
        import torchaudio  # noqa: F401
        from transformers import AutoModel
    except (ImportError, OSError) as e:
        raise ChordsUnavailable("화음 모델에 필요한 것이 없습니다. install_extra.bat을 실행해 주세요.") from e
    try:
        m = AutoModel.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True, cache_dir=str(_folder()),
                                      local_files_only=bool(os.environ.get("TRACKTOOL_NO_DOWNLOAD")))
    except Exception as e:  # 받은 코드라 어떤 오류든 날 수 있다. 화음 때문에 노트 만들기 전체가 멈추면 안 된다
        raise ChordsUnavailable(f"화음 모델을 불러오지 못했습니다. [{str(e)[:200]}]") from e
    m.hparams.input_audio_length = m.config.input_audio_length = FILL
    return m.eval().to(pick_device(device))


def _rows(p: Path) -> list[list[str]]:
    return [x.split("\t") for x in p.read_text(encoding="utf-8").splitlines() if x]


def listen(model, y: np.ndarray, progress: Callable[[float], None] | None = None) -> dict[str, list]:
    """y: 24kHz 모노. 반환 {beat·downbeat: [(시각, …)], chord·key: [(시작, 끝, 이름)]}"""
    import torch
    end, start = len(y) / SR, 0.0
    points, spans = {"beat": [], "downbeat": []}, {"chord": [], "key": []}
    # bf16은 RTX 20 시리즈에 회로가 없어 매우 느리다. 그런 그래픽카드에서는 줄이지 않고 센다
    kind = "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else "fp32"
    while True:
        stop = min(start + LONG, end)
        lo, hi = start + EDGE if start else 0.0, end if stop >= end else stop - EDGE
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            model.transcribe(y[int(start * SR):int(stop * SR)], sampling_rate=SR, output_dir=d, dtype=kind, prompts=ASK,
                             overlap_seconds=0, lookahead_seconds=0)
            for k, v in points.items():
                v += [(float(r[0]) + start, *r[1:]) for r in _rows(Path(d) / f"{k}.lab") if lo <= float(r[0]) + start < hi]
            for k, v in spans.items():
                v += [(max(float(r[0]) + start, lo), min(float(r[1]) + start, hi), r[2]) for r in _rows(Path(d) / f"{k}.lab")
                      if float(r[1]) + start > lo and float(r[0]) + start < hi]
        if progress:
            progress(min(hi / end, 1.0))
        if stop >= end:
            return {**points, **spans}
        start += STEP


def parse(name: str) -> tuple[int, str] | None:
    """"F#:min7/b3" → (6, "m7"). 화음 없음(N)이나 모르는 이름은 None"""
    m = re.fullmatch(r"([A-G](?:#|b)?)(?::([^/(]*)(\([^)]*\))?)?(?:/.*)?", name)
    if not m:
        return None
    root, kind, more = m[1], m[2] if m[2] is not None else "maj", m[3] or ""
    r = SHARP.index(root) if root in SHARP else FLAT.index(root) if root in FLAT else {"Cb": 11, "Fb": 4, "E#": 5, "B#": 0}[root]
    if kind == "sus4" and "b7" in more:
        return r, "7sus4"
    return (r, KINDS[kind]) if kind in KINDS else None


def tidy(rows: list) -> list[dict]:
    """모델의 화음 줄 → [{start, end, root, shape}]. 이어진 같은 화음은 하나로 합친다."""
    out: list[dict] = []
    for s, e, name in rows:
        got = parse(name)
        if got is None or e - s < 0.02:
            continue
        if out and s - out[-1]["end"] < 0.02 and (out[-1]["root"], out[-1]["shape"]) == got:
            out[-1]["end"] = e
        else:
            out.append({"start": max(s, out[-1]["end"]) if out else s, "end": e, "root": got[0], "shape": got[1]})
    return [c for c in out if c["end"] > c["start"]]


def key_name(name: str) -> str | None:
    """모델의 조 이름 "A:minor"·"Bb:maj" → notation.parse_key가 읽는 "A minor"·"Bb major". 조 없음(N)이나 모르는 이름은 None"""
    m = re.fullmatch(r"([A-G](?:#|b)?)(?::(.*))?", name.strip())
    if not m:
        return None
    mode = (m[2] or "maj").lower()
    if mode.startswith("min"):
        return f"{m[1]} minor"
    return f"{m[1]} major" if mode.startswith("maj") else None


def keys(rows: list) -> list[dict]:
    """모델의 조 줄 → [{s, e, n}] (이어진 같은 조는 하나로)."""
    out: list[dict] = []
    for s, e, name in rows:
        n = key_name(name)
        if n is None or e - s < 0.02:
            continue
        if out and s - out[-1]["e"] < 0.02 and out[-1]["n"] == n:
            out[-1]["e"] = round(e, 3)
        else:
            out.append({"s": round(max(s, out[-1]["e"]) if out else s, 3), "e": round(e, 3), "n": n})
    return [k for k in out if k["e"] > k["s"]]


def main_key(spans: list[dict]) -> str | None:
    """곡 전체의 조: 시간의 합이 가장 긴 조. 같으면 먼저 나온 조."""
    total: dict[str, float] = {}
    for k in spans:
        total[k["n"]] = total.get(k["n"], 0.0) + k["e"] - k["s"]
    return max(total, key=total.get) if total else None


def resample(y: np.ndarray, sr: int) -> np.ndarray:
    """모델이 배울 때와 같은 방법으로 24kHz로 바꾼다. librosa로 바꾸면 한 곡에서 박이 97 → 83%, 화음 밑음이 98 → 94%로 떨어졌다."""
    import torch
    import torchaudio
    return torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y, np.float32)), sr, SR).numpy()


def find(y: np.ndarray, sr: int, progress: Callable[[float], None] | None = None, model=None) -> list[dict]:
    """곡(모노)의 화음 [{start, end, root, shape}]. 쓸 수 없으면 ChordsUnavailable."""
    return hear(y, sr, progress, model)["chords"]


def hear(y: np.ndarray, sr: int, progress: Callable[[float], None] | None = None, model=None) -> dict:
    """곡(모노)의 {chords: [{start, end, root, shape}], keys: [{s, e, n}]}. 조는 모델이 화음과 함께 듣고 낸 것을 버리지 않고 쓴다.
    쓸 수 없으면 ChordsUnavailable."""
    import torch
    if len(y) < sr or np.abs(y).max() < 1e-4:
        return {"chords": [], "keys": []}
    for device in ("auto", "cpu"):
        m = None
        try:
            m = model or load(device)
            got = listen(m, resample(y, sr), progress)
            return {"chords": tidy(got["chord"]), "keys": keys(got["key"])}
        except torch.cuda.OutOfMemoryError:  # 다른 프로그램이 그래픽카드를 쓰는 중이면 느려도 CPU로 듣는다
            if device == "cpu" or model:
                raise ChordsUnavailable("그래픽카드 메모리가 부족해 화음 모델을 쓰지 못했습니다.") from None
        except ChordsUnavailable:
            raise
        except Exception as e:
            raise ChordsUnavailable(f"화음 모델이 이 곡을 듣지 못했습니다. [{str(e)[:200]}]") from e
        finally:
            del m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return {"chords": [], "keys": []}
