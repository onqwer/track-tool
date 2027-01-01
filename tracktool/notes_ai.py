"""음표를 함께 듣는 공개 모델 MuScriptor(Kyutai·Mirelo, 코드 MIT, 가중치 CC BY-NC 4.0)와 합치는 규칙.

한 악기만 든 소리 70개(고르는 데 쓰지 않은 것)에서 시작 50ms F1이 베이스 78 → 98, 피아노 85 → 94, 녹음 기타 79 → 86점(tests/measure_notes.py).
노래는 이 모델이 크게 못 들어 쓰지 않는다. 가중치는 허깅페이스에서 허락을 받아야 해서 스스로 받지 않고,
models/muscriptor 폴더에 model.safetensors가 있을 때만 쓴다. 그래픽카드가 없으면 너무 느려서 쓰지 않는다."""
from __future__ import annotations

import gc
import os
import re
from pathlib import Path
from typing import Callable

import numpy as np

from .separate import kind

NEAR = 0.05   # 두 귀가 들은 시작이 이 안이면 같은 음(초)
BASS = {"bass", "double-bass"}
STRINGS = ["violin", "viola", "cello", "contrabass", "string_ensemble", "synth_strings"]
BRASS = ["trumpet", "trombone", "tuba", "french_horn", "brass_section"]
REEDS = ["soprano_and_alto_sax", "tenor_sax", "baritone_sax", "oboe", "english_horn", "bassoon", "clarinet", "flutes"]
# 악기를 알려 주고 그 답을 그대로 쓰는 트랙. 소리가 천천히 커져 다른 방법이 시작을 못 찾는 악기들이다
TOLD = {"bowed_strings": STRINGS, "violin": ["violin"], "viola": ["viola"], "cello": ["cello"], "wind": BRASS + REEDS, "brass": BRASS,
        "trumpet": ["trumpet"], "trombone": ["trombone"], "french-horn": ["french_horn"], "tuba": ["tuba"], "woodwind": REEDS,
        "saxophone": REEDS[:3], "flute": ["flutes"], "clarinet": ["clarinet"], "oboe": ["oboe"], "bassoon": ["bassoon"]}


class EarUnavailable(Exception):
    pass


def weights() -> Path:
    from .mega import default_folder
    return default_folder() / "muscriptor" / "model.safetensors"


def ready() -> bool:
    """이 PC에서 쓸 수 있는가(모델을 불러오지는 않는다)."""
    import importlib.util

    import torch
    return (not os.environ.get("TRACKTOOL_BASIC_CHORDS") and weights().is_file() and torch.cuda.is_available()
            and importlib.util.find_spec("muscriptor") is not None)


def listen(paths: dict[str, str | os.PathLike], progress: Callable[[int, int], None] | None = None) -> dict[str, list[tuple[float, float, int]]]:
    """{트랙: 소리 파일} → {트랙: [(시작, 끝, 음)]}. 모델은 한 번만 불러오고 끝나면 그래픽카드를 비운다. 쓸 수 없으면 EarUnavailable."""
    import torch
    model = None
    try:
        from muscriptor.events import NoteEndEvent
        from muscriptor.transcription_model import TranscriptionModel
        model = TranscriptionModel.load_model(weights(), device="cuda", dtype="float32")
        out = {}
        for i, (k, path) in enumerate(paths.items()):
            if progress:
                progress(i, len(paths))
            got = [(float(e.start_event.start_time), float(e.end_time), int(e.start_event.pitch), e.start_event.instrument)
                   for e in model.transcribe(Path(path), instruments=TOLD.get(base(k))) if isinstance(e, NoteEndEvent)]
            out[k] = sorted((s, e, p) for s, e, p, who in got if who != "drums" and 21 <= p <= 108)
        return out
    except torch.cuda.OutOfMemoryError:
        raise EarUnavailable("그래픽카드 메모리가 부족해요.") from None
    except Exception as e:  # 이 모델 때문에 노트 만들기가 멈추면 안 된다
        raise EarUnavailable(f"[{str(e)[:200]}]") from e
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def base(track: str) -> str:
    """트랙 이름에서 악기: bass-copy1 → bass, synth-2 → synth, strings-pick → strings"""
    name = re.sub(r"-(copy)?\d+$", "", kind(track))
    return re.sub(r"-(pick|rest)$", "", name)


def pair(a: list, b: list, near: float = NEAR) -> list[int | None]:
    """a의 음마다 b에서 높이가 같고 시작이 near초 안인 가장 가까운 음의 번호(없으면 None). b의 음은 한 번만 쓴다."""
    at: dict[int, list] = {}
    for i, y in enumerate(b):
        at.setdefault(y[2], []).append((y[0], i))
    used, out = set(), []
    for x in a:
        c = [(abs(s - x[0]), i) for s, i in at.get(x[2], ()) if abs(s - x[0]) <= near and i not in used]
        out.append(min(c)[1] if c else None)
        used.add(out[-1])
    return out


def combine(track: str, app: list[tuple], raw: list[tuple], ear: list[tuple], force: Callable[[float, float, int], float]) -> list[tuple]:
    """세 귀의 답을 합친다: app(앱이 고른 음), raw(음표 찾기 모델이 낸 그대로), ear(MuScriptor). 음은 (시작, 끝, 높이[, 세기]).

    베이스는 MuScriptor의 시작에 앱의 끝, 현악기와 관악기는 MuScriptor 그대로, 나머지는 앱의 음에, 앱이 버렸지만 raw와 MuScriptor가 함께 들은 음을 더한다.
    (앱의 음은 raw에서 고른 것이라 셋 가운데 둘 이상이 들은 음만 남는다.)
    force: 앱이 듣지 못한 음의 세기를 재는 함수."""
    if not ear:   # 통째로 못 들은 트랙은 앱의 답을 지킨다
        return app
    name = base(track)
    if name in BASS or name in TOLD:
        hit = pair(ear, app)
        return sorted((s, max(app[i][1], s + .03) if i is not None and name in BASS else max(e, s + .03), p, app[i][3] if i is not None else force(s, e, p))
                      for (s, e, p), i in zip(ear, hit))
    both = [raw[i] for i in pair(ear, raw) if i is not None]
    out = sorted(both + [app[i] for i, j in enumerate(pair(app, both)) if j is None])
    after: dict[int, float] = {}
    for i in range(len(out) - 1, -1, -1):   # 더한 음이 같은 높이의 다음 음을 덮지 않게
        s, e, p, v = out[i]
        out[i] = (s, max(min(e, after.get(p, e)), s + .03), p, v)
        after[p] = s
    return out
