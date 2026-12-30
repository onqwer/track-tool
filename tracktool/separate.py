"""트랙(스템) 분리. MVSep Mega 53 모델로 53가지 소리를 찾은 뒤, 곡에 있는 악기만 겹치지 않게 골라 저장한다."""
from __future__ import annotations

import gc
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_io import load_audio, save_audio, to_stereo
from .plan import FRAME_SEC, MIX_FILE, RAW_GAIN, StemStat, apply_plan, choose_stems, save_stats

# 트랙 이름: 한글 이름 (화면에 나오는 순서)
STEM_KO = {
    "vocals": "보컬", "lead-vocal": "리드 보컬", "back-vocal": "코러스",
    "drums": "드럼", "kick": "킥", "snare": "스네어", "hh": "하이햇", "toms": "탐",
    "percussion": "타악기", "congas": "콩가", "tambourine": "탬버린", "triangle": "트라이앵글", "timpani": "팀파니",
    "bells": "벨", "glockenspiel": "글로켄슈필", "marimba": "마림바", "wind-chimes": "윈드차임",
    "bass": "베이스", "double-bass": "콘트라베이스",
    "guitar": "기타", "acoustic-guitar": "통기타", "electric-guitar": "일렉 기타",
    "ukulele": "우쿨렐레", "mandolin": "만돌린", "banjo": "밴조", "dobro": "도브로", "sitar": "시타르", "harp": "하프",
    "keys": "건반", "piano": "피아노", "digital-piano": "디지털 피아노", "organ": "오르간", "harpsichord": "하프시코드",
    "accordion": "아코디언", "synth": "신스",
    "bowed_strings": "현악기", "violin": "바이올린", "viola": "비올라", "cello": "첼로",
    "wind": "관악기", "brass": "금관악기", "trumpet": "트럼펫", "trombone": "트롬본", "french-horn": "호른", "tuba": "튜바",
    "woodwind": "목관악기", "saxophone": "색소폰", "flute": "플루트", "clarinet": "클라리넷", "oboe": "오보에",
    "bassoon": "바순", "harmonica": "하모니카",
    "other": "나머지",
}
# 모델의 strings는 기타·우쿨렐레까지 합친 묶음이라 다른 트랙과 늘 겹친다. 쓰지 않는다.
SKIP = {"strings"}
RENAME = {"vocal": "vocals"}

CHUNK = 20 * 44100   # 모델 제작자의 기본값: 20초씩, 절반 겹침
STEP = CHUNK // 2
VOICE = ("vocals", "lead-vocal", "back-vocal")
CUT = 0.8         # 두 번째로 들을 때 보컬을 줄이는 정도. 0.4·0.7·0.9·1.0을 정답 곡에서 견줘 0.7~0.9가 좋았다(docs/LOGIC_PLAN.md)
SUNG = 0.01       # 보컬이 원곡 에너지의 이만큼보다 작으면 다시 듣지 않는다

ProgressCB = Callable[[float, str], None]


def pick_device(device: str = "auto") -> str:
    import torch
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _blocks(model, mix: np.ndarray):
    """긴 곡을 겹쳐 가며 분리해 (시작 위치, 트랙×2×샘플) 조각을 차례로 내놓는다. 곡 길이와 상관없이 메모리를 일정하게 쓴다."""
    import torch
    n = mix.shape[1]
    x = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))
    pad = STEP if n > CHUNK else 0
    if pad:
        x = torch.nn.functional.pad(x, (pad, pad), mode="reflect")
    total = x.shape[1]
    fade = CHUNK // 10
    base = torch.ones(CHUNK)
    base[:fade], base[-fade:] = torch.linspace(0, 1, fade), torch.linspace(1, 0, fade)
    acc, weight = None, torch.zeros(CHUNK)
    for i in range(0, total, STEP):
        part = x[:, i:i + CHUNK]
        k = part.shape[1]
        if k < CHUNK:
            part = torch.nn.functional.pad(part, (0, CHUNK - k), mode="reflect" if k > CHUNK // 2 else "constant")
        win = base.clone()
        if i == 0:
            win[:fade] = 1
        if i + STEP >= total:
            win[-fade:] = 1
        y = model.separate_chunk(part)
        if acc is None:
            acc = torch.zeros_like(y)
        acc += y * win
        weight += win
        lo, hi = max(i, pad), min(i + STEP, pad + n)
        if hi > lo:  # 이 구간은 뒤 조각이 더 겹치지 않으므로 끝난 값
            yield lo - pad, (acc[..., lo - i:hi - i] / weight[lo - i:hi - i].clamp_min(1e-8)).numpy()
        acc = torch.cat([acc[..., STEP:], torch.zeros_like(acc[..., :STEP])], -1)
        weight = torch.cat([weight[STEP:], torch.zeros(STEP)])
        if i + STEP >= pad + n:
            break


def _frame_rms(block: np.ndarray, frame: int) -> np.ndarray:
    """(트랙, 2, 샘플) → (트랙, 구간) 모노 음량"""
    mono = block.mean(1)
    k = max(1, mono.shape[1] // frame)
    mono = mono[:, :k * frame]
    return np.sqrt((mono.reshape(len(mono), k, -1) ** 2).mean(-1))


def separate(path: str | os.PathLike, out_dir: str | os.PathLike, device: str = "auto",
             model_dir: str | None = None, progress: ProgressCB | None = None,
             model=None) -> tuple[dict[str, Path], dict[str, Path], list[StemStat]]:
    """음원을 분리해 out_dir에 트랙별 WAV(32비트 float)로 저장한다. 저장한 트랙을 모두 더하면 원곡이 된다.
    돌려주는 값: (최종 트랙 {이름: 경로}, 고를 수 있는 전체 트랙 {이름: 경로}, 분석 결과 목록)

    model 인자는 테스트용(names와 separate_chunk가 있는 모델을 직접 넘길 때).
    """
    import soundfile as sf
    import torch
    from . import mega

    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda p, m: None)

    report(0.01, "음원 읽는 중")
    audio, sr = load_audio(path, sr=mega.SR)
    mix = to_stereo(audio)
    if not mix.shape[1]:
        raise mega.ModelError("소리가 없는 파일이에요.")
    own = model is None
    if own:
        weights = mega.cached_model(model_dir, progress=lambda f: report(
            0.02 + 0.28 * f, f"분리 모델 받는 중 — 처음 한 번만 ({f * mega.SIZE / 1e9:.2f}/{mega.SIZE / 1e9:.2f}GB)"))
        report(0.3, "분리 모델 불러오는 중")
        model = mega.load_mega(weights, pick_device(device))
    start = 0.35 if own else 0.05

    idx = [i for i, s in enumerate(model.names) if s not in SKIP]
    names = [RENAME.get(model.names[i], model.names[i]) for i in idx]
    frame = int(sr * FRAME_SEC)
    n = mix.shape[1]
    files = {k: raw_dir / f"{k}.flac" for k in names}
    writers: list = []

    def listen(x, known: dict, lo: float, hi: float, msg: str):
        """x를 나눠 파일로 쓰고 고르는 데 쓸 값을 모은다. known에 있는 트랙은 다시 쓰지 않고 그 파일의 소리를 쓴다."""
        gram, dot, energy, frames, mix_frames = np.zeros((len(idx),) * 2), np.zeros(len(idx)), 0.0, [], []
        writers[:] = [None if k in known else sf.SoundFile(str(f), "w", sr, 2, format="FLAC", subtype="PCM_24") for k, f in files.items()]
        report(lo, msg)
        for s, block in _blocks(model, x):
            block = block[idx]
            m = block.shape[-1]
            for i, k in enumerate(names):
                if k in known:
                    block[i] = known[k].read(m, dtype="float32", always_2d=True, fill_value=0).T / RAW_GAIN
            ref = mix[:, s:s + m]
            flat = block.reshape(len(idx), -1)
            gram += flat @ flat.T
            dot += flat @ ref.reshape(-1)
            energy += float(np.sum(ref.astype(np.float64) ** 2))
            frames.append(_frame_rms(block, frame))
            mix_frames.append(_frame_rms(ref[None], frame)[0])
            list(pool.map(lambda w, b: w and w.write(np.clip(b * RAW_GAIN, -1, 1).T), writers, block))
            report(min(hi, lo + (hi - lo) * (s + m) / n), msg)
        for w in writers:
            if w:
                w.close()
        return gram, dot, energy, frames, mix_frames

    known: dict = {}
    try:
        with ThreadPoolExecutor(8) as pool:
            half = (start + 0.93) / 2
            heard = listen(mix, {}, start, half, "트랙 분리 중 (1/2)")
            v = names.index("vocals") if "vocals" in names else -1
            if v >= 0 and heard[0][v, v] >= SUNG * max(heard[2], 1e-9):
                # 보컬이 큰 동안 다른 악기의 높은 소리가 보컬로 끌려간다. 보컬을 줄인 곡을 한 번 더 들으면 악기가 더 온전히 나온다
                voice = sf.read(str(files["vocals"]), dtype="float32", always_2d=True)[0].T / RAW_GAIN
                known = {k: sf.SoundFile(str(files[k])) for k in names if k in VOICE}
                heard = listen(mix - np.float32(CUT) * voice, known, half, 0.93, "보컬을 줄이고 악기를 다시 듣는 중 (2/2)")
            gram, dot, energy, frames, mix_frames = heard
    except torch.cuda.OutOfMemoryError as e:
        raise mega.ModelError("그래픽카드 메모리가 부족해요. 곡 생성 서버나 게임처럼 그래픽카드를 쓰는 프로그램을 끄고 "
                              "다시 하거나, 연산 장치를 cpu로 바꿔 주세요(느려요).") from e
    finally:
        for w in [*writers, *known.values()]:
            if w:
                w.close()
        if own:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    report(0.94, "곡에 있는 악기 고르는 중")
    stats = choose_stems(names, gram, dot, energy, np.concatenate(frames, 1), np.concatenate(mix_frames), n)
    listed = {s.name for s in stats}
    for k in names:
        if k not in listed:
            files[k].unlink()
    raw = {k: files[k] for k in STEM_KO if k in listed and k in files}
    save_audio(mix, sr, raw_dir / MIX_FILE, "float")
    save_stats(stats, raw_dir)
    report(0.95, "트랙 저장 중")
    final = apply_plan(raw, [s.name for s in stats if s.keep], out_dir)
    report(1.0, "완료")
    return final, raw, stats
