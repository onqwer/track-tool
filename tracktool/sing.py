"""보컬 트랙을 음표로 적는다: 노래 전용 공개 모델 GAME 1.0 medium(OpenVPI, 코드와 가중치 MIT).

녹음한 노래 20곡(vocadito, 고르는 데 쓰지 않은 것)에서 시작 50ms F1이 예전 방법 54.3 → 63.5점(95% +4.8~+13.9). 같은 노래를 사람 둘이
적은 것끼리도 74.4점이다. 이 값은 반음보다 잘게 적은 음으로 잰 것이고, 앱의 노트처럼 가까운 반음으로 적으면 57.0점이다.
앱이 나눈 트랙(RWC 팝 20곡)에서는 반음으로 적어 33.8 → 59.1점(95% +21.5~+29.2), 나빠진 곡은 없다.
재는 도구는 tests/measure_sing.py(반주 없는 노래)와 tests/measure_sing_cut.py(나뉜 트랙).
모델은 음과 음 사이를 쉼 없이 잇는 버릇이 있어, 소리가 음의 큰 데보다 10dB 작아진 뒤는 잘라 낸다(끝까지 맞은 음 30 → 43점).
가중치(185MB)는 저장소에 넣지 않고 처음 쓸 때 받아 크기와 SHA-256을 확인한다."""
from __future__ import annotations

import io
import os
import zipfile
from types import SimpleNamespace as Box
from typing import Callable

import numpy as np

SR, FRAME = 44100, 0.01
URL = "https://github.com/openvpi/GAME/releases/download/v1.0.0/GAME-1.0-medium.zip"
SIZE, SHA256 = 184550485, "8c5b3e531e2905b935e664e2f533921cd637243770fab5282413bdb5051ca60c"
STEPS, EDGE, RADIUS, THERE = 8, .2, .02, .2   # 원본 infer.py의 기본값
LONGEST = 30.  # 한 번에 듣는 가장 긴 조각(초). 쉼이 없어 더 길면 가장 조용한 데서 나눈다
FADE, SHORT = 10., .06  # 음의 끝으로 볼 작아짐(dB), 가장 짧은 음(초)


class Unavailable(Exception):
    """모델을 받지 못했거나 돌리지 못했다. 부르는 쪽은 예전 방법으로 돌아간다."""


def off() -> bool:
    """시험에서 모델을 받지 않게 끈 상태인가(화음 모델과 같은 스위치)"""
    return bool(os.environ.get("TRACKTOOL_BASIC_CHORDS"))


def _net():
    """medium의 설정은 원본 config.yaml 그대로"""
    from .game.me_infer import SegmentationEstimationInferenceModel as Model
    base = dict(dim=256, num_heads=8, head_dim=64, ffn_type="glu", ffn_out_drop=.1)
    ebf = dict(base, c_kernel_size=31, m_kernel_size=31, ffn_latent_drop=0., use_ls=True, dropout_attn=0., out_drop=.1, c_out_drop=.1, c_latent_drop=0.)
    return Model(Box(mode="d3pm", use_languages=True, num_languages=127, region_cycle_len=3, in_dim=80, embedding_dim=256, estimator_out_dim=257,
                     encoder=Box(cls="EBFBackbone", kwargs=dict(ebf, num_layers=4)),
                     segmenter=Box(cls="EBFBackbone", kwargs=dict(ebf, num_layers=8, latent_layer_idx=6, latent_out_dim=16)),
                     estimator=Box(cls="JEBFBackbone", kwargs=dict(base, num_layers=4, c_kernel_size_pool=7, m_kernel_size_pool=5, c_kernel_size_x=31, m_kernel_size_x=31,
                                                                   qk_norm=True, ffn_latent_drop=.1, attn_type="joint", rope_mode="mixed", use_region_bias=False,
                                                                   region_token_num=1, pool_merge_mode="mean"))),
                 Box(features=Box(audio_sample_rate=SR, hop_size=441, fft_size=2048, win_size=2048, timestep=FRAME, spectrogram=Box(num_bins=80, fmin=0., fmax=8000.)),
                     midi_min=0., midi_max=128., midi_num_bins=257, midi_std=.5))


def _load(model_dir=None):
    import torch

    from .mega import ModelError, cached_model
    try:
        path = cached_model(model_dir, None, URL, SHA256, SIZE)
        with zipfile.ZipFile(path) as z:
            raw = z.read(next(n for n in z.namelist() if n.endswith("model.pt")))
        net = _net()
        net.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["state_dict"], strict=True)
    except ModelError as e:
        raise Unavailable(str(e).replace("분리 모델", "노래 음표 모델")) from e
    except Exception as e:  # noqa: BLE001 — 깨진 파일 등은 예전 방법으로 돌아갈 까닭일 뿐이다
        raise Unavailable(f"노래 음표 모델을 읽지 못했어요. [{str(e)[:200]}]") from e
    return net.eval().to("cuda" if torch.cuda.is_available() else "cpu")


def _pieces(y: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """쉬는 데서 나눈 조각 [(시작 초, 소리)]"""
    from .game.slicer2 import Slicer
    out = [(c["offset"], c["waveform"]) for c in Slicer(sr=SR, threshold=-40., min_length=1000, min_interval=200, max_sil_kept=100).slice(y)]
    i = 0
    while i < len(out):
        at, x = out[i]
        if len(x) <= LONGEST * SR:
            i += 1
            continue
        a, b = int(len(x) * .3), int(len(x) * .7)
        h = SR // 20
        loud = [float((x[j:j + h] ** 2).mean()) for j in range(a, b, h)]
        cut = a + int(np.argmin(loud)) * h + h // 2
        out[i:i + 1] = [(at, x[:cut]), (at + cut / SR, x[cut:])]
    return [(a, x) for a, x in out if len(x) >= SR // 20]


def trim(y: np.ndarray, notes: list[tuple]) -> list[tuple]:
    """소리가 작아진 뒤까지 늘어진 끝을 자른다."""
    h = SR // 100
    power = np.convolve(y ** 2, np.ones(2 * h) / (2 * h), "same")[::h]
    level, out = 10 * np.log10(power + 1e-10), []
    for s, e, p in notes:
        i = int(s * 100)
        z = level[i:max(int(e * 100), i + 3)]
        if len(z):
            out.append((s, min(e, max(s + SHORT, (i + np.where(z > np.percentile(z, 90) - FADE)[0][-1] + 1) / 100)), p))
    return out


def hear(model, y: np.ndarray, progress: Callable[[float], None] | None = None) -> list[tuple[float, float, float]]:
    """44.1kHz 모노 → [(시작, 끝, 음)]. 음은 소수(반음보다 잘게)."""
    import torch
    dev = next(model.parameters()).device
    num = lambda v: torch.tensor(v, device=dev)  # noqa: E731
    steps, notes = num([i / STEPS for i in range(STEPS)]), []
    todo, seen = _pieces(y), 0
    total = sum(len(x) for _, x in todo)
    with torch.inference_mode(), torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        for at, x in todo:
            torch.manual_seed(0)  # 모델이 경계를 무작위로 지웠다 다시 찾으므로, 같은 노래는 늘 같은 음표가 되게 한다
            length, there, pitch = (v[0].cpu().numpy() for v in model(
                waveform=torch.as_tensor(x[None], dtype=torch.float32, device=dev), known_durations=num([[len(x) / SR]]), language=num([0]), t=steps,
                boundary_threshold=num(EDGE), boundary_radius=num(round(RADIUS / FRAME)), score_threshold=num(THERE)))
            edge = at + np.concatenate([[0], np.cumsum(length)])
            notes += [(float(a), float(b), float(p)) for a, b, ok, p in zip(edge, edge[1:], there, pitch) if ok and b > a]
            seen += len(x)
            if progress:
                progress(seen / total)
    return trim(y, sorted(notes))


def listen(tracks: dict[str, np.ndarray], progress: Callable[[float], None] | None = None, model_dir=None) -> dict[str, list[tuple[float, float, int]]]:
    """{트랙: 44.1kHz 모노} → {트랙: [(시작, 끝, 가까운 반음)]}. 쓸 수 없으면 Unavailable."""
    import gc

    import torch
    if off():
        raise Unavailable("시험에서는 모델을 받지 않아요.")
    model = None
    try:
        model = _load(model_dir)
        out = {}
        for i, (k, y) in enumerate(tracks.items()):
            got = hear(model, np.asarray(y, np.float32), (lambda f: progress((i + f) / len(tracks))) if progress else None)  # noqa: B023
            out[k] = [(s, e, int(round(p))) for s, e, p in got]
        return out
    except Unavailable:
        raise
    except Exception as e:  # noqa: BLE001 — 이 모델 때문에 노트 만들기가 멈추면 안 된다
        raise Unavailable(f"노래 음표 모델을 돌리지 못했어요. [{str(e)[:200]}]") from e
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
