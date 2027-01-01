"""ADTOF: 드럼 소리에서 킥·스네어·탐·하이햇·심벌(크래시와 라이드)을 친 때를 찾는 공개 모델(Frame RNN, 가중치 3.6MB).

구조와 가중치: https://github.com/MZehren/ADTOF (Zehren 외, Signals 2023) — CC BY-NC-SA 4.0(비상업). 트랙 툴은 개인용이라 쓴다.
PyTorch로 옮긴 것: https://github.com/xavriley/ADTOF-pytorch (커밋 85c192e) — 라이선스 파일이 없다.
아래 코드는 그 저장소의 audio.py·model.py·post_processing.py에서 계산에 필요한 만큼만 옮겼다(값은 같다, tests/test_adtof.py).
가중치는 저장소에 넣지 않고 처음 쓸 때 고정된 커밋 주소에서 받아 크기와 SHA-256을 확인한다.

공개된 가중치는 하나뿐이고 ADTOF 자료(리듬 게임 악보)만으로 배운 판이다(근거는 tests/run_adtof.py 머리글).
새 PC에서 MDB Drums 12곡, 앱이 나눈 드럼 트랙: 전체 F1 67.1 → 86.3(docs/CLOUD_TASKS.md N6).

시각에 대해: 모델의 칸 i는 i*441 샘플(i/100초)을 가운데로 한 2048 샘플 창이고(원본의 madmom과 같이 가운데 맞춤),
원본이 배울 때도 정답 시각을 가장 가까운 칸(반올림)에 놓았다(ADTOF track.py getDenseEncoding, Frame_RNN의 labelOffset 0).
그래서 칸과 시각을 잇는 코드에는 10ms 어긋남의 까닭이 없다. 시작을 샘플까지 아는 합성 드럼(킥·스네어·하이햇을 칸 사이 아무 데나
40번씩 친 30초, 곡 6개)에서도 모델이 이르게 냈다: 킥 평균 -5ms, 스네어 -9ms, 하이햇 -9.5ms(칸 어림만이면 평균 0).
MDB만의 버릇이 아니라 모델이 배운 시각이 이른 것이다(배운 자료의 정답 시각이 소리보다 이르게 적혔을 것으로 보이나 확인하지 못함).
갈래마다 다르고 소리에 따라 달라 한 값으로 밀 근거가 약하다. 그래서 기본은 밀지 않고, 재 볼 수 있게 TRACKTOOL_ADTOF_LAG_MS만 둔다."""
from __future__ import annotations

import os

import numpy as np

SR, FPS = 44100, 100
HOP, NFFT = 441, 2048
NAMES = ("kick", "snare", "toms", "hh", "cymbal")           # 모델이 내는 순서(GM 35, 38, 47, 42, 49)
THRESHOLDS = (0.22, 0.24, 0.32, 0.22, 0.30)                # 원본 Frame_RNN의 문턱값
URL = "https://raw.githubusercontent.com/xavriley/ADTOF-pytorch/85c192e78f716ea0b111cc8a5ee4a8f6a3a4f8a9/src/adtof_pytorch/data/adtof_frame_rnn_pytorch_weights.pth"
SIZE, SHA256 = 3617805, "1bc986e596ec47ba0b44916f87cd4a39f0b2bec23596df3fb5d0e87749217320"


class Unavailable(Exception):
    """모델을 받지 못했거나 돌리지 못했다. 부르는 쪽은 예전 방법으로 돌아간다."""


def _filterbank() -> np.ndarray:
    """madmom의 LogarithmicFilterbank(옥타브당 12, 20Hz~20kHz, 겹치는 칸은 하나로, 합이 1) → (84, 1024)"""
    f, freqs = 20.0, []
    while f <= 20000.0 * (1 + 1e-12):
        freqs.append(f)
        f *= 2 ** (1 / 12)
    fft = np.fft.fftfreq(NFFT, 1 / SR)[:NFFT // 2]
    bins, last = [], -1
    for b in (int(np.argmin(np.abs(fft - x))) for x in freqs):
        if b > last:
            bins.append(b)
            last = b
    n = len(fft)
    fb = np.zeros((len(bins) - 2, n), np.float32)
    for i in range(len(bins) - 2):
        a, c, e = bins[i:i + 3]
        if e - a < 2:
            if 0 <= a < n:
                fb[i, a] = 1.0
            continue
        for b in range(a, c):
            fb[i, b] = (b - a) / float(c - a)
        fb[i, c] = 1.0
        for b in range(c + 1, min(e, n)):
            fb[i, b] = (e - b) / float(e - c)
    s = fb.sum(1, keepdims=True)
    s[s == 0] = 1
    return fb / s


def spectrogram(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """모노 소리 → (칸, 84) 로그 스펙트럼. 44.1kHz가 아니면 librosa.load와 같은 방법(soxr)으로 바꾼다."""
    import librosa
    x = np.asarray(x, np.float32)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    S = np.abs(librosa.stft(x, n_fft=NFFT, hop_length=HOP, window=np.hanning(NFFT).astype(np.float32), center=True, pad_mode="constant"))
    S = S[:NFFT // 2].astype(np.float32)
    return np.log10(1.0 + _filterbank() @ S).astype(np.float32).T


def _net():
    import torch
    from torch import nn

    class Pool(nn.Module):
        """주파수 쪽만 3칸씩 가장 큰 값(Keras 'same'처럼 모자란 만큼 채운다)"""
        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d((1, 3), (1, 3))

        def forward(self, x):
            w = x.shape[-1]
            need = max(0, ((w + 2) // 3 - 1) * 3 + 3 - w)
            if need:
                x = torch.nn.functional.pad(x, (need // 2, need - need // 2, 0, 0))
            return self.pool(x)

    class Net(nn.Module):
        """Frame RNN: 합성곱 두 묶음 → 양방향 GRU 셋 → 다섯 갈래. 이름은 가중치 파일과 맞춰야 한다."""
        def __init__(self, bins=84):
            super().__init__()
            self.cnn_blocks, c = nn.ModuleList(), 1
            for f in (32, 64):
                self.cnn_blocks.append(nn.Sequential(nn.Conv2d(c, f, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(f, eps=1e-3),
                                                     nn.Conv2d(f, f, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(f, eps=1e-3), Pool(), nn.Dropout2d(0.3)))
                c, bins = f, (bins + 2) // 3
            self.gru_layers = nn.ModuleList([nn.GRU(64 * bins if i == 0 else 120, 60, batch_first=True, bidirectional=True) for i in range(3)])
            self.output_layer = nn.Linear(120, 5)

        def forward(self, x):  # x: (1, 칸, 84)
            x = x[:, None]
            for b in self.cnn_blocks:
                x = b(x)
            x = x.permute(0, 2, 3, 1).reshape(x.shape[0], x.shape[2], -1)
            for g in self.gru_layers:
                x, _ = g(x)
            return torch.sigmoid(self.output_layer(x))
    return Net


_model: dict = {}


def weights_path(model_dir=None):
    """가중치 파일이 놓이는(놓일) 곳"""
    from pathlib import Path

    from .mega import default_folder
    return (Path(model_dir) if model_dir else default_folder()) / URL.rsplit("/", 1)[-1]


def load(model_dir=None):
    """(모델, 장치). 가중치가 없으면 받는다(3.6MB, 처음 한 번)."""
    import torch

    from .mega import ModelError, cached_model
    if "net" not in _model:
        try:
            path = cached_model(model_dir, None, URL, SHA256, SIZE)
            state = torch.load(str(path), map_location="cpu", weights_only=True)
        except ModelError as e:
            raise Unavailable(str(e).replace("분리 모델", "드럼 타점 모델")) from e
        except Exception as e:  # noqa: BLE001 — 깨진 파일 등은 예전 방법으로 돌아갈 까닭일 뿐이다
            raise Unavailable(f"드럼 타점 모델을 읽지 못했어요. [{e}]") from e
        net = _net()()
        net.load_state_dict(state.get("model_weights", state), strict=True)
        device = "cuda" if torch.cuda.is_available() and not os.environ.get("TRACKTOOL_ADTOF_CPU") else "cpu"
        _model["net"], _model["device"] = net.eval().to(device), device
    return _model["net"], _model["device"]


def activations(x: np.ndarray, sr: int = SR, model_dir=None) -> np.ndarray:
    """(칸, 5) 0~1. 곡 전체를 한 번에 넣는다(원본과 같이)."""
    import torch
    net, device = load(model_dir)
    spec = torch.from_numpy(spectrogram(x, sr))[None].to(device)
    try:
        with torch.no_grad():
            return net(spec)[0].cpu().numpy()
    except RuntimeError as e:  # 그래픽카드 메모리 부족 등
        if device == "cuda":
            _model["net"], _model["device"] = net.cpu(), "cpu"
            with torch.no_grad():
                return _model["net"](spec.cpu())[0].numpy()
        raise Unavailable(f"드럼 타점 모델을 돌리지 못했어요. [{e}]") from e


def peaks(act: np.ndarray, threshold: float) -> list[float]:
    """madmom NotePeakPickingProcessor(pre_avg 0.1, post_avg 0.01, pre_max 0.02, post_max 0.01, combine 0.02초)와 같은 봉우리 → 초"""
    act = np.asarray(act, np.float32).reshape(-1)
    if not len(act):
        return []
    lo, hi = int(round(0.1 * FPS)), int(round(0.01 * FPS))
    avg = np.convolve(np.pad(act, (lo, hi), mode="edge"), np.full(lo + hi + 1, 1 / (lo + hi + 1), np.float32), mode="valid").astype(np.float32)
    proc = np.maximum(0.0, act - avg)
    lo, hi = int(round(0.02 * FPS)), int(round(0.01 * FPS))
    wide = np.pad(proc, (lo, hi), mode="edge")
    top = np.stack([wide[k:k + len(proc)] for k in range(lo + hi + 1)]).max(0)
    idx = np.flatnonzero((proc >= top) & (proc >= threshold))
    if not len(idx):
        return []
    gap, kept, group = max(1, int(round(0.02 * FPS))), [], [int(idx[0])]
    for i in idx[1:]:
        if i - group[-1] <= gap:
            group.append(int(i))
        else:
            kept.append(max(group, key=lambda j: proc[j]))
            group = [int(i)]
    kept.append(max(group, key=lambda j: proc[j]))
    return [j / float(FPS) for j in kept]


def hear(x: np.ndarray, sr: int, model_dir=None) -> dict[str, list[float]]:
    """모노 드럼 소리(원래 크기) → {kick·snare·toms·hh·cymbal: [초]}. 모델을 쓰지 못하면 Unavailable."""
    if os.environ.get("TRACKTOOL_BASIC_HITS"):
        raise Unavailable("드럼 타점 모델이 꺼져 있어요(TRACKTOOL_BASIC_HITS).")
    if len(x) < NFFT or not np.abs(x).max() > 1e-4:
        return {k: [] for k in NAMES}
    act = activations(x, sr, model_dir)
    lag = float(os.environ.get("TRACKTOOL_ADTOF_LAG_MS", "0") or 0) / 1000  # 재기용. 기본은 원본 그대로
    return {k: [round(t + lag, 3) if lag else t for t in peaks(act[:, i], THRESHOLDS[i])] for i, k in enumerate(NAMES)}
