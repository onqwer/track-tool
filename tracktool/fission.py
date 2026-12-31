"""Stem Fission v1-Large: 보컬·드럼·베이스를 가장 온전하게 찾는 공개 모델. '최고 품질'로 나눌 때만 쓴다.

구조와 가중치: https://github.com/facebookresearch/stem-fission (MIT License, Copyright (c) Meta Platforms, Inc. and affiliates)
아래 클래스는 그 저장소(커밋 5f4ab8b)의 encoder.py·separator.py·pipeline.py에서 v1-Large에 필요한 계산만 옮긴 것이다. MIT License
전문은 THIRD_PARTY.md에 있다. 하위 모듈 이름은 가중치 파일과 맞춰야 하므로 바꾸지 않는다.

원본과 다른 점: 큰 계산을 나눠 해서 8GB 그래픽카드에 들어가게 했고(값은 같다), 음 높이 필터와 24kHz 변환을 torchaudio 없이 한다."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .mega import ModelError, cached_model, default_folder

SR = 44100
STEMS = ("vocals", "drums", "bass")
URL = "https://huggingface.co/facebook/stem-fission/resolve/main/stem-fission-v1-Large-"
FILES = {  # 이름: (파일 꼬리, 크기, SHA-256)
    "encoder": ("encoder-8045edcd.pt", 3358700595, "8045edcdb23bb2c459b9a8ffc6d4654a3938d0bc255d7e64f1b551ba56318269"),
    "vocals": ("vocals-9b7b98a7.pt", 259305076, "9b7b98a72ad7f755ece33f4487fbeaedb1675a5706ea5548097a0d4332ce6331"),
    "drums": ("drums-d6cba0a7.pt", 259293975, "d6cba0a7d0a549e09a0ade99a0e9678b76b4d3e05b6840b868324fe23a35fac2"),
    "bass": ("bass-ebeedc44.pt", 259293690, "ebeedc44bbda1b64a4640c20b218326ae4bb34ce2ac99e070b604f1d72b54f5d"),
}
SIZE = sum(f[1] for f in FILES.values())

CHUNK = 8 * SR
OVERLAP, PASSES = 4, 3   # 정답 있는 녹음에서 고른 설정(docs/HANDOFF.md)
N_FFT, HOP, FREQS, HEAD = 2048, 441, 1025, 64
E_SR, E_FFT, E_HOP, MELS = 24000, 1024, 240, 128
MEL_MEAN, MEL_STD = -4.089994845986366, 2.0242277159094813
PATCH, ROWS, POOL = (4, 16), MELS // 16, 128
E_STEP, FEATURE = PATCH[0] * E_HOP, ROWS * POOL


def has_weights(model_dir=None) -> bool:
    folder = Path(model_dir) if model_dir else default_folder()
    return all((folder / (URL.rsplit("/", 1)[-1] + f[0])).is_file() for f in FILES.values())


def cached_weights(model_dir=None, progress=None) -> dict[str, Path]:
    """네 파일의 경로. 없는 것은 받는다(모두 4.1GB, 처음 한 번). progress에는 전체에서 받은 비율을 준다."""
    got, done = {}, 0
    for k, (tail, size, sha) in FILES.items():
        got[k] = cached_model(model_dir, (lambda f, d=done, s=size: progress((d + f * s) / SIZE)) if progress else None, URL + tail, sha, size)
        done += size
    return got


def _polar(angles):
    return torch.polar(torch.ones_like(angles), angles)


def _turn(x, rotary):
    return torch.view_as_real(torch.view_as_complex(x.float().unflatten(-1, (-1, 2))) * rotary).flatten(-2).type_as(x)


def _norm(dim, eps=1e-24):
    return nn.RMSNorm(dim, eps=eps)


def _resample(x):
    """44.1kHz → 24kHz. torchaudio.functional.resample의 기본값과 같은 계산(너비 6, rolloff 0.99, Hann 창)."""
    old, new, wide = 147, 80, 6
    base = new * 0.99
    width = math.ceil(wide * old / base)
    t = torch.arange(0, -new, -1, dtype=torch.float64)[:, None] / new + torch.arange(-width, width + old, dtype=torch.float64)[None] / old
    t = (t * base).clamp(-wide, wide)
    kernel = (torch.sinc(t) * torch.cos(t * math.pi / wide / 2) ** 2 * base / old).to(x)
    y = F.conv1d(F.pad(x, (width, width + old))[:, None], kernel[:, None], stride=old)
    return y.transpose(1, 2).flatten(1)[:, :math.ceil(new * x.shape[-1] / old)]


def _log_mel(x):
    import librosa
    pad = (E_FFT - E_HOP) // 2
    x = F.pad(x, (pad, pad), mode="reflect")
    spec = torch.stft(x, E_FFT, E_HOP, window=torch.hann_window(E_FFT, device=x.device), center=False, return_complex=True)
    size = torch.view_as_real(spec).square().sum(-1).add(1e-9).sqrt()
    mel = torch.from_numpy(librosa.filters.mel(sr=E_SR, n_fft=E_FFT, n_mels=MELS, fmin=0, fmax=E_SR / 2)).to(size)
    return ((size.transpose(1, 2) @ mel.T).clamp(min=1e-5).log() - MEL_MEAN) / MEL_STD


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_out = nn.Linear(dim, dim)
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.feed_forward_in = nn.Linear(dim, 8 * dim)
        self.feed_forward_out = nn.Linear(4 * dim, dim)

    def forward(self, x, rotary):
        q, k, v = self.qkv(self.attention_norm(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(_turn(q, rotary), _turn(k, rotary), v)
        x = x + self.attention_out(y.transpose(1, 2).flatten(-2))
        gate, value = self.feed_forward_in(self.feed_forward_norm(x)).chunk(2, dim=-1)
        return x + self.feed_forward_out(F.silu(gate) * value)


class Encoder(nn.Module):
    """소리를 듣고 모든 층의 특징을 분리기의 시간 칸(10ms)에 맞춰 내놓는다."""

    def __init__(self, dim=1280, depth=32, heads=16):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.patch_embedding = nn.Conv2d(1, dim, kernel_size=PATCH, stride=PATCH)
        self.patch_norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(EncoderBlock(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)

    def forward(self, audio):
        """(묶음, 2, 샘플) → (묶음, 시간 칸, 층, FEATURE)"""
        frames = math.ceil(audio.shape[-1] / HOP)
        mono = _resample(audio.mean(1))
        mono = F.pad(mono, (0, max(0, E_STEP - mono.shape[-1])))
        x = self.patch_embedding(_log_mel(mono).to(self.norm.weight.dtype).unsqueeze(1)).permute(0, 2, 3, 1)
        rotary = self._rotary(x.shape[1], x.device)
        x = self.patch_norm(x.flatten(1, 2))
        got = [self._pool(x)]
        for block in self.blocks[:-1]:
            x = block(x, rotary)
            got.append(self._pool(x))
        got.append(self._pool(self.norm(self.blocks[-1](x, rotary))))
        return F.layer_norm(self._stretch(torch.stack(got, dim=2), frames), (FEATURE,))

    def _rotary(self, steps, device):
        turns = torch.pi * 2 ** torch.linspace(0, math.log2(112), self.dim // self.heads // 4, device=device)
        step = torch.linspace(-1, 1, steps, device=device)[:, None, None] * turns
        row = torch.linspace(-1, 1, ROWS, device=device)[None, :, None] * turns
        return _polar(torch.cat(torch.broadcast_tensors(step, row), dim=-1).flatten(0, 1))

    def _pool(self, x):
        return x.unflatten(-1, (POOL, -1)).mean(-1).unflatten(1, (-1, ROWS)).flatten(-2)

    def _stretch(self, x, frames):
        last = x.shape[1] - 1
        at = ((torch.arange(frames, device=x.device) * (HOP / SR) * E_SR - (E_STEP - 1) / 2) / E_STEP).clamp(0, last)
        left = at.long()
        return torch.lerp(x[:, left], x[:, (left + 1).clamp(max=last)], (at - left).to(x.dtype)[:, None, None])


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm = _norm(dim)
        self.qkv = nn.Linear(dim, 3 * heads * HEAD, bias=False)
        self.gate = nn.Linear(dim, heads)
        self.out = nn.Linear(heads * HEAD, dim, bias=False)

    def forward(self, x, rotary):
        x = self.norm(x)
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, HEAD)).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(_turn(q, rotary), _turn(k, rotary), v)
        return self.out((y.transpose(1, 2) * self.gate(x).sigmoid().unsqueeze(-1)).flatten(-2))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attention = Attention(dim, heads)
        self.feed_forward = nn.Sequential(_norm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.norm = _norm(dim)

    def forward(self, x, rotary):
        return torch.cat([self._part(p, rotary) for p in x.split(64)])  # 줄마다 따로 하는 계산이라 나눠도 값이 같다

    def _part(self, x, rotary):
        x = x + self.attention(x, rotary)
        return self.norm(x + self.feed_forward(x))


class Layer(nn.Module):
    """시간을 따라 한 번, 음 높이를 따라 한 번 듣는다."""

    def __init__(self, dim, heads):
        super().__init__()
        self.time, self.band = Block(dim, heads), Block(dim, heads)

    def forward(self, x, time_rotary, band_rotary):
        b, t, k, _ = x.shape
        x = self.time(x.transpose(1, 2).flatten(0, 1), time_rotary).unflatten(0, (b, k)).transpose(1, 2)
        return self.band(x.flatten(0, 1), band_rotary).unflatten(0, (b, t))


class SpectralAttention(nn.Module):
    def __init__(self, dim, heads, queries, keys):
        super().__init__()
        self.heads = heads
        self.queries = nn.Parameter(torch.zeros(heads, queries, dim // heads))
        self.bias = nn.Parameter(torch.zeros(heads, queries, keys))
        self.norm = _norm(dim, 1e-6)
        self.key_value = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.feed_forward_norm = _norm(dim, 1e-6)
        self.feed_forward_in = nn.Linear(dim, 4 * dim)
        self.feed_forward_out = nn.Linear(2 * dim, dim)

    def forward(self, x):
        return torch.cat([self._part(p) for p in x.split(128, 1)], 1)  # 시간 칸마다 따로 하는 계산이라 나눠도 값이 같다

    def _part(self, x):
        b, t = x.shape[:2]
        k, v = self.key_value(self.norm(x)).flatten(0, 1).unflatten(-1, (self.heads, 2, -1)).permute(3, 0, 2, 1, 4)
        x = F.scaled_dot_product_attention(self.queries.expand(b * t, -1, -1, -1), k, v, attn_mask=self.bias)
        x = self.out(x.transpose(1, 2).flatten(-2)).unflatten(0, (b, t))
        value, gate = self.feed_forward_in(self.feed_forward_norm(x)).chunk(2, dim=-1)
        return x + self.feed_forward_out(value * F.silu(gate))


class SpectralEncoder(nn.Module):
    def __init__(self, dim, small, heads, bands, channels):
        super().__init__()
        self.conv_in = nn.Conv2d(channels, small, kernel_size=3, padding=1)
        self.norm_in = _norm(small, 1e-6)
        self.attention = SpectralAttention(small, heads, bands, FREQS)
        self.conv_out = nn.Conv2d(small, dim, kernel_size=3, padding=1)
        self.norm_out = _norm(dim, 1e-6)

    def forward(self, x):
        x = self.attention(self.norm_in(self.conv_in(x).permute(0, 2, 3, 1)))
        return self.norm_out(self.conv_out(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))


class SpectralDecoder(nn.Module):
    def __init__(self, dim, small, heads, bands, channels):
        super().__init__()
        self.conv_in = nn.Conv2d(dim, small, kernel_size=3, padding=1)
        self.attention = SpectralAttention(small, heads, FREQS, bands)
        self.conv_out = nn.Conv2d(small, channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv_in(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.conv_out(self.attention(x).permute(0, 3, 1, 2))


class Adapter(nn.Module):
    def __init__(self, dim, layers):
        super().__init__()
        self.layer_weight = nn.Parameter(torch.zeros(layers, FEATURE))
        self.layer_bias = nn.Parameter(torch.zeros(FEATURE))
        self.proj_in = nn.Linear(FEATURE, dim)
        self.proj_out = nn.Linear(dim, dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)

    def forward(self, x):
        x = self.proj_out(F.gelu(self.proj_in((x * self.layer_weight).sum(2) + self.layer_bias)))
        return self.conv(x.transpose(1, 2)).transpose(1, 2).unsqueeze(2)


class Separator(nn.Module):
    """트랙 하나를 찾는다. 원곡을 '그 트랙'과 '나머지' 반반에서 시작해, 들을 때마다 둘을 더 나은 것으로 바꾼다(합은 늘 원곡)."""

    def __init__(self, dim=512, heads=8, bands=256, small=192, small_heads=8, layers=33, depth=8, passes=3):
        super().__init__()
        self.bands = bands
        self.encoder = SpectralEncoder(dim, small, small_heads, bands, 8)      # 실수·허수 × 좌우 × (트랙, 나머지)
        self.decoder = SpectralDecoder(dim, small, small_heads, bands, 16)
        self.pass_embedding = nn.Parameter(torch.zeros(passes, dim))
        self.adapters = nn.ModuleList(Adapter(dim, layers) for _ in range(depth + 1))
        self.layers = nn.ModuleList(Layer(dim, heads) for _ in range(depth))

    def forward(self, mix, features, passes=PASSES):
        """(묶음, 2, 샘플) → 그 트랙 (묶음, 2, 샘플)"""
        hints = [a(features) for a in self.adapters]
        mix = mix.unsqueeze(1)
        y = (mix / 2).expand(-1, 2, -1, -1)
        for i in range(passes):
            y = self._better(y, hints, self.pass_embedding[min(i, len(self.pass_embedding) - 1)])
            y = y + (mix - y.sum(1, keepdim=True)) / 2
        return y[:, 0]

    def _better(self, y, hints, embedding):
        b, n = y.shape[0], y.shape[-1]
        window = torch.hann_window(N_FFT, device=y.device)
        spec = torch.stft(y.flatten(0, 2), N_FFT, HOP, window=window, return_complex=True).transpose(1, 2).unflatten(0, (b, 2, 2))
        x = self.encoder(torch.view_as_real(spec).movedim(-1, 3).flatten(1, 3).to(embedding.dtype)) + embedding
        x = _hint(x, hints[0])
        turn = lambda k: _polar(torch.outer(torch.arange(k, device=x.device), 10000 ** (-torch.arange(0, HEAD, 2, device=x.device) / HEAD)))  # noqa: E731
        time_rotary, band_rotary = turn(x.shape[1]), turn(self.bands)
        for layer, h in zip(self.layers, hints[1:]):
            x = _hint(layer(x, time_rotary, band_rotary), h)
        re, im = self.decoder(x).float().unflatten(1, (2, 2, 2, 2)).unbind(1)
        spec = (torch.complex(re, im) * spec.unsqueeze(1)).sum(2)
        return torch.istft(spec.flatten(0, 2).transpose(1, 2), N_FFT, HOP, window=window, length=n).unflatten(0, (b, 2, 2))


def _hint(x, h):
    return x + F.pad(h, (0, 0, 0, 0, 0, x.shape[1] - h.shape[1]))


class Fission:
    def __init__(self, encoder: Encoder, separators: dict[str, Separator]):
        self.encoder, self.separators = encoder, separators
        self.names = list(separators)

    @torch.inference_mode()
    def separate_chunk(self, wav):
        """(2, CHUNK 이하 샘플) → (트랙, 2, 같은 길이)"""
        n = wav.shape[-1]
        x = wav.to(next(self.encoder.parameters()).device).float()[None]
        features = self.encoder(x)
        x = F.pad(x, (0, CHUNK - n), mode="reflect" if n > CHUNK // 2 else "constant")
        return torch.cat([s(x, features) for s in self.separators.values()])[..., :n].cpu()


def _build(kind, path: Path, device: str, dtype):
    try:
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        with torch.device("meta"):
            m = kind()
        m.load_state_dict({k: v.to(device, dtype) for k, v in state.items()}, assign=True)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as e:  # 파일이 상했으면 종류를 가리지 않고 같은 안내
        raise ModelError(f"최고 품질 모델 파일을 읽지 못했어요. {path}를 지우고 다시 눌러 주세요(다시 받아요). [{str(e)[:200]}]") from e
    return m.eval().requires_grad_(False)


def load_fission(paths: dict[str, Path], device: str) -> Fission:
    # 그래픽카드에서는 float16. RTX 2070 SUPER에서 bfloat16은 쓸 수 없을 만큼 느리다
    dtype = torch.float32 if device == "cpu" else torch.float16
    return Fission(_build(Encoder, paths["encoder"], device, dtype), {k: _build(Separator, paths[k], device, dtype) for k in STEMS})


def _left(seconds: float) -> str:
    return f"약 {round(seconds / 60)}분 남음" if seconds >= 60 else "1분 안에 끝남"


def listen(model, mix: np.ndarray, progress=None) -> dict[str, np.ndarray]:
    """곡 전체(2, 샘플)를 8초씩 3/4 겹쳐 들어 {트랙: (2, 샘플)}로 돌려준다."""
    n = mix.shape[1]
    hop = CHUNK // OVERLAP
    pad = CHUNK - hop if n > 2 * (CHUNK - hop) else 0   # 곡의 처음과 끝도 네 번 듣게 앞뒤를 되비춘다
    x = F.pad(torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32)), (pad, pad), mode="reflect" if pad else "constant")
    total, weight = torch.zeros(len(model.names), *x.shape), torch.zeros(x.shape[1])
    fade, starts, began = CHUNK // 10, range(0, pad + n, hop), time.monotonic()
    for i, a in enumerate(starts):
        part = x[:, a:a + CHUNK]
        k = part.shape[1]
        w = torch.ones(k)
        if a:
            w[:fade] = torch.linspace(0, 1, fade)[:k]
        if a + k < x.shape[1]:
            w[k - fade:] = torch.linspace(1, 0, fade)
        total[..., a:a + k] += w * model.separate_chunk(part)
        weight[a:a + k] += w
        if progress:
            progress((i + 1) / len(starts), _left((time.monotonic() - began) / (i + 1) * (len(starts) - i - 1)))
    total /= weight
    if not torch.isfinite(total).all():
        raise ModelError("최고 품질 모델이 계산에 실패했어요. '꼼꼼히'로 나눠 주세요.")
    return dict(zip(model.names, total[..., pad:pad + n].numpy()))
