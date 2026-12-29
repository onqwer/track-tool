"""MVSep Mega 53 분리 모델 (BS-RoFormer 구조). 모델 받기·불러오기·한 조각 계산만 맡는다.

구조와 가중치: https://github.com/ZFTurbo/Music-Source-Separation-Training (MIT License, Copyright (c) 2024 Roman Solovyev)
아래 클래스는 그 저장소의 models/bs_roformer/bs_roformer.py에서 분리에 필요한 계산만 옮긴 것이다. 원본 구현은
https://github.com/lucidrains/BS-RoFormer (MIT License, Copyright (c) 2023 Phil Wang).
MIT License 전문은 THIRD_PARTY.md에 있다. 하위 모듈 이름은 가중치 파일과 맞춰야 하므로 바꾸지 않는다.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

SR = 44100
URL = ("https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/"
       "mvsep_mega_model_bs_roformer_53_stems_v1.ckpt")
SHA256 = "c62820893bbf86d4e734f966bd142d9157cfc8bb8e79e9d8f9ea553f3ff3519f"
SIZE = 1368919887
STEMS = ["accordion", "acoustic-guitar", "back-vocal", "banjo", "bass", "bassoon", "bells", "bowed_strings", "brass",
         "cello", "clarinet", "congas", "digital-piano", "dobro", "double-bass", "drums", "electric-guitar", "flute",
         "french-horn", "glockenspiel", "guitar", "harmonica", "harp", "harpsichord", "hh", "keys", "kick",
         "lead-vocal", "mandolin", "marimba", "oboe", "organ", "percussion", "piano", "saxophone", "sitar", "snare",
         "strings", "synth", "tambourine", "timpani", "toms", "triangle", "trombone", "trumpet", "tuba", "ukulele",
         "viola", "violin", "vocal", "wind", "wind-chimes", "woodwind"]
BANDS = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)
N_FFT, HOP = 2048, 512


class ModelError(Exception):
    pass


def default_folder() -> Path:
    """모델을 두는 곳: 환경변수 TRACKTOOL_MODELS, 없으면 프로그램 폴더 안의 models."""
    if os.environ.get("TRACKTOOL_MODELS"):
        return Path(os.environ["TRACKTOOL_MODELS"])
    home = Path(sys.executable) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    return (home.parent if home.is_file() else home) / "models"


def free_gpu():
    """분리가 끝나면 그래픽카드 메모리를 돌려준다(AI 대화 모델이 바로 쓸 수 있게)."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def has_model() -> bool:
    return (default_folder() / URL.rsplit("/", 1)[-1]).is_file()


def cached_model(model_dir: str | os.PathLike | None = None, progress=None, url: str = URL, sha256: str = SHA256,
                 size: int = SIZE) -> Path:
    """모델 파일 경로. 없으면 받아서 해시를 확인한다(중간에 끊기면 다음에 이어 받음)."""
    folder = Path(model_dir) if model_dir else default_folder()
    path = folder / url.rsplit("/", 1)[-1]
    if path.is_file():
        return path
    if os.environ.get("TRACKTOOL_NO_DOWNLOAD"):  # 시험용으로 켠 앱이 큰 파일을 몰래 받지 않게
        raise ModelError(f"분리 모델이 {folder}에 없고, 내려받기가 꺼져 있어요(TRACKTOOL_NO_DOWNLOAD). 모델 위치를 TRACKTOOL_MODELS로 알려 주세요.")
    folder.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    have = part.stat().st_size if part.exists() else 0
    if shutil.disk_usage(folder).free < size - have + 200 * 2 ** 20:
        raise ModelError(f"분리 모델을 받을 공간이 부족해요. {folder} 드라이브에 {size / 1e9 + 0.2:.1f}GB 이상 비워 주세요.")
    try:
        if have < size:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                done = f.tell()
                while block := r.read(1 << 20):
                    f.write(block)
                    done += len(block)
                    if progress:
                        progress(min(done / size, 1.0))
    except (urllib.error.URLError, OSError) as e:
        raise ModelError(f"분리 모델을 받지 못했어요. 인터넷 연결을 확인하고 다시 눌러 주세요(이어서 받아요). [{e}]") from e
    h = hashlib.sha256()
    with open(part, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    if h.hexdigest() != sha256:
        if part.stat().st_size >= size:
            part.unlink()
        raise ModelError("받은 분리 모델 파일이 완전하지 않아요. 다시 시도해 주세요.")
    part.replace(path)
    return path


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class Rotary(nn.Module):
    """위치 정보를 q·k에 회전으로 넣는다 (rotary-embedding-torch의 기본 방식과 같은 계산)."""

    def __init__(self, dim):
        super().__init__()
        self.freqs = nn.Parameter(1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)))

    def forward(self, t):
        with torch.autocast(t.device.type, enabled=False):
            a = torch.arange(t.shape[-2], device=t.device, dtype=torch.float32)[:, None] * self.freqs.float()
            cos, sin = (f(a).repeat_interleave(2, -1) for f in (torch.cos, torch.sin))
            half = torch.stack((-t[..., 1::2], t[..., ::2]), -1).flatten(-2)
            return (t * cos + half * sin).to(t.dtype)


def _attend(q, k, v):
    if q.is_cuda:
        try:  # cuDNN 방식이 긴 구간에서 가장 빠르다
            from torch.nn.attention import SDPBackend as B, sdpa_kernel
            ctx = sdpa_kernel([B.CUDNN_ATTENTION, B.FLASH_ATTENTION, B.EFFICIENT_ATTENTION, B.MATH], set_priority=True)
        except (ImportError, AttributeError, TypeError):  # 예전 torch
            return F.scaled_dot_product_attention(q, k, v)
        with ctx:
            return F.scaled_dot_product_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.rotary_embed = Rotary(dim_head)
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False))

    def forward(self, x):
        x = self.norm(x)
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        out = _attend(self.rotary_embed(q), self.rotary_embed(k), v)
        out = out * self.to_gates(x).transpose(1, 2)[..., None].sigmoid()
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Identity(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head), FeedForward(dim)])])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class BandSplit(nn.Module):
    def __init__(self, dim, widths):
        super().__init__()
        self.widths = widths
        self.to_features = nn.ModuleList([nn.Sequential(RMSNorm(w), nn.Linear(w, dim)) for w in widths])

    def forward(self, x):
        return torch.stack([f(p) for p, f in zip(x.split(self.widths, -1), self.to_features)], -2)


class MaskEstimator(nn.Module):
    def __init__(self, dim, widths):
        super().__init__()
        self.to_freqs = nn.ModuleList([nn.Sequential(nn.Sequential(nn.Linear(dim, dim * 2), nn.Tanh(),
                                                                   nn.Linear(dim * 2, w * 2)), nn.GLU(-1)) for w in widths])

    def forward(self, x):
        return torch.cat([f(b) for b, f in zip(x.unbind(-2), self.to_freqs)], -1)


class Mega(nn.Module):
    """names: 결과 트랙 이름(모델 출력 순서). separate_chunk만 쓰면 된다."""

    def __init__(self, names=STEMS, dim=256, depth=12, heads=8, dim_head=64):
        super().__init__()
        self.names = list(names)
        widths = tuple(4 * b for b in BANDS)  # 스테레오 2 × 복소수 2
        self.layers = nn.ModuleList([nn.ModuleList([Transformer(dim, heads, dim_head) for _ in range(2)]) for _ in range(depth)])
        self.final_norm = RMSNorm(dim)
        self.band_split = BandSplit(dim, widths)
        self.mask_estimators = nn.ModuleList([MaskEstimator(dim, widths) for _ in self.names])

    @torch.no_grad()
    def separate_chunk(self, wav: torch.Tensor, group: int = 8) -> torch.Tensor:
        """(2, 샘플) → (트랙, 2, 샘플) CPU 텐서. 마지막 단계를 group개씩 나눠 그래픽카드 메모리를 아낀다."""
        dev = self.final_norm.gamma.device
        wav = wav.to(dev)
        win = torch.hann_window(N_FFT, device=dev)
        spec = torch.stft(wav, N_FFT, HOP, window=win, return_complex=True)      # 채널 × 주파수 × 시간
        z = spec.transpose(0, 1).flatten(0, 1)                                     # (주파수·채널 번갈아) × 시간
        amp = torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda")
        with amp:
            x = self.band_split(torch.view_as_real(z.T).flatten(-2)[None])         # 1 × 시간 × 대역 × dim
            for over_time, over_freq in self.layers:
                x = over_time(x[0].transpose(0, 1))[None].transpose(1, 2)
                x = over_freq(x[0])[None]
            x = self.final_norm(x)
        out = []
        for g in range(0, len(self.names), group):
            with amp:
                mask = torch.stack([m(x)[0] for m in self.mask_estimators[g:g + group]])
            mask = torch.view_as_complex(mask.float().unflatten(-1, (-1, 2)).contiguous()).transpose(1, 2)
            s = (z[None] * mask).unflatten(1, (-1, 2)).transpose(1, 2).flatten(0, 1).contiguous()
            s[:, 0] = 0
            y = torch.istft(s, N_FFT, HOP, window=win, length=wav.shape[-1])
            out.append(y.unflatten(0, (-1, 2)).cpu())
        return torch.cat(out)


def load_mega(path: str | os.PathLike, device: str) -> Mega:
    with torch.device("meta"):
        model = Mega()
    state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    model = model.float()
    if device == "cuda":  # 곱셈 가중치는 어차피 16비트로 계산하므로 16비트로 올려 메모리를 아낀다
        for m in model.modules():
            if isinstance(m, nn.Linear):
                m.half()
    return model.to(device).eval()
