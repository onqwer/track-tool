"""트랙(스템) 분리. 기본은 Meta의 Demucs(MIT 라이선스), 모델 없이 쓰는 HPSS 분리도 지원."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_io import load_audio, save_audio, to_stereo

# 이름: (설명, 결과 트랙)
METHODS = {
    "auto": ("자동 — 곡을 분석해 필요한 트랙만 분리 (추천)", []),
    "htdemucs": ("Demucs 4트랙 (보컬·드럼·베이스·기타) — 기본", ["drums", "bass", "other", "vocals"]),
    "htdemucs_6s": ("Demucs 6트랙 (+기타·피아노)", ["drums", "bass", "other", "vocals", "guitar", "piano"]),
    "htdemucs_ft": ("Demucs 4트랙 고품질 (4배 느림)", ["drums", "bass", "other", "vocals"]),
    "hpss": ("모델 없이 빠른 분리 (화성음/타악음 2트랙)", ["harmonic", "percussive"]),
}

STEM_KO = {
    "drums": "드럼", "bass": "베이스", "other": "기타 반주", "vocals": "보컬",
    "guitar": "기타", "piano": "피아노", "harmonic": "화성음", "percussive": "타악음",
}

ProgressCB = Callable[[float, str], None]


def pick_device(device: str = "auto") -> str:
    import torch
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_demucs(name: str, model_dir: str | None):
    from demucs.pretrained import get_model
    repo = Path(model_dir) if model_dir else None
    # model_dir 안에 받아 둔 모델 파일이 있으면 인터넷 없이 불러온다
    if repo is not None and not repo.is_dir():
        repo = None
    model = get_model(name, repo=repo)
    model.eval()
    return model


def separate(
    path: str | os.PathLike,
    out_dir: str | os.PathLike,
    method: str = "htdemucs",
    device: str = "auto",
    shifts: int = 1,
    model_dir: str | None = None,
    progress: ProgressCB | None = None,
    model=None,
) -> dict[str, Path]:
    """음원을 분리해 out_dir에 트랙별 WAV(32비트 float)로 저장하고 {트랙이름: 경로}를 돌려준다.

    model 인자는 테스트용(이미 불러온 Demucs 모델을 직접 넘길 때).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda p, m: None)

    if method == "hpss":
        return _separate_hpss(path, out_dir, report)
    if method == "auto":
        return separate_auto(path, out_dir, device=device, shifts=shifts, model_dir=model_dir,
                             progress=progress, model=model)[0]

    import torch
    from demucs.apply import apply_model

    report(0.02, "모델 불러오는 중 (처음 한 번은 다운로드)")
    if model is None:
        model = _load_demucs(method, model_dir)
    dev = pick_device(device)

    report(0.08, "음원 읽는 중")
    audio, sr = load_audio(path, sr=model.samplerate)
    audio = to_stereo(audio) if model.audio_channels == 2 else audio[:1]
    wav = torch.from_numpy(audio)

    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std()
    if std < 1e-8:
        std = torch.tensor(1.0)
    wav_n = (wav - mean) / std

    n_models = len(getattr(model, "models", [model]))

    def cb(d: dict):
        length = d.get("audio_length") or wav.shape[-1]
        frac = (d.get("model_idx_in_bag", 0) + d.get("segment_offset", 0) / max(length, 1)) / n_models
        report(0.1 + 0.85 * min(frac, 1.0), "트랙 분리 중")

    with torch.no_grad():
        sources = apply_model(model, wav_n[None], device=dev, shifts=shifts, split=True,
                              overlap=0.25, progress=False, callback=cb)[0]
    sources = sources * std + mean

    report(0.96, "트랙 저장 중")
    result: dict[str, Path] = {}
    for name, src in zip(model.sources, sources):
        p = out_dir / f"{name}.wav"
        save_audio(src.cpu().numpy(), sr, p, fmt="float")
        result[name] = p
    report(1.0, "완료")
    return result


def _separate_hpss(path, out_dir: Path, report: ProgressCB) -> dict[str, Path]:
    import librosa

    report(0.1, "음원 읽는 중")
    audio, sr = load_audio(path)
    harm, perc = [], []
    for i, ch in enumerate(audio):
        report(0.2 + 0.7 * i / len(audio), "화성/타악 분리 중")
        stft = librosa.stft(ch)
        h, p = librosa.decompose.hpss(stft, margin=1.0)  # margin=1: 두 트랙을 더하면 원본이 됨
        harm.append(librosa.istft(h, length=len(ch)))
        perc.append(librosa.istft(p, length=len(ch)))
    result = {}
    for name, arr in (("harmonic", harm), ("percussive", perc)):
        p = out_dir / f"{name}.wav"
        save_audio(np.stack(arr), sr, p, fmt="float")
        result[name] = p
    report(1.0, "완료")
    return result


def separate_auto(path, out_dir, device="auto", shifts=1, model_dir=None, progress=None, model=None,
                  use_classifier=False, classify_fn=None):
    """6트랙으로 분리 → 트랙별 소리 분석 → 필요한 트랙만 남기고 나머지는 '기타 반주'에 합침.
    돌려주는 값: (최종 트랙 {이름: 경로}, 원본 6트랙 {이름: 경로}, 분석 결과 목록)"""
    from .plan import analyze_stems, apply_plan
    out_dir = Path(out_dir)
    report = progress or (lambda p, m: None)
    raw = separate(path, out_dir / "raw", method="htdemucs_6s", device=device, shifts=shifts,
                   model_dir=model_dir, progress=lambda f, m: report(f * 0.9, m), model=model)
    report(0.92, "트랙별 소리 분석 중")
    stats = analyze_stems(raw)
    if use_classifier:
        from .plan import refine_with_classifier
        report(0.95, "악기 인식으로 판단 보정 중")
        stats = refine_with_classifier(stats, raw, classify_fn)
    final = apply_plan(raw, [s.name for s in stats if s.keep], out_dir)
    report(1.0, "완료")
    return final, raw, stats
