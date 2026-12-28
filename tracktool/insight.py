"""추정 분석: 악기 종류(오픈소스 AST 모델, AudioSet 527개 소리 분류), 효과 특성(리버브·디스토션·
컴프레션·스테레오 폭, 신호 특징으로 계산), 파일 메타데이터(인코더·제작 프로그램).
플러그인·샘플 팩 이름은 소리만으로는 알 수 없으며, 여기 나오는 값은 모두 추정치다."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np

from .audio_io import load_audio

AST_MODEL = os.environ.get("TRACKTOOL_AST_MODEL", "MIT/ast-finetuned-audioset-10-10-0.4593")
CAVEAT = "※ 아래 악기·효과는 소리로 추정한 값이고, 실제로 쓴 플러그인·샘플 이름은 음원에 남지 않아 알 수 없습니다."

LABEL_KO = {
    "Singing": "노래", "Speech": "말소리", "Male singing": "남성 보컬", "Female singing": "여성 보컬",
    "Choir": "합창", "Rapping": "랩", "Vocal music": "보컬 음악", "Drum kit": "드럼 세트", "Drum": "드럼",
    "Snare drum": "스네어", "Bass drum": "킥 드럼", "Hi-hat": "하이햇", "Cymbal": "심벌", "Drum machine": "드럼 머신",
    "Percussion": "타악기", "Bass guitar": "베이스 기타", "Double bass": "콘트라베이스", "Guitar": "기타",
    "Electric guitar": "일렉 기타", "Acoustic guitar": "어쿠스틱 기타", "Steel guitar, slide guitar": "슬라이드 기타",
    "Distortion": "디스토션", "Piano": "피아노", "Electric piano": "일렉 피아노", "Keyboard (musical)": "건반",
    "Organ": "오르간", "Hammond organ": "해먼드 오르간", "Synthesizer": "신시사이저", "Sampler": "샘플러",
    "Strings": "현악", "String section": "현악 합주", "Violin, fiddle": "바이올린", "Cello": "첼로",
    "Brass instrument": "금관", "Trumpet": "트럼펫", "Saxophone": "색소폰", "Flute": "플루트",
    "Harp": "하프", "Bell": "벨", "Electronic music": "전자음악", "Techno": "테크노", "Hip hop music": "힙합",
    "Pop music": "팝", "Rock music": "록", "Jazz": "재즈", "Classical music": "클래식", "Ambient music": "앰비언트",
    "Musical instrument": "악기", "Plucked string instrument": "발현악기", "Bowed string instrument": "찰현악기",
    "Mallet percussion": "말렛 타악기", "Marimba, xylophone": "마림바·실로폰", "Glockenspiel": "글로켄슈필",
    "Reverberation": "잔향", "Echo": "에코", "Silence": "무음", "Noise": "잡음", "Electronic dance music": "EDM",
    "Dubstep": "덥스텝", "House music": "하우스", "Synth pop": "신스팝", "Heavy metal": "헤비메탈",
}
SKIP = {"Music"}

_ast_cache: dict = {}


def _load_ast(model_id: str = AST_MODEL):
    if model_id not in _ast_cache:
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        fe = ASTFeatureExtractor.from_pretrained(model_id)
        model = ASTForAudioClassification.from_pretrained(model_id).eval()
        _ast_cache[model_id] = (fe, model)
    return _ast_cache[model_id]


def classify(path, top_k: int = 6, model=None, extractor=None, windows: int = 3) -> list[tuple[str, float]]:
    """소리 종류 상위 top_k개와 확률(0~1). 가장 큰 구간 몇 곳(각 10초)을 골라 평균낸다."""
    import torch
    if model is None or extractor is None:
        extractor, model = _load_ast()
    audio, sr = load_audio(path, sr=16000)
    y = audio.mean(axis=0)
    win = 16000 * 10
    if len(y) <= win:
        segs = [np.pad(y, (0, win - len(y)))]
    else:
        hop = win // 2
        starts = list(range(0, len(y) - win + 1, hop))
        energy = [float(np.mean(y[s:s + win] ** 2)) for s in starts]
        best = sorted(np.argsort(energy)[::-1][:windows])
        segs = [y[starts[i]:starts[i] + win] for i in best]
    if max(float(np.max(np.abs(s))) for s in segs) < 1e-4:
        return [("Silence", 1.0)]
    x = extractor(segs, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        probs = torch.sigmoid(model(**x).logits).mean(0).numpy()
    labels = model.config.id2label
    order = np.argsort(probs)[::-1]
    out = []
    for i in order:
        name = labels[int(i)]
        if name in SKIP:
            continue
        out.append((name, float(probs[i])))
        if len(out) >= top_k:
            break
    return out


def label_ko(name: str) -> str:
    return f"{LABEL_KO[name]} ({name})" if name in LABEL_KO else name


def estimate_effects(path) -> dict:
    """신호 특징으로 본 효과 추정. 값과 함께 쉬운 판단 문구를 돌려준다."""
    import librosa

    audio, sr = load_audio(path)
    mono = audio.mean(axis=0)
    res: dict = {}
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
    if rms < 1e-5:
        return {"note": "소리가 거의 없어 추정할 수 없음"}

    # 컴프레션: 크레스트 팩터(피크/평균)와 음량 변화 폭
    crest = 20 * np.log10(peak / rms)
    y = librosa.resample(mono, orig_sr=sr, target_sr=22050) if sr != 22050 else mono
    fr = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    frdb = 20 * np.log10(np.maximum(fr, 1e-9))
    loud = frdb[frdb > -50]
    dr = float(np.percentile(loud, 95) - np.percentile(loud, 10)) if loud.size > 10 else 0.0
    comp = "강함" if crest < 9 else ("보통" if crest < 13 else "약함·거의 없음")
    res["컴프레션"] = (comp, f"크레스트 {crest:.1f} dB, 음량 변화 폭 {dr:.1f} dB")

    # 디스토션·새추레이션: 파형 꼭대기가 눌린 정도(20ms 구간 크레스트) + 스펙트럼 평탄도 + 클리핑
    flat = librosa.feature.spectral_flatness(y=y, hop_length=512)[0]
    m = min(len(flat), len(frdb))
    fl = float(np.median(flat[:m][frdb[:m] > -50])) if np.any(frdb[:m] > -50) else 0.0
    n20 = int(0.02 * 22050)
    k = len(y) // n20
    blk = y[: k * n20].reshape(k, n20)
    b_rms = np.sqrt(np.mean(blk ** 2, axis=1))
    loud_b = b_rms > max(10 ** (-40 / 20), np.percentile(b_rms, 50))
    sc = float(np.median(20 * np.log10(np.max(np.abs(blk[loud_b]), axis=1) / b_rms[loud_b]))) if loud_b.any() else 9.0
    clip = float(np.mean(np.abs(audio) > 0.999))
    dist = "강함" if (sc < 2.5 or fl > 0.15) else ("약간" if (sc < 4.0 or fl > 0.05) else "깨끗함")
    if clip > 0.001:
        dist += " (클리핑 있음)"
    res["디스토션"] = (dist, f"짧은 구간 크레스트 {sc:.1f} dB, 평탄도 {fl:.3f}, 클리핑 {clip * 100:.2f}%")

    # 리버브: 어택 뒤 소리가 줄어드는 속도로 잔향 시간(RT60) 추정
    hop_t = 512 / 22050
    onsets = librosa.onset.onset_detect(y=y, sr=22050, hop_length=512, backtrack=False)
    slopes = []
    n_win = int(0.35 / hop_t)
    for i, o in enumerate(onsets):
        nxt = onsets[i + 1] if i + 1 < len(onsets) else len(frdb)
        if nxt - o < n_win:
            continue
        seg = frdb[o:o + n_win]
        p = int(np.argmax(seg[:5]))
        seg = seg[p:]
        if len(seg) < 6 or seg[0] < -45:
            continue
        slope = np.polyfit(np.arange(len(seg)) * hop_t, seg, 1)[0]
        if slope < 0:
            slopes.append(slope)
    if len(slopes) >= 3:
        rt60 = float(-60 / np.median(slopes))
        rev = "건조함" if rt60 < 0.4 else ("보통" if rt60 < 1.0 else "많음")
        res["리버브"] = (rev, f"잔향 시간 추정 약 {min(rt60, 9.9):.1f}초 (어택 {len(slopes)}곳 기준)")
    else:
        res["리버브"] = ("판별 어려움", "끊어지는 어택이 적어 계산 못 함")

    # 스테레오 폭 (코러스·스테레오 효과 정도)
    if audio.shape[0] >= 2:
        mid = (audio[0] + audio[1]) / 2
        side = (audio[0] - audio[1]) / 2
        w = float(np.sqrt(np.mean(side ** 2)) / max(np.sqrt(np.mean(mid ** 2)), 1e-9))
        width = "거의 모노" if w < 0.1 else ("보통" if w < 0.4 else "넓음")
        res["스테레오 폭"] = (width, f"좌우 차이/가운데 비율 {w:.2f}")
    return res


def metadata(path) -> dict[str, str]:
    """파일에 적힌 정보(제목, 아티스트, 인코더, 제작 프로그램 등)."""
    from .fetch import ffmpeg_exe
    exe = ffmpeg_exe()
    if not exe:
        return {}
    r = subprocess.run([exe, "-v", "error", "-i", str(path), "-f", "ffmetadata", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    keep = {"title", "artist", "album", "date", "genre", "encoder", "encoded_by", "software",
            "comment", "copyright", "composer", "tool", "creation_time", "isrc"}
    out = {}
    for line in r.stdout.splitlines():
        if "=" in line and not line.startswith(";"):
            k, v = line.split("=", 1)
            if k.lower() in keep and v.strip():
                out[k.lower()] = v.strip()[:200]
    return out


def insight_markdown(instruments: list[tuple[str, float]] | None, effects: dict, meta: dict) -> str:
    lines = [CAVEAT, ""]
    if instruments is not None:
        lines += ["**악기·소리 추정 (상위)**", "", "| 소리 | 확률 |", "|---|---|"]
        lines += [f"| {label_ko(n)} | {p * 100:.0f}% |" for n, p in instruments]
        lines.append("")
    if effects:
        lines += ["**효과 특성 추정**", "", "| 항목 | 판단 | 근거 |", "|---|---|---|"]
        if "note" in effects:
            lines.append(f"| - | {effects['note']} | |")
        else:
            lines += [f"| {k} | {v[0]} | {v[1]} |" for k, v in effects.items()]
        lines.append("")
    names = {"encoder": "인코더", "encoded_by": "인코딩", "software": "제작 프로그램", "tool": "제작 도구",
             "title": "제목", "artist": "아티스트", "album": "앨범", "date": "날짜", "genre": "장르",
             "comment": "메모", "copyright": "저작권", "composer": "작곡", "creation_time": "만든 시각", "isrc": "ISRC"}
    lines.append("**파일 정보**")
    if meta:
        lines += ["", "| 항목 | 값 |", "|---|---|"] + [f"| {names.get(k, k)} | {v} |" for k, v in meta.items()]
    else:
        lines.append("파일에 적힌 제작 정보가 없습니다.")
    return "\n".join(lines)


INSTRUMENT_HINTS = {
    "guitar": {"Guitar", "Electric guitar", "Acoustic guitar", "Steel guitar, slide guitar", "Plucked string instrument",
               "Distortion"},
    "piano": {"Piano", "Electric piano", "Keyboard (musical)", "Organ", "Hammond organ"},
    "vocals": {"Singing", "Speech", "Male singing", "Female singing", "Choir", "Rapping", "Vocal music"},
}


def instrument_score(stem: str, labels: list[tuple[str, float]]) -> float | None:
    hints = INSTRUMENT_HINTS.get(stem)
    if not hints:
        return None
    return max((p for n, p in labels if n in hints), default=0.0)
