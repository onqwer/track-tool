"""유사 샘플 검색과 어울리는 소스 추천.

내 샘플 폴더를 LAION CLAP(오픈소스, 음악용 모델)로 색인해 두고,
- 비슷한 샘플 찾기: 고른 트랙/구간과 소리가 비슷한 샘플 상위 N개
- 어울리는 소스 추천: 곡의 BPM·키에 맞고, 곡에 따로 없는 역할(기타·건반·패드 등)을 채울 샘플
을 보여 준다. 색인은 output\\sample_index 에만 저장하고 샘플 폴더는 건드리지 않는다.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .audio_io import load_audio

CLAP_MODEL = os.environ.get("TRACKTOOL_CLAP_MODEL", "laion/larger_clap_music")
AUDIO_EXT = {".wav", ".mp3", ".flac", ".aif", ".aiff", ".ogg", ".m4a"}

ROLES = {  # 역할: (한글 이름, 파일 이름 단서, CLAP 문장)
    "drums": ("드럼", ["drum", "kick", "snare", "hat", "hihat", "clap", "cymbal", "beat", "break", "top"],
              "a drum loop or drum hit"),
    "percussion": ("타악기", ["perc", "shaker", "conga", "bongo", "tamb", "rim"], "percussion like shaker or conga"),
    "bass": ("베이스", ["bass", "808", "sub"], "a bass line"),
    "vocals": ("보컬", ["vox", "vocal", "voice", "chant", "acapella", "adlib"], "a singing voice"),
    "guitar": ("기타", ["guitar", "gtr", "pluck"], "a guitar"),
    "keys": ("건반", ["piano", "keys", "rhodes", "organ", "epiano", "chord"], "a piano or keyboard"),
    "synth": ("신스", ["synth", "lead", "arp", "seq"], "a synthesizer lead or arpeggio"),
    "pad": ("패드·현악", ["pad", "string", "atmos", "ambient", "drone"], "a soft synth pad or strings"),
    "fx": ("효과음", ["fx", "riser", "sweep", "impact", "noise", "transition", "downlifter", "uplifter"],
           "a sound effect riser or impact"),
}
STEM_ROLE = {"drums": "drums", "bass": "bass", "vocals": "vocals", "guitar": "guitar", "piano": "keys", "keys": "keys",
             "acoustic-guitar": "guitar", "electric-guitar": "guitar", "ukulele": "guitar", "lead-vocal": "vocals",
             "back-vocal": "vocals", "kick": "drums", "snare": "drums", "percussion": "percussion", "digital-piano": "keys",
             "organ": "keys", "synth": "synth", "bowed_strings": "pad"}


@dataclass
class SampleInfo:
    path: str
    name: str
    duration: float
    kind: str              # loop | one-shot
    bpm: float | None
    key: str | None
    role: str
    role_by: str           # filename | clap
    mtime: float
    size: int = -1
    audio_role: str | None = None


class SamplesUnavailable(Exception):
    pass


class ClapEmbedder:
    """CLAP 음악 모델(처음 한 번 약 800MB 다운로드). 오디오·글을 같은 공간의 벡터로 바꾼다."""

    def __init__(self, model_id: str = CLAP_MODEL, model=None, processor=None):
        if model is None:
            from transformers import ClapModel, ClapProcessor
            processor = ClapProcessor.from_pretrained(model_id)
            model = ClapModel.from_pretrained(model_id)
        self.model = model.eval()
        self.processor = processor
        self.sr = 48000

    def audio(self, clips: list[np.ndarray]) -> np.ndarray:
        import torch
        fe = getattr(self.processor, "feature_extractor", self.processor)
        x = fe([c.astype(np.float32) for c in clips], sampling_rate=self.sr, return_tensors="pt")
        with torch.no_grad():
            e = self.model.get_audio_features(**x)
        e = e if isinstance(e, torch.Tensor) else e.pooler_output
        e = e.numpy()
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)

    def text(self, texts: list[str]) -> np.ndarray:
        import torch
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None:
            raise SamplesUnavailable("글 임베딩용 토크나이저가 없습니다.")
        x = tok(texts, padding=True, return_tensors="pt")
        with torch.no_grad():
            e = self.model.get_text_features(**x)
        e = e if isinstance(e, torch.Tensor) else e.pooler_output
        e = e.numpy()
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


_embedder: ClapEmbedder | None = None


def get_embedder() -> ClapEmbedder:
    global _embedder
    if _embedder is None:
        try:
            _embedder = ClapEmbedder()
        except Exception as e:
            raise SamplesUnavailable(f"CLAP 모델을 불러오지 못했습니다(인터넷 연결 확인): {str(e)[:150]}") from e
    return _embedder


def _clip(path_or_audio, sr: int, start: float = 0.0, end: float | None = None):
    if isinstance(path_or_audio, np.ndarray):
        y = path_or_audio
    else:
        a, _ = load_audio(path_or_audio, sr=sr)
        y = a.mean(axis=0)
    if y.ndim == 2:
        y = y.mean(axis=0)
    if start < 0 or (end and end <= start):
        raise SamplesUnavailable("검색 구간의 시작과 끝을 확인해 주세요.")
    y = y[int(start * sr):int(end * sr) if end else None]
    if not len(y):
        raise SamplesUnavailable("검색 구간에 소리가 없습니다.")
    return y


def _embedding(emb, y):
    # 긴 소리는 앞·중간·끝에서 최대 10초씩, 겹치지 않는 구간을 사용한다.
    n = 10 * emb.sr
    count = min(3, (len(y) + n - 1) // n)
    if len(y) <= 3 * n:
        clips = np.array_split(y, count)
    else:
        starts = (0, (len(y) - n) // 2, len(y) - n)
        clips = [y[start:start + n] for start in starts]
    active = [c for c in clips if np.any(c)]
    if not active:
        raise SamplesUnavailable("무음 구간은 검색할 수 없습니다.")
    v = emb.audio(active).mean(axis=0)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0:
        raise SamplesUnavailable("음색을 판별할 수 없습니다.")
    return v / norm


def _tokens(name):
    return re.findall(r"[a-z]+|[0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower())


def role_from_name(name: str) -> str | None:
    words = set(_tokens(name))
    aliases = {"snares":"snare", "drums":"drum", "hats":"hat", "vocals":"vocal",
               "strings":"string", "pads":"pad", "synths":"synth", "guitars":"guitar",
               "kicks":"kick", "loops":"loop", "contrabass":"bass", "drumloop":"drum"}
    words.update(aliases[w] for w in words.copy() if w in aliases)
    matches = [role for role, (_, hints, _) in ROLES.items() if words.intersection(hints)]
    return matches[0] if len(matches) == 1 else None


def bpm_from_name(name: str) -> float | None:
    """파일 이름에 적힌 BPM(예: 'loop_120bpm', 'Am_128')이 있으면 그 값을 쓴다(샘플 팩 관례)."""
    low = name.lower()
    low = re.sub(r"(?<!\d)\d+(?:[.,]\d+)?[ _-]*(?:khz|hz|kbps|bit|ms|db)", " ", low)
    # 'bpm'이 붙은 숫자를 먼저 보고, 없으면 60~200 사이의 첫 숫자를 쓴다('loop_01_120', '808_bass_140'의 01·808은 건너뜀)
    for pat in (r"(?<!\d)(\d{2,3})[\s_-]*bpm", r"bpm[\s_-]*(\d{2,3})(?!\d)", r"(?<![a-z0-9])(\d{2,3})(?![a-z0-9])"):
        for m in re.finditer(pat, low):
            if 60 <= int(m.group(1)) <= 200:
                return float(m.group(1))
    return None


def index_dir(folder: str | os.PathLike, root: str | os.PathLike) -> Path:
    h = hashlib.sha1(str(Path(folder).resolve()).encode()).hexdigest()[:12]
    return Path(root) / "sample_index" / h


def build_index(folder: str | os.PathLike, index_root: str | os.PathLike, embedder=None, progress=None,
                max_files: int | None = None) -> tuple[list[SampleInfo], np.ndarray]:
    """샘플 폴더(하위 폴더 포함)를 색인한다. 바뀌지 않은 파일은 다시 계산하지 않는다."""
    from .analyze import estimate_key

    import librosa
    if not str(folder).strip():
        raise SamplesUnavailable("샘플 폴더를 선택해 주세요.")
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise SamplesUnavailable(f"폴더를 찾을 수 없습니다: {folder}")
    report = progress or (lambda f, m: None)
    emb = embedder or get_embedder()
    idx = index_dir(folder, index_root)
    try:
        old_info, old_vec = load_index(folder, index_root)
    except SamplesUnavailable:
        old_info, old_vec = [], None
    old = {i.path: (i, v) for i, v in zip(old_info, old_vec)} if old_info else {}

    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXT and p.is_file())[:max_files]
    if not files:
        raise SamplesUnavailable("폴더에 오디오 파일이 없습니다.")
    role_vecs = None
    infos, vecs = [], []
    for n, f in enumerate(files):
        report(n / len(files), f"샘플 색인 중 {n + 1}/{len(files)}")
        stat = f.stat()
        mt = stat.st_mtime_ns
        if str(f) in old and old[str(f)][0].mtime == mt and old[str(f)][0].size == stat.st_size:
            infos.append(old[str(f)][0]); vecs.append(old[str(f)][1])
            continue
        try:
            a, sr = load_audio(f)
        except Exception:
            continue
        mono = a.mean(axis=0)
        dur = len(mono) / sr
        y22 = librosa.resample(mono, orig_sr=sr, target_sr=22050)
        tags = set(_tokens(f.stem))
        single = "oneshot" in tags or {"one", "shot"} <= tags
        explicit_loop = bool(tags & {"loop", "loops", "drumloop"})
        bpm = bpm_from_name(f.stem)
        kind = "one-shot"
        if not single and (explicit_loop or bpm or dur >= 1):
            # 박이 세 개 이상 있어야 두 박 간격을 비교할 수 있다.
            beats = []
            if not explicit_loop or not bpm:
                tempo, beats = librosa.beat.beat_track(y=y22, sr=22050, trim=False)
                if bpm is None and len(beats) >= 3:
                    bpm = round(float(np.atleast_1d(tempo)[0]), 1)
            if explicit_loop or len(beats) >= 3 or "bpm" in f.stem.lower() and bpm:
                kind = "loop"
        if kind == "one-shot":
            bpm = None
        key, conf = estimate_key(y22, 22050)
        if conf is not None and conf < 0.5:
            key = None
        y48 = librosa.resample(mono, orig_sr=sr, target_sr=emb.sr)
        try:
            v = _embedding(emb, y48)
        except SamplesUnavailable:
            continue
        role = role_from_name(f.stem) or role_from_name(f.parent.name)
        if role_vecs is None:
            try:
                role_vecs = emb.text([r[2] for r in ROLES.values()])
            except (AttributeError, SamplesUnavailable):
                role_vecs = False  # 오디오 전용 모델은 텍스트 비교를 지원하지 않는다.
        audio_role = None if role_vecs is False else list(ROLES)[int(np.argmax(role_vecs @ v))]
        by = "filename" if role else ("clap" if audio_role else "unknown")
        infos.append(SampleInfo(str(f), f.name, round(dur, 2), kind, bpm, key,
                                role or audio_role or "unknown", by, mt, stat.st_size, audio_role))
        vecs.append(v)
    if not vecs:
        raise SamplesUnavailable("읽을 수 있는 오디오 파일이 하나도 없습니다. 파일이 깨졌는지 확인해 주세요.")
    idx.mkdir(parents=True, exist_ok=True)
    matrix = np.stack(vecs)
    meta = json.dumps({"model": CLAP_MODEL, "folder": str(folder), "samples": [asdict(i) for i in infos]},
                      ensure_ascii=False).encode()
    with tempfile.NamedTemporaryFile(dir=idx, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with pending.open("wb") as stream:
            np.savez(stream, metadata=np.frombuffer(meta, dtype=np.uint8), vectors=matrix)
        pending.replace(idx / "index-v2.npz")
    finally:
        pending.unlink(missing_ok=True)
    report(1.0, "색인 완료")
    return infos, matrix


def last_folder(index_root: str | os.PathLike) -> str:
    """가장 최근에 색인한 샘플 폴더. 없거나 못 읽으면 빈 글."""
    for p in sorted(Path(index_root).glob("sample_index/*/index-v2.npz"), key=lambda p: -p.stat().st_mtime):
        try:
            with np.load(p, allow_pickle=False) as data:
                return str(json.loads(data["metadata"].tobytes())["folder"])
        except (ValueError, TypeError, KeyError, OSError, EOFError, zipfile.BadZipFile):
            continue
    return ""


def load_index(folder, index_root) -> tuple[list[SampleInfo], np.ndarray | None]:
    idx = index_dir(folder, index_root)
    path = idx / "index-v2.npz"
    if not path.exists():
        if (idx / "samples.json").exists():
            raise SamplesUnavailable("이전 버전 색인입니다. 색인 만들기·갱신을 한 번 실행해 주세요.")
        return [], None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].tobytes())
            vectors = data["vectors"]
        infos = [SampleInfo(**row) for row in meta["samples"]]
        if (meta["model"] != CLAP_MODEL or Path(meta["folder"]) != Path(folder).resolve()
                or not infos or vectors.ndim != 2 or vectors.shape[0] != len(infos)
                or not vectors.shape[1] or not np.isfinite(vectors).all()):
            raise ValueError("inconsistent index")
        return infos, vectors
    except (ValueError, TypeError, KeyError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise SamplesUnavailable("색인을 읽을 수 없습니다. 색인 만들기·갱신을 실행해 주세요.") from exc


def search(query, infos, vecs, embedder=None, start=0.0, end=None, top_n=10) -> list[tuple[SampleInfo, float]]:
    emb = embedder or get_embedder()
    q = _embedding(emb, _clip(query, emb.sr, start, end))
    if vecs.ndim != 2 or vecs.shape != (len(infos), len(q)):
        raise SamplesUnavailable("색인과 검색 모델이 다릅니다. 색인을 다시 만들어 주세요.")
    sims = vecs @ q
    order = np.argsort(sims)[::-1][:top_n]
    return [(infos[i], float(sims[i])) for i in order]


def _parse_key(k: str | None):
    if not k:
        return None
    from .analyze import NOTES
    note, mode = k.split()
    return NOTES.index(note), ("major" if mode == "장조" else "minor")


def key_match(song: str | None, sample: str | None) -> tuple[float, str]:
    a, b = _parse_key(song), _parse_key(sample)
    if a is None or b is None:
        return 0.5, "키 정보 없음(타악·효과음은 상관없음)"
    if a == b:
        return 1.0, "같은 키"
    rel = (a[0] + (9 if a[1] == "major" else 3)) % 12
    if a[1] != b[1] and b[0] == rel:
        return 0.85, "나란한조(같은 음 사용)"
    if a[1] == b[1] and (b[0] - a[0]) % 12 in (5, 7):
        return 0.6, "가까운 조(5도 관계)"
    return 0.0, f"키가 다름({sample})"


def bpm_match(song: float | None, sample: float | None, kind: str) -> tuple[float, str]:
    if kind == "one-shot":
        return 0.6, "원샷이라 템포 상관없음"
    if not sample:
        return 0.5, "샘플 BPM 미상"
    if not song:
        return 0.5, "곡 BPM 미상"
    best = min(abs(sample * m / song - 1) for m in (0.5, 1, 2))
    if best <= 0.02:
        return 1.0, f"BPM 일치({sample:.0f})"
    if best <= 0.06:
        return 0.6, f"BPM 비슷함({sample:.0f}, 조금 늘이면 맞음)"
    return 0.0, f"BPM 다름({sample:.0f})"


def recommend(song_bpm, song_key, present_roles: set[str], infos, vecs, song_clip=None, embedder=None,
              per_role=3) -> list[dict]:
    """곡에 따로 없는 역할을 채울 샘플을 BPM·키·분위기(소리 유사도) 점수로 골라 이유와 함께 돌려준다."""
    style = None
    if song_clip is not None:
        emb = embedder or get_embedder()
        style = vecs @ _embedding(emb, _clip(song_clip, emb.sr))
    missing = [r for r in ROLES if r not in present_roles]
    out = []
    for role in missing + [r for r in ROLES if r in present_roles]:
        cands = []
        for i, s in enumerate(infos):
            if s.role != role:
                continue
            ks, kr = key_match(song_key, s.key) if role not in ("drums", "percussion", "fx") else (0.7, "타악·효과음")
            bs, br = bpm_match(song_bpm, s.bpm, s.kind)
            st = float(style[i]) if style is not None else 0.0
            score = 0.4 * ks + 0.35 * bs + 0.25 * max(st, 0) + (0.15 if role in missing else 0)
            if ks == 0 or bs == 0:
                score *= 0.4
            gap = f"곡에 {ROLES[role][0]} 역할이 따로 없어 채울 수 있음" if role in missing else f"{ROLES[role][0]} 보강용"
            why = " · ".join([gap, kr, br] + ([f"분위기 유사도 {st:.2f}"] if style is not None else []))
            cands.append({"sample": s, "score": round(score, 3), "role": role, "reason": why})
        out += sorted(cands, key=lambda c: -c["score"])[:per_role]
    return sorted(out, key=lambda c: -c["score"])
