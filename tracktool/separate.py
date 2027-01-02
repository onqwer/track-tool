"""트랙(스템) 분리. MVSep Mega 53 모델로 53가지 소리를 찾은 뒤, 곡에 있는 악기만 겹치지 않게 골라 저장한다."""
from __future__ import annotations

import gc
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_io import load_audio, save_audio, to_stereo
from .plan import EXACT_FILE, FRAME_SEC, MERGE_TARGET, MIX_FILE, PARENT, RAW_GAIN, StemStat, apply_plan, choose_stems, save_stats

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
INSIDE = "-ai-(?:" + "|".join(sorted(map(re.escape, [*STEM_KO, "rest"]), key=len, reverse=True)) + ")"   # 다시 분리해 나온 트랙 이름의 꼬리 (other-ai-piano)
PIECE = re.compile(r"(-(?:copy\d+|\d+|pick|rest|low|melody|arp|chords))+$")  # 복제했거나 더 나눈 조각 이름의 꼬리(score.COPY, voices.ROLE_KO)
RENAME = {"vocal": "vocals"}

CHUNK = 20 * 44100   # 모델 제작자의 기본값: 20초씩, 절반 겹침
STEP = CHUNK // 2
VOICE = ("vocals", "lead-vocal", "back-vocal")
TUNED = ("bass", "guitar", "keys", "synth", "bowed_strings", "wind")   # 드럼을 들을 때 보컬과 함께 줄이는 악기(묶음만. 세부를 넣으면 두 번 빠진다)
HITS_DIR = "hits"   # raw 안의 폴더. 트랙으로 고르지 않은 킥·스네어·하이햇·탐의 원자료를 타점 찾기용으로만 둔다(drums._raw)
HIT_PARTS = ("kick", "snare", "hh", "toms")   # drums.PITCH와 같은 이름
SILENT = 10 ** (-50 / 20)   # 이보다 큰 0.1초 구간이 하나도 없으면 무음으로 보고 원자료를 남기지 않는다(plan.choose_stems의 '들리는 소리' 기준과 같은 값)
BEATS = ("drums", "kick", "snare", "hh", "toms", "percussion", "tambourine", "congas", "triangle", "timpani", "wind-chimes", "bells")
SHIFTS = (0, 30011, 71003, 110017)   # 조각을 자르는 자리를 옮겨 네 번 듣고 평균한다. 자리가 0.1초만 달라도 드럼이 1dB쯤 오르내린다
CUT = 0.8         # 다시 들을 때 이미 찾은 소리를 줄이는 정도. 0.4·0.7·0.9·1.0을 정답 곡에서 견줘 0.7~0.9가 좋았다(docs/LOGIC_PLAN.md)
SUNG = 0.01       # 빨리 들을 때: 보컬이 원곡 에너지의 이만큼보다 작으면 다시 듣지 않는다

ProgressCB = Callable[[float, str], None]


def kind(track: str) -> str:
    """다시 분리해 나온 트랙이 어떤 악기인지: other-ai-piano → piano, drums-ai-rest → drums. 다른 이름은 그대로."""
    m = re.fullmatch(rf"(.+)({INSIDE})((?:-.+)?)", track)
    if not m:
        return track
    name = m[2][len("-ai-"):]
    return (kind(m[1]) if name == "rest" else name) + m[3]


def root(track: str) -> str:
    """복제하거나 더 나눈 조각까지 거슬러 올라간 악기: drums-1 → drums, other-ai-kick-2 → kick, vocals-melody-copy1 → vocals."""
    return PIECE.sub("", kind(track))


def pick_device(device: str = "auto") -> str:
    import torch
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _blocks(model, mix: np.ndarray, shift: int = 0, take: list[int] | None = None):
    """긴 곡을 겹쳐 가며 분리해 (시작 위치, 트랙×2×샘플) 조각을 차례로 내놓는다. 곡 길이와 상관없이 메모리를 일정하게 쓴다.
    shift만큼 앞을 늘려 조각을 자르는 자리를 옮긴다. take가 있으면 그 번호의 트랙만 내놓는다."""
    import torch
    n = mix.shape[1]
    x = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))
    pad = STEP if n > CHUNK else 0
    if pad:
        x = torch.nn.functional.pad(x, (pad, pad), mode="reflect")
    if shift:
        x = torch.nn.functional.pad(x, (shift, 0), mode="reflect" if x.shape[1] > shift else "constant")
        pad += shift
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
        if take is not None:
            y = y[take]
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


def _steady(model, mix: np.ndarray, take: list[int] | None = None, shifts=SHIFTS):
    """자르는 자리를 옮겨 가며 여러 번 들은 평균을 _blocks처럼 STEP 길이 조각으로 내놓는다. 여러 번을 나란히 진행해 곡 전체를 메모리에 두지 않는다."""
    n, base, buf = mix.shape[1], 0, None
    runs, ends = [_blocks(model, mix, s, take) for s in shifts], [0] * len(shifts)
    while base < n:
        i = ends.index(min(ends))
        at, b = next(runs[i])
        if buf is None:
            buf = np.zeros((*b.shape[:2], 2 * STEP), np.float32)
        buf[..., at - base:at - base + b.shape[-1]] += b / len(shifts)
        ends[i] = at + b.shape[-1]
        done = min(ends)
        while base < n and done >= min(base + STEP, n):
            m = min(STEP, n - base)
            yield base, buf[..., :m].copy()
            buf[..., :-STEP], buf[..., -STEP:] = buf[..., STEP:].copy(), 0
            base += m


def drum_hit_share(x: np.ndarray, sr: int) -> float | None:
    """모노 드럼 소리(원래 크기)에서 타점 모델(ADTOF)이 친 때를 찾은 0.1초 칸의 비율(0~1). 모델을 쓰지 못하면 None.
    plan.choose_stems의 '들리는 시간'과 같은 칸을 쓴다. 분리는 이것 때문에 멈추지 않는다."""
    from . import adtof
    try:
        got = adtof.hear(x, sr)
    except Exception as e:  # noqa: BLE001  모델을 받지 못하거나 그래픽카드 오류: 예전 규칙으로 고른다
        print(f"드럼 타점을 재지 못해 예전 규칙으로 골라요: {e}")
        return None
    total = max(1, -(-len(x) // max(1, int(sr * FRAME_SEC))))
    return len({int(t / FRAME_SEC) for ts in got.values() for t in ts}) / total


def _frame_rms(block: np.ndarray, frame: int) -> np.ndarray:
    """(트랙, 2, 샘플) → (트랙, 구간) 모노 음량"""
    mono = block.mean(1)
    k = max(1, mono.shape[1] // frame)
    mono = mono[:, :k * frame]
    return np.sqrt((mono.reshape(len(mono), k, -1) ** 2).mean(-1))


def separate(path: str | os.PathLike, out_dir: str | os.PathLike, device: str = "auto",
             model_dir: str | None = None, progress: ProgressCB | None = None,
             model=None, careful: bool | None = None, best: bool = False, fission=None, skip=()) -> tuple[dict[str, Path], dict[str, Path], list[StemStat]]:
    """음원을 분리해 out_dir에 트랙별 WAV(32비트 float)로 저장한다. 저장한 트랙을 모두 더하면 원곡이 된다.
    돌려주는 값: (최종 트랙 {이름: 경로}, 고를 수 있는 전체 트랙 {이름: 경로}, 분석 결과 목록)

    careful: 보컬 → 보컬을 줄이고 악기 → 둘 다 줄이고 드럼의 차례로, 자르는 자리를 옮겨 네 번씩 듣는다(모두 12번).
    False면 한 번 듣고 보컬이 있으면 악기를 한 번 더 듣는다. 정하지 않으면 그래픽카드가 있을 때만 True(CPU로는 몇 시간이 걸린다).
    best: 보컬·드럼·베이스를 Stem Fission(fission.py)으로 찾아 그대로 쓰고, 그 안의 세부 악기만 Mega로 나눈다. 그래픽카드가 있어야 한다.
    skip: 찾지 않을 트랙(트랙 하나를 다시 나눌 때 그 트랙 자신).
    model·fission 인자는 테스트용(names와 separate_chunk가 있는 모델을 직접 넘길 때).
    """
    import soundfile as sf
    import torch
    from . import mega

    if best and fission is None and pick_device(device) == "cpu":
        raise mega.ModelError("최고 품질은 NVIDIA 그래픽카드가 있어야 해요(CPU로는 하루가 넘게 걸려요). '꼼꼼히'나 '빠르게'를 골라 주세요.")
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
    heard: dict[str, np.ndarray] = {}
    (raw_dir / EXACT_FILE).unlink(missing_ok=True)
    for old in (raw_dir / HITS_DIR).glob("*.flac"):  # 앞에 나눈 결과의 원자료가 남아 새 곡의 타점이 섞이지 않게
        old.unlink()
    if best:
        from . import fission as fs
        mine = fission is None
        try:
            if mine:
                paths = fs.cached_weights(model_dir, lambda f: report(
                    0.02 + 0.08 * f, f"최고 품질 모델 받는 중 — 처음 한 번만 ({f * fs.SIZE / 1e9:.2f}/{fs.SIZE / 1e9:.2f}GB)"))
                report(0.1, "최고 품질 모델 불러오는 중")
                fission = fs.load_fission(paths, pick_device(device))
            heard = fs.listen(fission, mix, lambda f, left: report(0.1 + 0.6 * f, f"보컬·드럼·베이스를 듣는 중 (1/2) — {left}"))
        except torch.cuda.OutOfMemoryError as e:
            raise mega.ModelError("그래픽카드 메모리가 부족해요. 최고 품질은 4GB쯤 비어 있어야 해요. 그래픽카드를 쓰는 프로그램을 끄고 "
                                  "다시 하거나 '꼼꼼히'를 골라 주세요.") from e
        finally:
            fission = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if own:
        weights = mega.cached_model(model_dir, progress=lambda f: report(
            (0.7 if best else 0.02) + (0.02 if best else 0.28) * f, f"분리 모델 받는 중 — 처음 한 번만 ({f * mega.SIZE / 1e9:.2f}/{mega.SIZE / 1e9:.2f}GB)"))
        report(0.72 if best else 0.3, "분리 모델 불러오는 중")
        model = mega.load_mega(weights, pick_device(device))
    if careful is None:
        careful = not own or pick_device(device) != "cpu"
    start = 0.73 if best else 0.35 if own else 0.05

    idx = [i for i, s in enumerate(model.names) if s not in SKIP and RENAME.get(s, s) not in skip]
    names = [RENAME.get(model.names[i], model.names[i]) for i in idx]
    frame = int(sr * FRAME_SEC)
    n = mix.shape[1]
    files = {k: raw_dir / f"{k}.flac" for k in names}
    writers: list = []

    def listen(x, take: list[str], lo: float, hi: float, msg: str):
        """x를 듣고 take에 든 트랙을 파일로 쓴다(이미 있으면 바꾼다)."""
        if not take:
            return
        writers[:] = [sf.SoundFile(str(files[k]), "w", sr, 2, format="FLAC", subtype="PCM_24") for k in take]
        report(lo, msg)
        for s, block in _steady(model, x, [idx[names.index(k)] for k in take], SHIFTS if careful else SHIFTS[:1]):
            list(pool.map(lambda w, b: w.write(np.clip(b * RAW_GAIN, -1, 1).T), writers, block))
            report(min(hi, lo + (hi - lo) * (s + block.shape[-1]) / n), msg)
        for w in writers:
            w.close()

    def without(x, heard):
        """x에서 이미 찾은 트랙을 CUT만큼 줄인 소리"""
        x = x.copy()
        for k in heard:
            if k in names:
                x -= np.float32(CUT / RAW_GAIN) * sf.read(str(files[k]), dtype="float32", always_2d=True)[0].T
        return x

    voice, beats = [k for k in names if k in VOICE], [k for k in names if k in BEATS]
    band = [k for k in names if k not in VOICE]
    try:
        with ThreadPoolExecutor(8) as pool:
            if best:
                # 세 트랙은 찾은 그대로 두고, 저마다의 안에서 세부 악기를 찾는다
                a, b, c = (start + (0.9 - start) * f for f in (1 / 3, 2 / 3, 1))
                for k, x in heard.items():
                    save_audio(np.clip(x * RAW_GAIN, -1, 1), sr, files[k], "flac")
                listen(mix - sum(heard.values()), [k for k in band if k not in BEATS and k not in heard], start, a, "나머지에서 악기를 찾는 중 (2/2)")
                listen(heard["drums"], [k for k in beats if k not in heard], a, b, "드럼을 나누는 중 (2/2)")
                listen(heard["vocals"], [k for k in voice if k not in heard], b, c, "보컬을 나누는 중 (2/2)")
            elif careful:
                # 보컬이 큰 동안 다른 악기의 높은 소리가 보컬로, 드럼이 다른 악기로 끌려간다. 찾은 것을 줄이고 다시 들으면 더 온전히 나온다
                a, b, c = (start + (0.9 - start) * f for f in (1 / 3, 2 / 3, 1))
                listen(mix, voice, start, a, "보컬 듣는 중 (1/3)")
                quiet = without(mix, ["vocals"])
                listen(quiet, [k for k in band if k not in BEATS], a, b, "보컬을 줄이고 악기를 듣는 중 (2/3)")
                listen(without(quiet, TUNED), beats, b, c, "보컬과 악기를 줄이고 드럼을 듣는 중 (3/3)")
                del quiet
            else:
                half = (start + 0.9) / 2
                listen(mix, names, start, half, "트랙 분리 중 (1/2)")
                quiet = without(mix, ["vocals"])
                if float(np.sum((mix - quiet).astype(np.float64) ** 2)) >= SUNG * CUT ** 2 * max(float(np.sum(mix.astype(np.float64) ** 2)), 1e-9):
                    listen(quiet, band, half, 0.9, "보컬을 줄이고 악기를 다시 듣는 중 (2/2)")
                del quiet
            # 고르는 데 쓸 값: 트랙끼리, 트랙과 원곡이 얼마나 겹치는지와 구간별 음량
            report(0.9, "나눈 소리 살펴보는 중")
            gram, dot, energy, frames, mix_frames = np.zeros((len(idx),) * 2), np.zeros(len(idx)), 0.0, [], []
            writers[:] = [sf.SoundFile(str(files[k])) for k in names]
            for s in range(0, n, STEP):
                ref = mix[:, s:s + STEP]
                block = np.stack(list(pool.map(lambda f: f.read(ref.shape[1], dtype="float32", always_2d=True, fill_value=0).T / RAW_GAIN, writers)))
                flat = block.reshape(len(idx), -1)
                gram += flat @ flat.T
                dot += flat @ ref.reshape(-1)
                energy += float(np.sum(ref.astype(np.float64) ** 2))
                frames.append(_frame_rms(block, frame))
                mix_frames.append(_frame_rms(ref[None], frame)[0])
    except torch.cuda.OutOfMemoryError as e:
        raise mega.ModelError("그래픽카드 메모리가 부족해요. 곡 생성 서버나 게임처럼 그래픽카드를 쓰는 프로그램을 끄고 "
                              "다시 하거나, 연산 장치를 cpu로 바꿔 주세요(느려요).") from e
    finally:
        for w in writers:
            w.close()
        if own:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    report(0.94, "곡에 있는 악기 고르는 중")
    frames = np.concatenate(frames, 1)
    stats = choose_stems(names, gram, dot, energy, frames, np.concatenate(mix_frames), n, heard)
    if "drums" in names and not any(s.name == "drums" and s.keep for s in stats):  # 작은 드럼: 타점이 들리는지 보고 다시 고른다
        share = drum_hit_share(sf.read(str(files["drums"]), dtype="float32", always_2d=True)[0].mean(1) / RAW_GAIN, sr)
        if share is not None:
            stats = choose_stems(names, gram, dot, energy, frames, np.concatenate(mix_frames), n, heard, hits=share)
    listed = {s.name for s in stats}
    if set(HIT_PARTS) & set(names):
        (raw_dir / HITS_DIR).mkdir(exist_ok=True)  # 비어 있어도 둔다: 여기에도 raw에도 없는 것은 무음이었다는 뜻이다(drums._hh_source)
    for i, k in enumerate(names):
        if k in listed:
            continue
        if k in HIT_PARTS and frames[i].max(initial=0) >= SILENT:
            # 고르는 목록에는 넣지 않지만 타점 찾기에는 쓴다. 하이햇은 소리가 작아 목록에서 자주 빠지고, 지우면 그 곡의 하이햇을 모두 놓친다
            files[k].replace(raw_dir / HITS_DIR / files[k].name)
        else:
            files[k].unlink()
    if best:
        (raw_dir / EXACT_FILE).write_text(json.dumps([k for k in heard if k in listed]), encoding="utf-8")
    raw = {k: files[k] for k in STEM_KO if k in listed and k in files}
    save_audio(mix, sr, raw_dir / MIX_FILE, "float")
    save_stats(stats, raw_dir)
    report(0.95, "트랙 저장 중")
    final = apply_plan(raw, [s.name for s in stats if s.keep], out_dir)
    report(1.0, "완료")
    return final, raw, stats


def reseparate(path: str | os.PathLike, out_dir: str | os.PathLike, most: int, device: str = "auto", progress: ProgressCB | None = None,
               model=None) -> dict[str, Path]:
    """이미 나눈 트랙 하나만 AI가 다시 듣고 그 안의 악기를 '이름-ai-악기'로, 남은 소리를 '이름-ai-rest'로 저장한다. 모두 더하면 그 트랙이다.
    most: 만들 수 있는 조각의 수(남은 소리까지)."""
    from .mega import SR
    path, out_dir = Path(path), Path(out_dir)
    whole, sr = load_audio(path)
    whole = to_stereo(whole)
    peak = float(np.abs(whole).max()) if whole.size else 0.0
    if most < 2:
        raise ValueError("트랙 수가 가득 찼어요. 다른 트랙을 합치거나 지우고 다시 해 주세요.")
    if peak < 1e-3:
        raise ValueError("소리가 거의 없는 트랙이라 다시 분리할 수 없어요.")
    me = kind(path.stem)
    skip = {me, PARENT.get(me)} | ({"lead-vocal"} if me == "back-vocal" else {"back-vocal"} if me == "lead-vocal" else set())
    up = np.float32(0.7 / peak)   # 작게 뽑힌 트랙도 보통 크기로 들려준다
    with tempfile.TemporaryDirectory(prefix="tracktool_again_", ignore_cleanup_errors=True) as tmp:
        src = save_audio(whole * up, sr, Path(tmp) / "track.wav", "float")
        final, raw, stats = separate(src, Path(tmp) / "stems", device=device, progress=progress, model=model, careful=False, skip=skip)
        found = sorted((s for s in stats if s.name in final), key=lambda s: -s.share)
        if len(found) >= most:
            final = apply_plan(raw, [s.name for s in found[:most - 1]], Path(tmp) / "stems")
        got = {}
        for k in STEM_KO:
            if k in final and k != MERGE_TARGET:
                a, rate = load_audio(final[k])
                if rate != sr:
                    import librosa
                    a = librosa.resample(a, orig_sr=rate, target_sr=sr)
                a = a[:, :whole.shape[1]] / up
                got[k] = np.pad(a, ((0, 0), (0, whole.shape[1] - a.shape[1])))
    rest = whole - sum(got.values()) if got else whole
    if not got or len(got) == 1 and float(np.sum(rest ** 2, dtype=np.float64)) < 0.01 * float(np.sum(whole ** 2, dtype=np.float64)):
        only = f" 거의 다 {STEM_KO[next(iter(got))]} 소리로 들려요." if got else ""
        raise ValueError(f"이 트랙에서 따로 나눌 다른 악기를 찾지 못했어요.{only} 트랙은 그대로예요.")
    return {f"{path.stem}-ai-{k}": save_audio(a, sr, out_dir / f"{path.stem}-ai-{k}.wav", "float") for k, a in {**got, "rest": rest}.items()}


FOUND = 10 ** (-40 / 20)   # 찾은 소리의 전체 크기가 트랙의 이만큼(-40dB)도 안 되면 섞이지 않은 것으로 본다


def find_in(path: str | os.PathLike, want: str, device: str = "auto", progress: ProgressCB | None = None, model=None) -> tuple[np.ndarray, int] | None:
    """이미 나눈 트랙 하나만 다시 들어 그 안에 섞인 악기(want)의 소리만 찾는다 → (소리, 샘플레이트). 없으면 None.
    전체 곡에서는 다른 악기에 가려 놓친 소리도, 그 트랙만 들으면 두드러져 들린다(tests/measure_move.py)."""
    import torch
    from . import mega
    report = progress or (lambda f, m: None)
    whole, sr = load_audio(path)
    whole = to_stereo(whole)
    peak = float(np.abs(whole).max(initial=0))
    if peak < 1e-3:
        return None
    x = whole
    if sr != mega.SR:
        import librosa
        x = librosa.resample(whole, orig_sr=sr, target_sr=mega.SR)
    own = model is None
    try:
        if own:
            model = mega.load_mega(mega.cached_model(None, progress=lambda f: report(0.3 * f, "분리 모델 받는 중 — 처음 한 번만")), pick_device(device))
        names = [RENAME.get(k, k) for k in model.names]
        if want not in names:
            raise ValueError(f"{STEM_KO.get(want, want)} 소리는 따로 가려낼 수 없어요.")
        up, out = np.float32(0.7 / peak), np.zeros_like(x)   # 작게 뽑힌 트랙도 보통 크기로 들려준다
        for s, block in _steady(model, x * up, [names.index(want)], SHIFTS[:1]):
            part = block[0][:, :x.shape[1] - s]
            out[:, s:s + part.shape[1]] = part / up
            report(min(1.0, (s + part.shape[1]) / x.shape[1]), f"섞인 {STEM_KO.get(want, want)} 찾는 중")
    except torch.cuda.OutOfMemoryError as e:
        raise mega.ModelError("그래픽카드 메모리가 부족해요. 그래픽카드를 쓰는 다른 프로그램을 끄고 다시 해 주세요.") from e
    finally:
        if own:
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if sr != mega.SR:
        out = librosa.resample(out, orig_sr=mega.SR, target_sr=sr)
        out = np.pad(out, ((0, 0), (0, max(whole.shape[1] - out.shape[1], 0))))[:, :whole.shape[1]]
    if float(np.sum(out.astype(np.float64) ** 2)) < FOUND ** 2 * float(np.sum(whole.astype(np.float64) ** 2)):
        return None
    return out.astype(np.float32), sr
