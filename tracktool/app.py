"""웹 화면(Gradio). 실행하면 브라우저에 http://127.0.0.1:7860 이 열린다. 인터넷 공개는 하지 않는다."""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # 외부로 사용 통계 보내지 않음

import numpy as np
import gradio as gr  # noqa: E402

from .analyze import analyze, plot_spectrogram, plot_waveform
from .edit import EditOptions, Session, TrackSettings, active_tracks, apply_track, export_all, mixdown
from .audio_io import load_audio, save_audio, to_stereo
from .ai_chat import describe as chat_describe, format_analysis as chat_format, interpret as chat_interpret
from .ai_edit import OLLAMA_MODEL, AIUnavailable, _match_track, interpret, ollama_status, unload_model
from .dawproject import export_dawproject
from .fetch import NOTICE, FetchError, fetch
from .generate import KEYS as GEN_KEYS, LANGS as GEN_LANGS, NOTICE as GEN_NOTICE, GenUnavailable, generate as gen_song
from .generate import health as gen_health
from .notes import NotesUnavailable, transcribe
from .samples import ROLES, STEM_ROLE, SamplesUnavailable, build_index, load_index, recommend, search
from .jobs import finished, job, status_html
from .mobile import CSS, HEAD, ICON
from .insight import classify, estimate_effects, insight_markdown, metadata
from .mega import ModelError
from .layers import MAX_LAYERS, split_layers
from .pick import PART_KO, pick_sound
from .plan import CHILDREN, MAX_AUTO, MIX_FILE, SPLIT_NAME, apply_plan, load_stats, mark_kept, plan_markdown
from .player import file_url, player_html, players as track_players, score_html, write_mp3
from .remaster import LOUDNESS, remaster
from .score import UNPITCHED, build_score, load_score, move_notes, notes_by_track, put_back
from .separate import STEM_KO, pick_device, separate
from .voices import ROLE_KO, split_voices

MAX_TRACKS = MAX_AUTO + 1  # '나머지' 트랙까지
OUTPUT_ROOT = Path(os.environ.get("TRACKTOOL_OUTPUT", Path.cwd() / "output"))


def _label(name: str) -> str:
    m = re.fullmatch(r"(.+)-(\d+)", name)
    if m and m[1] in STEM_KO:
        return f"{STEM_KO[m[1]]} {m[2]}겹 ({name})"
    head, _, tail = name.rpartition("-")
    if tail in ROLE_KO and head in STEM_KO:
        return f"{STEM_KO[head]} {ROLE_KO[tail]} ({name})"
    base = SPLIT_NAME.sub("", name)
    if base != name and base in STEM_KO:  # synth-rest-pick → 신스 남은 소리 뽑은 소리
        parts = name[len(base) + 1:].split("-")
        return " ".join([STEM_KO[base]] + [PART_KO.get(p) or ROLE_KO.get(p) or f"{p}겹" for p in parts]) + f" ({name})"
    return f"{STEM_KO.get(name, name)} ({name})"


def _new_dir(stem: str) -> Path:
    d = OUTPUT_ROOT / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _player_label(name: str, stems) -> str:
    """세부 트랙을 따로 둔 묶음에는 그 나머지만 들어 있다는 것을 제목에 적는다."""
    inside = [STEM_KO.get(c, c) for c in CHILDREN.get(name, []) if c in stems]
    return _label(name) + (f" — {'·'.join(inside)} 뺀 나머지" if inside else "")


def _track_updates(stems: dict[str, Path], work_dir):
    """트랙 줄(최대 MAX_TRACKS개)의 화면 갱신값: 줄마다 [그룹, 플레이어, 볼륨, 팬, 뮤트, 솔로]."""
    ups = []
    boxes = track_players({n: _player_label(n, stems) for n in stems}, stems, work_dir)
    for i in range(MAX_TRACKS):
        if i < len(boxes):
            ups += [gr.update(visible=True), gr.update(value=boxes[i]),
                    gr.update(value=0), gr.update(value=0), gr.update(value=False), gr.update(value=False)]
        else:
            ups += [gr.update(visible=False), gr.update(value=""), gr.update(), gr.update(),
                    gr.update(), gr.update()]
    return ups


def _after_load(state: dict):
    choices = ["원본"] + [_label(n) for n in state["stems"]] if state.get("source") else [_label(n) for n in state["stems"]]
    msg = f"트랙 {len(state['stems'])}개 준비됨 · 저장 폴더: {state['dir']}"
    dd = gr.update(choices=choices, value=choices[0])
    return [state, msg, dd, dd] + _track_updates(state["stems"], state["dir"])


def _plan_updates(state):
    names = list(state["stems"]) if state.get("raw") else []
    pick = next((n for n in ("synth", "keys", "other") if n in names), names[0] if names else None)
    layer = gr.update(choices=[_label(n) for n in names], value=_label(pick) if pick else None)
    synth = next((n for n in state["stems"] if n.startswith("synth")), next(iter(state["stems"]), None))
    pick_from = gr.update(choices=[_label(n) for n in state["stems"]], value=_label(synth) if synth else None)
    if state.get("stats"):
        return [gr.update(value=plan_markdown(state["stats"]), visible=True),
                gr.update(choices=[(f"{STEM_KO.get(s.name, s.name)} ({s.name})", s.name) for s in state["stats"]],
                          value=[s.name for s in state["stats"] if s.keep], visible=True),
                gr.update(visible=True), layer, gr.update(visible=True), pick_from]
    return [gr.update(value="", visible=False), gr.update(visible=False), gr.update(visible=False), layer,
            gr.update(visible=False), pick_from]


@job("링크 불러오기")
def do_fetch(url, progress=gr.Progress()):
    try:
        wav, title = fetch(url, OUTPUT_ROOT / "downloads", progress=lambda f, m: progress(f, desc=m))
    except FetchError as e:
        raise gr.Error(str(e))
    r = analyze(wav, name=title)
    return str(wav), r.to_markdown()


@job("트랙 분리")
def do_separate(file, device="auto", progress=gr.Progress()):
    if not file:
        raise gr.Error("먼저 음원 파일을 올리거나 링크를 불러와 주세요.")
    if pick_device(device) == "cuda":
        unload_model()  # AI 대화 모델이 그래픽카드 메모리를 차지하고 있으면 비운다
    elif device == "auto" and shutil.which("nvidia-smi"):
        gr.Warning("NVIDIA 그래픽카드를 못 쓰고 있어 오래 걸려요. install_gpu.bat을 한 번 실행하면 훨씬 빨라집니다.")
    out = _new_dir(Path(file).stem)
    try:
        stems, raw, stats = separate(file, out / "stems", device=device,
                                     progress=lambda f, m: progress(f, desc=m))
    except ModelError as e:
        raise gr.Error(str(e))
    state = {"dir": str(out), "source": str(file), "stems": {k: str(v) for k, v in stems.items()},
             "raw": {k: str(v) for k, v in raw.items()}, "stats": stats}
    return _after_load(state) + _plan_updates(state)


@job("트랙 다시 만들기")
def do_replan(state, keep):
    if not state or not state.get("raw"):
        raise gr.Error("트랙 분리를 먼저 해 주세요.")
    if len(keep or []) > MAX_AUTO:
        raise gr.Error(f"따로 둘 트랙은 {MAX_AUTO}개까지 고를 수 있어요. 지금 {len(keep)}개예요.")
    stems = apply_plan(state["raw"], list(keep or []), Path(state["dir"]) / "stems")
    mark_kept(state["stats"], stems)
    state["stems"] = {k: str(v) for k, v in stems.items()}
    return _after_load(state) + _plan_updates(state)


def _score_updates(state, score=None):
    """[노트 보기, 고른 음표, 옮길 트랙]"""
    stems = (state or {}).get("stems") or {}
    score = score or (load_score(stems, state["dir"]) if stems else None)
    names = [_label(n) for n in stems]
    view = score_html(score, {n: _label(n).split(" (")[0] for n in stems}, stems, state["dir"]) if score else ""
    return [gr.update(value=view), "[]", gr.update(choices=names, value=names[0] if names else None)]


def do_show_score(state):
    return _score_updates(state)


@job("노트 만들기")
def do_score(state, progress=gr.Progress()):
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    try:
        score = load_score(state["stems"], state["dir"]) or build_score(state["stems"], state["dir"],
                                                                        lambda f, m: progress(f, desc=m))
    except NotesUnavailable as e:
        raise gr.Error(str(e))
    return _score_updates(state, score)


def do_mix_tracks(state, ask):
    """노트 보기에서 고른 트랙들을 한 파일로 섞어 준다. 음량은 트랙 원래 크기."""
    try:
        want = json.loads(ask)
        keys, folder = list(want["keys"]), str(want["dir"])
    except (ValueError, KeyError, TypeError):
        return ""
    reply = {"dir": folder, "keys": keys}
    stems = (state or {}).get("stems") or {}
    if not keys or Path((state or {}).get("dir", "")).name != folder or any(k not in stems for k in keys):
        return json.dumps(reply | {"error": "트랙이 바뀌었어요. 노트를 다시 만들어 주세요."}, ensure_ascii=False)
    sign = "|".join(f"{k}:{os.stat(stems[k]).st_mtime_ns}" for k in keys)
    out = Path(state["dir"]) / "stems" / "listen" / "mix" / f"{hashlib.sha1(sign.encode()).hexdigest()[:16]}.mp3"
    if not out.is_file():
        tracks, sr = Session({k: stems[k] for k in keys}).load()
        y = sum(tracks.values())
        write_mp3(y / max(1.0, float(np.abs(y).max())), sr, out)
    return json.dumps(reply | {"url": file_url(out)}, ensure_ascii=False)


def do_auto_score(state, progress=gr.Progress()):
    """분리가 끝나면 이어서 노트를 만든다. 음표 기능을 설치하지 않았으면 조용히 넘어간다."""
    try:
        return do_score(state, progress)
    except gr.Error:
        return _score_updates(state)


PRESETS = ["자동 (추천)", "보컬 / 반주", "보컬 · 드럼 · 베이스 / 나머지", "드럼을 낱개로"]


def do_preset(state, preset):
    """프리셋에 맞게 '따로 둘 트랙' 체크를 바꾼다. 곡에 없는 악기는 빠진다."""
    if not state or not state.get("raw"):
        raise gr.Error("트랙 분리를 먼저 해 주세요.")
    auto = [s.name for s in load_stats(state["raw"]) if s.keep]
    keep = {PRESETS[1]: ["vocals"], PRESETS[2]: ["vocals", "drums", "bass"],
            PRESETS[3]: [k for k in auto if k != "drums"] + CHILDREN["drums"]}.get(preset, auto)
    return gr.update(value=[s.name for s in state["stats"] if s.name in keep][:MAX_AUTO])


@job("음표 옮기기")
def do_move_notes(state, picked, target):
    """고른 음표의 소리를 다른 트랙으로 옮긴다. 볼륨 같은 편집 설정은 건드리지 않는다."""
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    name = next((n for n in state["stems"] if _label(n) == target), None)
    if target is not None and name is None:
        raise gr.Error("옮길 트랙을 골라 주세요.")
    if name in UNPITCHED:
        raise gr.Error("드럼 같은 타악기 트랙으로는 옮길 수 없어요.")
    try:
        score, _ = move_notes(state["stems"], state["dir"], [int(i) for i in json.loads(picked or "[]")], name)
    except ValueError as e:
        raise gr.Error(str(e))
    boxes = track_players({n: _player_label(n, state["stems"]) for n in state["stems"]}, state["stems"], state["dir"])
    up = _score_updates(state, score)
    up[2] = gr.update()
    return up + [gr.update(value=boxes[i]) if i < len(boxes) else gr.update() for i in range(MAX_TRACKS)]


@job("음표 되돌리기")
def do_put_back(state, picked):
    """자동으로 옮긴 음표를 원래 트랙으로 되돌린다. 소리는 그대로라 플레이어는 바꾸지 않는다."""
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    try:
        score = put_back(state["stems"], state["dir"], [int(i) for i in json.loads(picked or "[]")])
    except ValueError as e:
        raise gr.Error(str(e))
    up = _score_updates(state, score)
    up[2] = gr.update()
    return up


@job("음표 지우기")
def do_erase_notes(state, picked):
    return do_move_notes(state, picked, None)


LAYER_WAYS = ["음 높낮이·길이로 (저음·멜로디·분산화음·화음)", "비슷한 소리끼리 (겹 수 지정)"]


@job("겹친 소리 나누기")
def do_layers(state, which, count, way=None, progress=gr.Progress()):
    """고른 트랙을 여러 겹으로 나눠 그 자리에 넣는다."""
    if not state or not state.get("raw"):
        raise gr.Error("트랙 분리를 먼저 해 주세요.")
    name = next((n for n in state["stems"] if _label(n) == which), None)
    if not name:
        raise gr.Error("나눌 트랙을 골라 주세요.")
    flow = way == LAYER_WAYS[0]
    if len(state["stems"]) - 1 + (len(ROLE_KO) if flow else int(count)) > MAX_TRACKS:
        raise gr.Error(f"트랙은 모두 {MAX_TRACKS}개까지예요. 겹 수를 줄여 주세요.")
    dev = pick_device("auto")
    if dev == "cuda":
        unload_model()
    try:
        say = lambda f, m: progress(f, desc=m)  # noqa: E731
        out = Path(state["dir"]) / "stems"
        if flow:
            bpm, _ = _song_info(state)
            parts = split_voices(state["stems"][name], out, 60 / bpm if bpm else 0.5, dev, say)
        else:
            parts = split_layers(state["stems"][name], int(count), out, dev, say)
    except (ValueError, NotesUnavailable) as e:
        raise gr.Error(str(e))
    stems = {}
    for n, p in state["stems"].items():
        stems.update({k: str(v) for k, v in parts.items()} if n == name else {n: p})
    Path(state["stems"][name]).unlink(missing_ok=True)  # 원래 트랙은 raw에 있어 '이 구성으로 다시 만들기'로 돌아온다
    state["stems"] = stems
    return _after_load(state) + _plan_updates(state)


@job("소리 뽑기")
def do_pick(state, which, want, others, progress=gr.Progress()):
    """고른 트랙에서 예시 구간의 소리와 닮은 것만 뽑아 '뽑은 소리'와 '남은 소리'로 나눈다."""
    if not state or not state.get("stems"):
        raise gr.Error("트랙 분리를 먼저 해 주세요.")
    name = next((n for n in state["stems"] if _label(n) == which), None)
    if not name:
        raise gr.Error("소리를 뽑을 트랙을 골라 주세요.")
    if len(state["stems"]) + 1 > MAX_TRACKS:
        raise gr.Error(f"트랙은 모두 {MAX_TRACKS}개까지예요.")
    dev = pick_device("auto")
    if dev == "cuda":
        unload_model()
    try:
        parts = pick_sound(state["stems"][name], Path(state["dir"]) / "stems", want, others, dev, lambda f, m: progress(f, desc=m))
    except ValueError as e:
        raise gr.Error(str(e))
    stems = {}
    for n, p in state["stems"].items():
        stems.update({k: str(v) for k, v in parts.items()} if n == name else {n: p})
    Path(state["stems"][name]).unlink(missing_ok=True)  # 둘을 더하면 원래 트랙이라 '합치기'로 돌아온다
    state["stems"] = stems
    return _after_load(state) + _plan_updates(state)


@job("뽑은 소리 합치기")
def do_unpick(state):
    """마지막으로 나눈 '뽑은 소리'와 '남은 소리'를 합쳐 뽑기 전 트랙으로 되돌린다."""
    stems = (state or {}).get("stems") or {}
    pairs = [n[:-5] for n in stems if n.endswith("-pick") and n[:-5] + "-rest" in stems]
    if not pairs:
        raise gr.Error("합칠 소리가 없어요.")
    name = max(pairs, key=len)  # 남은 소리에서 또 뽑았으면 안쪽부터
    a, sr = load_audio(stems[name + "-pick"])
    whole = save_audio(a + load_audio(stems[name + "-rest"])[0], sr, Path(state["dir"]) / "stems" / f"{name}.wav", "float")
    out = {}
    for n, p in stems.items():
        if n == name + "-pick":
            out[name] = str(whole)
        elif n != name + "-rest":
            out[n] = p
    for k in ("-pick", "-rest"):
        Path(stems[name + k]).unlink(missing_ok=True)
    state["stems"] = out
    return _after_load(state) + _plan_updates(state)


@job("트랙 불러오기")
def do_load(files, src_path=None):
    if not files:
        raise gr.Error("트랙 파일을 하나 이상 올려 주세요.")
    if len(files) > MAX_TRACKS:
        gr.Warning(f"트랙은 {MAX_TRACKS}개까지 불러올 수 있어서 {len(files)}개 중 앞의 {MAX_TRACKS}개만 불러왔어요.")
    files = [f if isinstance(f, str) else f.name for f in files][:MAX_TRACKS]
    stems = {}
    for f in files:
        name = Path(f).stem
        while name in stems:
            name += "_"
        stems[name] = f
    out = _new_dir("loaded")
    state = {"stems": stems, "dir": str(out), "source": None, "seen_src": src_path}
    return _after_load(state) + _plan_updates(state)


def recent_jobs(limit: int = 20) -> list[str]:
    """output 폴더에 남아 있는 분리 결과의 폴더 이름, 최신순."""
    if not OUTPUT_ROOT.is_dir():
        return []
    dirs = [d for d in OUTPUT_ROOT.iterdir() if d.is_dir() and any((d / "stems").glob("*.wav"))]
    return [d.name for d in sorted(dirs, key=lambda d: d.stat().st_mtime, reverse=True)[:limit]]


def do_recent():
    jobs = recent_jobs()
    return gr.update(choices=jobs, value=jobs[0] if jobs else None)


def do_tick(seen):
    """1초마다 진행 막대를 갱신하고, 작업이 끝났으면 최근 작업 목록도 새로 읽는다."""
    n = finished()
    return status_html(), n, do_recent() if n != seen else gr.skip()


@job("작업 다시 열기")
def do_reopen(name, src_path=None):
    """폰 화면이 꺼져 연결이 끊겨도 분리 결과는 PC에 남으므로 다시 불러온다."""
    if not name or name not in recent_jobs():
        raise gr.Error("다시 열 작업이 없어요. 페이지를 새로고침한 뒤 골라 주세요.")
    d = OUTPUT_ROOT / name
    order = list(STEM_KO)
    base = lambda f: SPLIT_NAME.sub("", f.stem)  # noqa: E731  synth-1 → synth
    role = lambda f: next((i for i, r in enumerate(ROLE_KO) if f.stem.endswith("-" + r)), -1)  # noqa: E731
    files = sorted((d / "stems").glob("*.wav"),
                   key=lambda f: (order.index(base(f)) if base(f) in order else len(order), role(f), f.stem))
    state = {"stems": {f.stem: str(f) for f in files[:MAX_TRACKS]}, "dir": str(d), "source": None, "seen_src": src_path}
    raw = {f.stem: str(f) for f in (d / "stems" / "raw").glob("*.flac")}
    raw = {k: raw[k] for k in order if k in raw}
    if raw and (d / "stems" / "raw" / MIX_FILE).is_file():  # 다시 분리하지 않고 구성을 바꿀 수 있게
        state.update(raw=raw, stats=load_stats(raw))
        mark_kept(state["stats"], state["stems"])
    return _after_load(state) + _plan_updates(state)


@job("분석")
def do_analyze(state, which, with_cls=False, progress=gr.Progress()):
    if not state or not state.get("stems"):
        raise gr.Error("분리하거나 트랙을 불러온 뒤에 분석할 수 있어요.")
    if which == "원본":
        path, name = state["source"], "원본"
    else:
        name = next(n for n in state["stems"] if _label(n) == which)
        path = state["stems"][name]
    r = analyze(path, name=_label(name) if name != "원본" else "원본")
    d = Path(state["dir"]) / "analysis"
    w = plot_waveform(path, d / f"{name}_wave.png", r.beat_times)
    s = plot_spectrogram(path, d / f"{name}_spec.png")
    progress(0.6, desc="효과 특성 추정 중")
    inst = None
    if with_cls:
        progress(0.7, desc="악기 추정 중 (처음엔 모델 다운로드)")
        try:
            inst = classify(path)
        except Exception as e:  # 모델을 못 받았을 때도 나머지 분석은 보여 줌
            gr.Warning(f"악기 추정 모델을 불러오지 못했습니다: {str(e)[:120]}")
    meta = metadata(state["source"] if name == "원본" else path)
    return r.to_markdown(), insight_markdown(inst, estimate_effects(path), meta), str(w), str(s)


def _current(state, start, end, fade_in, fade_out, semitones, tempo, normalize, fmt, controls) -> dict:
    tracks = {}
    for i, n in enumerate(state.get("stems", {})):
        g, pn, m, so = controls[i * 4: i * 4 + 4]
        tracks[n] = {"gain_db": g, "pan": pn, "mute": m, "solo": so}
    return {"tracks": tracks, "start_sec": start, "end_sec": end, "fade_in_sec": fade_in,
            "fade_out_sec": fade_out, "semitones": semitones, "tempo": tempo, "normalize": normalize,
            "format": fmt}


def do_ai_status():
    ok, models = ollama_status()
    if not ok:
        return ("🔴 로컬 AI(Ollama)가 꺼져 있어 AI 대화는 쓸 수 없어요. 나머지 기능은 그대로 됩니다. "
                "설치 방법은 README의 'AI 대화'를 보세요.")
    has = any(m == OLLAMA_MODEL or m.startswith(OLLAMA_MODEL + ":") for m in models)
    if not has:
        return f"🟡 Ollama는 켜져 있지만 '{OLLAMA_MODEL}' 모델이 없어요. 명령창에서 `ollama pull {OLLAMA_MODEL}` 을 실행하세요."
    return f"🟢 로컬 AI 준비됨 ({OLLAMA_MODEL})"


def do_ai(state, prompt, start, end, fade_in, fade_out, semitones, tempo, normalize, fmt, *controls):
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    cur = _current(state, start, end, fade_in, fade_out, semitones, tempo, normalize, fmt, controls)
    try:
        plan = interpret(prompt, list(state["stems"]), cur)
    except (AIUnavailable, ValueError) as e:
        raise gr.Error(str(e))
    return plan, plan, f"**AI 해석:** {plan.get('summary') or '(설명 없음)'} — 아래 값을 확인하고 '적용'을 누르세요."


def do_ai_apply(state, plan):
    if not plan:
        raise gr.Error("먼저 'AI로 해석'을 눌러 주세요.")
    ups = []
    names = list(state.get("stems", {}))
    for i in range(MAX_TRACKS):
        t = plan.get("tracks", {}).get(names[i], {}) if i < len(names) else {}
        ups += [gr.update(value=t["gain_db"]) if "gain_db" in t else gr.update(),
                gr.update(value=t["pan"]) if "pan" in t else gr.update(),
                gr.update(value=t["mute"]) if "mute" in t else gr.update(),
                gr.update(value=t["solo"]) if "solo" in t else gr.update()]
    for k in ("start_sec", "end_sec", "fade_in_sec", "fade_out_sec", "semitones", "tempo", "normalize", "format"):
        ups.append(gr.update(value=plan[k]) if k in plan else gr.update())
    return ups + ["✅ 적용했어요. '믹스 미리듣기'로 확인해 보세요."]


def _session(state, controls) -> Session:
    names = list(state["stems"])
    settings = {}
    for i, n in enumerate(names):
        gain, pan, mute, solo = controls[i * 4: i * 4 + 4]
        settings[n] = TrackSettings(gain_db=float(gain), pan=float(pan), mute=bool(mute), solo=bool(solo))
    return Session(state["stems"], settings)


@job("리마스터링")
def do_remaster(state, ref, loud, clear, *controls, progress=gr.Progress()):
    """트랙을 (화면의 볼륨·팬·뮤트대로) 다시 섞어 마스터를 만든다. [비교 플레이어, 설명, 파일]"""
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    sess = _session(state, controls)
    tracks, sr = sess.load()
    source = sum(tracks.values())
    tracks = {k: apply_track(tracks[k], sess.settings[k]) for k in active_tracks(sess.settings)}
    try:
        ref_audio = None
        if ref:
            a, ref_sr = load_audio(ref)
            ref_audio = (to_stereo(a), ref_sr)
        y, info = remaster(tracks, sr, LOUDNESS.get(loud, -14.0), ref_audio, float(clear or 0), lambda f, m: progress(f, desc=m))
    except ValueError as e:
        raise gr.Error(str(e))
    progress(0.9, desc="저장하는 중")
    out = Path(state["dir"]) / "remaster"
    name = "_".join(["리마스터", f"{LOUDNESS.get(loud, -14.0):.0f}LUFS"] + (["참고곡음색"] if ref else [])
                    + ([f"보컬{float(clear):g}dB"] if clear else []))
    final = save_audio(y, sr, out / f"{name}.wav", "wav")
    shows = [("원곡", save_audio(source, sr, out / "비교" / "원곡.wav", "float")), (f"{name} (완성본)", final)]
    if ref or clear:  # 큰 쪽이 좋게 들리는 착각을 막으려고 음량을 원곡에 맞춘 것도 둔다
        same = y * np.float32(10 ** ((info["before"]["lufs"] - info["after"]["lufs"]) / 20))
        shows.append(("음색만 비교 (완성본을 원곡 음량으로)", save_audio(same, sr, out / "비교" / f"{name}_원곡음량.wav", "float")))
    b, a = info["before"], info["after"]
    lines = ["| | 원곡 | 완성본 |", "|---|---|---|", f"| 음량 | {b['lufs']:.1f} LUFS | {a['lufs']:.1f} LUFS |",
             f"| 최고점 | {b['peak']:.1f} dBTP | {a['peak']:.1f} dBTP |", "",
             f"리미터가 가장 많이 누른 순간: {a['press']:.1f}dB" + (" (3dB를 넘으면 큰 소리가 납작해질 수 있어요)" if a["press"] > 3 else "")]
    if info.get("eq"):
        lines += ["", "참고 곡에 맞춰 바꾼 음색: " + " · ".join(f"{f}Hz {g:+.1f}" for f, g in info["eq"][::3])]
    html_out = "".join(player_html(k, p, out / "비교" / "listen") for k, p in shows)
    return html_out, "\n".join(lines), [str(final), str(write_mp3(y, sr, final.with_suffix(".mp3")))]


def _opts(start, end, fade_in, fade_out, semitones, tempo, normalize) -> EditOptions:
    return EditOptions(start_sec=float(start or 0), end_sec=float(end) if end else None,
                       fade_in_sec=float(fade_in or 0), fade_out_sec=float(fade_out or 0),
                       semitones=float(semitones or 0), tempo=float(tempo or 1), normalize=bool(normalize))


@job("믹스 미리듣기")
def do_preview(state, start, end, fade_in, fade_out, semitones, tempo, normalize, *controls):
    if not state or not state.get("stems"):
        raise gr.Error("트랙이 없습니다.")
    mix, sr = mixdown(_session(state, controls), _opts(start, end, fade_in, fade_out, semitones, tempo, normalize))
    p = Path(state["dir"]) / f"preview_{int(time.time())}.mp3"  # 폰에서도 바로 들리게 가볍게
    return str(write_mp3(mix, sr, p))


def _same_file(a, b) -> bool:
    """화면을 거치면 같은 음원도 임시 폴더로 복사돼 경로가 달라지므로 내용으로 비교한다."""
    if not a or not b:
        return False
    a, b = Path(a), Path(b)
    if a == b:
        return True
    try:
        return a.stat().st_size == b.stat().st_size and filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def _new_upload(state, src_path):
    """지금 트랙들을 만든 뒤에 다른 음원을 새로 올렸으면 그 경로, 아니면 None."""
    if not src_path or not state or not state.get("stems"):
        return None
    return None if _same_file(src_path, state.get("source") or state.get("seen_src")) else src_path


def _song_path(state) -> str:
    """곡 전체의 소리: 원본 파일. 불러온 트랙만 있으면 모두 섞은 파일."""
    if state.get("source"):
        return state["source"]
    mix, sr = mixdown(Session(state["stems"]), EditOptions(normalize=False))
    return str(save_audio(mix, sr, Path(state["dir"]) / "_song_mix.wav", "float"))


def _pick(state, which):
    if which == "원본" or not which:
        return _song_path(state), "원본"
    name = next(n for n in state["stems"] if _label(n) == which)
    return state["stems"][name], name


def _song_info(state) -> tuple[float | None, str | None]:
    """곡 BPM·키 (한 번 계산해 state에 저장)."""
    if "bpm" not in state:
        r = analyze(_song_path(state))
        state["bpm"], state["key"] = r.bpm, r.key
    return state["bpm"], state["key"]


@job("내보내기")
def do_export(state, start, end, fade_in, fade_out, semitones, tempo, normalize, fmt, stems_too, daw, *controls):
    if not state or not state.get("stems"):
        raise gr.Error("트랙이 없습니다.")
    opt = _opts(start, end, fade_in, fade_out, semitones, tempo, normalize)
    sess = _session(state, controls)
    out = Path(state["dir"]) / "export"
    files = export_all(sess, out, opt, fmt=fmt, basename="mix", stems_too=bool(stems_too))
    paths = [str(p) for p in files.values()]
    if daw:
        bpm, _ = _song_info(state)
        score = load_score(state["stems"], state["dir"])
        notes = (notes_by_track(score) if score else {}) | {k: v for k, v in state.get("notes", {}).items() if k in state["stems"]}
        paths.append(str(export_dawproject(sess, out / "TrackTool.dawproject", opt, bpm=bpm, notes=notes,
                                           title=Path(state["dir"]).name)))
    return paths, f"저장 완료: {out}", state


@job("음표 뽑기")
def do_notes(state, which, progress=gr.Progress()):
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    path, name = _pick(state, which)
    progress(0.1, desc="곡 BPM 확인 중")
    bpm, _ = _song_info(state)  # MIDI 파일에 곡의 BPM을 적어야 DAW에서 박자가 맞음
    progress(0.3, desc="음표 뽑는 중")
    try:
        r = transcribe(path, Path(state["dir"]) / "notes", name=name, bpm=bpm)
    except NotesUnavailable as e:
        raise gr.Error(str(e))
    if name != "원본":
        state.setdefault("notes", {})[name] = r["notes"]
    md = r["summary"] + ("\n\n내보내기에서 DAWproject를 고르면 이 음표가 MIDI 트랙으로 함께 들어가요." if name != "원본" else "")
    return md, str(r["png"]), [str(r["midi"]), str(r["csv"])], state


def _preview(path):
    """샘플 폴더의 파일은 화면에서 바로 열 수 없어 output\\_preview에 복사해 들려준다."""
    if not path:
        return None
    import hashlib
    d = OUTPUT_ROOT / "_preview"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / (hashlib.sha1(str(path).encode()).hexdigest()[:12] + Path(path).suffix)
    if not dst.exists():
        shutil.copy2(path, dst)
    return str(dst)


def _samples_table(rows):
    data = []
    for i, (s, score, why) in enumerate(rows, 1):
        data.append([i, s.name, ROLES.get(s.role, (s.role,))[0], s.kind, s.bpm or "-", s.key or "-",
                     f"{s.duration:.1f}s", f"{score:.2f}", why])
    choices = [(f"{i}. {s.name}", s.path) for i, (s, _, _) in enumerate(rows, 1)]
    return data, gr.update(choices=choices, value=choices[0][1] if choices else None), _preview(rows[0][0].path if rows else None)


def do_gen_status():
    if gen_health():
        return "🟢 생성 서버(ACE-Step 1.5) 준비됨"
    return ("🔴 생성 서버가 꺼져 있어요. install_gen.bat으로 설치한 뒤 start_gen.bat을 실행하고 이 탭을 다시 열어 주세요. "
            "나머지 기능은 그대로 됩니다.")


@job("곡 만들기")
def do_generate(caption, lyrics, dur, bpm, key, lang, steps, think, progress=gr.Progress()):
    try:
        path = gen_song(OUTPUT_ROOT / "generated", progress=lambda f, m: progress(f, desc=m),
                        caption=caption, lyrics=lyrics, duration=dur, bpm=bpm, key=key,
                        language=GEN_LANGS.get(lang, "ko"), steps=steps, thinking=think)
    except (GenUnavailable, ValueError) as e:
        raise gr.Error(str(e))
    r = analyze(path, name=path.stem)
    return str(path), r.to_markdown()


def do_gen_to_sep(path):
    if not path:
        raise gr.Error("먼저 곡을 만들어 주세요.")
    return gr.update(value=path), gr.Tabs(selected=0)


@job("트랙 분리")
def do_gen_auto(path, progress=gr.Progress()):
    if not path:
        raise gr.Error("먼저 곡을 만들어 주세요.")
    return [gr.update(value=path)] + do_separate(path, "auto", progress) + [gr.Tabs(selected=1)]


def _chat_ctx(state, gen_path, edit_vals, controls) -> dict:
    ctx = {"tracks": list((state or {}).get("stems", {})), "generate_ready": bool(gen_path)}
    if state and state.get("stems"):
        ctx["current"] = _current(state, *edit_vals, controls)
        if "bpm" in state:
            ctx["song"] = {"bpm": state["bpm"], "key": state["key"]}
        if state.get("stats"):
            ctx["plan"] = {s.name: ("따로" if s.keep else "합침") for s in state["stats"]}
    return ctx


def _say(history, user, bot):
    return (history or []) + [{"role": "user", "content": user}, {"role": "assistant", "content": bot}]


def _hide2():
    return gr.update(visible=False), gr.update(visible=False)


@job("AI 답변")
def do_chat_send(msg, history, state, src_path, gen_path, *rest):
    edit_vals, controls = rest[:8], rest[8:]
    if not msg or not msg.strip():
        return history, {}, "", *_hide2()
    try:
        new_src = _new_upload(state, src_path)
        ctx = _chat_ctx(state, gen_path, edit_vals, controls)
        if new_src:  # 앞 곡의 BPM·구성을 새 곡의 것으로 알려 주지 않게
            ctx.pop("song", None)
            ctx.pop("plan", None)
        act = chat_interpret(msg, ctx, history)
    except AIUnavailable as e:
        return _say(history, msg, f"⚠️ {e}"), {}, "", *_hide2()
    except ValueError as e:
        return _say(history, msg, str(e)), {}, "", *_hide2()
    a = act["action"]
    if a == "answer":
        return _say(history, msg, act["reply"] or "네."), {}, "", *_hide2()
    if a == "analyze":
        if not state or not (state.get("stems") or state.get("source")):
            path = src_path
            if not path:
                return _say(history, msg, "먼저 음원을 올리거나 링크를 불러와 주세요."), {}, "", *_hide2()
            name = "원본"
        elif new_src and act["analyze"]["track"] == "원본":
            path, name = new_src, "새로 올린 음원"
        else:
            path, name = _pick(state, "원본" if act["analyze"]["track"] == "원본" else _label(act["analyze"]["track"]))
        items = act["analyze"]["items"]
        r = analyze(path, name=name)
        song_bpm = r.bpm
        if state and state.get("stems") and name != "새로 올린 음원":
            if name == "원본":
                state["bpm"], state["key"] = r.bpm, r.key
                if not state.get("source"):
                    name = "불러온 트랙 전체"
            elif "notes" in items:
                song_bpm, _ = _song_info(state)
        fx = estimate_effects(path) if "effects" in items else None
        inst = None
        if "instruments" in items:
            try:
                inst = classify(path)
            except Exception:
                inst = None
        plan = plan_markdown(state["stats"]) if "plan" in items and not new_src and state and state.get("stats") else None
        notes_sum = None
        if "notes" in items:
            try:
                notes_sum = transcribe(path, Path((state or {}).get("dir") or OUTPUT_ROOT) / "notes", name=name,
                                       bpm=song_bpm)["summary"]
            except Exception as e:
                notes_sum = f"- 음표 분석을 못 했어요: {e}"
        return _say(history, msg, chat_format(name, items, r, fx, inst, plan, notes_sum)), {}, "", *_hide2()
    if a in ("edit",) and not (state and state.get("stems")):
        return _say(history, msg, "먼저 곡을 분리하거나 트랙을 불러와 주세요."), {}, "", *_hide2()
    if a == "separate" and not (src_path or (state or {}).get("source")):
        return _say(history, msg, "분리할 음원을 먼저 올리거나 링크를 불러와 주세요."), {}, "", *_hide2()
    tail = "" if "적용" in act["reply"] else "\n\n**적용**을 누르면 반영돼요."
    text = (act["reply"] + "\n\n" if act["reply"] else "") + chat_describe(act) + tail
    return _say(history, msg, text), act, "", gr.update(visible=True), gr.update(visible=True)


def do_chat_cancel(history):
    return (history or []) + [{"role": "assistant", "content": "취소했어요."}], {}, *_hide2()


N_EDIT = MAX_TRACKS * 4 + 8


@job("AI 지시 실행")
def do_chat_apply(act, history, state, src_path, progress=gr.Progress()):
    no_edit = [gr.update()] * N_EDIT
    no_plan = [state] + [gr.update()] * (3 + MAX_TRACKS * 6 + 6)
    no_gen = [gr.update()] * 2 + [gr.update()] * 8
    head = lambda h: [h, {}, *_hide2()]  # noqa: E731
    if not act:
        return head(history) + no_edit + no_plan + no_gen + [gr.update()]
    a = act["action"]
    try:
        if a == "edit":
            ups = do_ai_apply(state, act["edit"])[:-1]
            h = history + [{"role": "assistant", "content": "✅ 적용했어요. 편집 탭에서 '믹스 미리듣기'로 확인해 보세요."}]
            return head(h) + ups + no_plan + no_gen + [gr.Tabs(selected=1)]
        if a == "separate":
            s = act["separate"]
            new_src = _new_upload(state, src_path)
            src = new_src or (state or {}).get("source") or src_path
            again = not new_src and state and state.get("raw") and s["keep"]
            out = None if again else do_separate(src, "auto", progress)
            st = state if again else out[0]
            note = ""
            if s["keep"]:
                found = {k: _match_track(k, list(st["raw"])) for k in s["keep"]}
                keep = list(dict.fromkeys(v for v in found.values() if v))
                if keep:
                    out = do_replan(st, keep)
                    st = out[0]
                missing = [STEM_KO.get(k, k) for k, v in found.items() if not v]
                if missing:
                    note = f"\n\n⚠️ 이 곡에서 찾지 못한 소리: {', '.join(missing)}"
                if not keep and again:
                    return head(history + [{"role": "assistant", "content": f"트랙은 그대로 뒀어요.{note}"}]) \
                        + no_edit + no_plan + no_gen + [gr.update()]
            h = history + [{"role": "assistant", "content": f"✅ 분리했어요: {', '.join(_label(n) for n in st['stems'])}{note}"}]
            return head(h) + no_edit + out + no_gen + [gr.Tabs(selected=1)]
        if a == "generate":
            g = act["generate"]
            lang = next((k for k, v in GEN_LANGS.items() if v == g["language"]), "한국어")
            key = g["key"] if g["key"] in GEN_KEYS else "자동"
            path, md = do_generate(g["caption"], g["lyrics"], g["duration"], g["bpm"], key, lang, 8, False, progress)
            h = history + [{"role": "assistant", "content": "✅ 곡을 만들었어요. 생성 탭에서 들어 보고 '바로 자동 분리하기'를 누를 수 있어요."}]
            fields = [gr.update(value=v) for v in (g["caption"], g["lyrics"], g["duration"], g["bpm"], key, lang)] + [gr.update()] * 2
            return head(h) + no_edit + no_plan + [path, md] + fields + [gr.Tabs(selected=4)]
    except gr.Error as e:
        h = history + [{"role": "assistant", "content": f"⚠️ {e.message if hasattr(e, 'message') else e}"}]
        return head(h) + no_edit + no_plan + no_gen + [gr.update()]
    return head(history) + no_edit + no_plan + no_gen + [gr.update()]


@job("샘플 색인")
def do_index(folder, progress=gr.Progress()):
    try:
        infos, _ = build_index(folder.strip().strip('"'), OUTPUT_ROOT, progress=lambda f, m: progress(f, desc=m))
    except SamplesUnavailable as e:
        raise gr.Error(str(e))
    by_role = {}
    for i in infos:
        by_role[ROLES.get(i.role, (i.role,))[0]] = by_role.get(ROLES.get(i.role, (i.role,))[0], 0) + 1
    return f"샘플 {len(infos)}개 색인 완료 · " + ", ".join(f"{k} {v}" for k, v in sorted(by_role.items()))


def _index_or_error(folder):
    infos, vecs = load_index(folder.strip().strip('"'), OUTPUT_ROOT)
    if not infos:
        raise gr.Error("먼저 샘플 폴더를 색인해 주세요.")
    return infos, vecs


@job("샘플 찾기")
def do_search(state, folder, which, start, end, top_n):
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    infos, vecs = _index_or_error(folder)
    path, _ = _pick(state, which)
    try:
        res = search(path, infos, vecs, start=float(start or 0), end=float(end) if end else None, top_n=int(top_n))
    except SamplesUnavailable as e:
        raise gr.Error(str(e))
    return _samples_table([(s, sc, "소리 유사도") for s, sc in res])


@job("샘플 추천")
def do_recommend(state, folder):
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    infos, vecs = _index_or_error(folder)
    bpm, key = _song_info(state)
    present = {STEM_ROLE[n] for n in state["stems"] if n in STEM_ROLE}
    try:
        recs = recommend(bpm, key, present, infos, vecs, song_clip=state.get("source"))
    except SamplesUnavailable as e:
        raise gr.Error(str(e))
    head = f"곡 BPM {bpm or '?'} · 키 {key or '?'} · 곡에 있는 역할: {', '.join(ROLES[r][0] for r in present) or '없음'}"
    return (*_samples_table([(c["sample"], c["score"], c["reason"]) for c in recs]), head, state)


def build() -> gr.Blocks:
    with gr.Blocks(title="TrackTool", analytics_enabled=False) as demo:
        state = gr.State({})
        gr.Markdown("# 🎚️ TrackTool\n음원을 트랙으로 나누고, 트랙별로 분석·편집해서 다시 섞어 내보냅니다.")
        status = gr.Markdown("")
        job_bar = gr.HTML("", elem_id="tt-jobs")
        job_seen = gr.State(-1)
        with gr.Accordion("🤖 AI 대화 — 분리·분석·편집·생성을 말로 지시하세요 (내 PC의 로컬 AI만 사용)", open=True):
            chat_status = gr.Markdown()
            chat = gr.Chatbot(height=280, label="AI 대화", show_label=False, elem_id="tt-chat", buttons=["copy"],
                              placeholder="예: 보컬만 분리해 줘 · BPM이랑 키 알려 줘 · 베이스 3dB 올리고 1분까지 잘라 줘 · 이 곡 스타일로 30초 만들어 줘")
            with gr.Row():
                chat_box = gr.Textbox(show_label=False, placeholder="여기에 지시를 쓰고 Enter", scale=6)
                chat_send = gr.Button("보내기", scale=1)
                chat_apply = gr.Button("적용", variant="primary", scale=1, visible=False)
                chat_cancel = gr.Button("취소", scale=1, visible=False)
            chat_pending = gr.State({})

        with gr.Tabs() as tabs:
            with gr.Tab("1. 분리", id=0):
                with gr.Row():
                    with gr.Column():
                        with gr.Row():
                            url = gr.Textbox(label="스트리밍 링크 (유튜브·사운드클라우드·직접 오디오 주소)",
                                             placeholder="https://…", scale=4)
                            url_btn = gr.Button("링크 불러오기", scale=1)
                        gr.Markdown(NOTICE)
                        src = gr.Audio(label="음원 (파일을 올리거나 링크를 불러오면 여기서 들을 수 있어요)",
                                       type="filepath", buttons=["download"])
                        src_info = gr.Markdown()
                        gr.Markdown("곡에 있는 악기를 53가지 중에서 찾아 나눕니다. NVIDIA 그래픽카드로 3분 곡에 1분쯤 걸리고, "
                                    "없으면 곡 길이의 몇 배가 걸려요. 처음 한 번 분리 모델 1.4GB를 받습니다.")
                        device = gr.Dropdown(["auto", "cpu", "cuda"], value="auto", label="연산 장치")
                        sep_btn = gr.Button("트랙 분리 시작", variant="primary")
                    with gr.Column():
                        recent = gr.Dropdown([], label="최근 작업 (분리 중 화면이 꺼졌거나 연결이 끊겼을 때)")
                        reopen_btn = gr.Button("이 작업 다시 열기")
                        gr.Markdown("**이미 분리된 트랙 불러오기** (WAV/FLAC/MP3 여러 개)")
                        stem_files = gr.File(file_count="multiple", file_types=["audio"], label="트랙 파일들")
                        load_btn = gr.Button("트랙 불러오기")
                plan_md = gr.Markdown(visible=False)
                preset = gr.Radio(PRESETS, label="트랙 구성 프리셋 (고르면 아래 체크가 바뀌어요)", visible=False)
                keep_box = gr.CheckboxGroup([], label="따로 둘 트랙 (체크 안 한 소리는 '나머지' 트랙에 들어감)", visible=False)
                replan_btn = gr.Button("이 구성으로 다시 만들기", visible=False)

            with gr.Tab("2. 편집", id=1):
                with gr.Accordion("🎼 노트 보기 — 화음·음표·파형", open=True):
                    score_box = gr.HTML("")
                    score_btn = gr.Button("노트 만들기 (화음과 트랙별 음표)")
                    with gr.Row(elem_classes="tt-stack"):
                        note_to = gr.Dropdown([], label="고른 음표를 옮길 트랙")
                        note_btn = gr.Button("고른 음표 옮기기")
                        erase_btn = gr.Button("고른 음표 소리 지우기")
                        back_btn = gr.Button("자동으로 옮긴 음표 되돌리기")
                    gr.Markdown("틀린 자리가 분명한 음표는 노트를 만들 때 자동으로 제 트랙에 옮겨집니다(음표만 옮기고 소리는 그대로). "
                                "더 고칠 것이 있으면 음표를 눌러 고른 뒤 옮기세요. 직접 옮기면 그 음의 소리도 함께 옮겨집니다. "
                                "화음과 음표는 자동으로 찾은 것이라 틀릴 수 있어요. 되돌리려면 '1. 분리' 탭의 '이 구성으로 다시 만들기'를 누르세요.")
                    note_sel = gr.Textbox("[]", show_label=False, elem_id="tt-note-sel", container=False)
                    mix_ask = gr.Textbox("", show_label=False, elem_id="tt-mix-ask", container=False)
                    mix_out = gr.Textbox("", show_label=False, elem_id="tt-mix-out", container=False)
                gr.Markdown("트랙마다 볼륨(dB)·좌우 위치(팬)·뮤트·솔로를 정한 뒤 아래에서 미리듣기나 내보내기를 누르세요. "
                            "트랙의 ▶는 그 트랙의 원래 소리만 들려주고, 볼륨·솔로 같은 설정은 '믹스 미리듣기'에서 들려요.")
                rows, controls, players = [], [], []
                for i in range(MAX_TRACKS):
                    with gr.Group(visible=False) as g:
                        with gr.Row():
                            with gr.Column(scale=3):
                                pl = gr.HTML("")
                            with gr.Column(scale=2):
                                gain = gr.Slider(-30, 12, value=0, step=0.5, label="볼륨 (dB)")
                                pan = gr.Slider(-1, 1, value=0, step=0.05, label="팬 (왼쪽 -1 ~ 오른쪽 +1)")
                                with gr.Row():
                                    mute = gr.Checkbox(label="뮤트")
                                    solo = gr.Checkbox(label="솔로")
                    rows.append(g)
                    players.append(pl)
                    controls += [gain, pan, mute, solo]
                with gr.Accordion("🎯 이 소리만 뽑기 — 예시를 들려주면 같은 소리를 찾아요 (시험 기능)", open=True):
                    gr.Markdown("1. 위 노트 보기에서 트랙(예: 🔊 신스)을 골라 재생하고, 뽑고 싶은 소리가 **혼자(또는 거의 혼자)** 나오는 3~10초를 찾으세요.  \n"
                                "2. 시작할 때 **예시 시작**, 끝날 때 **뽑을 소리**를 누르세요. 그 소리가 없는 곳을 **다른 소리**로도 알려 주면 더 깨끗해져요.  \n"
                                "3. **뽑기**를 누르고 들어 보세요. 마음에 안 들면 **합치기**로 되돌리고 예시를 바꿔 다시 뽑으면 됩니다.")
                    ex_track = gr.Dropdown([], label="어느 트랙에서")
                    with gr.Row(elem_classes="tt-stack"):
                        ex_want = gr.Textbox("", label="뽑을 소리 예시 (예: 0:05-0:12)", elem_id="tt-ex-want")
                        ex_other = gr.Textbox("", label="다른 소리 예시 (없어도 됨)", elem_id="tt-ex-other")
                    with gr.Row(elem_classes="tt-stack"):
                        ex_btn = gr.Button("🎯 뽑기", variant="primary")
                        ex_back = gr.Button("↩ 합치기")
                with gr.Accordion("🎹 겹친 소리 나누기 — 신디 여러 개가 한 트랙에 들어 있을 때 (시험 기능)", open=False):
                    gr.Markdown("**비슷한 소리끼리**: 좌우 위치·음색·연주 모양이 비슷한 것끼리 묶어요.  \n"
                                "**음 높낮이·길이로**: 저음·멜로디·분산화음·화음으로 나눠요. 악기를 가려내는 것이 아니라 "
                                "신디 하나가 여러 조각이 될 수 있어요. '이 구성으로 다시 만들기'로 되돌립니다.")
                    layer_way = gr.Radio(LAYER_WAYS, value=LAYER_WAYS[1], label="나누는 방법")
                    with gr.Row(elem_classes="tt-stack"):
                        layer_pick = gr.Dropdown([], label="나눌 트랙")
                        layer_n = gr.Slider(2, MAX_LAYERS, value=5, step=1, label="몇 겹으로 (비슷한 소리끼리일 때)")
                    layer_btn = gr.Button("겹 나누기")
                with gr.Accordion("✨ 리마스터링 — 분리한 트랙을 다시 섞어 음량과 음색을 다듬어요", open=False):
                    gr.Markdown("위에서 정한 트랙별 볼륨·팬·뮤트가 그대로 들어갑니다. 참고 곡을 넣으면 그 곡의 음색(저음·고음 균형)에 가깝게 맞춰요. "
                                "**크게**는 요즘 곡처럼 크지만 큰 소리가 조금 눌립니다.")
                    rm_ref = gr.File(label="참고 곡 (없어도 됨)", file_types=["audio"], type="filepath")
                    with gr.Row(elem_classes="tt-stack"):
                        rm_loud = gr.Radio(list(LOUDNESS), value=list(LOUDNESS)[0], label="음량")
                        rm_clear = gr.Slider(0, 4, value=0, step=0.5, label="보컬 또렷하게 (보컬이 나올 때 반주를 비켜 주는 정도, dB)")
                    rm_btn = gr.Button("✨ 리마스터링", variant="primary")
                    rm_out = gr.HTML("")
                    rm_info = gr.Markdown("")
                    rm_files = gr.File(label="완성본 받기 (WAV·MP3)", file_count="multiple")
                gr.Markdown("### 구간·효과")
                with gr.Row():
                    start = gr.Number(0, label="시작 (초)", elem_id="tt-start")
                    end = gr.Number(0, label="끝 (초, 0이면 끝까지)", elem_id="tt-end")
                    fade_in = gr.Number(0, label="페이드 인 (초)")
                    fade_out = gr.Number(0, label="페이드 아웃 (초)")
                with gr.Row(elem_classes="tt-stack"):
                    semitones = gr.Slider(-12, 12, value=0, step=1, label="피치 (반음)")
                    tempo = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="템포 배율")
                    normalize = gr.Checkbox(True, label="노멀라이즈 (피크 -1 dBFS)")
                edit_inputs = [state, start, end, fade_in, fade_out, semitones, tempo, normalize]
                prev_btn = gr.Button("믹스 미리듣기")
                prev_out = gr.Audio(label="미리듣기", type="filepath", interactive=False, buttons=["download"])
                with gr.Row(elem_classes="tt-stack"):
                    fmt = gr.Dropdown(["wav", "wav16", "flac", "mp3"], value="wav", label="내보내기 형식")
                    stems_too = gr.Checkbox(True, label="편집된 개별 트랙도 함께 저장")
                    daw = gr.Checkbox(True, label="DAWproject로도 내보내기 (Bitwig·Studio One·Cubase 14+)")
                exp_btn = gr.Button("내보내기", variant="primary")
                exp_files = gr.File(label="결과 파일", file_count="multiple")

            with gr.Tab("3. 분석", id=2):
                which = gr.Dropdown([], label="분석할 트랙")
                with_cls = gr.Checkbox(True, label="악기 추정 포함 (처음 한 번 약 350MB 모델 다운로드)")
                an_btn = gr.Button("분석하기", variant="primary")
                with gr.Row():
                    an_md = gr.Markdown()
                    in_md = gr.Markdown()
                wave_img = gr.Image(label="파형 (세로선 = 4박마다)", type="filepath", buttons=["download", "fullscreen"])
                spec_img = gr.Image(label="스펙트로그램", type="filepath", buttons=["download", "fullscreen"])
                gr.Markdown("### 음표 분석 (MIDI)")
                notes_btn = gr.Button("이 트랙의 음표 뽑기")
                notes_md = gr.Markdown()
                roll_img = gr.Image(label="피아노롤", type="filepath", buttons=["download", "fullscreen"])
                notes_files = gr.File(label="MIDI · 음표 목록(CSV)", file_count="multiple")

            with gr.Tab("4. 샘플", id=3):
                gr.Markdown("내 샘플 폴더를 한 번 색인하면, 트랙과 비슷한 소리를 찾거나 곡에 어울리는 소스를 추천받을 수 있어요. "
                            "(처음 한 번 CLAP 음악 모델 약 800MB 다운로드, 색인은 output 폴더에만 저장)")
                with gr.Row():
                    folder = gr.Textbox(label="샘플 폴더 경로", placeholder=r"D:\Samples", scale=4)
                    idx_btn = gr.Button("색인 만들기·갱신", scale=1)
                idx_msg = gr.Markdown()
                with gr.Row():
                    which2 = gr.Dropdown([], label="기준 트랙")
                    s_start = gr.Number(0, label="구간 시작(초)")
                    s_end = gr.Number(0, label="구간 끝(초, 0=끝까지)")
                    top_n = gr.Slider(3, 30, value=10, step=1, label="개수")
                with gr.Row():
                    srch_btn = gr.Button("비슷한 샘플 찾기", variant="primary")
                    rec_btn = gr.Button("어울리는 소스 추천", variant="primary")
                rec_head = gr.Markdown()
                s_table = gr.Dataframe(headers=["#", "파일", "역할", "종류", "BPM", "키", "길이", "점수", "이유"],
                                       interactive=False, wrap=True)
                with gr.Row():
                    s_pick = gr.Dropdown([], label="미리듣기할 샘플")
                    s_audio = gr.Audio(type="filepath", interactive=False, buttons=["download"], label="미리듣기")


            with gr.Tab("5. 생성", id=4):
                gr.Markdown("가사와 스타일 설명으로 보컬이 들어간 곡을 만들어요. **ACE-Step 1.5**(오픈소스)를 내 PC에서 돌립니다. "
                            "먼저 install_gen.bat으로 설치하고 start_gen.bat을 켜 두세요. NVIDIA 그래픽카드(VRAM 6GB 이상)를 권장합니다.")
                gen_status = gr.Markdown()
                gr.Markdown(GEN_NOTICE)
                with gr.Row():
                    with gr.Column(scale=3):
                        g_caption = gr.Textbox(label="스타일 설명", lines=2,
                                               placeholder="예: 잔잔한 시티팝, 여성 보컬, 신스 베이스, 따뜻한 일렉 피아노")
                        g_lyrics = gr.Textbox(label="가사 ([verse] [chorus] 같은 구간 표시 가능, 비우면 연주곡)", lines=10,
                                              placeholder="[verse]\n노을 진 강변을 걸어\n...\n[chorus]\n...")
                    with gr.Column(scale=2):
                        g_dur = gr.Slider(10, 600, value=120, step=5, label="길이 (초)")
                        g_bpm = gr.Number(0, label="BPM (0이면 자동)")
                        g_key = gr.Dropdown(GEN_KEYS, value="자동", label="키")
                        g_lang = gr.Dropdown(list(GEN_LANGS), value="한국어", label="가사 언어")
                        g_steps = gr.Slider(4, 64, value=8, step=1, label="생성 단계 (높을수록 느리고 정교함)")
                        g_think = gr.Checkbox(False, label="AI가 곡 구성을 먼저 생각하게 하기 (느려짐)")
                gen_btn = gr.Button("곡 만들기", variant="primary")
                gen_audio = gr.Audio(label="만든 곡", type="filepath", interactive=False, buttons=["download"])
                gen_info = gr.Markdown()
                with gr.Row():
                    gen_to_sep = gr.Button("분리 탭으로 보내기")
                    gen_auto = gr.Button("바로 자동 분리하기", variant="primary")
        track_outputs = []
        for g, pl, i in zip(rows, players, range(MAX_TRACKS)):
            track_outputs += [g, pl] + controls[i * 4: i * 4 + 4]
        load_outputs = [state, status, which, which2] + track_outputs

        plan_outputs = load_outputs + [plan_md, keep_box, replan_btn, layer_pick, preset, ex_track]
        preset.input(do_preset, [state, preset], keep_box)
        score_out = [score_box, note_sel, note_to]
        layer_btn.click(do_layers, [state, layer_pick, layer_n, layer_way], plan_outputs).success(do_show_score, state, score_out)
        ex_btn.click(do_pick, [state, ex_track, ex_want, ex_other], plan_outputs).success(do_auto_score, state, score_out)
        ex_back.click(do_unpick, state, plan_outputs).success(do_auto_score, state, score_out)
        score_btn.click(do_score, state, score_out)
        mix_ask.change(do_mix_tracks, [state, mix_ask], mix_out, show_progress="hidden")
        note_btn.click(do_move_notes, [state, note_sel, note_to], score_out + players)
        back_btn.click(do_put_back, [state, note_sel], score_out)
        erase_btn.click(do_erase_notes, [state, note_sel], score_out + players)
        url_btn.click(do_fetch, [url], [src, src_info])
        sep_btn.click(do_separate, [src, device], plan_outputs).success(do_auto_score, state, score_out)
        to_edit = lambda: gr.Tabs(selected=1)  # noqa: E731  불러온 트랙이 바로 보이게
        reopen_btn.click(do_reopen, [recent, src], plan_outputs).success(to_edit, None, tabs).then(do_show_score, state, score_out)
        gr.Timer(1).tick(do_tick, [job_seen], [job_bar, job_seen, recent], queue=False, show_progress="hidden",
                         api_visibility="private")
        replan_btn.click(do_replan, [state, keep_box], plan_outputs).success(do_show_score, state, score_out)
        load_btn.click(do_load, [stem_files, src], plan_outputs).success(to_edit, None, tabs).then(do_show_score, state, score_out)
        an_btn.click(do_analyze, [state, which, with_cls], [an_md, in_md, wave_img, spec_img])
        edit_fields = [start, end, fade_in, fade_out, semitones, tempo, normalize, fmt]
        gen_fields = [g_caption, g_lyrics, g_dur, g_bpm, g_key, g_lang, g_steps, g_think]
        chat_in = [chat_box, chat, state, src, gen_audio] + edit_fields + controls
        for ev in (chat_send.click, chat_box.submit):
            ev(do_chat_send, chat_in, [chat, chat_pending, chat_box, chat_apply, chat_cancel])
        chat_apply.click(do_chat_apply, [chat_pending, chat, state, src],
                         [chat, chat_pending, chat_apply, chat_cancel] + controls + edit_fields + plan_outputs
                         + [gen_audio, gen_info] + gen_fields + [tabs]).then(do_show_score, state, score_out)
        chat_cancel.click(do_chat_cancel, [chat], [chat, chat_pending, chat_apply, chat_cancel])
        demo.load(do_ai_status, None, chat_status)
        demo.load(do_gen_status, None, gen_status)
        gen_btn.click(do_generate, [g_caption, g_lyrics, g_dur, g_bpm, g_key, g_lang, g_steps, g_think],
                      [gen_audio, gen_info])
        gen_to_sep.click(do_gen_to_sep, [gen_audio], [src, tabs])
        gen_auto.click(do_gen_auto, [gen_audio], [src] + plan_outputs + [tabs]).success(do_show_score, state, score_out)
        rm_btn.click(do_remaster, [state, rm_ref, rm_loud, rm_clear] + controls, [rm_out, rm_info, rm_files])
        prev_btn.click(do_preview, edit_inputs + controls, prev_out)
        exp_btn.click(do_export, edit_inputs + [fmt, stems_too, daw] + controls, [exp_files, status, state])
        notes_btn.click(do_notes, [state, which], [notes_md, roll_img, notes_files, state])
        idx_btn.click(do_index, [folder], idx_msg)
        srch_btn.click(do_search, [state, folder, which2, s_start, s_end, top_n], [s_table, s_pick, s_audio])
        rec_btn.click(do_recommend, [state, folder], [s_table, s_pick, s_audio, rec_head, state])
        s_pick.change(_preview, s_pick, s_audio)
    return demo


def launch(port: int = 7860, inbrowser: bool = True):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    build().queue().launch(server_name="127.0.0.1", server_port=port, inbrowser=inbrowser,
                           allowed_paths=[str(OUTPUT_ROOT)], css=CSS, head=HEAD, favicon_path=str(ICON), pwa=True)
