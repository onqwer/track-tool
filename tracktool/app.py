"""웹 화면(Gradio). 실행하면 브라우저에 http://127.0.0.1:7860 이 열린다. 인터넷 공개는 하지 않는다."""
from __future__ import annotations

import contextlib
import errno
import filecmp
import functools
import hashlib
import json
import math
import os
import re
import shutil
import threading
import tempfile
import time
import traceback
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # 외부로 사용 통계 보내지 않음

import numpy as np
import gradio as gr  # noqa: E402
import soundfile as sf  # noqa: E402

from . import __version__, effects, loops, pack, sections, session, sounds
from .analyze import NOTES, analyze, plot_spectrogram
from .edit import EditOptions, Session, TrackSettings, active_tracks, apply_edit, apply_track, export_all, mixdown
from .audio_io import discard, load_audio, save_audio, tidy, to_stereo
from .ai_chat import changes as chat_changes, describe as chat_describe, TASKS, do_lines, format_analysis as chat_format, interpret as chat_interpret, plain as _plain
from .ai_edit import AIUnavailable, _match_track, ollama_status, pick_model, unload_model
from .dawproject import export_dawproject, fit_notes
from .fission import has_weights
from .fetch import NOTICE, FetchError, fetch
from .generate import KEYS as GEN_KEYS, LANGS as GEN_LANGS, NOTICE as GEN_NOTICE, GenUnavailable, generate as gen_song
from .generate import health as gen_health
from .notes import NotesUnavailable, read_midi, summarize, transcribe, write_notes
from .samples import ROLES, STEM_ROLE, SamplesUnavailable, build_index, last_folder, load_index, recommend, search
from .jobs import Step, finished, job as _job, status_html
from .mobile import BELL, CSS, HEAD, ICON
from .insight import classify, estimate_effects, insight_markdown, metadata
from .mega import ModelError, free_gpu, has_model
from .play import PLAY_VERSION, new_voice, play_new, remake, shown
from .layers import MAX_LAYERS, split_layers
from .lines import split_lines
from .pick import PART_KO, pick_sound
from .arrange import again, edit_part, set_marks, stretch_part
from .beats import tempo
from .plan import CHILDREN, MAX_AUTO, MIX_FILE, SPLIT_NAME, apply_plan, load_stats, mark_kept, plan_markdown
from .player import file_url, player_html, score_html, score_rev, write_mp3
from .remaster import LOUDNESS, limit, lufs, remaster
from .score import (LOOP, join_track, owners, add_audio, COPY, add_hits, add_note, build_score, change_notes, clean_stems, copy_tracks, drop_tracks, edit_beats, renew_beats, fit_chords, flex_notes, forget, is_drum, keep_made, load_score,
                    load_view, make_tracks, merge_tracks, move_notes, neat, notes_by_track, old_ear, put_back, redo, set_auto, set_chord, split_track, tops, tune_notes, undo)
from .separate import INSIDE, STEM_KO, kind, pick_device, reseparate, separate
from .voices import ROLE_KO, split_voices

MAX_TRACKS = MAX_AUTO + 1  # '나머지' 트랙까지
OUTPUT_ROOT = Path(os.environ.get("TRACKTOOL_OUTPUT", Path.cwd() / "output"))


def _wake(args) -> None:
    """줄여 둔 작업(pack.py)이면 쓰기 전에 푼다."""
    for a in args:
        if isinstance(a, dict) and a.get("dir") and a.get("stems"):
            pack.wake(a["dir"])


def awake(fn):
    @functools.wraps(fn)
    def run(*args, **kw):
        _wake([*args, *kw.values()])
        return fn(*args, **kw)
    return run


class _NoteLock:
    """두 기기가 한 작업의 파일을 한꺼번에 고치지 않게, 작업 폴더마다 한 번에 하나씩만 들어간다."""

    def __init__(self):
        self._all: dict[str, list] = {}  # 폴더: [잠금, 오래 걸리는 일을 하는 중인가]
        self._guard = threading.Lock()

    def _of(self, state) -> list:
        with self._guard:
            return self._all.setdefault(str(Path((state or {}).get("dir") or "")), [threading.Lock(), False])

    def locked(self) -> bool:
        return any(one[0].locked() for one in list(self._all.values()))

    @contextlib.contextmanager
    def __call__(self, state):
        with self._of(state)[0]:
            yield

    @contextlib.contextmanager
    def long(self, state):
        """이미 들어온 채로 몇 분 걸리는 일을 한다. 그동안에도 듣고 볼륨을 바꿀 수 있다(quick)."""
        one = self._of(state)
        one[1] = True
        try:
            yield
        finally:
            one[1] = False

    @contextlib.contextmanager
    def quick(self, state):
        """볼륨 저장처럼 session.json만 건드리는 일. 음표 편집은 기다리지만, 오래 걸리는 일은 기다리지 않는다."""
        one = self._of(state)
        while not (got := one[0].acquire(timeout=0.1)) and not one[1]:
            pass
        try:
            yield
        finally:
            if got:
                one[0].release()


_note_lock = _NoteLock()


def alone(fn):
    """트랙이나 노트 파일을 통째로 바꾸는 오래 걸리는 일. 끝날 때까지 다른 화면의 편집을 기다리게 한다."""
    @functools.wraps(fn)
    def run(state, *args, **kw):
        with _note_lock(state), _note_lock.long(state):
            if not all(Path(p).is_file() for p in ((state or {}).get("stems") or {}).values()):
                raise gr.Error("다른 화면에서 트랙이 바뀌었어요. 작업을 다시 열어 주세요.")
            return fn(state, *args, **kw)
    return run


def job(title: str):
    """작업 기록(jobs.job)에 더해, 어떤 실패든 이유를 화면에 보여 준다. 그냥 두면 Gradio는 '오류'라고만 띄운다."""
    def deco(fn):
        @functools.wraps(fn)
        def run(*args, **kw):
            try:
                _wake([*args, *kw.values()])
                return fn(*args, **kw)
            except gr.Error:
                raise
            except MemoryError:
                raise gr.Error("메모리가 모자라요. 다른 프로그램을 닫고 다시 해 주세요.")
            except OSError as e:
                traceback.print_exc()
                if e.errno == errno.ENOSPC:
                    raise gr.Error("디스크가 가득 찼어요. output 폴더의 오래된 작업을 지우고 다시 해 주세요.")
                if isinstance(e, PermissionError):
                    raise gr.Error("다른 화면이나 프로그램이 이 트랙 파일을 쓰고 있어요. 받기나 재생이 끝난 뒤 다시 해 주세요. 바뀐 것은 없어요.")
                raise gr.Error(f"파일을 읽거나 쓰지 못했어요: {e}")
            except Exception as e:
                if re.search("[가-힣]", str(e)):  # 우리가 쓴 안내문
                    raise gr.Error(str(e))
                traceback.print_exc()
                raise gr.Error(f"예상하지 못한 문제로 멈췄어요: {type(e).__name__}: {str(e)[:200]}")
        return _job(title)(run)
    return deco


MADE = re.compile(r"part(\d+)")  # 새 악기 트랙
LOOP_MOST = 60  # 넣을 수 있는 루프의 최대 길이(초)


def _short(name: str, names=None) -> str:
    """화면에 보일 트랙 이름. names는 사용자가 붙인 이름 {트랙: 이름}."""
    if name in (names or {}):
        return names[name]
    m = COPY.search(name)
    if m:
        return f"{_short(name[:m.start()], names)} 복사본{'' if m[0] == '-copy1' else ' ' + m[0][5:]}"
    m = MADE.fullmatch(name)
    if m:
        return f"새 악기 {m[1]}"
    if LOOP.fullmatch(name):
        return f"루프 {name[4:]}"
    m = CUT_TAIL.search(name)
    if m and re.search(INSIDE, name):  # other-ai-piano → 나머지 속 피아노
        head, t = _short(name[:m.start()], names), m[1]
        return f"{head} 속 {STEM_KO[t[3:]]}" if t[3:] in STEM_KO else f"{head} {PART_KO.get(t.removeprefix('ai-')) or ROLE_KO.get(t) or t + '겹'}"
    m = re.fullmatch(r"(.+)-(\d+)", name)
    if m and m[1] in STEM_KO:
        return f"{STEM_KO[m[1]]} {m[2]}겹"
    head, _, tail = name.rpartition("-")
    if tail in ROLE_KO and head in STEM_KO:
        return f"{STEM_KO[head]} {ROLE_KO[tail]}"
    base = SPLIT_NAME.sub("", name)
    if base != name and base in STEM_KO:  # synth-rest-pick → 신스 남은 소리 뽑은 소리
        parts = name[len(base) + 1:].split("-")
        return " ".join([STEM_KO[base]] + [PART_KO.get(p) or ROLE_KO.get(p) or f"{p}겹" for p in parts])
    return STEM_KO.get(name, name)


def _label(name: str, names=None) -> str:
    return f"{_short(name, names)} ({name})"


def _names(state) -> dict[str, str]:
    """사용자가 붙인 트랙 이름."""
    return session.load(state["dir"])["names"] if (state or {}).get("dir") else {}


def _find(state, which) -> str | None:
    """목록에서 고른 글자(_label)가 가리키는 트랙."""
    names = _names(state)
    return next((n for n in (state or {}).get("stems") or {} if _label(n, names) == which), None)


EMPTY = '<p class="tt-empty">아직 열린 곡이 없어요. <b>1. 곡 열기</b>에서 새 곡을 나누거나 최근 작업을 여세요.</p>'


def _new_dir(stem: str) -> Path:
    while True:
        d = OUTPUT_ROOT / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
        try:
            d.mkdir(parents=True)
            return d
        except FileExistsError:  # 같은 초에 같은 이름의 작업이 또 시작됐다. 섞이지 않게 다음 초를 쓴다
            time.sleep(0.3)


_making: set[str] = set()  # 지금 트랙을 만들고 있는 작업 폴더의 이름. 지우지 못하게 한다


@contextlib.contextmanager
def _busy(folder):
    _making.add(Path(folder).name)
    try:
        yield
    finally:
        _making.discard(Path(folder).name)


def _player_label(name: str, stems, names=None) -> str:
    """세부 트랙을 따로 둔 묶음에는 그 나머지만 들어 있다는 것을 제목에 적는다."""
    inside = [STEM_KO.get(c, c) for c in CHILDREN.get(name, []) if c in stems]
    return _label(name, names) + (f" — {'·'.join(inside)} 뺀 나머지" if inside else "")


def _track_updates(state):
    """트랙(최대 MAX_TRACKS개)의 조절값: 트랙마다 [있음, 볼륨, 팬, 뮤트, 솔로]. 저장해 둔 값으로 채운다."""
    ups, kept = [], list(session.values(state["dir"], state["stems"]).values())
    for i in range(MAX_TRACKS):
        if i < len(kept):
            ups += [gr.update(visible=True)] + [gr.update(value=kept[i][k]) for k in ("gain", "pan", "mute", "solo")]
        else:
            ups += [gr.update(visible=False)] + [gr.update()] * 4
    return ups


def _after_load(state: dict):
    msg = f"**{_job_label(Path(state['dir']).name)}** · 트랙 {len(state['stems'])}개 준비됨"
    return [state, msg] + _track_updates(state)


def _keep_label(s) -> str:
    """따로 둘 트랙의 줄: 이름, 크기 막대(한 칸이 원곡의 10%까지), 크기, 들리는 시간. 분리할 때 잰 값이다."""
    n = min(max(-int(-s.share * 1000 // 100), 0), 10)  # 올림: 작은 소리도 한 칸은 보인다
    return f"{STEM_KO.get(s.name, s.name)} ({s.name}) {'▰' * n}{'▱' * (10 - n)} 크기\u00a0{s.share * 100:.1f}% · 들림\u00a0{s.active * 100:.0f}%"


def do_keep_note(state, keep) -> tuple:
    """체크를 바꿨을 때 무엇이 달라지는지와, 달라질 때만 눌리는 단추."""
    stats = (state or {}).get("stats")
    if not stats or not state.get("raw"):
        return "", gr.skip()
    ko = lambda names: ", ".join(STEM_KO.get(n, n) for n in names)  # noqa: E731
    keep, now = set(keep or []), {s.name for s in stats if s.keep}
    more, less = [s.name for s in stats if s.name in keep - now], [s.name for s in stats if s.name in now - keep]
    if len(keep) > MAX_AUTO:
        return f"⚠️ 따로 둘 트랙은 {MAX_AUTO}개까지예요. 지금 {len(keep)}개를 골랐어요.", gr.update(interactive=False)
    if not more and not less:
        return f"지금 구성과 같아요 (따로 {len(now)}개와 나머지).", gr.update(interactive=False)
    what = [f"새로 따로 두기: **{ko(more)}**"] * bool(more) + [f"'나머지'로 넣기: **{ko(less)}**"] * bool(less)
    return " · ".join(what) + f" → 따로 {len(keep)}개와 나머지", gr.update(interactive=True)


def do_ask_replan(state) -> tuple:
    """다시 만들면 사라질 것을 지금 상태에서 세어 묻는다. 세는 것은 do_replan이 버리는 것과 같다."""
    if not state or not state.get("raw"):
        raise gr.Error("트랙 분리를 먼저 해 주세요.")
    from .score import can_undo
    saved, stays = session.load(state["dir"]), {k for k in state["stems"] if LOOP.fullmatch(k)} | set(_made(state))
    mine = [k for k in state["stems"] if k not in stays]
    knobs = [k for k, v in session.values(state["dir"], mine).items() if v != session.PLAIN]
    named = [k for k in mine if k in saved["names"] or k in saved["colors"]]
    lost = [f"볼륨·효과 등을 바꾼 트랙 {len(knobs)}개의 설정"] * bool(knobs) + [f"바꾼 이름·색 {len(named)}개"] * bool(named)
    copies = [k for k in mine if COPY.search(k)]
    lost += [f"복제한 트랙 {len(copies)}개"] * bool(copies)
    lost += ["더 나눈 조각"] * any(SPLIT_NAME.sub("", k) != k for k in mine) + ["고친 음표·박자·화음, 고른 트랙만 편집한 구간, 합치거나 지운 트랙"] * bool(can_undo(state["stems"], state["dir"]))  # 가장 새 되돌리기 기록은 늘 남는다(score._swap)
    return gr.update(visible=True), ("⚠️ 다시 만들면 사라져요: **" + "**, **".join(lost) + "**. 되돌릴 수 없어요. 표시와 곡 전체에 한 구간 편집, 남는 트랙의 자동화 선은 그대로예요." if lost else "사라질 편집은 없어요.") + " 트랙과 음표를 새로 만들까요?", state["dir"]


def do_replan_sure(state, keep, asked):
    """물어본 곡과 지금 곡이 같을 때만 다시 만든다(다른 곡을 여는 중에 누른 대답을 새 곡에 쓰지 않게)."""
    if not state or state.get("dir") != asked:
        raise gr.Error("그사이 다른 곡이 열렸어요. 구성을 다시 확인해 주세요.")
    return do_replan(state, keep)


def _plan_updates(state, pick=None):
    """[구성 표, 따로 둘 트랙, 다시 만들기, 프리셋, 더 나눌 트랙, 다시 나눌 수 없다는 안내, 편집 칸 전체]"""
    names, own = list(state["stems"]), _names(state)
    pick = pick or next((n for n in names if n.startswith("synth")), None) or next((n for n in names if n in ("keys", "other")), names[0])
    cut_from = gr.update(choices=[_label(n, own) for n in names], value=_label(pick, own))
    on, off = gr.update(visible=True), gr.update(visible=False)
    if state.get("stats"):
        return [gr.update(value=plan_markdown(state["stats"])),
                gr.update(choices=[(_keep_label(s), s.name) for s in state["stats"]],
                          value=[s.name for s in state["stats"] if s.keep], visible=True), on, on, cut_from, off, on]
    return [gr.update(value=""), off, off, off, cut_from, on, on]


@job("링크 불러오기")
def do_fetch(url, progress=gr.Progress()):
    try:
        wav, title = fetch(url, OUTPUT_ROOT / "downloads", progress=lambda f, m: progress(f, desc=m))
    except FetchError as e:
        raise gr.Error(str(e))
    r = analyze(wav, name=title)
    return str(wav), r.to_markdown()


WAYS = ["꼼꼼히 (추천)", "빠르게", "최고 품질 (아주 오래 걸림)"]   # 꼼꼼히: 보컬·악기·드럼을 차례로 네 번씩 듣는다. 최고 품질: fission.py
WAY_CARDS = {  # 나누는 방법 카드의 글. 시간은 잰 값만(docs/HANDOFF.md, RTX 2070 SUPER)
    WAYS[1]: "빠르게\n한 번 듣고 나눠요\n⏱ 3분 41초 곡에 2분 27초",
    WAYS[0]: "꼼꼼히 (추천)\n보컬·악기·드럼을 차례로 줄여 가며 다시 들어요\n⏱ 3분 41초 곡에 9분 22초",
    WAYS[2]: "최고 품질\n보컬·드럼·베이스가 더 깨끗해요. 곡에 따라 다른 트랙이 나빠지기도 해요\n⏱ 곡 길이의 약 9배 · 그래픽카드 필요",
}


def _notes_first(state, progress) -> None:
    """편집 화면을 열기 전에 노트까지 만든다. 저장된 노트가 있으면 바로 끝난다. 음표 기능이 없거나 실패해도 곡은 파형만으로 열린다."""
    try:
        with _busy(state["dir"]):
            do_score(state, progress)
    except gr.Error as e:
        gr.Warning(f"음표 없이 파형만 보여 드려요. {getattr(e, 'message', e)}")


@job("트랙 분리")
def do_separate(file, device="auto", way=WAYS[0], progress=gr.Progress(), notes=True):
    if not file:
        raise gr.Error("먼저 음원 파일을 올리거나 링크를 불러와 주세요.")
    if pick_device(device) == "cuda":
        unload_model()  # AI 대화 모델이 그래픽카드 메모리를 차지하고 있으면 비운다
    elif device == "auto" and shutil.which("nvidia-smi"):
        gr.Warning("NVIDIA 그래픽카드를 못 쓰고 있어 오래 걸려요. install_gpu.bat을 한 번 실행하면 훨씬 빨라집니다.")
    if shutil.disk_usage(OUTPUT_ROOT if OUTPUT_ROOT.is_dir() else Path.cwd()).free < 3 * 2 ** 30:
        gr.Warning("디스크에 3GB도 남지 않았어요. 곡 하나에 1GB쯤 쓰니 '저장된 작업 지우기'에서 오래된 작업을 지워 주세요.")
    out = _new_dir(Path(file).stem)
    first = Step(progress, "1/2 트랙 나누기") if notes else progress
    try:
        with _busy(out):
            stems, raw, stats = separate(file, out / "stems", device=device, careful=False if way == WAYS[1] else None, best=way == WAYS[2],
                                         progress=lambda f, m: first(f, desc=m))
    except ModelError as e:
        raise gr.Error(str(e))
    finally:
        free_gpu()
    state = {"dir": str(out), "source": str(file), "stems": {k: str(v) for k, v in stems.items()},
             "raw": {k: str(v) for k, v in raw.items()}, "stats": stats}
    None if not notes else _notes_first(state, Step(progress, "2/2 노트 만들기"))
    return _after_load(state) + _plan_updates(state)


@job("트랙 다시 만들기")
@alone
def do_replan(state, keep):
    if not state or not state.get("raw"):
        raise gr.Error("트랙 분리를 먼저 해 주세요.")
    if len(keep or []) > MAX_AUTO:
        raise gr.Error(f"따로 둘 트랙은 {MAX_AUTO}개까지 고를 수 있어요. 지금 {len(keep)}개예요.")
    aside = {k: Path(p).with_suffix(".keep") for k, p in state["stems"].items() if LOOP.fullmatch(k)}  # 트랙을 새로 만들 때 폴더가 비워진다
    for k, p in aside.items():
        os.replace(state["stems"][k], p)
    try:
        stems = apply_plan(state["raw"], list(keep or []), Path(state["dir"]) / "stems")
    finally:
        for p in aside.values():
            os.replace(p, p.with_suffix(".wav"))
    forget(state["dir"], stems)
    mark_kept(state["stats"], stems)
    state["stems"] = {k: str(v) for k, v in stems.items()}
    again(state["stems"], state["dir"])  # 곡 전체에 한 구간 편집은 새 트랙에도 똑같이
    state["stems"].update({k: str(p.with_suffix(".wav")) for k, p in list(aside.items())[:max(MAX_TRACKS - len(stems), 0)]})
    session.reset(state["dir"], [*aside, *keep_made(state["stems"], state["dir"], MAX_TRACKS - len(state["stems"]))])
    return _after_load(state) + _plan_updates(state)


def _score_view(state):
    """악보·파형 자리의 새 내용. 노트가 아직 없으면 파형만."""
    stems = (state or {}).get("stems") or {}
    if not stems:
        return gr.update(value=EMPTY)
    if not all(Path(p).is_file() for p in stems.values()):  # 그사이 트랙을 다시 나눴다. 그쪽에서 새 화면을 그린다
        return gr.skip()
    undo_kind, redo_kind = session.next_steps(stems, state["dir"])
    view, names, voices = load_view(stems, state["dir"]), _names(state), _voices(state)
    more = {"made": [k for k in view.get("made", []) if k in stems], "colors": session.load(state["dir"])["colors"], "names": names, "most": MAX_TRACKS, "grid": session.load(state["dir"])["grid"], "tops": tops(stems, state["dir"]),
            "ear": old_ear(stems, state["dir"])}
    return gr.update(value=score_html(view, {n: _short(n, names) for n in stems}, stems, state["dir"],
                                      [n for n in stems if not is_drum(n)], undo_kind,
                                      {n: _player_label(n, stems, names) for n in stems}, voices, shown(voices.values(), sounds.names(state["dir"])),
                                      redo_kind, [n for n in stems if is_drum(n)],
                                      {k: [v["gain"], v["pan"], v["mute"], v["solo"], sounds.usable(v["voice"], state["dir"]), v["fx"]] for k, v in session.values(state["dir"], stems).items()}, more))


@awake
def do_pick_track(state, name):
    """노트 왼쪽에서 고른 트랙을 '나누기'의 대상으로도 쓴다."""
    if name not in ((state or {}).get("stems") or {}):
        return gr.skip()
    return gr.update(value=_label(name, _names(state)))


@awake
def do_show_score(state):
    return _score_view(state)


@job("노트 만들기")
@alone
def do_score(state, progress=gr.Progress(), again=False):
    return _make_notes(state, progress, again)


@job("노트 만들기")
def _make_notes(state, progress, again):
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    try:
        again = again or old_ear(state["stems"], state["dir"]) == "fresh"
        None if again else add_hits(state["stems"], state["dir"])
        if again or not load_score(state["stems"], state["dir"]):
            made = build_score(state["stems"], state["dir"], lambda f, m: progress(f, desc=m))
            by = made.get("chords_by", "")
            if made.get("notes_by", "").startswith("기본: "):
                gr.Warning(f"음표를 두 번째 귀(MuScriptor) 없이 찾았어요. {made['notes_by'][4:]}")
            if made.get("hits_by"):
                gr.Warning(f"드럼 타점 모델을 쓰지 못해 타점이 덜 정확하거나 비어 있을 수 있어요. {made['hits_by'][4:]}")
            if made.get("sung_by"):
                gr.Warning(f"노래의 음표를 기본 방법으로 찾았어요. {made['sung_by'][4:]}")
            if by.startswith("기본") and not os.environ.get("TRACKTOOL_BASIC_CHORDS"):
                gr.Warning(f"화음을 덜 정확한 기본 방법으로 찾았어요. {by[4:]}")
        else:
            progress(0.1, desc="박자를 다시 살펴보는 중")
            renew_beats(state["stems"], state["dir"])
    except NotesUnavailable as e:
        if not add_hits(state["stems"], state["dir"]):  # 음표 찾기를 설치하지 않은 PC에서는 예전 노트를 그대로 쓴다
            raise gr.Error(str(e))
    return _score_view(state)


def _settings(names, value) -> dict[str, TrackSettings]:
    """화면이 보낸 {트랙: [볼륨, 팬, 끄기, 이것만]}"""
    return {k: TrackSettings(gain_db=min(max(float(value[k][0]), -60), 24), pan=min(max(float(value[k][1]), -1), 1),
                             mute=bool(value[k][2]), solo=bool(value[k][3])) for k in names}


_play_lock = threading.Lock()


def _voices(state) -> dict[str, str]:
    """다시 연주할 트랙과 악기 {트랙: 악기}. 작업 폴더에 남아 다시 열어도 그대로다."""
    return {k: u for k, v in session.values(state["dir"], state["stems"]).items() if (u := sounds.usable(v["voice"], state["dir"]))}


def _remember(state, value) -> None:
    """화면이 보낸 {트랙: [볼륨, 좌우, 끄기, 이것만, 악기, 효과]}를 저장한다. 뒤의 둘이 없으면 저장된 것을 둔다. 다른 곡이나 예전 트랙 구성에서 온 값은 버린다."""
    if set(value) == set(state["stems"]):
        kept = session.values(state["dir"], value)
        session.put(state["dir"], {k: {"gain": v[0], "pan": v[1], "mute": v[2], "solo": v[3], "voice": sounds.usable(str(v[4] or ""), state["dir"]) if len(v) > 4 else kept[k]["voice"],
                                       "fx": v[5] if len(v) > 5 else kept[k]["fx"]} for k, v in value.items()})


@awake
def do_save(state, ask):
    """조절값이 바뀔 때마다 저장한다. op가 undo·redo면 마지막 설정 변경을 되돌린 값을 돌려준다."""
    try:
        want = json.loads(ask)
        folder, value, op = str(want["dir"]), dict(want["set"]), want.get("op")
        stems = (state or {}).get("stems") or {}
        if Path((state or {}).get("dir", "")).name != folder or set(value) != set(stems):
            return ""
        with _note_lock.quick(state):
            _remember(state, value)
            back, again = session.next_steps(stems, state["dir"])
            now = None
            if op and (back if op == "undo" else again) == "set":
                now = {k: [v["gain"], v["pan"], v["mute"], v["solo"], v["voice"], v["fx"]] for k, v in session.step(stems, state["dir"], op == "undo").items()}
                back, again = session.next_steps(stems, state["dir"])
        return json.dumps({"dir": folder, "n": want.get("n"), "undo": back, "redo": again, "set": now}, ensure_ascii=False)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        traceback.print_exc()
        return ""


EXPORT_KEYS = ("start", "end", "fade_in", "fade_out", "semitones", "tempo", "loud", "fmt", "clear", "stems_too", "midi", "daw")


def do_save_export(state, *fields):
    """내보내기 설정을 저장한다. 다른 곡을 여는 중에 온 값은 버린다."""
    if (state or {}).get("stems") and state.get("fields_of") == state["dir"]:
        session.put_export(state["dir"], dict(zip(EXPORT_KEYS, fields)))


def do_span_hint(on: str) -> None:
    if not on:
        gr.Info("먼저 재생 단추 옆의 ⟲ 반복을 켜고 마디 줄을 끌어 구간을 고르세요.")


def do_restore_export(state):
    """곡을 열면 그 곡의 내보내기 설정을 되살린다. 저장한 것이 없으면 처음 값."""
    if not (state or {}).get("stems") or state.get("fields_of") == state["dir"]:
        return [gr.skip()] * (len(EXPORT_KEYS) + 1)
    plain = dict(zip(EXPORT_KEYS, (0, 0, 0, 0, 0, 1.0, LEVELS[0], "wav", 0, True, True, True)))
    kept = session.load(state["dir"])["export"]
    state["fields_of"] = state["dir"]
    return [gr.update(value=kept[k] if type(kept.get(k)) in ((int, float) if type(v) in (int, float) else (type(v),)) else v) for k, v in plain.items()] + [state]


def _sources(state, names=None, raw=False) -> dict[str, str]:
    """실제로 들리는 소리 파일 {트랙: 경로}. 악기로 바꾼 트랙은 연주한 파일, 나머지는 원래 트랙. 원래 트랙 파일은 건드리지 않는다.
    raw면 새 악기 트랙만 연주하고 나머지는 원래 소리로 둔다(원본 재생)."""
    stems, voices = state["stems"], _voices(state)
    out = {k: stems[k] for k in names or stems}
    score = load_score(stems, state["dir"])
    made = set(score.get("made", [])) if score else set()
    if raw:
        voices = {k: v for k, v in _voices(state).items() if k in made}
    voices = {k: voices.get(k) or new_voice() for k in out if k in made or k in voices}  # 새 악기 트랙은 늘 악기가 연주한다
    if not voices:
        return out
    notes = notes_by_track(neat(score, session.load(state["dir"])["grid"])) if score else {}
    folder = Path(state["dir"]) / "play"
    with _play_lock:
        for k, kind in voices.items():
            if not notes.get(k) or is_drum(k) != kind.startswith("hits:"):
                continue
            sign = f"{PLAY_VERSION}|{os.stat(stems[k]).st_mtime_ns}|{kind}|{notes[k]}"
            f = folder / f"{k}.{hashlib.sha1(sign.encode()).hexdigest()[:12]}.wav"
            if not f.is_file():
                audio, sr = load_audio(stems[k])
                tmp = f.with_suffix(".part.wav")
                mine = sounds.instrument(state["dir"], kind, sr) if kind.startswith("own_") else None
                if kind.startswith("hits:"):
                    y = sounds.dress(stems, state["dir"], k, to_stereo(audio), sr, score["notes"], sounds.hits_of(kind))
                else:
                    y = play_new(notes[k], audio.shape[1] / sr, sr, kind, mine)[:, :audio.shape[1]] if k in made else remake(to_stereo(audio), notes[k], sr, kind, mine)
                save_audio(y, sr, tmp, "float")
                os.replace(tmp, f)
                tidy(folder, re.escape(k) + r"\.[0-9a-f]{12}\.wav", f, 1)
            out[k] = str(f)
    return out


def _shape(state) -> dict:
    """Session에 넘길 효과와 자동화."""
    return {"fx": {k: v["fx"] for k, v in session.values(state["dir"], state["stems"]).items() if v["fx"]},
            "auto": (load_score(state["stems"], state["dir"]) or {}).get("auto") or {}}


SHEET_VERSION = 3  # 악보 자료의 모양이 바뀌면 올린다
_meters: dict[str, dict] = {}  # 섞은 파일마다 잰 최고점


@awake
def do_mix_tracks(state, ask):
    """지금 볼륨·좌우·끄기·이것만 설정대로 섞은 듣기용 파일을 만들어 준다."""
    try:
        want = json.loads(ask)
        value, folder = dict(want["set"]), str(want["dir"])
    except (ValueError, KeyError, TypeError):
        return ""
    reply = {"dir": folder, "key": want.get("key")}
    fail = lambda m: json.dumps(reply | {"error": m}, ensure_ascii=False)  # noqa: E731
    stems = (state or {}).get("stems") or {}
    if Path((state or {}).get("dir", "")).name != folder or set(value) != set(stems):
        return fail("트랙이 바뀌었어요. 잠시 뒤 다시 눌러 주세요.")
    try:
        sets = _settings(stems, value)
        with _note_lock.quick(state):
            _remember(state, value)
            if want.get("grid") is not None:
                session.put_grid(state["dir"], want["grid"])
        keys = active_tracks(sets)
        if not keys:
            return fail("모든 트랙이 꺼져 있어요.")
        live, shape = _sources(state, keys, bool(want.get("raw"))), _shape(state)
        clip = [round(float(t), 4) for t in want["clip"]] if want.get("clip") else None
        sign = "|".join([f"{live[k]}:{os.stat(live[k]).st_mtime_ns}:{sets[k].gain_db}:{sets[k].pan}:{shape['fx'].get(k)}:{shape['auto'].get(k)}" for k in keys] + ([str(clip)] if clip else []))
        quick = bool(want.get("quick"))  # PC에서 들을 때: MP3보다 4배 빨리 만들어지는 무손실로
        out = Path(state["dir"]) / "stems" / "listen" / "mix" / f"{hashlib.sha1(sign.encode()).hexdigest()[:16]}{'.flac' if clip else 'q.flac' if quick else '.mp3'}"
        if not out.is_file() or out.name not in _meters:
            tracks, sr = Session(live, **shape).load()
            y, top = np.zeros_like(tracks[keys[0]]), {}
            for k in keys:
                a = apply_track(tracks.pop(k), sets[k])
                top[k] = _db(a)
                y += a
            while len(_meters) > 200:
                _meters.pop(next(iter(_meters)))
            _meters[out.name] = {"tracks": top, "mix": _db(y)}
            y = y / max(1.0, float(np.abs(y).max(initial=0)))
            if clip:  # 구간 반복: 그 구간만 무손실로 준다. MP3는 앞뒤에 빈 소리가 붙어 이음매가 벌어진다
                a = min(max(int(round(clip[0] * sr)), 0), max(y.shape[1] - 1, 0))
                y = y[:, a:min(max(int(round(clip[1] * sr)), a + 1), y.shape[1])]
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".part.flac")
                save_audio(y, sr, tmp, "flac")
                os.replace(tmp, out)
            elif quick:
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".part.flac")
                sf.write(str(tmp), y.T, sr, format="FLAC", subtype="PCM_16", compression_level=0)
                os.replace(tmp, out)
            else:
                write_mp3(y, sr, out)
            tidy(out.parent, r"[0-9a-f]+q\.flac", out, 4)  # 3분에 20MB쯤이라 조금만 둔다
            tidy(out.parent, r"[0-9a-f]+\.(mp3|flac)", out, 30)
    except (OSError, ValueError, TypeError, IndexError):
        traceback.print_exc()
        return fail("섞지 못했어요. 트랙이 바뀌었으면 잠시 뒤 다시 눌러 주세요.")
    return json.dumps(reply | {"url": file_url(out), "top": _meters.get(out.name)}, ensure_ascii=False)


def _wav_data(path) -> dict:
    """32비트 float WAV에서 소리가 시작하는 바이트 자리와 모양. 화면이 음표 하나만큼만 골라 받는다."""
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF" or head[8:] != b"WAVE":
            raise ValueError("WAV가 아니에요.")
        kind = None
        while len(head := f.read(8)) == 8:
            size = int.from_bytes(head[4:], "little")
            if head[:4] == b"data":
                if not kind or kind[0] != 3 or kind[3] != 32:
                    raise ValueError("32비트 float WAV가 아니에요.")
                size = min(size, os.stat(path).st_size - f.tell())
                return {"at": f.tell(), "sr": kind[2], "ch": kind[1], "frames": size // (4 * kind[1])}
            if head[:4] == b"fmt ":
                b = f.read(size)
                n = lambda i, k: int.from_bytes(b[i:i + k], "little")  # noqa: E731
                kind = (n(24, 2) if n(0, 2) == 0xFFFE else n(0, 2), n(2, 2), n(4, 4), n(14, 2))
                f.seek(size % 2, 1)
            else:
                f.seek(size + size % 2, 1)
    raise ValueError("소리가 없는 파일이에요.")


@awake
def do_hear(state, ask):
    """음표 하나를 들을 때 쓸 트랙의 소리 파일과, 악기로 연주하는 트랙이면 연주한 음표들의 자리."""
    try:
        want = json.loads(ask)
        folder, t, raw = str(want["dir"]), str(want["t"]), bool(want.get("raw"))
    except (ValueError, KeyError, TypeError):
        return ""
    reply = {"dir": folder, "key": want.get("key"), "n": want.get("n")}
    fail = lambda m: json.dumps(reply | {"error": m}, ensure_ascii=False)  # noqa: E731
    stems = (state or {}).get("stems") or {}
    if Path((state or {}).get("dir", "")).name != folder or t not in stems:
        return fail("트랙이 바뀌었어요. 잠시 뒤 다시 눌러 주세요.")
    try:
        if isinstance(want.get("set"), dict) and set(want["set"]) == set(stems):  # 방금 고른 악기로 들려준다
            with _note_lock.quick(state):
                _remember(state, want["set"])
                if want.get("grid") is not None:
                    session.put_grid(state["dir"], want["grid"])
        path = _sources(state, [t], raw)[t]
        reply |= _wav_data(path) | {"url": file_url(Path(path))}
        if path != stems[t] and not is_drum(t):
            score = load_score(stems, state["dir"])
            reply["notes"] = [[round(float(s), 4), round(float(e), 4), int(p)] for s, e, p, _ in notes_by_track(neat(score, session.load(state["dir"])["grid"])).get(t, [])]
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        traceback.print_exc()
        return fail("이 트랙의 소리를 준비하지 못했어요. 잠시 뒤 다시 눌러 주세요.")
    return json.dumps(reply, ensure_ascii=False)


@awake
def do_sheet(state, ask):
    """오선 악보로 그릴 자료를 파일로 만들어 주소를 준다. 내보내는 악보(MusicXML)와 같은 음표·같은 격자다."""
    try:
        want = json.loads(ask)
        folder, tracks = str(want["dir"]), [str(t) for t in want["tracks"]]
    except (ValueError, KeyError, TypeError):
        return ""
    reply = {"dir": folder, "key": want.get("key"), "n": want.get("n")}
    fail = lambda m: json.dumps(reply | {"error": m}, ensure_ascii=False)  # noqa: E731
    stems = (state or {}).get("stems") or {}
    if Path((state or {}).get("dir", "")).name != folder or not set(tracks) <= set(stems):
        return fail("트랙이 바뀌었어요. 악보를 닫았다가 다시 펼쳐 주세요.")
    try:
        score = load_score(stems, state["dir"])
        if not score or len(score.get("beats") or []) <= 2:
            return fail("이 곡은 박자를 찾지 못해 오선 악보를 만들 수 없어요.")
        tracks = [t for t in score["tracks"] if t in tracks]
        sign = f"{SHEET_VERSION}|{score_rev(state['dir'])}|{tracks}|{_names(state)}"
        out = Path(state["dir"]) / "stems" / "listen" / "sheet" / f"{hashlib.sha1(sign.encode()).hexdigest()[:16]}.json"
        if not out.is_file():
            from .notation import build, on_time
            notes = [n for n in neat(on_time(score))["notes"] if n["t"] in tracks]
            if not notes:
                return fail("고른 트랙에 음표가 없어요.")
            sheet = build(notes, score["beats"], score.get("bar") or 0, score.get("meter") or 4, tracks, score.get("key"), easy=True)
            names = _names(state)
            for p in sheet["parts"]:
                p["name"] = _short(p["track"], names)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(f".{threading.get_ident()}.part")  # 두 화면이 함께 만들어도 섞이지 않게
            tmp.write_text(json.dumps(sheet, ensure_ascii=False, default=lambda x: x.item()), encoding="utf-8")
            os.replace(tmp, out)
            tidy(out.parent, r"[0-9a-f]+\.json", out, 6)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        traceback.print_exc()
        return fail("오선 악보를 만들지 못했어요. 새로고침한 뒤 다시 펼쳐 주세요.")
    return json.dumps(reply | {"url": file_url(out)}, ensure_ascii=False)


def _db(a) -> float:
    return round(float(20 * np.log10(np.abs(a).max(initial=0) + 1e-6)), 1)


@awake
def do_auto_score(state, progress=gr.Progress()):
    """곡을 열면 이어서 노트를 만든다. 음표 기능을 설치하지 않았거나 실패하면 파형만 보여 준다."""
    if not (state or {}).get("stems"):
        return _score_view(state)
    try:
        return do_score(state, progress)
    except gr.Error as e:
        gr.Warning(f"음표 없이 파형만 보여 드려요. {getattr(e, 'message', e)}")
        return _score_view(state)


PRESETS = ["자동 (추천)", "보컬 / 반주", "보컬 · 드럼 · 베이스 / 나머지", "드럼을 낱개로"]


@awake
def do_preset(state, preset):
    """프리셋에 맞게 '따로 둘 트랙' 체크를 바꾼다. 곡에 없는 악기는 빠진다."""
    if not state or not state.get("raw"):
        raise gr.Error("트랙 분리를 먼저 해 주세요.")
    auto = [s.name for s in load_stats(state["raw"]) if s.keep]
    keep = {PRESETS[1]: ["vocals"], PRESETS[2]: ["vocals", "drums", "bass"],
            PRESETS[3]: [k for k in auto if k != "drums"] + CHILDREN["drums"]}.get(preset, auto)
    return gr.update(value=[s.name for s in state["stats"] if s.name in keep][:MAX_AUTO])


@job("음표 옮기기")
def do_move_notes(state, ids, target):
    """고른 음표의 소리를 다른 트랙으로 옮긴다(None이면 지운다). 볼륨 같은 편집 설정은 건드리지 않는다."""
    if target is not None and target not in state["stems"]:
        raise ValueError("옮길 트랙을 골라 주세요.")
    if target is not None and is_drum(target):
        raise ValueError("드럼 같은 타악기 트랙으로는 옮길 수 없어요.")
    move_notes(state["stems"], state["dir"], ids, target)
    return _score_view(state)


@job("음표 원래 자리로")
def do_put_back(state, ids):
    """자동으로 옮긴 음표를 원래 트랙으로 되돌린다. 소리는 그대로다."""
    put_back(state["stems"], state["dir"], ids)
    return _score_view(state)


@job("되돌리기")
def do_undo_notes(state):
    undo(state["stems"], state["dir"])
    return _score_view(state)


@job("다시 하기")
def do_redo_notes(state):
    redo(state["stems"], state["dir"])
    return _score_view(state)


def _pull(how) -> float:
    return min(max(float(how.get("pull", 1)), 0), 1)


@job("음표 고치기")
def do_change_notes(state, ids, how):
    """고른 음의 높이·위치·길이·세기를 바꾼다. 그 음의 소리만 원본에서 떼어 바꾸고 나머지는 그대로 둔다."""
    num = lambda k, top: min(max(float(how.get(k) or 0), -top), top)  # noqa: E731
    change_notes(state["stems"], state["dir"], ids, up=round(num("up", 48)), later=num("later", 3600), longer=num("longer", 60),
                 louder=num("louder", 30), snap=round(num("snap", 8)), legato=bool(how.get("legato")), swing=bool(how.get("swing")), pull=_pull(how))
    return _score_view(state)


@job("구간 고치기")
def do_part(state, how):
    """구간 빼기·되풀이·복사·옮기기·빈 자리. tracks가 있으면 그 트랙만, 없으면 곡 전체."""
    names = how.get("tracks")
    if how["kind"] == "stretch":
        stretch_part(state["stems"], state["dir"], float(how["s"]), float(how["e"]), float(how["size"]), [str(k) for k in names or []])
        return _score_view(state)
    edit_part(state["stems"], state["dir"], str(how["kind"]), float(how["s"]), float(how["e"]), float(how.get("at") or 0), int(how.get("times") or 1),
              None if names is None else [str(k) for k in names])
    return _score_view(state)


@job("박자 고치기")
def do_beats(state, how):
    edit_beats(state["stems"], state["dir"], str(how["how"]), float(how.get("at") or 0), float(how.get("value") or 0))
    return _score_view(state)


@job("화음 고치기")
def do_chord(state, how):
    set_chord(state["stems"], state["dir"], float(how["s"]), float(how["e"]), str(how["name"]))
    return _score_view(state)


@job("화음에 맞추기")
def do_fit(state, ids):
    fit_chords(state["stems"], state["dir"], ids)
    return _score_view(state)


@job("자동화")
def do_auto(state, track, how):
    set_auto(state["stems"], state["dir"], track, str(how["kind"]), [[float(t), float(v)] for t, v in how["points"]])
    return _score_view(state)


@job("음정 고치기")
def do_tune(state, ids, how):
    tune_notes(state["stems"], state["dir"], ids, cents=min(max(float(how.get("cents") or 0), -400), 400), fit=bool(how.get("fit")), flat=min(max(float(how.get("flat") or 0), 0), 1))
    return _score_view(state)


@job("늘여서 박자 맞추기")
def do_flex(state, ids, how):
    flex_notes(state["stems"], state["dir"], ids, later=min(max(float(how.get("later") or 0), -2), 2), snap=min(max(round(float(how.get("snap") or 0)), 0), 8), swing=bool(how.get("swing")), pull=_pull(how))
    return _score_view(state)


@job("구간 표시")
def do_marks(state, how):
    marks = how.get("marks")
    if marks is None:
        marks = sections.from_stems(state["stems"], load_score(state["stems"], state["dir"]))
    set_marks(state["stems"], state["dir"], marks)
    return _score_view(state)


@job("음표 넣기")
def do_add_note(state, track, how):
    add_note(state["stems"], state["dir"], track, float(how["at"]), int(how["p"]), min(float(how["len"]), 30))
    return _score_view(state)


@job("섞인 소리 옮기기")
def do_give(state, froms, to, progress=gr.Progress()):
    """메뉴의 '섞인 소리 옮기기': froms(빈 목록이면 모든 트랙)에서 to의 소리를 찾아 옮긴다. AI에게 말로 맡기는 것과 같은 일이다."""
    from . import tasks
    from .mega import ModelError
    if to not in state["stems"] or not isinstance(froms, list) or not set(froms) <= set(state["stems"]):
        raise gr.Error("그 사이에 트랙이 바뀌었어요. 다시 골라 주세요.")
    if pick_device("auto") == "cuda":
        unload_model()
    try:
        rows = tasks.give(state["stems"], state["dir"], froms or None, to, lambda k: _short(k, _names(state)), lambda f, m: progress(f, desc=m))
    except (ValueError, ModelError) as e:
        gr.Warning(str(e))
        return _score_view(state)
    finally:
        free_gpu()
    gr.Info(" ".join(rows) + " 되돌리기로 되돌릴 수 있어요.", duration=15)
    return _score_view(state)


@job("새어 든 소리 치우기")
def do_clean(state):
    names = clean_stems(state["stems"], state["dir"])
    gr.Info("쉬는 트랙에 새어 든 소리를 제 트랙으로 옮겼어요: " + ", ".join(_short(k, _names(state)) for k in names))
    return _score_view(state)


def _room(state, more: int) -> None:
    if len(state["stems"]) + more > MAX_TRACKS:
        raise ValueError(f"트랙은 모두 {MAX_TRACKS}개까지예요. 지금 {len(state['stems'])}개라 {more}개를 더 넣을 수 없어요. 안 쓰는 트랙을 지우거나 합쳐 주세요.")


def _taken(state) -> list[str]:
    """지운 트랙의 이름은 다시 쓰지 않는다. 되돌려서 살아나면 겹친다."""
    return list(session.load(state["dir"])["tracks"])


def _add_parts(state, parts: list[dict]) -> list[str]:
    """새 악기 트랙들을 만들어 끝에 둔다. parts: [{"notes", "voice", "name"}]"""
    _room(state, len(parts))
    new = make_tracks(state["stems"], state["dir"], [p["notes"] for p in parts], _taken(state))
    session.hand_over(state["dir"], {k: {"voice": p["voice"]} for k, p in zip(new, parts)})
    session.describe(state["dir"], "names", {k: p["name"] for k, p in zip(new, parts) if p.get("name")})
    return new


@job("트랙 합치기")
def _merge(state, names, want):
    merge_tracks(state["stems"], state["dir"], names)


@job("트랙 지우기")
def _drop(state, names, want):
    drop_tracks(state["stems"], state["dir"], names)


@job("트랙 복제")
def _copy(state, names, want):
    _room(state, len(names))
    new = copy_tracks(state["stems"], state["dir"], names, _taken(state))
    session.hand_over(state["dir"], new)
    own = session.load(state["dir"])
    session.describe(state["dir"], "names", {k: own["names"][o] + " 복사본" for k, o in new.items() if o in own["names"] and MADE.fullmatch(k)})


@job("새 악기 트랙")
def _new(state, names, want):
    _add_parts(state, [{"notes": [], "voice": new_voice()}])


def _turn(state, names, want):
    (undo if want["op"] == "undo" else redo)(state["stems"], state["dir"])


def _describe(state, names, want):
    session.describe(state["dir"], {"rename": "names", "color": "colors"}[want["op"]], {k: want.get("value") for k in names})


def _shift(state, names, want):
    """고른 트랙들을 한 칸 위나 아래로. 고른 것끼리의 차례는 지킨다."""
    order, d = list(state["stems"]), -1 if want["op"] == "up" else 1
    for k in names if d < 0 else reversed(names):
        i = order.index(k)
        if 0 <= i + d < len(order) and order[i + d] not in names:
            order[i], order[i + d] = order[i + d], order[i]
    session.put_order(state["dir"], order)


TRACK_OPS = {"merge": _merge, "undo": _turn, "redo": _turn, "delete": _drop, "copy": _copy, "new": _new, "rename": _describe, "color": _describe, "up": _shift, "down": _shift}
LOOKS = {"rename", "color", "up", "down"}  # 보이는 것만 바뀌어 노트가 없어도, 그사이 노트가 바뀌었어도 할 수 있다


def _controls_in(state, controls) -> None:
    if len(state["stems"]) * 4 <= len(controls):  # 화면에 칸이 있는 만큼만 받을 수 있다
        _remember(state, {k: controls[i * 4: i * 4 + 4] for i, k in enumerate(state["stems"])})


def _tracks_changed(state):
    """트랙이 늘거나 줄거나 자리가 바뀐 뒤 화면의 트랙 칸을 새로 맞춘다. 남은 트랙의 볼륨·좌우는 지킨다."""
    session.arrange(state["dir"], state["stems"])
    if state.get("stats"):
        mark_kept(state["stats"], state["stems"])
    return _after_load(state) + _plan_updates(state)


@awake
def do_merge(state, ask, *controls):
    """트랙 단위 명령(TRACK_OPS). ask: {"op", "names": [트랙], "value": 이름이나 색, "dir", "rev"}"""
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    try:
        want = json.loads(ask)
        op, names, same = want["op"], [k for k in state["stems"] if k in (want.get("names") or [])], want["dir"] == Path(state["dir"]).name
        run = TRACK_OPS[op]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise gr.Error("알 수 없는 편집 명령이에요. 새로고침해 주세요.")
    with _note_lock(state):
        if not same or op not in LOOKS and (not load_score(state["stems"], state["dir"]) or want.get("rev") != score_rev(state["dir"])):
            raise gr.Error("그사이 노트가 바뀌었어요. 작업을 다시 열어 주세요.")
        _controls_in(state, controls)
        try:
            run(state, names, want)
        except ValueError as e:
            raise gr.Error(str(e))
        return _tracks_changed(state)


@job("MIDI 불러오기")
def do_midi(state, file, *controls):
    """MIDI 파일의 트랙마다 새 악기 트랙을 만든다. 시각은 파일에 적힌 그대로다."""
    if not file:
        return [gr.skip()] * (2 + MAX_TRACKS * 5 + N_PLAN)
    if not state or not state.get("stems"):
        raise gr.Error("곡을 먼저 열어 주세요.")
    parts = read_midi(file)
    with _note_lock(state):
        score = load_score(state["stems"], state["dir"])
        if not score:
            raise gr.Error("노트가 있어야 MIDI를 넣을 수 있어요. 작업을 다시 열어 주세요.")
        end, late = score["seconds"], 0
        for p in parts:
            had = len(p["notes"])
            p["notes"] = [(s, min(e, end), n, v) for s, e, n, v in p["notes"] if s < end - 0.05]
            late += had - len(p["notes"])
            p["voice"] = new_voice(p["program"], p["drums"])
        parts = [p for p in parts if p["notes"]]
        if not parts:
            raise gr.Error("넣을 음표가 없어요. 음이 모두 곡이 끝난 뒤에 있거나 빈 MIDI 파일이에요.")
        room = MAX_TRACKS - len(state["stems"])
        if room < 1:
            _room(state, 1)
        most = sorted(sorted(range(len(parts)), key=lambda i: -len(parts[i]["notes"]))[:room])  # 자리가 모자라면 음이 많은 트랙부터
        left = [p["name"] or "이름 없음" for i, p in enumerate(parts) if i not in most]
        _controls_in(state, controls)
        _add_parts(state, [parts[i] for i in most])
        if left:
            gr.Warning(f"트랙은 {MAX_TRACKS}개까지라 음이 적은 {len(left)}개는 뺐어요: {', '.join(left[:8])}")
        if late:
            gr.Warning(f"곡이 끝난 뒤에 있는 음 {late}개는 뺐어요.")
        return _tracks_changed(state)


def _put_once(state, x, rate, at, name, controls):
    """소리 하나를 그 시각에 한 번만 넣은 새 트랙. 빠르기와 높이는 바꾸지 않는다."""
    info = sf.info(next(iter(state["stems"].values())))
    if not 0 <= at < info.frames / info.samplerate - 0.05:
        raise gr.Error("곡이 끝나기 전 자리에 재생 위치를 두고 눌러 주세요.")
    try:
        _room(state, 1)
        if rate != info.samplerate:
            import librosa
            x = librosa.resample(x, orig_sr=rate, target_sr=info.samplerate)
        y, a = np.zeros((2, info.frames), np.float32), int(at * info.samplerate)
        x = x[:, :info.frames - a]
        y[:, a:a + x.shape[1]] = x
        _controls_in(state, controls)
        new = add_audio(state["stems"], state["dir"], y, info.samplerate, _taken(state))
    except ValueError as e:
        raise gr.Error(str(e))
    session.hand_over(state["dir"], {new: {}})
    session.describe(state["dir"], "names", {new: name[:40]})
    return _tracks_changed(state)


@job("루프 넣기")
def do_loop(state, file, ask, *controls):
    """루프 파일을 곡의 빠르기와 조에 맞춰 새 트랙으로 넣는다. ask: {"at": 초, "bars": 마디 수, "speed": "auto|half|double", "key": 조 맞추기, "once": 그대로 한 번만}"""
    if not file:
        return [gr.skip()] * (2 + MAX_TRACKS * 5 + N_PLAN)
    if not state or not state.get("stems"):
        raise gr.Error("곡을 먼저 열어 주세요.")
    try:
        want = json.loads(ask or "{}")
        at, bars, speed, tune = float(want.get("at") or 0), min(max(int(want.get("bars") or 8), 1), 400), want.get("speed"), bool(want.get("key", True))
        once = bool(want.get("once"))
    except (ValueError, TypeError, AttributeError):
        raise gr.Error("알 수 없는 명령이에요. 새로고침해 주세요.")
    try:
        x, rate = load_audio(file)
    except Exception:  # noqa: BLE001 — 형식마다 나는 오류가 다르다
        raise gr.Error("루프 파일을 읽지 못했어요. WAV·FLAC·MP3인지 확인해 주세요.")
    x = to_stereo(x).astype(np.float32)
    if not x.size or np.abs(x).max() < 1e-4:
        raise gr.Error("소리가 없는 파일이에요.")
    if once and x.shape[1] / rate > LOOP_MOST:
        raise gr.Error(f"{LOOP_MOST}초까지만 넣을 수 있어요.")
    if not once and not 0.3 <= x.shape[1] / rate <= LOOP_MOST:
        raise gr.Error(f"루프는 0.3초에서 {LOOP_MOST}초 사이여야 해요. 딱 한 바퀴만 잘라 낸 파일을 넣어 주세요.")
    with _note_lock(state):
        score = load_score(state["stems"], state["dir"])
        if once:
            return _put_once(state, x, rate, at, Path(file).stem, controls)
        if not score or len(score["beats"]) < 8:
            raise gr.Error("박자를 찾은 곡에만 루프를 넣을 수 있어요.")
        beats, meter = score["beats"], score.get("meter") or 4
        firsts = list(range(score["bar"] % meter, len(beats), meter))
        bar = min(range(len(firsts)), key=lambda i: abs(beats[firsts[i]] - at))
        info = sf.info(next(iter(state["stems"].values())))
        try:
            _room(state, 1)
            if rate != info.samplerate:
                import librosa
                x = librosa.resample(x, orig_sr=rate, target_sr=info.samplerate)
            got = loops.measure(x, info.samplerate, meter, Path(file).stem, song_bpm=tempo(beats))
            if speed in ("half", "double"):
                f = 0.5 if speed == "half" else 2
                got |= {"bpm": got["bpm"] * f, "beats": max(int(got["beats"] * f), 1), "bars": got["bars"] * f}
            count = min(bars * meter, len(beats) - firsts[bar])
            shift = None if tune and not got["drum"] else 0
            key = _song_info(state)[1] if shift is None else None
            y = loops.place(x, info.samplerate, got, beats, firsts[bar], count, key, shift, info.frames)
            end = min(int(loops.beat_time(beats, firsts[bar] + count) * info.samplerate), info.frames)
            n = min(int(0.005 * info.samplerate), end)
            y[:, end - n:end] *= np.linspace(1, 0, n, dtype=np.float32)
            _controls_in(state, controls)
            new = add_audio(state["stems"], state["dir"], y, info.samplerate, _taken(state))
        except ValueError as e:
            raise gr.Error(str(e))
        session.hand_over(state["dir"], {new: {}})
        session.describe(state["dir"], "names", {new: Path(file).stem[:40]})
        moved = loops.key_shift((got["root"], got["mode"]), key) if key and got["root"] is not None else 0
        gr.Info(f"루프를 {got['bpm']:.0f}BPM({got['bars']:g}마디{', 드럼' if got['drum'] else ''})으로 보고 {bar + 1}마디부터 {count // meter}마디에 맞췄어요."
                + (f" 곡의 조에 맞춰 {moved:+d}반음 옮겼어요." if moved else "") + " 박이 안 맞으면 되돌리고 '빠르기'를 절반이나 두 배로 바꿔 다시 넣어 보세요.")
        return _tracks_changed(state)


@job("내 소리 넣기")
def do_own(state, file):
    """고른 소리 파일을 이 작업에 넣는다. 트랙의 '소리' 목록과 드럼 타격 목록에 나타난다."""
    if not file:
        return gr.skip()
    if not state or not state.get("stems"):
        raise gr.Error("곡을 먼저 열어 주세요.")
    try:
        with _note_lock(state):
            key = sounds.keep(state["dir"], file)
    except ValueError as e:
        raise gr.Error(str(e))
    gr.Info(f"'{sounds.names(state['dir'])[key]}'을(를) 넣었어요. '소리' 목록 맨 위의 '내 소리'에서 고르세요.")
    return _score_view(state)


# 편집 명령에 꼭 있어야 하는 것과, 있으면 숫자여야 하는 것
ASK_TEXT = {"part": "kind", "beats": "how", "chord": "name", "auto": "kind"}
ASK_NUM = {"part": ("s", "e"), "chord": ("s", "e"), "add": ("at", "p", "len")}
ASK_MAYBE = ("at", "times", "value", "up", "later", "longer", "louder", "snap", "pull", "cents", "flat", "size")


def _check_ask(op, want: dict) -> None:
    """화면이 보낸 명령의 모양이 맞는지 미리 본다. 틀리면 ValueError·KeyError·TypeError."""
    def num(v):
        if isinstance(v, (bool, str)) or not math.isfinite(v):
            raise ValueError(v)
    if op in ASK_TEXT and not isinstance(want[ASK_TEXT[op]], str):
        raise TypeError(op)
    for k in ASK_NUM.get(op, ()) + (("size",) if op == "part" and want["kind"] == "stretch" else ()):
        num(want[k])
    for k in ASK_MAYBE:
        if want.get(k) is not None:
            num(want[k])
    if op == "part" and want.get("tracks") is not None and not isinstance(want["tracks"], list):
        raise TypeError("tracks")
    if op == "auto":
        for t, v in want["points"]:
            num(t), num(v)
    if op == "marks":
        for m in want.get("marks") or []:
            num(m["s"])
            m["n"]
    if isinstance(want.get("set"), dict):
        for v in want["set"].values():
            num(v[0]), num(v[1]), v[3]
            if len(v) > 5 and not isinstance(v[5] or {}, dict):
                raise TypeError("fx")


@awake
def do_note_cmd(state, ask, progress=gr.Progress()):
    """노트 화면의 편집 명령. ask: {"op": move|erase|back|undo|redo|edit|add|clean|part|marks|beats|chord|fit|auto|tune|flex|again|give, "ids": [...], "to": 트랙, "dir": 작업 폴더, "rev": 보고 있던 판}"""
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    try:
        want = json.loads(ask)
        op, ids, to = want["op"], [int(i) for i in want.get("ids") or []], want.get("to")
        _check_ask(op, want)
        same = want["dir"] == Path(state["dir"]).name
        if op not in ("move", "erase", "back", "undo", "redo", "edit", "add", "clean", "part", "marks", "beats", "chord", "fit", "auto", "tune", "flex", "again", "give") or (op in ("move", "add", "auto", "give") and not isinstance(to, str)):
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, IndexError):
        raise gr.Error("알 수 없는 편집 명령이에요. 새로고침해 주세요.")
    with _note_lock(state):
        if not same or not load_score(state["stems"], state["dir"]) or want.get("rev") != score_rev(state["dir"]):
            gr.Warning("그사이 노트가 바뀌어서 새로 보여 드려요. 음표를 다시 골라 주세요.")
            return _score_view(state)
        if isinstance(want.get("set"), dict):  # 방금 바꾼 볼륨이 이 편집보다 먼저 한 일로 남게
            _remember(state, want["set"])
        try:
            if op in ("undo", "redo", "clean"):
                return {"undo": do_undo_notes, "redo": do_redo_notes, "clean": do_clean}[op](state)
            if op in ("part", "marks", "beats", "chord"):
                return {"part": do_part, "marks": do_marks, "beats": do_beats, "chord": do_chord}[op](state, want)
            if op == "auto":
                return do_auto(state, to, want)
            if op == "again":
                with _note_lock.long(state):
                    return _make_notes(state, progress, True)
            if op == "give":
                with _note_lock.long(state):
                    return do_give(state, want["from"], to, progress)
            if op in ("tune", "flex"):
                return (do_tune if op == "tune" else do_flex)(state, ids, want)
            if op == "fit":
                return do_fit(state, ids)
            if op == "edit":
                return do_change_notes(state, ids, want)
            if op == "add":
                return do_add_note(state, to, want)
            return do_put_back(state, ids) if op == "back" else do_move_notes(state, ids, to if op == "move" else None)
        except (KeyError, TypeError):
            raise gr.Error("알 수 없는 편집 명령이에요. 새로고침해 주세요.")
        except ValueError as e:
            raise gr.Error(str(e))


def _retire(old, new) -> None:
    """새 파일로 바뀐 예전 트랙을 지운다. 누가 받는 중이라 못 지우면 새 파일을 치워 처음 상태로 둔다."""
    try:
        discard(old)
    except OSError:
        for p in new:
            Path(p).unlink(missing_ok=True)
        raise


def _made(state) -> list[str]:
    """새 악기 트랙들."""
    return (load_score(state["stems"], state["dir"]) or {}).get("made", [])


def _file(state, name) -> str:
    """트랙 하나의 소리. 새 악기 트랙은 연주한 소리."""
    return _sources(state, [name])[name] if name in _made(state) else state["stems"][name]


CUT_WAYS = ["비슷한 소리끼리", "음 높낮이·길이로 (저음·멜로디·분산화음·화음)", "예시를 들려주고 그 소리만 뽑기", "AI로 다시 분리하기 (안에 든 악기 찾기)",
            "선율(악기)별로"]
CUT_HELP = {
    CUT_WAYS[0]: "좌우 위치·음색·연주 모양이 비슷한 소리끼리 묶어요. 신디 여러 개가 한 트랙에 뭉쳐 있을 때 써 보세요.",
    CUT_WAYS[1]: "음표를 읽어 저음·멜로디·분산화음·화음으로 나눠요. 악기를 가려내는 것이 아니라서 신디 하나가 여러 조각이 될 수 있어요.",
    CUT_WAYS[2]: "위에서 그 트랙만 켜고 들으면서, 뽑을 소리가 **혼자** 나오는 3~10초를 찾으세요. **구간** 칸의 "
                 "'예시 시작' → '여기까지 뽑을 소리'를 누르면 아래 칸이 채워져요.",
    CUT_WAYS[3]: "고른 트랙만 분리 모델이 다시 듣고, 안에 섞여 있는 다른 악기를 찾아 따로 둬요. 그래픽카드로 4분 곡에 2~3분쯤 걸려요. "
                 "곡에 따라 나아지기도 나빠지기도 하니 들어 보고, 별로면 '나뉜 조각 합치기'로 되돌리세요.",
    CUT_WAYS[4]: "음마다 음색·좌우 위치·흐름을 견줘 같은 악기가 친 음끼리 묶고, 선율마다 트랙을 따로 만들어요. 몇 갈래인지는 스스로 찾아요. "
                 "신디 여러 개가 다른 선율을 겹쳐 연주할 때 써 보세요. 노트가 있으면 음표도 함께 나뉘고, 되돌리기를 할 수 있어요.",
}


def do_cut_way(way):
    return CUT_HELP[way], gr.update(visible=way == CUT_WAYS[0]), gr.update(visible=way == CUT_WAYS[2])


@job("트랙 더 나누기")
@alone
def do_cut(state, which, way, count=5, want="", others="", progress=gr.Progress()):
    """고른 트랙 하나를 더 나눠 그 자리에 넣는다. 조각을 모두 더하면 원래 트랙이다."""
    if not state or not state.get("stems"):
        raise gr.Error("곡을 먼저 열어 주세요.")
    name = _find(state, which)
    if not name:
        raise gr.Error("나눌 트랙을 골라 주세요.")
    if name in _made(state):
        raise gr.Error("새 악기 트랙은 음표로 연주하는 트랙이라 나눌 소리가 없어요.")
    if is_drum(name) and way in (CUT_WAYS[1], CUT_WAYS[4]):
        raise gr.Error(f"드럼과 타악기에는 음높이가 없어 이 방법으로 나눌 수 없어요. '{CUT_WAYS[0]}'나 '{CUT_WAYS[2]}'로 나눠 보세요.")
    pieces = {CUT_WAYS[0]: int(count), CUT_WAYS[1]: len(ROLE_KO), CUT_WAYS[3]: 2}.get(way, 2)
    if len(state["stems"]) - 1 + pieces > MAX_TRACKS:
        raise gr.Error(f"트랙은 모두 {MAX_TRACKS}개까지예요. 겹 수를 줄이거나 조각을 먼저 합쳐 주세요.")
    dev = pick_device("auto")
    if dev == "cuda":
        unload_model()
    say = lambda f, m: progress(f, desc=m)  # noqa: E731
    src, out = state["stems"][name], Path(state["dir"]) / "stems"
    if way == CUT_WAYS[4]:
        return _cut_lines(state, name, dev, say)
    if way == CUT_WAYS[1]:
        bpm, _ = _song_info(state)
        parts = split_voices(src, out, 60 / bpm if bpm else 0.5, dev, say)
    elif way == CUT_WAYS[3]:
        try:
            parts = reseparate(src, out, MAX_TRACKS - len(state["stems"]) + 1, "auto", say)
        except ModelError as e:
            raise gr.Error(str(e))
        finally:
            free_gpu()
    elif way == CUT_WAYS[2]:
        parts = pick_sound(src, out, want, others, dev, say)
    else:
        parts = split_layers(src, int(count), out, dev, say)
    if _edited(state):
        return _cut_kept(state, name, parts)
    stems = {}
    for n, p in state["stems"].items():
        stems.update({k: str(v) for k, v in parts.items()} if n == name else {n: p})
    _retire([src], parts.values())
    state["stems"] = stems
    session.hand_over(state["dir"], {k: name for k in parts})
    return _after_load(state) + _plan_updates(state, next(iter(parts)))


def _edited(state) -> bool:
    """음표·박자·화음이나 트랙을 고친 곡인가. 그러면 트랙을 나누거나 합칠 때 노트를 새로 만들지 않고 이어받는다."""
    from .score import can_undo
    return bool(load_score(state["stems"], state["dir"]) and can_undo(state["stems"], state["dir"]))


def _cut_kept(state, name, parts):
    """고친 곡의 트랙을 나눈 조각으로 바꾼다. 음표는 그 음이 가장 크게 들리는 조각으로 가고, 다른 트랙·박자·화음은 그대로다. 되돌릴 수 있다."""
    from .drums import hits_in
    stems, here = state["stems"], state["dir"]
    with tempfile.TemporaryDirectory(dir=here) as tmp:  # 같은 디스크에 두어야 제자리로 옮길 수 있다
        new = {k: str(shutil.move(p, Path(tmp) / f"{k}.wav")) for k, p in parts.items()}  # 되돌리기는 마지막 것부터라 예전에 쓴 이름을 또 써도 겹치지 않는다
        owner = owners(load_score(stems, here), name, new)
        found = [] if is_drum(name) else [k for k in new if is_drum(k)]
        hits = hits_in({k: new[k] for k in found}) if found else []  # 새로 나온 드럼 조각에는 옮길 음표가 없어 타점을 찾는다
        split_track(stems, here, name, new, owner, hits)
    session.hand_over(here, {k: name for k in new})
    return _after_load(state) + _plan_updates(state, next(iter(new)))


def _cut_lines(state, name, dev, say):
    """선율마다 나눈다. 노트가 있으면 음표도 제 선율을 따라간다."""
    stems, here, room = state["stems"], state["dir"], MAX_TRACKS - len(state["stems"]) + 1
    score = load_score(stems, here)
    notes = [(n["s"], n["e"], n["p"]) for n in score["notes"] if n["t"] == name] if score and not is_drum(name) else None
    with tempfile.TemporaryDirectory(dir=here) as tmp:  # 같은 디스크에 두어야 제자리로 옮길 수 있다
        parts, owner = split_lines(stems[name], tmp, notes or None, min(room, 8), dev, say)
        new = {}
        for k, p in parts.items():  # 되돌리기로 살아날 수 있는 이름은 피한다
            i = 1
            while (c := f"{name}-{i}") in {*stems, *new, *_taken(state)}:
                i += 1
            new[c] = str(p)
        if notes:
            split_track(stems, here, name, new, owner)
        else:
            out = {k: str(shutil.move(p, Path(stems[name]).parent / f"{k}.wav")) for k, p in new.items()}
            _retire([stems[name]], out.values())
            state["stems"] = {a: b for n, p in stems.items() for a, b in (out.items() if n == name else [(n, p)])}
    session.hand_over(here, {k: name for k in new})
    return _after_load(state) + _plan_updates(state, next(iter(new)))


CUT = r"-(\d+|pick|rest|" + "|".join(map(re.escape, ROLE_KO)) + "|" + INSIDE[1:] + ")"   # 나눈 조각 이름의 꼬리
CUT_TAIL = re.compile(CUT + "$")


def _pieces(name: str, stems) -> tuple[str, list[str]]:
    """그 조각이 나오기 전의 트랙 이름과, 거기서 나온 모든 조각(더 잘게 나눈 것도)."""
    base = CUT_TAIL.sub("", name)
    tail = re.compile(re.escape(base) + "(" + CUT + ")+")
    return base, [n for n in stems if tail.fullmatch(n)] if base != name else []


@job("조각 합치기")
@alone
def do_join(state, which):
    """고른 트랙과 함께 나뉜 조각들을 다시 하나로 더한다."""
    stems = (state or {}).get("stems") or {}
    name = _find(state, which) or ""
    base, parts = _pieces(name, stems)
    if len(parts) < 2 or base in stems:
        raise gr.Error("이 트랙은 더 나눈 조각이 아니에요. '신스 2겹'처럼 나뉜 트랙을 골라 주세요.")
    if _edited(state):
        join_track(stems, state["dir"], base, parts)
        session.hand_over(state["dir"], {base: parts[0]})
        return _after_load(state) + _plan_updates(state, base)
    tracks, sr = Session({k: stems[k] for k in parts}).load()
    whole = save_audio(sum(tracks.values()), sr, Path(state["dir"]) / "stems" / f"{base}.wav", "float")
    out = {}
    for n, p in stems.items():
        if n == parts[0]:
            out[base] = str(whole)
        elif n not in parts:
            out[n] = p
    _retire([stems[k] for k in parts], [whole])
    state["stems"] = out
    session.hand_over(state["dir"], {base: parts[0]})
    return _after_load(state) + _plan_updates(state, base)


@job("트랙 불러오기")
def do_load(files, src_path=None, progress=gr.Progress()):
    if not files:
        raise gr.Error("트랙 파일을 하나 이상 올려 주세요.")
    if len(files) > MAX_TRACKS:
        gr.Warning(f"트랙은 {MAX_TRACKS}개까지 불러올 수 있어서 {len(files)}개 중 앞의 {MAX_TRACKS}개만 불러왔어요.")
    files = [f if isinstance(f, str) else f.name for f in files][:MAX_TRACKS]
    got, bad = {}, []
    for f in files:
        name = Path(f).stem
        while name in got:
            name += "_"
        try:
            a, rate = load_audio(f)
        except Exception:  # 형식마다 나는 오류가 달라 이름만 알려 준다
            a, rate = np.zeros((1, 0)), 0
        if a.shape[1]:
            got[name] = (to_stereo(a), rate)
        else:
            bad.append(Path(f).name)
    if not got:
        raise gr.Error(f"소리를 읽을 수 있는 파일이 없어요: {', '.join(bad)}")
    if bad:
        gr.Warning(f"읽지 못해서 뺐어요: {', '.join(bad)}")
    # 샘플레이트와 길이를 맞춰 작업 폴더에 둔다. 그래야 음표 옮기기와 '이 작업 다시 열기'가 된다
    out = _new_dir("loaded")
    sr = max(r for _, r in got.values())
    if any(r != sr for _, r in got.values()):
        import librosa
        got = {k: (a if r == sr else librosa.resample(a, orig_sr=r, target_sr=sr), sr) for k, (a, r) in got.items()}
    size = max(a.shape[1] for a, _ in got.values())
    with _busy(out):
        stems = {k: str(save_audio(np.pad(a, ((0, 0), (0, size - a.shape[1]))), sr, out / "stems" / f"{k}.wav", "float")) for k, (a, _) in got.items()}
    state = {"stems": stems, "dir": str(out), "source": None, "seen_src": src_path}
    _notes_first(state, Step(progress, "노트 만들기"))
    return _after_load(state) + _plan_updates(state)


def recent_jobs(limit: int | None = 20) -> list[str]:
    """output 폴더에 남아 있는 분리 결과의 폴더 이름, 최신순."""
    if not OUTPUT_ROOT.is_dir():
        return []
    dirs = [d for d in OUTPUT_ROOT.iterdir() if d.is_dir() and (pack.is_packed(d) or any((d / "stems").glob("*.wav")))]
    return [d.name for d in sorted(dirs, key=lambda d: d.stat().st_mtime, reverse=True)[:limit]]


def _job_label(name: str) -> str:
    """곡_20261229_214010 → 곡 · 12월 29일 21:40"""
    m = re.fullmatch(r"(.+)_\d{4}(\d\d)(\d\d)_(\d\d)(\d\d)\d\d", name)
    return f"{'불러온 트랙' if m[1] == 'loaded' else m[1]} · {int(m[2])}월 {int(m[3])}일 {m[4]}:{m[5]}" if m else name


def do_recent():
    jobs = recent_jobs()
    return gr.update(choices=[(_job_label(n), n) for n in jobs], value=jobs[0] if jobs else None)


def _job_meta(name: str) -> str:
    """최근 작업 줄의 작은 글: 트랙 수 · 길이 · 날짜"""
    d = OUTPUT_ROOT / name
    wavs = sorted((d / "stems").glob("*.wav"))
    bits = [f"{len(wavs)}트랙" if wavs else "보관됨"]
    try:
        sec = sf.info(str(wavs[0])).duration if wavs else 0
        if sec:
            bits.append(f"{int(sec // 60)}:{int(sec % 60):02d}")
    except (RuntimeError, OSError):
        pass
    label = _job_label(name)
    return " · ".join(bits + ([label.split(" · ", 1)[1]] if " · " in label else []))


def _job_list_html(jobs: list[str], picked: str | None) -> str:
    """최근 작업 목록. 줄을 누르면 고르고, 두 번 누르거나 ⋯의 '열기'로 연다(mobile.py의 OPEN_JS)."""
    import html
    if not jobs:
        return '<p class="tt-small tt-jnone">아직 나눈 곡이 없어요.</p>'
    rows = []
    for n in jobs:
        title = html.escape(_job_label(n).split(" · ")[0])
        on = " tt-on" if n == picked else ""
        rows.append(f'<div class="tt-jrow{on}" data-job="{html.escape(n, quote=True)}" tabindex="0" role="option" aria-selected="{str(bool(on)).lower()}">'
                    f'<div class="tt-jtext"><b>{title}</b><small>{html.escape(_job_meta(n))}</small></div>'
                    '<details class="tt-jmenu"><summary aria-label="작업 메뉴">⋯</summary><div>'
                    '<button type="button" data-jact="open">열기</button><button type="button" data-jact="del">지우기</button></div></details></div>')
    find = '<input class="tt-jfind" type="search" placeholder="찾기" aria-label="최근 작업 찾기">' if len(jobs) > 1 else ""
    return f'<div class="tt-jhead"><b>최근 작업</b>{find}</div><div class="tt-jlist" role="listbox">{"".join(rows)}</div>'


def do_job_list(picked=None):
    """최근 작업 목록을 새로 그린다 → [목록, 고른 작업]. 고른 것이 없으면 가장 최근 것."""
    jobs = recent_jobs()
    picked = picked if picked in jobs else (jobs[0] if jobs else "")
    return _job_list_html(jobs, picked), picked


def do_first_list():
    """페이지를 열 때 → [끝난 작업 수, 최근 작업, 목록]. 목록은 recent가 바뀌면서 한 번만 그려진다. 두 번 그리면 그사이 고른 줄이
    화면에는 남고 서버에는 가장 최근 곡으로 적혀 '열기'가 다른 곡을 연다. 나눈 곡이 없으면 recent가 바뀌지 않으므로 여기서 적는다."""
    return finished(), do_recent(), gr.skip() if recent_jobs(1) else _job_list_html([], None)


def do_ask_delete_one(ask):
    """⋯ 메뉴의 '지우기': 그 작업 하나를 지울지 묻는다(do_ask_delete와 같은 확인 창)"""
    try:
        name = json.loads(ask)["name"]
    except (ValueError, KeyError, TypeError):
        return gr.skip(), gr.skip(), gr.skip()
    return do_ask_delete([name])


TRASH = "_trash"  # output 안에서 지우는 중인 작업을 잠시 두는 곳


def _gb(size: float) -> str:
    return f"{size / 1e9:.1f}GB" if size >= 1e8 else f"{max(size / 1e6, 0.1):.1f}MB"


def _job_size(name: str) -> int:
    total = 0
    for p in (OUTPUT_ROOT / name).rglob("*"):
        try:
            total += p.stat().st_size if p.is_file() else 0
        except OSError:  # 그사이 사라진 임시 파일
            pass
    return total


def do_list_jobs():
    """지울 작업 고르기: 저장된 모든 작업과 크기."""
    jobs = recent_jobs(None)
    return gr.update(choices=[(f"{_job_label(n)} · {_gb(_job_size(n))}", n) for n in jobs], value=[])


def do_ask_delete(picked):
    """정말 지울지 묻는다 → [물은 작업들, 묻는 글, 묻는 칸]"""
    names = [n for n in recent_jobs(None) if n in set(picked or [])]
    if not names:
        raise gr.Error("지울 작업을 먼저 골라 주세요.")
    return (names, f"**작업 {len(names)}개({_gb(sum(map(_job_size, names)))})를 지울까요? 되돌릴 수 없어요.**\n\n" + "\n".join(f"- {_job_label(n)}" for n in names),
            gr.update(visible=True))


def _empty_trash() -> None:
    for d in (OUTPUT_ROOT / TRASH).glob("*"):
        shutil.rmtree(d, ignore_errors=True)


def _delete_job(name: str) -> bool:
    """작업 하나를 통째로 지운다. 쓰는 중이면 아무것도 건드리지 않고 False."""
    d, lock = OUTPUT_ROOT / name, _note_lock._of({"dir": str(OUTPUT_ROOT / name)})[0]
    if name in _making or not lock.acquire(blocking=False):
        return False
    try:
        (OUTPUT_ROOT / TRASH).mkdir(exist_ok=True)
        # 이름 바꾸기는 모두 되거나 하나도 안 된다. 윈도우에서는 누가 파일을 열어 두었으면 실패해서, 반만 지워진 작업이 생기지 않는다
        os.replace(d, OUTPUT_ROOT / TRASH / f"{name}_{time.time_ns()}")
        return True
    except OSError:
        traceback.print_exc()
        return False
    finally:
        lock.release()


@job("작업 지우기")
def do_delete_jobs(state, names):
    """물어본 작업만 지운다 → [열린 곡, 제목 줄, 편집 화면, 편집 칸, 작업 고르기, 묻는 칸, 결과]. 지운 작업이 열려 있었으면 화면도 비운다."""
    have = [n for n in names or [] if n in recent_jobs(None)]
    kept = [n for n in have if not _delete_job(n)]
    _empty_trash()
    note = f"✅ 작업 {len(have) - len(kept)}개를 지웠어요." if len(have) > len(kept) else "" if kept else "이미 지워진 작업이에요."
    if kept:
        note += f"\n\n⚠️ 지금 쓰는 중이라 지우지 못했어요: {', '.join(map(_job_label, kept))}. 나누기나 재생이 끝난 뒤 다시 해 주세요."
    gone = (state or {}).get("dir") and Path(state["dir"]).name in set(names or []) - set(kept)
    shut = [{}, "", gr.update(value=EMPTY), gr.update(visible=False)] if gone else [gr.skip()] * 4
    return shut + [do_list_jobs(), gr.update(visible=False), note.strip()]


def do_tick(seen):
    """1초마다 진행 막대를 갱신하고, 작업이 끝났으면 최근 작업 목록도 새로 읽는다."""
    n = finished()
    return status_html(), n, do_recent() if n != seen else gr.skip()


@job("작업 다시 열기")
def do_reopen(name, src_path=None, progress=gr.Progress()):
    """폰 화면이 꺼져 연결이 끊겨도 분리 결과는 PC에 남으므로 다시 불러온다."""
    if not name or name not in recent_jobs():
        raise gr.Error("다시 열 작업이 없어요. 페이지를 새로고침한 뒤 골라 주세요.")
    d = OUTPUT_ROOT / name
    pack.wake(d)
    order = list(STEM_KO)
    base = lambda f: SPLIT_NAME.sub("", f.stem)  # noqa: E731  synth-1 → synth
    role = lambda f: next((i for i, r in enumerate(ROLE_KO) if f.stem.endswith("-" + r)), -1)  # noqa: E731
    files = sorted((d / "stems").glob("*.wav"),
                   key=lambda f: (order.index(base(f)) if base(f) in order else len(order), role(f), f.stem))
    state = {"stems": {f.stem: str(f) for f in files[:MAX_TRACKS]}, "dir": str(d), "source": None, "seen_src": src_path}
    session.arrange(d, state["stems"])
    raw = {f.stem: str(f) for f in (d / "stems" / "raw").glob("*.flac")}
    raw = {k: raw[k] for k in order if k in raw}
    if raw and (d / "stems" / "raw" / MIX_FILE).is_file():  # 다시 분리하지 않고 구성을 바꿀 수 있게
        state.update(raw=raw, stats=load_stats(raw))
        mark_kept(state["stats"], state["stems"])
    _notes_first(state, Step(progress, "노트 만들기"))
    return _after_load(state) + _plan_updates(state)


def _chosen(state, ask) -> tuple[list[str], tuple[float, float] | None]:
    """화면이 보낸 악보의 상태(score.js의 ttPlace) → (고른 트랙들, 반복 구간)."""
    try:
        want = json.loads(ask)
        picked, same = [k for k in state["stems"] if k in want["tracks"]], want["dir"] == Path(state["dir"]).name
        loop = (float(want["loop"][0]), float(want["loop"][1])) if want.get("loop") else None
    except (ValueError, KeyError, TypeError, IndexError):
        raise gr.Error("악보를 읽지 못했어요. 새로고침해 주세요.")
    if not same:
        raise gr.Error("곡이 바뀌었어요. 다시 눌러 주세요.")
    if len(picked) > 1:
        raise gr.Error("트랙을 하나만 골라 주세요.")
    return picked, loop


def _info_cards(r, score, track=None) -> str:
    """곡 정보의 숫자 카드. 빠르기·박자·조는 악보에 보이는 값(고쳤으면 고친 값)이고, 악보가 없을 때만 소리로 추정한 값이다."""
    import html
    ko = lambda k: k.replace(" major", " 장조").replace(" minor", " 단조")  # noqa: E731
    m, s = divmod(r.duration_sec, 60)
    beats = (score or {}).get("beats") or []
    cards = []
    if track is None:
        bpm = tempo(beats) if len(beats) > 2 else None
        keys = [ko(k["n"]) for k in (score or {}).get("keys") or []] or ([ko(score["key"])] if (score or {}).get("key") else [])
        keys = [k for i, k in enumerate(keys) if not i or k != keys[i - 1]]
        cards.append(("빠르기", f"{bpm:.1f} BPM", "악보") if bpm else ("빠르기", f"{r.bpm:.1f} BPM" if r.bpm else "알 수 없음", "소리로 추정"))
        if bpm:
            cards.append(("박자", f"{score.get('meter') or 4}/4", "악보"))
        cards.append(("조", " → ".join(keys[:4]) + (" …" if len(keys) > 4 else ""), "악보") if keys else ("조", r.key or "알 수 없음", "소리로 추정"))
    cards.append(("길이", f"{int(m)}:{s:04.1f}", ""))
    cards.append(("가장 큰 순간", f"{r.peak_dbfs:.1f} dB", "0을 넘으면 찌그러져요" if r.peak_dbfs > 0 else "0이 한계"))
    cards.append(("평균 크기", f"{r.rms_dbfs:.1f} dB", ""))
    if track is not None:
        cards.append(("쉬는 시간", f"{r.silent_ratio * 100:.0f}%", ""))
        notes = [n["p"] for n in (score or {}).get("notes") or [] if n["t"] == track]
        if notes:
            name = lambda p: f"{NOTES[p % 12]}{p // 12 - 1}"  # noqa: E731
            cards.append(("음표", f"{len(notes)}개", "" if is_drum(track) else f"{name(min(notes))} ~ {name(max(notes))}"))
    return '<div class="tt-cards2">' + "".join(f"<div><small>{k}</small><b>{html.escape(v)}</b><small>{html.escape(w)}</small></div>" for k, v, w in cards) + "</div>"


@job("분석")
def do_analyze(state, ask, with_cls=False, progress=gr.Progress()):
    """악보에서 고른 트랙(없으면 원곡)의 정보 → [숫자 카드, 자세한 표, 효과·악기 추정, 스펙트로그램]"""
    if not state or not state.get("stems"):
        raise gr.Error("분리하거나 트랙을 불러온 뒤에 분석할 수 있어요.")
    picked, _ = _chosen(state, ask)
    path, name = (_file(state, picked[0]), picked[0]) if picked else (_song_path(state), "원본")
    title = _plain(_label(name, _names(state))) if picked else "원곡"
    r = analyze(path, name=title)
    d = Path(state["dir"]) / "analysis"
    s = plot_spectrogram(path, d / f"{name}_spec.png")
    progress(0.6, desc="효과 특성 추정 중")
    inst = None
    if with_cls:
        progress(0.7, desc="악기 추정 중 (처음엔 모델 다운로드)")
        try:
            inst = classify(path)
        except Exception as e:  # 모델을 못 받았을 때도 나머지 분석은 보여 줌
            gr.Warning(f"악기 추정 모델을 불러오지 못했습니다: {str(e)[:120]}")
    meta = metadata(path)
    table = "소리만 듣고 추정한 BPM과 키라서 위의 악보 값과 다를 수 있어요.\n\n" + r.to_markdown()
    return f"### {title} · {_plain(_job_label(Path(state['dir']).name))}", _info_cards(r, load_score(state["stems"], state["dir"]), picked[0] if picked else None), table, insight_markdown(inst, estimate_effects(path), meta), gr.update(value=str(s), visible=True)


def _current(state, start, end, fade_in, fade_out, semitones, tempo, normalize, fmt, controls) -> dict:
    tracks = {}
    for i, n in enumerate(state.get("stems", {})):
        g, pn, m, so = controls[i * 4: i * 4 + 4]
        tracks[n] = {"gain_db": g, "pan": pn, "mute": m, "solo": so}
    return {"tracks": tracks, "start_sec": start, "end_sec": end, "fade_in_sec": fade_in,
            "fade_out_sec": fade_out, "semitones": semitones, "tempo": tempo, "normalize": normalize != LEVELS[1],
            "format": fmt}


def do_ai_status():
    ok, models = ollama_status()
    if not ok:
        return ("🔴 로컬 AI(Ollama)가 꺼져 있어 AI 대화는 쓸 수 없어요. 나머지 기능은 그대로 됩니다. "
                "설치 방법은 README의 'AI 대화'를 보세요.")
    model, has = pick_model(models)
    if not has:
        return f"🟡 Ollama는 켜져 있지만 쓸 수 있는 모델이 없어요. 명령창에서 `ollama pull {model}` 을 실행하세요."
    return f"🟢 로컬 AI 준비됨 ({model})"


@awake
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
        v = LEVELS[0 if plan[k] else 1] if k == "normalize" and k in plan else plan.get(k)
        ups.append(gr.update(value=v) if k in plan else gr.update())
    return ups


def _session(state, controls) -> Session:
    names = list(state["stems"])
    settings = {}
    for i, n in enumerate(names):
        gain, pan, mute, solo = controls[i * 4: i * 4 + 4]
        settings[n] = TrackSettings(gain_db=float(gain), pan=float(pan), mute=bool(mute), solo=bool(solo))
    return Session(_sources(state), settings, **_shape(state))


def _opts(start, end, fade_in, fade_out, semitones, tempo, normalize) -> EditOptions:
    return EditOptions(start_sec=float(start or 0), end_sec=float(end) if end else None,
                       fade_in_sec=float(fade_in or 0), fade_out_sec=float(fade_out or 0),
                       semitones=float(semitones or 0), tempo=float(tempo or 1), normalize=normalize == LEVELS[0])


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
    name = _find(state, which)
    if not name:
        raise gr.Error("트랙을 다시 골라 주세요.")
    return _file(state, name), name


def _song_info(state) -> tuple[float | None, str | None]:
    """곡 BPM·키 (한 번 계산해 state에 저장)."""
    if "bpm" not in state:
        r = analyze(_song_path(state))
        state["bpm"], state["key"] = r.bpm, r.key
    return state["bpm"], state["key"]


def _tempo(state) -> tuple[float | None, int]:
    """(빠르기, 한 마디의 박 수). 노트의 박이 있으면 그것(고친 것까지), 없으면 원본을 분석한 값."""
    score = load_score(state["stems"], state["dir"]) or {}
    return tempo(score.get("beats") or []) or _song_info(state)[0], score.get("meter") or 4


LEVELS = ["원래대로 (최고점만 맞춤)", "손대지 않음", *LOUDNESS]


def _master(tracks, sr, opt, loud, ref, clear, tick):
    """볼륨을 정한 트랙들 → 음색·음량을 다듬고 구간·피치까지 적용한 완성본."""
    ref_audio = None
    if ref:
        a, ref_sr = load_audio(ref)
        ref_audio = (to_stereo(a), ref_sr)
    target = LOUDNESS.get(loud)
    if target is None:
        target = lufs(sum(tracks.values()), sr)
    y, info = remaster(tracks, sr, target, ref_audio, float(clear or 0), tick)
    y = apply_edit(y, sr, opt, final=False)
    if opt.semitones or opt.tempo != 1:  # 피치·템포를 바꾸면 최고점이 달라진다
        y, _ = limit(y, sr)
    return y, info


PER_SECOND = {"wav": 3, "wav16": 2, "flac": 3}  # 한 채널 한 샘플의 바이트. FLAC은 눌리지 않았을 때


def do_export_plan(state, start, end, fade_in, fade_out, semitones, tempo, loud, fmt, clear, stems_too, midi, daw, *mutes) -> str:
    """누르기 전에 무엇이 만들어지는지: 파일 수·길이·크기의 위쪽 끝. 세는 법은 do_export와 같다(tests/test_export_plan.py가 견준다). mutes: 트랙마다 [끄기, 이것만]."""
    if not state or not state.get("stems"):
        return ""
    import soundfile as sf
    names = list(state["stems"])
    on = active_tracks({n: TrackSettings(mute=bool(mutes[i * 2]), solo=bool(mutes[i * 2 + 1])) for i, n in enumerate(names)})
    if not on:
        return "⚠️ 모든 트랙이 꺼져 있어요. 하나 이상 켜야 내보낼 수 있어요."
    try:
        every = [sf.info(str(f)) for f in state["stems"].values()]
    except (OSError, RuntimeError):
        return ""
    info = max(every, key=lambda f: f.duration)
    opt = _opts(start, end, fade_in, fade_out, semitones, tempo, loud)
    a, b = max(opt.start_sec, 0.0), min(opt.end_sec or info.duration, info.duration)
    if b <= a:
        return f"⚠️ 구간의 끝이 시작보다 앞이에요. 이 곡은 {info.duration:.1f}초예요."
    length, score = (b - a) / opt.tempo, load_score(state["stems"], state["dir"])
    what, songs = ["완성본"], 1
    if stems_too:
        what, songs = what + [f"트랙 {len(on)}개", "모두 묶은 ZIP"], songs + len(on)
    count = songs + bool(stems_too)
    if midi and score and any(k in on for k in notes_by_track(score)):
        sheet = len(score.get("beats") or []) > 2
        what, count = what + ["MIDI·음표 목록" + ("·악보" if sheet else "")], count + 2 + sheet
    elif midi:
        what.append("(음표가 없어 MIDI는 빠져요)")
    one = length * (40_000 if fmt == "mp3" else info.samplerate * 2 * PER_SECOND[fmt])  # MP3는 규격의 위쪽 끝인 320kbps
    size = one * (songs + (songs if stems_too else 0))  # ZIP에 같은 소리가 한 번 더 들어간다
    if daw:
        what, count, size = what + ["DAW 프로젝트"], count + 1, size + length * info.samplerate * 6 * len(names)  # 끈 트랙도 꺼진 채로 들어간다
    made = [f"{a:.1f}~{b:.1f}초만"] if b - a < info.duration - 0.05 else []
    made += [f"페이드 {opt.fade_in_sec:g}초·{opt.fade_out_sec:g}초"] if opt.fade_in_sec or opt.fade_out_sec else []
    made += [f"피치 {opt.semitones:+g}반음"] if opt.semitones else []
    made += [f"빠르기 {opt.tempo:g}배"] if opt.tempo != 1 else []
    made += [f"보컬 또렷하게 {clear:g}dB"] if clear else []
    off = [_plain(_short(n, _names(state))) for n in names if n not in on]
    return (f"**파일 {count}개 · {int(length) // 60}:{int(length) % 60:02d} · 많아야 {max(size / 1e6, 0.1):,.1f}MB** — " + ", ".join(what)
            + (f"  \n바꾸는 것: {', '.join(made)}" if made else "") + (f"  \n⚠️ 꺼져 있어 빠지는 트랙: {', '.join(off)}" if off else ""))


@job("내보내기")
def do_export(state, start, end, fade_in, fade_out, semitones, tempo, loud, fmt, ref=None, clear=0, stems_too=True, midi=True, daw=True,
              *controls, progress=gr.Progress()):
    """편집한 그대로 완성본을 만든다 → [듣기, 설명, 파일들, state]"""
    if not state or not state.get("stems"):
        raise gr.Error("곡을 먼저 열어 주세요.")
    opt = _opts(start, end, fade_in, fade_out, semitones, tempo, loud)
    sess = _session(state, controls)
    on = active_tracks(sess.settings)
    if not on:
        raise gr.Error("모든 트랙이 꺼져 있어요. '볼륨'에서 하나 이상 켜 주세요.")
    out, mix, info = Path(state["dir"]) / "export", None, None
    if loud in LOUDNESS or ref or clear:
        tracks, sr = sess.load()
        y, info = _master({k: apply_track(tracks[k], sess.settings[k]) for k in on}, sr, opt, loud, ref, clear, lambda f, m: progress(f * 0.7, desc=m))
        mix = (y, sr)
        del tracks
    progress(0.75, desc="저장하는 중")
    files = export_all(sess, out, opt, fmt=fmt, basename="mix", stems_too=bool(stems_too), mix=mix)
    names = _names(state)
    names |= {k: _short(k, names) for k in on if MADE.fullmatch(k)}
    paths, score = [str(p) for p in files.values()], load_score(state["stems"], state["dir"])
    notes = {k: v for k, v in (notes_by_track(score) if score else {}).items() if k in on}
    bpm, meter = _tempo(state) if daw or midi and notes else (None, 4)
    if midi and notes:
        paths += [str(p) for p in write_notes({k: fit_notes(v, opt) for k, v in notes.items()}, out, (bpm or 120) * opt.tempo, names, _voices(state), meter)]
        if len(score.get("beats") or []) > 2:
            from .notation import on_time, write_musicxml
            sheet = neat(on_time(score))
            sheet = sheet | {"notes": [n for n in sheet["notes"] if n["t"] in on], "tracks": [k for k in score["tracks"] if k in on]}
            paths.append(str(write_musicxml(sheet, out / "악보.musicxml", easy=True, title=_job_label(Path(state["dir"]).name).split(" · ")[0])))
    if daw:
        progress(0.9, desc="DAWproject 만드는 중")
        paths.append(str(export_dawproject(sess, out / "TrackTool.dawproject", opt, bpm=bpm, notes=notes, meter=meter,
                                           title=Path(state["dir"]).name, names=names, colors=session.load(state["dir"])["colors"])))
    page = player_html(f"완성본 ({files['mix'].name})", files["mix"], out / "listen")
    lines = [f"저장한 곳: `{out}`"]
    if len(on) < len(sess.settings):
        lines.append(f"⚠️ 켜져 있는 트랙만 들어갔어요: {', '.join(_plain(_short(n, names)) for n in on)}")
    remade = {k: v for k, v in _voices(state).items() if k in on and str(sess.stems[k]) != str(Path(state["stems"][k]))}
    if remade:
        lines.append("악기로 다시 연주한 트랙: " + ", ".join(f"{_plain(_short(k, names))}({_plain(sounds.label(v, state['dir']))})" for k, v in remade.items()))
    if info:
        first = Path(state["dir"]) / "export" / "listen" / "다듬기 전.wav"
        raw, sr = mixdown(sess, replace(opt, normalize=False))
        page += player_html("다듬기 전", save_audio(raw, sr, first, "float"), out / "listen")
        b, a = info["before"], info["after"]
        lines += ["", "| | 다듬기 전 | 완성본 |", "|---|---|---|", f"| 음량 | {b['lufs']:.1f} LUFS | {a['lufs']:.1f} LUFS |",
                  f"| 최고점 | {b['peak']:.1f} dBTP | {a['peak']:.1f} dBTP |", "",
                  f"가장 많이 눌린 순간: {a['press']:.1f}dB" + (" (3dB를 넘으면 큰 소리가 납작해질 수 있어요)" if a["press"] > 3 else "")]
        if info.get("eq"):
            lines += ["", "참고 곡에 맞춰 바꾼 음색: " + " · ".join(f"{f}Hz {g:+.1f}" for f, g in info["eq"][::3])]
    if midi and not notes:
        lines.append("음표가 없어서 MIDI는 만들지 않았어요.")
    return page, "\n".join(x + "  " if not x.startswith("|") else x for x in lines), gr.update(value=paths, visible=True), state


def _preview(path):
    """샘플 폴더의 파일은 화면에서 바로 열 수 없어 output\\_preview에 복사해 들려준다."""
    if not path:
        return None
    import hashlib
    d = OUTPUT_ROOT / "_preview"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / (hashlib.sha1(f"{path}|{os.stat(path).st_mtime_ns}".encode()).hexdigest()[:12] + Path(path).suffix)
    if not dst.exists():
        shutil.copy2(path, dst)
    return str(dst)


def _found_list(rows) -> tuple[str, list[tuple[str, str]]]:
    """찾은 샘플 [(샘플, 점수, 이유)] → [목록 HTML, 파일들]. 단추는 몇 번째인지만 알리고(mobile.py의 FOUND_JS) 파일은 서버가 고른다."""
    import html
    out = []
    for i, (s, score, why) in enumerate(rows):
        if s.audio_role and s.audio_role != s.role:
            why += f" · 이름과 다름(음향 추정 {ROLES[s.audio_role][0]})"
        elif s.role_by == "clap":
            why += " · 음향 추정"
        loop = s.kind == "loop"
        facts = [ROLES.get(s.role, (s.role,))[0], "루프" if loop else "한 번 소리", f"{s.bpm:g}BPM" if s.bpm else "", s.key or "", f"{s.duration:.1f}초"]
        name = html.escape(s.name, quote=True)
        out.append(f'<div class="tt-frow" data-i="{i}"><button type="button" data-fact="hear" aria-label="{name} 듣기">▶</button>'
                   f'<div class="tt-ftext"><b title="{name}">{name}</b><small>{html.escape(" · ".join(x for x in facts if x))}</small>'
                   f'<small>{html.escape(why)} · 점수 {score:.2f}</small></div>'
                   f'<button type="button" data-fact="put" aria-label="{name} 트랙에 넣기" title="{"재생 위치(반복 중이면 반복 구간)에 박자와 조를 맞춰" if loop else "재생 위치에 한 번만"} 새 트랙으로 넣습니다">트랙에 넣기</button></div>')
    return f'<div class="tt-found">{"".join(out)}</div>' if out else '<p class="tt-small">고른 조건에 맞는 샘플이 없어요.</p>', [(s.path, s.kind) for s, _, _ in rows]


def do_gen_status():
    if gen_health():
        return "🟢 준비됐어요", gr.update(visible=True)
    return ("🔴 아직 쓸 수 없어요. PC에서 `install_gen.bat`으로 한 번 설치하고 `start_gen.bat`을 켠 뒤 이 탭을 다시 누르면 입력 칸이 나옵니다. "
            "NVIDIA 그래픽카드(메모리 6GB 이상)가 필요해요."), gr.update(visible=False)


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


@job("트랙 분리")
def do_gen_auto(path, progress=gr.Progress()):
    if not path:
        raise gr.Error("먼저 곡을 만들어 주세요.")
    return [gr.update(value=path)] + do_separate(path, "auto", progress=progress) + [gr.Tabs(selected=1)]


def _app_now(state, voices) -> dict:
    """AI가 답할 때 볼 지금 상태: 박자, 걸어 둔 효과, 바꾼 악기."""
    out, kept = {}, session.values(state["dir"], state["stems"])
    score = load_score(state["stems"], state["dir"])
    if score and len(score.get("beats") or []) > 3:
        meter = score.get("meter") or 4
        out = {"meter": f"{meter}/4", "bars": math.ceil((len(score["beats"]) - (score.get("bar") or 0)) / meter)}
    fx = {k: [n for n, ks in (("울림", ["verb"]), ("메아리", ["echo"]), ("컴프레서", ["thr", "make"]), ("음색", ["cut", "low", "mid", "high"])) if any((v["fx"] or {}).get(x) for x in ks)] for k, v in kept.items()}
    used = {k: voices.get(u, "악기") for k, u in _voices(state).items()}
    return {**out, "effects_on": {k: v for k, v in fx.items() if v}, "played_by": used}


def _chat_ctx(state, gen_path, edit_vals, controls) -> dict:
    ctx = {"tracks": list((state or {}).get("stems", {})), "generate_ready": bool(gen_path),
           "recent_jobs": [_job_label(n) for n in recent_jobs(8)]}
    if state and state.get("stems"):
        ctx["open_job"] = _job_label(Path(state["dir"]).name)
        ctx["labels"] = {n: _short(n, _names(state)) for n in state["stems"]}
        ctx["current"] = _current(state, *edit_vals, controls)
        if "bpm" in state:
            ctx["song"] = {"bpm": state["bpm"], "key": state["key"]}
        if state.get("stats"):
            ctx["plan"] = {s.name: ("따로" if s.keep else "합침") for s in state["stats"]}
        ctx["voices"] = {k: n for _, ks in shown(_voices(state).values(), sounds.names(state["dir"])) for k, n in ks.items()}
        ctx["fx"] = {k: v["fx"] or {} for k, v in session.values(state["dir"], state["stems"]).items()}
        ctx["app"] = _app_now(state, ctx["voices"])
    return ctx


def _say(history, user, bot):
    return (history or []) + [{"role": "user", "content": user}, {"role": "assistant", "content": bot}]


CHAT_SAYS = ["다른 트랙에 섞인 보컬 찾아서 옮겨 줘", "보컬이 묻혀", "1분으로 줄여 줘", "뭐 할 수 있어?"]  # 누르면 그대로 보낸다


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
        if src_path and not ctx["tracks"]:
            ctx["new_upload"] = Path(src_path).stem
        if new_src:  # 앞 곡의 BPM·구성을 새 곡의 것으로 알려 주지 않게
            ctx.pop("song", None)
            ctx.pop("plan", None)
            ctx["new_upload"] = Path(new_src).stem  # 새로 올렸지만 아직 나누지 않은 곡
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
            path, name = _pick(state, "원본" if act["analyze"]["track"] == "원본" else _label(act["analyze"]["track"], _names(state)))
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
                score = load_score(state["stems"], state["dir"]) if state and state.get("stems") else None
                if score and name in state["stems"]:  # 화면에 보이는 음표와 같은 것으로 답한다
                    notes_sum = summarize(sorted(notes_by_track(score).get(name, [])), _label(name, _names(state)))
                else:
                    notes_sum = transcribe(path, Path((state or {}).get("dir") or OUTPUT_ROOT) / "notes", name=name,
                                           bpm=song_bpm)["summary"]
            except Exception as e:
                notes_sum = f"- 음표 분석을 못 했어요: {e}"
        return _say(history, msg, chat_format(name, items, r, fx, inst, plan, notes_sum)), {}, "", *_hide2()
    if a in ("edit", "do") and not (state and state.get("stems")):
        return _say(history, msg, "먼저 곡을 분리하거나 트랙을 불러와 주세요."), {}, "", *_hide2()
    if a == "separate" and not (new_src or (state or {}).get("raw") or (state or {}).get("source")):
        if state and state.get("stems"):
            return _say(history, msg, "지금 열린 작업은 이미 나뉜 트랙만 있어서 처음부터 다시 나눌 수 없어요. 한 트랙을 더 나누려면 편집 화면의 "
                                      "'나누기'를 쓰거나, 원본 음원을 '곡 열기'에 올린 뒤 다시 말해 주세요."), {}, "", *_hide2()
    if a == "separate" and not (src_path or (state or {}).get("raw") or (state or {}).get("source")):
        return _say(history, msg, "분리할 음원을 먼저 올리거나 링크를 불러와 주세요."), {}, "", *_hide2()
    if a == "edit":
        shown, now = dict(act["edit"]), {**ctx["current"], "normalize": edit_vals[6]}
        if "normalize" in shown:
            shown["normalize"] = LEVELS[0 if shown["normalize"] else 1]  # do_ai_apply가 넣는 값
        if not chat_changes(shown, now):  # 적용해도 달라질 것이 없다
            return _say(history, msg, "이미 그 값이라 바꿀 것이 없어요."), {}, "", *_hide2()
        text, act = chat_describe({**act, "edit": shown}, ctx["labels"], now), {**act, "dir": Path(state["dir"]).name}
    elif a == "do":
        act = {**act, "dir": Path(state["dir"]).name, "lines": do_lines(act["do"], ctx["labels"], ctx["current"])}
        if act.get("auto"):  # 재고 고치는 일은 되돌릴 수 있으니 시키면 바로 한다(do_chat_auto)
            return _say(history, msg, (act["reply"].replace("적용을 누르면 반영돼요.", "").strip() or "살펴볼게요.") + "\n\n" + "\n".join(f"⏳ {_plain(x)}  " for x in act["lines"])), act, "", *_hide2()
        if act["now"]:  # 듣기·보기·되돌리기는 묻지 않고 바로 한다
            return _say(history, msg, act["reply"].replace("적용을 누르면 반영돼요.", "").strip() or "네."), act, "", *_hide2()
        text = chat_describe(act, ctx["labels"], ctx["current"])
    else:
        text = chat_describe(act, ctx.get("labels"))
    tail = "" if "적용" in act["reply"] else "\n\n**적용**을 누르면 반영돼요."
    text = (act["reply"] + "\n\n" if act["reply"] else "") + text + tail
    return _say(history, msg, text), act, "", gr.update(visible=True), gr.update(visible=True)


def do_chat_todo(act):
    """화면이 할 일을 숨은 칸에 적는다. 바로 할 일(now)이거나 적용을 누른 것(todo)일 때만."""
    steps = (act or {}).get("todo") or ((act or {}).get("do") if (act or {}).get("now") else None)
    if not steps:
        return gr.skip(), gr.skip()
    return json.dumps({"n": time.time_ns(), "dir": act.get("dir"), "steps": steps, "lines": act.get("lines", [])}, ensure_ascii=False), {}


def _ended(ask: str, ok: bool) -> str:
    """화면이 보낸 편집 명령 하나가 끝났음을 그 번호로 알린다."""
    try:
        return json.dumps({"n": json.loads(ask)["n"], "ok": ok})
    except (ValueError, KeyError, TypeError):
        return ""


def do_chat_said(said, history):
    """화면이 한 일의 결과를 대화에 적는다."""
    try:
        rows = [(str(r["line"]), str(r.get("err") or "")) for r in json.loads(said)["done"]]
    except (ValueError, KeyError, TypeError):
        return gr.skip()
    text = "\n".join(f"{'⚠️' if e else '✅'} {_plain(x)}" + (f" — {_plain(e)}" if e else "") + "  " for x, e in rows)
    return (history or []) + [{"role": "assistant", "content": text}]


def do_chat_cancel(history):
    return (history or []) + [{"role": "assistant", "content": "취소했어요."}], {}, *_hide2()


N_EDIT = MAX_TRACKS * 4 + 8
N_PLAN = 7  # _plan_updates가 돌려주는 개수


def _task(state, step, line, out, progress):
    """AI에게 맡긴 일 하나(tasks.py) → (대화에 더할 글, 화면에 보낼 값)."""
    from . import tasks
    from .mega import ModelError
    label, say = lambda k: _short(k, _names(state)), lambda f, m: progress(f, desc=m)  # noqa: E731
    clips, steps = [], 1
    try:
        with _note_lock(state), _note_lock.long(state):
            if step["cmd"] == "give":
                if pick_device("auto") == "cuda":
                    unload_model()
                rows = tasks.give(state["stems"], state["dir"], step["from"] or None, step["to"], label, say)
            elif step["cmd"] == "polish":
                rows, clips, steps = tasks.polish(state["stems"], state["dir"], step.get("tracks"), label, say)
            elif step["cmd"] == "shorten":
                rows, _ = tasks.shorten(state["stems"], state["dir"], step["seconds"], say)
            else:
                kept = session.values(state["dir"], state["stems"])
                now = Session(_sources(state), {k: TrackSettings(gain_db=v["gain"], pan=v["pan"], mute=v["mute"], solo=v["solo"]) for k, v in kept.items()}, **_shape(state))
                arrays, sr = now.load()
                heard = {k: apply_track(arrays[k], now.settings[k]) for k in active_tracks(now.settings)}
                if not heard:
                    raise ValueError("들리는 트랙이 없어요. 끈 트랙을 켜고 다시 말해 주세요.")
                rows, clips, steps = tasks.balance(state["stems"], state["dir"], heard, sr, step["want"], step["how"] == "fix", label, say)
    except (ValueError, ModelError) as e:
        return [{"role": "assistant", "content": f"⚠️ {_plain(line)} — {_plain(str(e))}"}], out
    finally:
        free_gpu()
    changed = step["cmd"] in ("give", "shorten") or steps > 0
    text = f"{'✅' if changed else '🔎'} {_plain(line)}\n" + "\n".join(f"- {_plain(r)}" for r in rows) + ("\n\n마음에 들지 않으면 \"" + ("되돌려" if steps < 2 else f"{steps}번 되돌려") + "\"라고 하세요." if changed else "")
    more = [{"role": "assistant", "content": {"path": str(p), "alt_text": t}} for p, t in zip(clips, ("고치기 전", "고친 뒤"))]
    if more:
        more = [{"role": "assistant", "content": "고치기 전 (크기를 맞춰 견주기)"}, more[0], {"role": "assistant", "content": "고친 뒤"}, more[1]]
    return [{"role": "assistant", "content": text}, *more], _after_load(state) + _plan_updates(state) if changed else out


def do_chat_auto(act, history, state, src_path, progress=gr.Progress()):
    """맡긴 일이면 적용을 기다리지 않고 바로 한다. 아니면 화면을 그대로 둔다."""
    if not (act or {}).get("auto"):
        return [gr.skip()] * (4 + N_EDIT + 2 + MAX_TRACKS * 5 + N_PLAN + 10 + 2)
    return do_chat_apply(act, history, state, src_path, progress=progress) + [str(time.time_ns())]


@job("AI 지시 실행")
def do_chat_apply(act, history, state, src_path, progress=gr.Progress()):
    no_edit = [gr.update()] * N_EDIT
    no_plan = [state] + [gr.update()] * (1 + MAX_TRACKS * 5 + N_PLAN)
    no_gen = [gr.update()] * 2 + [gr.update()] * 8
    head = lambda h: [h, {}, *_hide2()]  # noqa: E731
    if not act:
        return head(history) + no_edit + no_plan + no_gen + [gr.update()]
    a = act["action"]
    try:
        if a == "edit":
            if act.get("dir") and act["dir"] != Path((state or {}).get("dir") or "").name:
                raise gr.Error("제안한 뒤에 다른 곡을 열어서 적용하지 않았어요. 이 곡에서 다시 말해 주세요.")
            ups = do_ai_apply(state, act["edit"])
            h = history + [{"role": "assistant", "content": "✅ 적용했어요. 편집 화면에서 ▶ 재생을 누르면 볼륨이 바뀐 소리가 들려요. 구간·페이드·피치·템포는 '내보내기'를 누를 때 반영돼요."}]
            return head(h) + ups + no_plan + no_gen + [gr.Tabs(selected=1)]
        if a == "do":
            if act["dir"] != Path((state or {}).get("dir") or "").name:
                raise gr.Error("제안한 뒤에 다른 곡을 열어서 하지 않았어요. 이 곡에서 다시 말해 주세요.")
            fmt, out, todo, lines, h = next((s["format"] for s in act["do"] if "format" in s), None), None, [], [], history
            for s, line in zip(act["do"], act["lines"]):
                if s["cmd"] in TASKS:
                    got, out = _task(state, s, line, out, progress)
                    h = h + got
                    if got[0]["content"].startswith("⚠️"):
                        todo = []
                        break
                elif s["cmd"] == "split":  # 트랙 구성이 바뀌는 일은 여기서 하고, 나머지는 새 화면이 이어서 한다
                    which = _label(s["track"], _names(state))
                    try:
                        out = do_join(state, which) if s["way"] == "join" else do_cut(state, which, {"lines": CUT_WAYS[4], "ai": CUT_WAYS[3], "similar": CUT_WAYS[0], "roles": CUT_WAYS[1]}[s["way"]], progress=progress)
                    except gr.Error as e:  # 앞서 된 일은 화면에 남기고, 뒤의 일은 하지 않는다
                        h, todo = h + [{"role": "assistant", "content": f"⚠️ {_plain(line)} — {_plain(e.message)}"}], []
                        break
                    state = out[0]
                    h = h + [{"role": "assistant", "content": f"✅ {_plain(line)}"}]
                else:
                    todo.append(s)
                    lines.append(line)
            left = {"todo": todo, "lines": lines, "dir": act["dir"]} if todo else {}
            return [h, left, *_hide2()] + (do_ai_apply(state, {"format": fmt}) if fmt else no_edit) + (list(out) if out else [state] + no_plan[1:]) + no_gen + [gr.update()]
        if a == "separate":
            s = act["separate"]
            new_src = _new_upload(state, src_path)
            src = new_src or (state or {}).get("source") or src_path
            again = not new_src and state and state.get("raw")  # 이미 찾아 둔 소리가 있으면 구성만 바꾼다(다시 연 작업도)
            out = None if again else do_separate(src, "auto", progress=progress, notes=False)
            st = state if again else out[0]
            note = ""
            if again and not s["keep"]:
                out = do_replan(st, [x.name for x in load_stats(st["raw"]) if x.keep])
                st = out[0]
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
            _notes_first(st, Step(progress, "노트 만들기"))
            h = history + [{"role": "assistant", "content": f"✅ 분리했어요: {', '.join(_label(n) for n in st['stems'])}{note}"}]
            return head(h) + no_edit + out + no_gen + [gr.Tabs(selected=1)]
        if a == "open":
            name = next((n for n in recent_jobs(8) if _job_label(n) == act["open"]["job"]), None)
            out = do_reopen(name, src_path, progress)
            h = history + [{"role": "assistant", "content": f"✅ 열었어요: {act['open']['job']} · 트랙 {len(out[0]['stems'])}개 ({', '.join(_short(n, _names(out[0])) for n in out[0]['stems'])})"}]
            return head(h) + no_edit + out + no_gen + [gr.Tabs(selected=1)]
        if a == "generate":
            g = act["generate"]
            lang = next((k for k, v in GEN_LANGS.items() if v == g["language"]), "한국어")
            key = g["key"] if g["key"] in GEN_KEYS else "자동"
            path, md = do_generate(g["caption"], g["lyrics"], g["duration"], g["bpm"], key, lang, 8, False, progress)
            h = history + [{"role": "assistant", "content": "✅ 곡을 만들었어요. 추가 기능 탭에서 들어 보고 '바로 자동 분리하기'를 누를 수 있어요."}]
            fields = [gr.update(value=v) for v in (g["caption"], g["lyrics"], g["duration"], g["bpm"], key, lang)] + [gr.update()] * 2
            return head(h) + no_edit + no_plan + [path, md] + fields + [gr.Tabs(selected=2)]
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
    try:
        infos, vecs = load_index(folder.strip().strip('"'), OUTPUT_ROOT)
    except SamplesUnavailable as exc:
        raise gr.Error(str(exc)) from exc
    if not infos:
        raise gr.Error("먼저 샘플 폴더를 색인해 주세요.")
    return infos, vecs


PLACE_JS = "() => JSON.stringify({ ...(window.ttPlace && window.ttPlace()), n: Date.now() })"  # 누른 순간 악보의 상태
KINDS = [("모두", ""), ("루프", "loop"), ("한 번 소리", "one-shot")]


def _only(infos, vecs, role, sort):
    """고른 역할·종류의 샘플만."""
    keep = [i for i, s in enumerate(infos) if (not role or s.role == role) and (not sort or s.kind == sort)]
    return [infos[i] for i in keep], vecs[keep]


@job("샘플 찾기")
def do_search(state, folder, ask, top_n, role="", sort=""):
    """ask(score.js의 ttPlace): {"dir", "tracks": 악보에서 고른 트랙, "loop": [시작, 끝] 또는 없음} → [찾은 목록, 파일들, 무엇을 듣고 찾았는지]"""
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    infos, vecs = _only(*_index_or_error(folder), role, sort)
    picked, loop = _chosen(state, ask)
    start, end = loop or (0., None)
    path, name = (_file(state, picked[0]), picked[0]) if picked else (_song_path(state), "원본")
    try:
        res = search(path, infos, vecs, start=start, end=end, top_n=int(top_n)) if infos else []
    except SamplesUnavailable as e:
        raise gr.Error(str(e))
    what = _label(name, _names(state)) if picked else "원곡"
    return *_found_list([(s, sc, "소리 유사도") for s, sc in res]), f"**{what}** " + (f"{start // 60:.0f}:{start % 60:04.1f}~{end // 60:.0f}:{end % 60:04.1f}" if end else "전체") + "와 소리가 비슷한 차례예요."


@job("샘플 추천")
def do_recommend(state, folder, role="", sort=""):
    if not state or not state.get("stems"):
        raise gr.Error("트랙을 먼저 분리하거나 불러와 주세요.")
    infos, vecs = _only(*_index_or_error(folder), role, sort)
    bpm, key = _song_info(state)
    present = {STEM_ROLE[k] for k in map(kind, state["stems"]) if k in STEM_ROLE}
    try:
        recs = recommend(bpm, key, present, infos, vecs, song_clip=state.get("source")) if infos else []
    except SamplesUnavailable as e:
        raise gr.Error(str(e))
    head = f"곡 {f'{bpm:g}' if bpm else '?'}BPM · 키 {key or '?'} · 곡에 있는 역할: {', '.join(ROLES[r][0] for r in present) or '없음'}"
    return *_found_list([(c["sample"], c["score"], c["reason"]) for c in recs]), head, state


def _found_one(found, ask):
    """화면이 누른 줄 → (파일, 명령). 찾은 목록에 있는 파일만 연다."""
    try:
        want = json.loads(ask)
        i = int(want["i"])
        if not 0 <= i < len(found or []):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise gr.Error("목록이 바뀌었어요. 다시 찾아 주세요.")
    path, want["once"] = found[i][0], found[i][1] != "loop"
    if not os.path.isfile(path):
        raise gr.Error("샘플 파일이 없어졌어요. 색인을 갱신해 주세요.")
    return path, want


def do_hear_sample(found, ask):
    return _preview(_found_one(found, ask)[0])


def do_put_sample(state, found, ask, *controls):
    """찾은 샘플을 새 트랙으로 넣는다. 루프는 박자와 조에 맞추고, 한 번 소리는 재생 위치에 그대로 한 번."""
    path, want = _found_one(found, ask)
    if want.get("dir") != Path((state or {}).get("dir", "")).name:
        raise gr.Error("곡이 바뀌었어요. 다시 찾아 주세요.")
    return do_loop(state, path, json.dumps(want), *controls)


def build() -> gr.Blocks:
    with gr.Blocks(title="TrackTool", analytics_enabled=False) as demo:
        state = gr.State({})
        gr.Markdown(f"# 🎚️ TrackTool <small>v{__version__}</small>")
        status = gr.Markdown("", elem_id="tt-status")
        job_bar = gr.HTML("", elem_id="tt-jobs")
        job_seen = gr.State(-1)
        with gr.Accordion("🤖 AI에게 말로 시키기 (내 PC의 로컬 AI)", open=False, elem_id="tt-ai"):
            chat_status = gr.Markdown()
            chat = gr.Chatbot(height=280, label="AI 대화", show_label=False, elem_id="tt-chat", buttons=["copy"],
                              placeholder="예: 신스에 섞인 보컬을 보컬 트랙으로 옮겨 줘 · 드럼이 너무 약해 · 알아서 다듬어 줘 · 5마디부터 8마디까지 빼 줘")
            with gr.Row():  # 바뀔 내용 바로 아래
                chat_apply = gr.Button("적용", variant="primary", visible=False, elem_id="tt-chat-apply")
                chat_cancel = gr.Button("취소", visible=False, elem_id="tt-chat-cancel")
            with gr.Row():
                chat_box = gr.Textbox(show_label=False, elem_id="tt-chat-box", placeholder="여기에 지시를 쓰고 Enter", scale=6)
                chat_send = gr.Button("보내기", scale=1)
            with gr.Row():
                chat_says = [gr.Button(x, size="sm", min_width=120, elem_classes="tt-say") for x in CHAT_SAYS]
            chat_pending = gr.State({})
            ai_do = gr.Textbox("", show_label=False, elem_id="tt-ai-do", container=False)
            ai_ran = gr.Textbox("", show_label=False, elem_id="tt-ai-ran", container=False)
            ai_end = gr.Textbox("", show_label=False, elem_id="tt-ai-end", container=False)
            ai_said = gr.Textbox("", show_label=False, elem_id="tt-ai-said", container=False)

        with gr.Tabs() as tabs:
            with gr.Tab("1. 곡 열기", id=0, elem_id="tt-open"):
                with gr.Row(elem_classes="tt-otop"):
                    with gr.Column(min_width=260):
                        src = gr.Audio(label="파일을 끌어 놓거나 눌러서 고르기 · WAV·FLAC·MP3·M4A", type="filepath", sources=["upload"],
                                       buttons=["download"], elem_classes="tt-drop")
                    with gr.Column(min_width=260):
                        with gr.Row(elem_classes="tt-link"):
                            url = gr.Textbox(label="또는 링크 (유튜브·사운드클라우드·오디오 주소)", placeholder="https://…", scale=3, min_width=160)
                            url_btn = gr.Button("불러오기", scale=1, min_width=96)
                        gr.Markdown(NOTICE, elem_classes="tt-small")
                        src_info = gr.Markdown()
                way = gr.Radio([(WAY_CARDS[w], w) for w in (WAYS[1], WAYS[0], WAYS[2])], value=WAYS[0], label="나누는 방법", elem_classes="tt-cards")
                with gr.Row(elem_classes="tt-go"):
                    gr.Markdown("시간은 NVIDIA 그래픽카드(RTX 2070 SUPER)에서 잰 값이에요. 그래픽카드가 없으면 최고 품질은 고를 수 없고 늘 빠르게 나누며, 곡 길이의 몇 배가 걸려요."
                                + ("" if has_model() else " **누르면 먼저 분리 모델 1.4GB를 인터넷에서 받습니다(처음 한 번).**")
                                + ("" if has_weights() else " 최고 품질을 처음 고르면 모델 4.1GB를 더 받습니다."), elem_classes="tt-small")
                    sep_btn = gr.Button("트랙으로 나누기", variant="primary", scale=0, min_width=200)
                jobs_html = gr.HTML('<p class="tt-small">최근 작업을 읽는 중…</p>', elem_id="tt-joblist")  # 아래 demo.load가 채운다
                job_pick = gr.Textbox("", show_label=False, elem_id="tt-job-pick", container=False)
                job_del = gr.Textbox("", show_label=False, elem_id="tt-job-del", container=False)
                recent = gr.Dropdown([], label="최근 작업", elem_id="tt-recent")
                with gr.Row(elem_classes="tt-go"):
                    gr.Markdown("줄을 두 번 누르거나 ⋯에서 열 수도 있어요.", elem_classes="tt-small")
                    reopen_btn = gr.Button("열기", variant="primary", scale=0, min_width=160, elem_id="tt-reopen")
                gr.HTML(BELL)  # 목록 위에 두면 목록이 밀려 줄의 메뉴가 진행 막대에 가린다
                del_names = gr.State([])
                with gr.Column(visible=False, elem_classes="tt-sure") as del_sure:
                    del_ask = gr.Markdown()
                    with gr.Row():
                        del_yes = gr.Button("네, 지우기", variant="stop")
                        del_no = gr.Button("그만두기")
                    gr.Markdown("나눈 트랙, 음표, 내보낸 파일까지 그 작업 폴더가 모두 지워져요. 링크로 받은 원곡 파일은 남아요.", elem_classes="tt-small")
                del_note = gr.Markdown()
                with gr.Accordion("여러 작업 한꺼번에 지우기", open=False) as del_box:
                    del_pick = gr.CheckboxGroup([], label="지울 작업 (여러 개 가능)", elem_id="tt-del-pick")
                    del_btn = gr.Button("고른 작업 지우기")
                with gr.Accordion("이미 나뉜 트랙 파일로 시작하기", open=False):
                    stem_files = gr.File(file_count="multiple", file_types=["audio"], label="트랙 파일들 (WAV·FLAC·MP3 여러 개)")
                    load_btn = gr.Button("이 트랙들로 시작")
                with gr.Accordion("고급", open=False):
                    device = gr.Dropdown([("자동 (추천)", "auto"), ("CPU (느림)", "cpu"), ("NVIDIA 그래픽카드", "cuda")],
                                         value="auto", label="연산 장치")

            with gr.Tab("2. 편집", id=1):
                score_box = gr.HTML(EMPTY)
                note_ask = gr.Textbox("", show_label=False, elem_id="tt-note-ask", container=False)
                merge_ask = gr.Textbox("", show_label=False, elem_id="tt-merge-ask", container=False)
                mix_ask = gr.Textbox("", show_label=False, elem_id="tt-mix-ask", container=False)
                mix_out = gr.Textbox("", show_label=False, elem_id="tt-mix-out", container=False)
                sheet_ask = gr.Textbox("", show_label=False, elem_id="tt-sheet-ask", container=False)
                sheet_out = gr.Textbox("", show_label=False, elem_id="tt-sheet-out", container=False)
                hear_ask = gr.Textbox("", show_label=False, elem_id="tt-hear-ask", container=False)
                hear_out = gr.Textbox("", show_label=False, elem_id="tt-hear-out", container=False)
                save_ask = gr.Textbox("", show_label=False, elem_id="tt-save-ask", container=False)
                save_out = gr.Textbox("", show_label=False, elem_id="tt-save-out", container=False)
                midi_file = gr.File(show_label=False, file_types=[".mid", ".midi"], type="filepath", elem_id="tt-midi", container=False)
                loop_ask = gr.Textbox("", show_label=False, elem_id="tt-loop-ask", container=False)
                loop_file = gr.File(show_label=False, file_types=["audio"], type="filepath", elem_id="tt-loop", container=False)
                own_file = gr.File(show_label=False, file_types=["audio"], type="filepath", elem_id="tt-own", container=False)
                pick_ask = gr.Textbox("", show_label=False, elem_id="tt-pick-ask", container=False)
                rows, controls = [], []
                with gr.Column(elem_id="tt-knobs"):  # 화면에는 안 보인다. 노트 왼쪽과 조정 칸(score.js)이 이 값을 읽고 쓴다
                    for i in range(MAX_TRACKS):
                        with gr.Group(visible=False) as g:
                            gain = gr.Slider(-30, 12, value=0, step=0.5, label="볼륨 (dB)", elem_id=f"tt-gain-{i}")
                            pan = gr.Slider(-1, 1, value=0, step=0.05, label="좌우", elem_id=f"tt-pan-{i}")
                            mute = gr.Checkbox(label="끄기", elem_id=f"tt-mute-{i}")
                            solo = gr.Checkbox(label="이것만", elem_id=f"tt-solo-{i}")
                        rows.append(g)
                        controls += [gain, pan, mute, solo]
                with gr.Column(visible=False, elem_id="tt-panels") as panels, gr.Tabs():
                    with gr.Tab("나누기", render_children=True):
                        gr.Markdown("### 어떤 악기를 따로 둘까요?")
                        no_plan = gr.Markdown("이 작업에는 원곡 분석 자료가 없어서 악기 구성을 바꿀 수 없어요. 아래 '고른 트랙만 다시 분리하기'는 됩니다.", visible=False)
                        preset = gr.Radio(PRESETS, label="빠른 선택", visible=False)
                        keep_box = gr.CheckboxGroup([], label="따로 둘 트랙 (체크 안 한 소리는 '나머지'에 들어감)", visible=False, elem_id="tt-keep")
                        keep_note = gr.Markdown(elem_id="tt-keepnote")
                        replan_btn = gr.Button("이 구성으로 다시 만들기", visible=False, elem_id="tt-replan")
                        with gr.Column(visible=False, elem_classes="tt-sure") as replan_sure:
                            replan_ask, replan_for = gr.Markdown(elem_id="tt-replanask"), gr.State("")
                            with gr.Row():
                                replan_yes = gr.Button("네, 다시 만들기", variant="stop", elem_id="tt-replanyes")
                                replan_no = gr.Button("그만두기", elem_id="tt-replanno")
                        with gr.Accordion("왜 이렇게 나눴나요?", open=False):
                            plan_md = gr.Markdown()
                        gr.Markdown("### 고른 트랙만 다시 분리하기·더 나누기 (시험 기능)")
                        cut_from = gr.Dropdown([], label="나눌 트랙", elem_id="tt-cut")
                        cut_way = gr.Radio([CUT_WAYS[4], CUT_WAYS[3], *CUT_WAYS[:3]], value=CUT_WAYS[4], label="나누는 방법")
                        cut_help = gr.Markdown(CUT_HELP[CUT_WAYS[4]])
                        cut_n = gr.Slider(2, MAX_LAYERS, value=3, step=1, label="몇 겹으로", visible=False)
                        with gr.Row(elem_classes="tt-stack", visible=False) as cut_ex:
                            ex_want = gr.Textbox("", label="뽑을 소리 예시 (예: 0:05-0:12)", elem_id="tt-ex-want")
                            ex_other = gr.Textbox("", label="다른 소리 예시 (없어도 됨)", elem_id="tt-ex-other")
                        with gr.Row(elem_classes="tt-stack"):
                            cut_btn = gr.Button("나누기", variant="primary")
                            join_btn = gr.Button("↩ 나뉜 조각 합치기")
                    with gr.Tab("곡 정보", render_children=True):
                        gr.Markdown("고른 트랙을 봐요. 고른 것이 없으면 원곡을 봐요.", elem_classes="tt-small")
                        with_cls = gr.Checkbox(False, label="악기도 추정하기 (처음 한 번 약 350MB 모델 다운로드)")
                        an_btn = gr.Button("빠르기·조·크기·효과 알아보기", variant="primary", elem_id="tt-info-go")
                        an_ask = gr.Textbox("", show_label=False, elem_id="tt-info-ask", container=False)
                        an_title = gr.Markdown(elem_id="tt-info-title")
                        an_cards = gr.HTML("", elem_id="tt-info")
                        with gr.Accordion("자세히", open=False), gr.Row(elem_classes="tt-stack"):
                            an_md = gr.Markdown()
                            in_md = gr.Markdown()
                        spec_img = gr.Image(label="스펙트로그램 (시간에 따른 소리의 높낮이)", type="filepath", buttons=["download", "fullscreen"], visible=False)
                    with gr.Tab("샘플", render_children=True):
                        with gr.Accordion("내 샘플 폴더", open=not last_folder(OUTPUT_ROOT)):
                            gr.Markdown("샘플이 든 폴더를 한 번 색인하면 소리로 찾을 수 있어요(처음 한 번 음악 모델 약 800MB 다운로드). 샘플을 더 넣었으면 다시 눌러 갱신하세요.")
                            with gr.Row(elem_classes="tt-stack"):
                                folder = gr.Textbox(lambda: last_folder(OUTPUT_ROOT), label="샘플 폴더 경로", placeholder=r"D:\Samples", scale=4, elem_id="tt-smp-folder")
                                idx_btn = gr.Button("색인 만들기·갱신", scale=1)
                            idx_msg = gr.Markdown()
                        with gr.Row(elem_classes="tt-stack"):
                            s_role = gr.Dropdown([("모두", "")] + [(v[0], k) for k, v in ROLES.items()], value="", label="악기")
                            s_kind = gr.Radio(KINDS, value="", label="종류")
                            top_n = gr.Slider(3, 30, value=10, step=1, label="개수")
                        gr.Markdown("고른 트랙의 소리로 찾아요. 고른 것이 없으면 원곡 전체로, ⟲ 반복을 켜 두었으면 그 구간만 듣고 찾아요.", elem_classes="tt-small")
                        with gr.Row(elem_classes="tt-stack"):
                            srch_btn = gr.Button("고른 트랙과 비슷한 샘플", variant="primary", elem_id="tt-smp-search")
                            rec_btn = gr.Button("곡에 어울리는 샘플", variant="primary", elem_id="tt-smp-recommend")
                        s_head = gr.Markdown(elem_id="tt-smp-head")
                        s_list = gr.HTML("", elem_id="tt-found")
                        s_audio = gr.Audio(type="filepath", interactive=False, autoplay=True, buttons=["download"], label="듣기", elem_id="tt-smp-audio")
                        found = gr.State([])
                        s_span = gr.Textbox("", show_label=False, elem_id="tt-smp-span", container=False)
                        s_hear = gr.Textbox("", show_label=False, elem_id="tt-smp-hear", container=False)
                        s_put = gr.Textbox("", show_label=False, elem_id="tt-smp-put", container=False)
                    with gr.Tab("내보내기", render_children=True) as exp_tab:
                        with gr.Row(elem_classes="tt-stack"):
                            with gr.Column(scale=1, min_width=280):
                                gr.Markdown("**무엇을 만들까요** — 완성본은 늘 만들어요")
                                stems_too = gr.Checkbox(True, label="트랙별 파일도")
                                midi = gr.Checkbox(True, label="음표도 (MIDI·악보·CSV)")
                                daw = gr.Checkbox(True, label="DAW 프로젝트도 (Bitwig·Studio One·Cubase 14+)")
                            with gr.Column(scale=2, min_width=320):
                                fmt = gr.Dropdown([("WAV 24비트", "wav"), ("WAV 16비트", "wav16"), ("FLAC", "flac"), ("MP3", "mp3")], value="wav", label="형식")
                                loud = gr.Radio(LEVELS, value=LEVELS[0], label="완성본 음량")
                                with gr.Row():
                                    start = gr.Number(0, label="시작 (초)", elem_id="tt-start", min_width=120)
                                    end = gr.Number(0, label="끝 (초, 0이면 끝까지)", elem_id="tt-end", min_width=120)
                                with gr.Row():
                                    span_btn = gr.Button("⟲ 반복 구간만", min_width=120, elem_id="tt-span")
                                    whole_btn = gr.Button("곡 전체", min_width=120, elem_id="tt-whole")
                                    span_on = gr.Textbox(visible=False)
                        with gr.Accordion("바꿔서 내보내기 — 페이드·피치·빠르기", open=False):
                            with gr.Row():
                                fade_in = gr.Number(0, label="페이드 인 (초)")
                                fade_out = gr.Number(0, label="페이드 아웃 (초)")
                            with gr.Row(elem_classes="tt-stack"):
                                semitones = gr.Slider(-12, 12, value=0, step=1, label="피치 (반음)")
                                tempo = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="템포 배율")
                        with gr.Accordion("음색 다듬기", open=False):
                            rm_ref = gr.File(label="참고 곡: 이 곡의 저음·고음 균형에 가깝게 맞춰요 (없어도 됨)", file_types=["audio"], type="filepath")
                            rm_clear = gr.Slider(0, 4, value=0, step=0.5, label="보컬 또렷하게: 보컬이 나올 때 반주를 비켜 주는 정도 (dB)")
                        exp_plan = gr.Markdown("", elem_id="tt-expplan")
                        exp_btn = gr.Button("내보내기", variant="primary", elem_id="tt-export")
                        gr.HTML(BELL)
                        exp_play = gr.HTML("")
                        exp_md = gr.Markdown("")
                        exp_files = gr.File(label="받기", file_count="multiple", visible=False)

            with gr.Tab("3. 추가 기능", id=2):
                gr.Markdown("따로 준비해야 쓸 수 있는 기능이에요. 준비하지 않아도 1·2번은 모두 됩니다.")
                with gr.Accordion("🎵 곡 만들기 — 스타일과 가사로 새 곡 생성 (ACE-Step 1.5)", open=False):
                    gen_status = gr.Markdown()
                    gr.Markdown(GEN_NOTICE, elem_classes="tt-small")
                    with gr.Column(visible=False) as gen_box:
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
                        gen_auto = gr.Button("이 곡을 트랙으로 나누기")

        track_outputs = []
        for i, g in enumerate(rows):
            track_outputs += [g] + controls[i * 4: i * 4 + 4]
        plan_outputs = [state, status] + track_outputs + [plan_md, keep_box, replan_btn, preset, cut_from, no_plan, panels]
        to_edit = lambda: gr.Tabs(selected=1)  # noqa: E731

        kept_fields = [start, end, fade_in, fade_out, semitones, tempo, loud, fmt, rm_clear, stems_too, midi, daw]

        def opens(event, ready=False):
            """곡이 열리거나 트랙이 바뀐 뒤 편집 화면으로 간다. ready: 노트까지 만들고 끝나는 일. 아니면 파형을 먼저 보여 주고 이어서 노트를 만든다."""
            last = event.success(to_edit, None, tabs).then(do_show_score, state, score_box).then(
                do_restore_export, state, kept_fields + [state], show_progress="hidden")
            None if ready else last.then(do_auto_score, state, score_box)

        # 1. 곡 열기
        url_btn.click(do_fetch, [url], [src, src_info])
        opens(sep_btn.click(do_separate, [src, device, way], plan_outputs), ready=True)
        opens(reopen_btn.click(do_reopen, [job_pick, src], plan_outputs), ready=True)
        recent.change(do_job_list, recent, [jobs_html, job_pick], show_progress="hidden")  # 가장 최근 것이 바뀌면(새 곡이 끝나면) 그 곡을 고른다
        job_del.change(do_ask_delete_one, job_del, [del_names, del_ask, del_sure], show_progress="hidden")
        opens(load_btn.click(do_load, [stem_files, src], plan_outputs), ready=True)
        del_box.expand(do_list_jobs, None, del_pick, show_progress="hidden")
        del_btn.click(do_ask_delete, del_pick, [del_names, del_ask, del_sure])
        gr.on([del_no.click, del_pick.input], lambda: gr.update(visible=False), None, del_sure, show_progress="hidden")
        del_yes.click(do_delete_jobs, [state, del_names], [state, status, score_box, panels, del_pick, del_sure, del_note]).then(
            do_job_list, job_pick, [jobs_html, job_pick], show_progress="hidden")
        gr.Timer(1).tick(do_tick, [job_seen], [job_bar, job_seen, recent], queue=False, show_progress="hidden", api_visibility="private")
        # 2. 편집
        noted, merged = note_ask.change(do_note_cmd, [state, note_ask], score_box), merge_ask.change(do_merge, [state, merge_ask] + controls, plan_outputs)
        for ev, ask in ((noted, note_ask), (merged, merge_ask)):  # AI 대화가 시킨 일이 됐는지 화면에 알린다
            ev.success(lambda x: _ended(x, True), ask, ai_end, show_progress="hidden")
            ev.failure(lambda x: _ended(x, False), ask, ai_end, show_progress="hidden")
        opens(merged)
        got_midi = midi_file.upload(do_midi, [state, midi_file] + controls, plan_outputs)
        opens(got_midi)
        got_midi.then(lambda: None, None, midi_file, show_progress="hidden")  # 같은 파일을 또 고를 수 있게 비운다
        got_loop = loop_file.upload(do_loop, [state, loop_file, loop_ask] + controls, plan_outputs)
        opens(got_loop)
        got_loop.then(lambda: None, None, loop_file, show_progress="hidden")
        got_own = own_file.upload(do_own, [state, own_file], score_box)
        got_own.then(lambda: None, None, own_file, show_progress="hidden")
        mix_ask.change(do_mix_tracks, [state, mix_ask], mix_out, show_progress="hidden", concurrency_limit=2)
        sheet_ask.change(do_sheet, [state, sheet_ask], sheet_out, show_progress="hidden", concurrency_limit=2)
        hear_ask.change(do_hear, [state, hear_ask], hear_out, show_progress="hidden", concurrency_limit=2)
        save_ask.change(do_save, [state, save_ask], save_out, show_progress="hidden", concurrency_limit=2)
        gr.on([c.change for c in kept_fields], do_save_export, [state] + kept_fields, None, show_progress="hidden")
        mutes = [c for i, c in enumerate(controls) if i % 4 > 1]
        gr.on([c.change for c in kept_fields + mutes] + [exp_tab.select, score_box.change], do_export_plan, [state] + kept_fields + mutes, exp_plan,
              show_progress="hidden", trigger_mode="always_last")
        span_btn.click(do_span_hint, span_on, None, show_progress="hidden",
                       js="() => { const on = document.querySelector('.tt-score [data-a=loop]')?.getAttribute('aria-pressed') === 'true'; if (on) document.querySelector('.tt-score [data-a=span]').click(); return on ? '1' : ''; }")
        whole_btn.click(lambda: (0, 0), None, [start, end], show_progress="hidden")
        pick_ask.change(do_pick_track, [state, pick_ask], cut_from, show_progress="hidden")
        for c in controls:  # 볼륨을 바꾸면 위 재생기가 새 소리를 받아 온다
            c.change(None, js="() => { window.ttMix && window.ttMix(); }")
        preset.input(do_preset, [state, preset], keep_box)
        gr.on([keep_box.change, plan_md.change], do_keep_note, [state, keep_box], [keep_note, replan_btn], show_progress="hidden", trigger_mode="always_last")
        replan_btn.click(do_ask_replan, state, [replan_sure, replan_ask, replan_for], show_progress="hidden")
        gr.on([replan_no.click, keep_box.change, plan_md.change], lambda: gr.update(visible=False), None, replan_sure, show_progress="hidden")
        opens(replan_yes.click(do_replan_sure, [state, keep_box, replan_for], plan_outputs))
        cut_way.change(do_cut_way, cut_way, [cut_help, cut_n, cut_ex])
        opens(cut_btn.click(do_cut, [state, cut_from, cut_way, cut_n, ex_want, ex_other], plan_outputs))
        opens(join_btn.click(do_join, [state, cut_from], plan_outputs))
        state.change(lambda: ("", "", "", "", gr.update(value=None, visible=False)), None, [an_title, an_cards, an_md, in_md, spec_img], show_progress="hidden")  # 앞 곡의 정보가 새 곡의 것처럼 남지 않게
        an_btn.click(None, None, an_ask, js=PLACE_JS).then(do_analyze, [state, an_ask, with_cls], [an_title, an_cards, an_md, in_md, spec_img])
        edit_fields = [start, end, fade_in, fade_out, semitones, tempo, loud, fmt]
        exp_btn.click(do_export, [state] + edit_fields + [rm_ref, rm_clear, stems_too, midi, daw] + controls, [exp_play, exp_md, exp_files, state])
        # AI 대화
        gen_fields = [g_caption, g_lyrics, g_dur, g_bpm, g_key, g_lang, g_steps, g_think]
        chat_in = [chat_box, chat, state, src, gen_audio] + edit_fields + controls
        chat_outputs = [chat, chat_pending, chat_apply, chat_cancel] + controls + edit_fields + plan_outputs + [gen_audio, gen_info] + gen_fields + [tabs, ai_ran]
        for ev in (chat_send.click, chat_box.submit):
            ev(do_chat_send, chat_in, [chat, chat_pending, chat_box, chat_apply, chat_cancel]).then(do_chat_todo, chat_pending, [ai_do, chat_pending], show_progress="hidden").then(do_chat_auto, [chat_pending, chat, state, src], chat_outputs)
        for b in chat_says:
            b.click(lambda x=b.value: x, None, chat_box, show_progress="hidden").then(do_chat_send, chat_in, [chat, chat_pending, chat_box, chat_apply, chat_cancel]).then(do_chat_todo, chat_pending, [ai_do, chat_pending], show_progress="hidden").then(do_chat_auto, [chat_pending, chat, state, src], chat_outputs)
        chat_apply.click(do_chat_apply, [chat_pending, chat, state, src],
                         [chat, chat_pending, chat_apply, chat_cancel] + controls + edit_fields + plan_outputs
                         + [gen_audio, gen_info] + gen_fields + [tabs]).then(do_show_score, state, score_box).then(
            do_restore_export, state, kept_fields + [state], show_progress="hidden").then(do_auto_score, state, score_box).then(
            do_chat_todo, chat_pending, [ai_do, chat_pending], show_progress="hidden")
        ai_ran.change(do_show_score, state, score_box).then(do_restore_export, state, kept_fields + [state], show_progress="hidden").then(
            do_auto_score, state, score_box).then(do_chat_todo, chat_pending, [ai_do, chat_pending], show_progress="hidden")
        ai_do.change(None, ai_do, None, js="x => { window.ttDo && window.ttDo(x); }")
        ai_said.change(do_chat_said, [ai_said, chat], chat, show_progress="hidden")
        chat_cancel.click(do_chat_cancel, [chat], [chat, chat_pending, chat_apply, chat_cancel])
        demo.load(do_ai_status, None, chat_status)
        demo.load(do_first_list, None, [job_seen, recent, jobs_html], show_progress="hidden")
        # 3. 추가 기능
        gr.on([demo.load, tabs.change], do_gen_status, None, [gen_status, gen_box], show_progress="hidden")
        gen_btn.click(do_generate, gen_fields, [gen_audio, gen_info])
        opens(gen_auto.click(do_gen_auto, [gen_audio], [src] + plan_outputs + [tabs]), ready=True)
        idx_btn.click(do_index, [folder], idx_msg)
        srch_btn.click(None, None, s_span, js=PLACE_JS).then(
            do_search, [state, folder, s_span, top_n, s_role, s_kind], [s_list, found, s_head])
        rec_btn.click(do_recommend, [state, folder, s_role, s_kind], [s_list, found, s_head, state])
        s_hear.change(do_hear_sample, [found, s_hear], s_audio, show_progress="hidden")
        opens(s_put.change(do_put_sample, [state, found, s_put] + controls, plan_outputs))
    return demo


def launch(port: int = 7860, inbrowser: bool = True):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=effects.warm, daemon=True).start()
    _empty_trash()  # 지우다 앱이 꺼졌으면 마저 지운다
    pack.keep_small(OUTPUT_ROOT)
    build().queue().launch(server_name="127.0.0.1", server_port=port, inbrowser=inbrowser,
                           allowed_paths=[str(OUTPUT_ROOT)], css=CSS, head=HEAD, favicon_path=str(ICON), pwa=True)
