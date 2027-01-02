"""실제 로컬 AI(Ollama)에 말로 지시하고 해석과 결과를 확인한다. Ollama가 켜져 있어야 하고 test.bat에는 들어 있지 않다.
   python tests/live_ai.py              # 해석만 (모델: TRACKTOOL_OLLAMA_MODEL, 기본은 앱이 고르는 것)
   python tests/live_ai.py 노래.mp3     # 이어서 실제로 분리·편집·내보내기까지 하고 소리를 잰다
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TRACKTOOL_OUTPUT", tempfile.mkdtemp(prefix="tracktool_live_"))

from tracktool import app  # noqa: E402
from tracktool.ai_chat import interpret  # noqa: E402
from tracktool.ai_edit import ollama_status, pick_model  # noqa: E402
from tracktool.audio_io import load_audio  # noqa: E402

TRACKS = ["drums", "guitar", "bass", "vocals", "other"]


def sep(*keep):
    return lambda a: a["action"] == "separate" and set(a["separate"]["keep"]) == set(keep)


def edit(tracks=None, **top):
    def ok(a):
        e = a.get("edit") or {}
        same = lambda got, want: all(got.get(k) == v for k, v in want.items())  # noqa: E731
        return (a["action"] == "edit" and set(e["tracks"]) == set(tracks or {}) and same(e, top)
                and all(same(e["tracks"][t], v) for t, v in (tracks or {}).items()))
    return ok


def ana(track, *items):
    return lambda a: a["action"] == "analyze" and a["analyze"]["track"] == track and set(items) <= set(a["analyze"]["items"])


CASES = [
    ("트랙 분리해 줘", sep()),
    ("이 곡에 있는 악기 알아서 다 나눠 줘", sep()),
    ("보컬만 분리해 줘", sep("vocals")),
    ("기타랑 드럼 따로 분리해 줘", sep("guitar", "drums")),
    ("킥이랑 스네어를 따로 나눠 줘", sep("kick", "snare")),
    ("리드 보컬하고 코러스를 나눠 줘", sep("lead-vocal", "back-vocal")),
    ("통기타와 일렉기타를 따로 분리해", sep("acoustic-guitar", "electric-guitar")),
    ("바이올린이랑 첼로 따로 뽑아 줘", sep("violin", "cello")),
    ("색소폰만 빼내 줘", sep("saxophone")),
    ("드럼, 베이스, 보컬, 건반 이렇게 나눠 줘", sep("drums", "bass", "vocals", "keys")),
    ("빠르게 분리해 줘", sep()),
    ("좋은 품질로 트랙 나눠 줘", sep()),
    ("피아노 소리만 따로 빼서 분리해 줘", sep("piano")),
    ("건반하고 신스 따로 분리", sep("keys", "synth")),
    ("하이햇이랑 탬버린 뽑아 줄래?", sep("hh", "tambourine")),
    ("노래 목소리랑 반주로 나눠 줘", sep("vocals")),
    ("기타 없애 줘", edit({"guitar": {"mute": True}})),
    ("드럼 꺼 줘", edit({"drums": {"mute": True}})),
    ("보컬이랑 기타만 들려줘", edit({"vocals": {"solo": True}, "guitar": {"solo": True}})),
    ("베이스 3dB 올려 줘", edit({"bass": {"gain_db": 3}})),
    ("보컬 빼 줘", edit({"vocals": {"mute": True}})),
    ("드럼만 들려줘", edit({"drums": {"solo": True}})),
    ("기타 6dB 줄이고 1분 30초까지만 잘라 줘", edit({"guitar": {"gain_db": -6}}, end_sec=90)),
    ("반음 두 개 낮추고 템포는 0.9배로", edit(semitones=-2, tempo=0.9)),
    ("끝에 3초 페이드아웃 넣어 줘", edit(fade_out_sec=3)),
    ("이 곡 BPM이랑 키 알려 줘", ana("원본", "bpm", "key")),
    ("베이스 트랙에 무슨 효과가 걸려 있어?", ana("bass", "effects")),
    ("잔잔한 시티팝 여성 보컬로 30초짜리 만들어 줘", lambda a: a["action"] == "generate" and a["generate"]["duration"] == 30),
    # 아래는 프롬프트를 고칠 때 보지 않고 나중에 넣은 표현
    ("플루트랑 클라리넷만 꺼내 줘", sep("flute", "clarinet")),
    ("우쿨렐레 따로 떼어 줘", sep("ukulele")),
    ("일렉기타 솔로 파트만 분리하고 싶어", sep("electric-guitar")),
    ("전체 악기 분리 부탁해", sep()),
    ("보컬 소리 좀 키워 줘", edit({"vocals": {"gain_db": 3}})),
    ("베이스를 왼쪽으로 완전히 보내 줘", edit({"bass": {"pan": -1}})),
    ("30초부터 1분까지만 남겨", edit(start_sec=30, end_sec=60)),
    ("키 세 개 올려 줘", edit(semitones=3)),
    ("mp3로 바꿔서 내보내 줘", lambda a: a["action"] == "do" and a["do"] == [{"cmd": "make", "how": "export", "format": "mp3"}]),
    ("flac 파일로 저장할래", lambda a: a["action"] == "do" and a["do"] == [{"cmd": "make", "how": "export", "format": "flac"}]),
    ("오르간이랑 트럼펫 나눠 줘", sep("organ", "trumpet")),
    ("템포 10% 느리게 하고 보컬은 꺼", edit({"vocals": {"mute": True}}, tempo=0.9)),
    ("드럼은 2dB 올리고 보컬은 5dB 내려", edit({"drums": {"gain_db": 2}, "vocals": {"gain_db": -5}})),
    ("이 노래 길이가 얼마야?", ana("원본", "duration")),
    ("무슨 악기가 쓰였어?", ana("원본", "instruments")),
    ("신나는 댄스곡 1분짜리 하나 만들어 줄래", lambda a: a["action"] == "generate" and a["generate"]["duration"] == 60),
    ("고마워", lambda a: a["action"] == "answer"),
    ("이 프로그램 어떻게 써?", lambda a: a["action"] == "answer" and a["reply"]),
]


def check_words() -> int:
    ctx = {"tracks": TRACKS, "current": {"tracks": {t: {"gain_db": 0, "pan": 0, "mute": False, "solo": False} for t in TRACKS},
                                         "start_sec": 0, "end_sec": 0, "semitones": 0, "tempo": 1.0}}
    bad = 0
    for msg, ok in CASES:
        t = time.time()
        a = interpret(msg, ctx)
        good = bool(ok(a))
        bad += not good
        print(f"{'통과' if good else '실패'} {time.time() - t:4.1f}초 | {msg} → {a['action']} {a.get(a['action'], a['reply'][:60])}", flush=True)
    print(f"해석 {len(CASES) - bad}/{len(CASES)} 통과")
    return bad


OPEN = {"open_job": "Late at Night · 12월 30일 06:03", "tracks": ["vocals", "drums", "electric-guitar-1", "electric-guitar-2", "other"],
        "labels": {"electric-guitar-1": "일렉 기타 1겹", "electric-guitar-2": "일렉 기타 2겹"},
        "recent_jobs": ["Late at Night · 12월 30일 06:03", "Love Lee · 12월 29일 21:07", "Song23p · 12월 29일 21:40"]}
says = lambda *w: (lambda a: a["action"] == "answer" and any(x in a["reply"] for x in w) and "올려 주" not in a["reply"])  # noqa: E731
opens = lambda n: (lambda a: a["action"] == "open" and a["open"]["job"].startswith(n))  # noqa: E731
JOB_CASES = [  # (지시, 맞는 답, 열린 곡이 있는지)
    ("지금 무슨 곡 열려 있어?", says("Late at Night"), True),
    ("불러온 작업이 뭐야?", says("Late at Night"), True),
    ("지금 트랙 뭐뭐 있어?", lambda a: a["action"] == "analyze" and "plan" in a["analyze"]["items"] or says("드럼", "drums")(a), True),
    ("이 작업 다시 나눠 줘", sep(), True),
    ("일렉 기타 2겹 꺼 줘", edit({"electric-guitar-2": {"mute": True}}), True),
    ("보컬만 분리해 줘", sep("vocals"), True),
    ("러브리 작업 열어 줘", opens("Love Lee"), True),
    ("Song23 불러와", opens("Song23p"), True),
    ("최근 작업 열어 줘", opens("Late at Night"), False),
    ("지난번에 하던 거 이어서 할래", opens("Late at Night"), False),
    ("저장된 작업 뭐 있어?", says("Love Lee", "Song23p"), False),
]


def check_jobs() -> int:
    bad = 0
    for msg, ok, is_open in JOB_CASES:
        a = interpret(msg, OPEN if is_open else {"tracks": [], "recent_jobs": OPEN["recent_jobs"]})
        good = bool(ok(a))
        bad += not good
        print(f"{'통과' if good else '실패'} | {'열림' if is_open else '없음'} | {msg} → {a['action']} {a.get(a['action'], a['reply'][:90])}", flush=True)
    print(f"열린 작업 알아보기 {len(JOB_CASES) - bad}/{len(JOB_CASES)} 통과")
    return bad


def check_song(song: str):
    """화면과 같은 순서로: 말하기 → (적용) → 실제 결과 파일의 소리를 잰다."""
    vals = {"state": {}, "hist": [], "edit": [0, 0, 0, 0, 0, 1.0, False, "wav"], "ctl": [0, 0, False, False] * app.MAX_TRACKS}

    def say(msg, apply=True):
        t = time.time()
        out = app.do_chat_send(msg, vals["hist"], vals["state"], song, None, *vals["edit"], *vals["ctl"])
        vals["hist"], act = out[0], out[1]
        if act and apply:
            o = app.do_chat_apply(act, vals["hist"], vals["state"], song)
            vals["hist"], vals["state"] = o[0], o[4 + app.N_EDIT]
            new = [u.get("value", old) if isinstance(u, dict) else u for u, old in
                   zip(o[4:4 + app.N_EDIT], vals["ctl"] + vals["edit"])]
            if act["action"] == "separate":  # 새 트랙이면 화면의 조절값이 처음으로 돌아간다
                new[:len(vals["ctl"])] = [0, 0, False, False] * app.MAX_TRACKS
            vals["ctl"], vals["edit"] = new[:len(vals["ctl"])], new[len(vals["ctl"]):]
        print(f"\n🗣 {msg}  ({time.time() - t:.0f}초)\n   {vals['hist'][-1]['content']}", flush=True)
        return vals["state"]

    def total(stems):
        return sum(load_audio(p)[0] for p in stems.values())

    def render():
        files, _, _ = app.do_export(vals["state"], *vals["edit"], False, False, *vals["ctl"])
        return load_audio(files[0])

    st = say("이 곡 트랙 분리해 줘")
    mix = total(st["stems"])
    auto = set(st["stems"])
    assert "other" in auto and len(auto) >= 2, auto
    st = say("드럼이랑 베이스만 따로 분리해 줘")
    assert set(st["stems"]) == {"drums", "bass", "other"}, set(st["stems"])
    assert np.abs(total(st["stems"]) - mix).max() < 1e-4  # 다시 나눠도 더하면 같은 곡
    stems = {k: load_audio(p)[0] for k, p in st["stems"].items()}
    say("베이스 6dB 줄여 줘")
    say("드럼 빼 줘")
    out, sr = render()
    want = stems["bass"] * 10 ** (-6 / 20) + stems["other"]
    err = np.abs(out - np.clip(want, -1, 1)).max()
    print(f"   내보낸 소리와 계산값(베이스 -6dB, 드럼 없음)의 최대 차이 {err:.5f}")
    assert err < 1e-3
    say("앞에서 20초까지만 잘라 줘")
    out, sr = render()
    print(f"   내보낸 길이 {out.shape[1] / sr:.2f}초")
    assert abs(out.shape[1] / sr - 20) < 0.05
    say("이 곡 BPM이랑 키 알려 줘", apply=False)
    assert "BPM: " in vals["hist"][-1]["content"]
    print("\n실제 곡 흐름 통과")


if __name__ == "__main__":
    ok, models = ollama_status()
    model, has = pick_model(models)
    if not has:
        sys.exit(f"Ollama가 꺼져 있거나 {model} 모델이 없습니다. 있는 모델: {models}")
    print("모델:", model)
    failed = check_jobs() + check_words()
    if len(sys.argv) > 1:
        check_song(sys.argv[1])
    sys.exit(bool(failed))
