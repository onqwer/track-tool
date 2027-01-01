"""나눈 드럼 조각을 앱 어디서나 드럼으로 다루는가: 이름, 타점, 편집, 악보, MIDI. python tests/test_drum_bits.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_split_plan import S, app, song  # noqa: E402  가짜 모델로 나눈 곡과 임시 작업 폴더를 함께 쓴다
from tracktool import adtof, drums, notation, notes, tidy  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.player import score_rev  # noqa: E402
from tracktool.separate import STEM_KO, root  # noqa: E402

KICK, HAT = [i + .0 for i in range(1, 15)], [i + .5 for i in range(1, 15)]


def _kit():
    """(킥만, 하이햇만) 16초"""
    sr, rng, t = 44100, np.random.default_rng(0), np.arange(8000) / 44100
    a, b = np.zeros((2, sr * 16), np.float32), np.zeros((2, sr * 16), np.float32)
    for s in KICK:
        a[:, int(s * sr):int(s * sr) + 8000] += (.6 * np.sin(2 * np.pi * 55 * t) * np.exp(-25 * t)).astype("f4")
    for s in HAT:
        b[:, int(s * sr):int(s * sr) + 8000] += (.3 * np.diff(rng.normal(size=8001)) * np.exp(-60 * t)).astype("f4")
    return a, b


def _ears(work):
    """ADTOF 대신 소리의 높낮이로 킥과 하이햇을 가르는 가짜 귀. 모델 자체는 test_adtof가 본다."""
    real = adtof.hear

    def hear(x, sr, model_dir=None):
        out = {"kick": [], "hh": []}
        for s, k in [(s, "kick") for s in KICK] + [(s, "hh") for s in HAT]:
            y = x[int(s * sr):int((s + .05) * sr)]
            if np.abs(y).max() > .05:
                out[k].append(s)
        return out
    adtof.hear = hear
    try:
        return work()
    finally:
        adtof.hear = real


def test_names():
    for k in STEM_KO:  # 꼬리를 떼다 원래 악기 이름까지 떼지 않는다
        assert root(k) == k == root(f"{k}-2") == root(f"{k}-pick-copy1") == root(f"other-ai-{k}") == root(f"other-ai-{k}-3"), k
    yes = ["drums", "drums-1", "drums-pick", "drums-rest-2", "drums-ai-rest", "drums-ai-rest-1", "other-ai-drums", "other-ai-drums-2", "kick-1", "drums-1-copy1"]
    no = ["bass-1", "drums-ai-piano", "drums-ai-piano-1", "part1", "loop1", "synth-chords", "vocals-1"]
    assert [k for k in yes if not S.is_drum(k)] == [] and [k for k in no if S.is_drum(k)] == []


def test_hits():
    a, b = _kit()
    d = Path(tempfile.mkdtemp())
    st = {k: str(save_audio(x, 44100, d / "stems" / f"{k}.wav", "float")) for k, x in
          (("drums-1", a), ("drums-2", b), ("other-ai-drums", a + b), ("other-ai-drums-copy1", b), ("bass", a * 0))}
    got = _ears(lambda: drums.hits_in(st))
    of = lambda t, p: [round(n["s"] - n.get("late", 0), 3) for n in got if n["t"] == t and n["p"] == p]  # noqa: E731
    assert of("drums-1", 36) == KICK and not of("drums-1", 42) and of("drums-2", 42) == HAT and not of("drums-2", 36)
    assert of("other-ai-drums", 36) == KICK and of("other-ai-drums", 42) == HAT and of("other-ai-drums-copy1", 42) == HAT
    # 따로 꺼낸 킥은 드럼에서 나눈 조각에는 없고, 다른 트랙 속에서 나온 드럼에는 있을 수 있다
    got = _ears(lambda: drums.hits_in(st | {"kick": st["drums-1"]}))
    assert not of("drums-1", 36) and of("other-ai-drums", 36) == KICK


def test_late():
    """적는 시각은 늦추되, 지우거나 옮길 때 떼는 소리는 늦추지 않은 때와 샘플까지 같다."""
    a, b = _kit()
    d = Path(tempfile.mkdtemp())
    for k, x in (("kick", a), ("hh", b)):
        (d / "stems" / "raw").mkdir(parents=True, exist_ok=True)
        sf.write(d / "stems" / "raw" / f"{k}.flac", (x * drums.RAW_GAIN).T, 44100, subtype="PCM_24")
    st, x = {"drums": str(save_audio(a + b, 44100, d / "stems" / "drums.wav", "float"))}, a + b
    new = _ears(lambda: drums.hits_in(st))
    late = drums.LATE
    drums.LATE = {}
    try:
        old = _ears(lambda: drums.hits_in(st))
    finally:
        drums.LATE = late
    assert all("late" not in n for n in old) and [n["s"] for n in new if n["p"] == 36] == [round(s + .005, 4) for s in KICK]
    assert [n["s"] for n in new if n["p"] == 42] == [round(s + .0095, 4) for s in HAT]
    for i in (3, 20):
        gone = [drums.edit_hits(st, d, "drums", x, 44100, [dict(n) for n in ns], {i: None}) for ns in (new, old)]
        assert np.array_equal(*gone) and not np.array_equal(gone[0], x)
        moved = [drums.edit_hits(st, d, "drums", x, 44100, [dict(n) for n in ns], {i: {**ns[i], "s": ns[i]["s"] + .25}}) for ns in (new, old)]
        assert np.abs(moved[0] - moved[1]).max() < 1e-6


def test_song():
    """고치지 않은 곡의 드럼을 나누고 노트를 새로 만들면 조각마다 타점이 있고, 고르고 지울 수 있고, 악보와 MIDI에 드럼으로 나간다."""
    a, b = _kit()
    st, d = song("drumbits")
    save_audio(a + b, 44100, st["stems"]["drums"], "float")
    app.do_cut(st, app._label("drums", app._names(st)), app.CUT_WAYS[0], 2)
    bits = [k for k in st["stems"] if k.startswith("drums-")]
    s = _ears(lambda: S.build_score(st["stems"], d))
    mine = [n for n in s["notes"] if n["t"] in bits]
    assert len(bits) == 2 and {n["p"] for n in mine} == {36, 42} and {round(n["s"] - n["late"], 3) for n in mine} == {*KICK, *HAT}, mine[:5]
    assert S.old_ear(st["stems"], d) == ""
    # 타격 하나 지우기: 그 자리의 소리가 작아지고 다른 자리는 그대로
    n = next(n for n in mine if n["s"] == round(KICK[3] + .005, 4))
    i, was = s["notes"].index(n), load_audio(st["stems"][n["t"]])[0]
    out = app.do_note_cmd(st, json.dumps({"op": "erase", "dir": d.name, "rev": score_rev(d), "ids": [i]}))
    now = load_audio(st["stems"][n["t"]])[0]
    at = lambda x, s: float((x[:, int(s * 44100):int((s + .1) * 44100)] ** 2).sum())  # noqa: E731
    assert at(now, KICK[3]) < .3 * at(was, KICK[3]), (out, at(now, KICK[3]), at(was, KICK[3]))
    assert abs(at(now, KICK[8]) / at(was, KICK[8]) - 1) < .01
    # 정리와 MIDI
    s = S.load_score(st["stems"], d)
    import pretty_midi
    tracks = {k: [(n["s"], n["e"], n["p"], n["v"]) for n in s["notes"] if n["t"] == k] for k in bits}
    mid = pretty_midi.PrettyMIDI(str(notes.write_notes(tracks | {"bass-1": [(0, 1, 40, .5)]}, d / "midi")[0]))
    assert sorted(i.is_drum for i in mid.instruments) == [False, True, True]
    assert all(notation.kind_of(k) == "drums" for k in bits)
    late = [n | {"s": n["s"] + .03, "e": n["e"] + .03} for n in s["notes"] if n["t"] in bits]  # 드럼으로 정리하면 길이를 잇거나 자르지 않는다
    flat = tidy.tidy_notes(late, s["beats"])["notes"]
    assert len(flat) == len(late) and {n["p"] for n in flat} == {36, 42}
    # 예전 판이 음높이로 적은 조각은 알려만 준다
    s["notes"].append({"t": bits[0], "s": 1, "e": 2, "p": 64, "v": .5})
    S._save(s, st["stems"], d)
    assert S.old_ear(st["stems"], d) == "edited"


def test_told_when_no_model():
    """드럼 모델을 쓰지 못하면 노트 만들기는 끝까지 가고, 까닭을 화면에 알린다."""
    st, d = song("drumsnomodel")
    said, real = [], (app.gr.Warning, adtof.hear)

    def off(x, sr, model_dir=None):
        raise adtof.Unavailable("드럼 타점 모델을 받지 못했어요.")
    app.gr.Warning, adtof.hear = lambda m, *a, **k: said.append(m), off
    try:
        app._make_notes(st, lambda *a, **k: None, True)
    finally:
        app.gr.Warning, adtof.hear = real
    assert S.load_score(st["stems"], d) and [m for m in said if "드럼 타점 모델을 받지 못했어요." in m], said


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("통과", name)
