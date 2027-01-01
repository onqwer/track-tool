"""박 찾기(박 모델의 답에서 고르기)와 읽기 쉬운 악보. 모델은 부르지 않는다."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"

from tracktool import beats as B, notation as N, score as S  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402


def heard(times, seconds, low=-5.0, high=5.0):
    """모델이 낸 것처럼 1/50초마다의 값"""
    x = np.full(int(seconds * B.FPS), low, np.float32)
    x[np.round(np.asarray(times) * B.FPS).astype(int)] = high
    return x


def test_path():
    """몇 박을 못 듣고 엉뚱한 자리를 들어도 밀리지 않는다."""
    true = 0.3 + 0.6 * np.arange(160)
    x = heard(np.delete(true, [20, 21, 22, 23, 70, 110]), 97)
    for t in true[15:22] + 0.3:  # 엇박을 박으로 들은 곳
        x[int(round(t * B.FPS))] = 1.0
    got = B.straight(B.path(x))
    assert len(got) == 160 and np.abs(got - true).max() < 0.015
    full = B.reach(got[10:-10], 97)
    assert full[0] < 0.6 and full[-1] > 96 and np.allclose(np.diff(full), 0.6, atol=1e-3)
    down = heard(true[3::4], 97)
    assert B.first_beat(got, down) == 3


def test_tempo_changes():
    """빠르기가 바뀌는 곡은 펴지 않고 따라간다."""
    step = np.concatenate([np.full(60, 0.6), np.linspace(0.6, 0.5, 40), np.full(60, 0.5)])
    true = 0.2 + np.concatenate([[0], np.cumsum(step)])
    got = B.straight(B.path(heard(true, true[-1] + 1)))
    assert all(np.abs(got - t).min() < 0.03 for t in true) and abs(len(got) - len(true)) <= 1


def test_renew():
    """예전 방법으로 찾은 박만 새로 찾는다. 음표는 그대로이고, 사람이 고친 박은 건드리지 않는다."""
    d = Path(tempfile.mkdtemp())
    st = {"bass": str(save_audio(np.random.default_rng(0).normal(0, .1, (2, 44100 * 20)).astype("f4"), 44100, d / "stems" / "bass.wav", "float"))}
    notes = [{"t": "bass", "s": 1.0, "e": 1.5, "p": 40, "v": .8}]
    old = {"notes": notes, "maybe": [], "peaks": {}, "seconds": 20, "beats": [i * .47 for i in range(40)], "bar": 2, "meter": 4, "chords": [], "easy": [], "tracks": ["bass"], "hits": 1, "ear": S.EAR}
    S._save(dict(old), st, d)
    assert not S.renew_beats(st, d)  # 모델을 못 쓰면 그대로
    keep = S.find
    S.find = lambda y: ([0.5 * i for i in range(40)], 1, "BeatThis")
    try:
        assert S.renew_beats(st, d)
        s = S.load_score(st, d)
        assert s["beats"][2] == 1.0 and s["bar"] == 1 and s["notes"] == notes
        assert not S.renew_beats(st, d)
        S._save(dict(old), st, d)
        S.edit_beats(st, d, "first", 1.0)
        assert not S.renew_beats(st, d)
    finally:
        S.find = keep


def model(notes, **kw):
    beats = [i * .5 for i in range(60)]
    m = N.build([{"t": t, "s": a * .5, "e": b * .5, "p": p, "v": .8} for t, a, b, p in notes], beats, 0, 4, None, "C major", easy=True, **kw)
    assert N.check(N.to_musicxml(m)) == []
    return {p["track"]: p for p in m["parts"]}


def test_easy():
    # 살짝 겹치거나 일찍 끊긴 노래: 한 성부, 쉼표 없이 이어진다
    v = model([("vocals", 0, 1.25, 60), ("vocals", 1, 1.75, 62), ("vocals", 2, 2.75, 64), ("vocals", 3, 4, 65)])["vocals"]["notes"]
    assert [(n["start"], n["dur"]) for n in v] == [(0, 24), (24, 24), (48, 24), (72, 24)] and len({n["voice"] for n in v}) == 1
    # 오래 누른 음은 둘째 성부로 남고, 성부는 둘을 넘지 않는다
    rng = np.random.default_rng(0)
    p = model([("synth", 0, 8, 65)] + [("synth", i, i + 1, 72 + i) for i in range(8)])["synth"]["notes"]
    assert {(n["p"], n["dur"]) for n in p if n["p"] == 65} == {(65, 192)}
    many = [("synth", a, a + rng.uniform(.2, 5), int(rng.integers(65, 90))) for a in rng.integers(0, 160, 300) / 4]
    got = model(many)["synth"]["notes"]
    assert len({n["voice"] for n in got}) <= 2
    # 시작 자리와 높이는 하나도 잃지 않는다
    want = {(round(a * 4) * 6, q) for _, a, _, q in many}
    assert want == {(n["start"], n["p"]) for n in got}


def test_clefs():
    wide = [("synth", i, i + 1, 36 if i % 3 == 0 else 79) for i in range(30)]
    assert model(wide)["synth"]["kind"] == "keys"
    assert N.kind_of("piano-pick", [60]) == "keys" and N.kind_of("other-ai-piano", [60]) == "keys" and N.kind_of("drums-ai-rest") == "drums"
    assert N.kind_of("vocals", [40, 70] * 20) != "keys" and N.kind_of("synth-rest-pick", [40] * 9) == "low"


def test_sixths():
    """드럼이 박을 여섯으로 나눈 자리를 그대로 적고, 16분만 치면 쓰지 않는다."""
    rng = np.random.default_rng(1)
    at = [b + x for b in range(40) for x in (0, 1 / 3, 1 / 2, 5 / 6)]
    got = model([("drums", a + rng.normal(0, .005), a + .1, 36) for a in at])["drums"]["notes"]
    assert sorted({n["start"] for n in got}) == [round(a * 24) for a in at]
    assert all(n["start"] // 24 == (n["start"] + n["dur"] - 1) // 24 for n in got)
    at = [b + x for b in range(40) for x in (0, .25, .5, .75)]
    got = model([("drums", a + rng.normal(0, .02), a + .1, 36) for a in at])["drums"]["notes"]
    assert np.mean([n["start"] % 6 == 0 for n in got]) > .97


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("통과:", name)
