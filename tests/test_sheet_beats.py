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
    keep, read, asked = (S.find, S.can_listen), S._all, []
    S._all = lambda st: asked.append("읽음") or read(st)
    try:
        assert not S.renew_beats(st, d) and asked == []  # 모델이 없으면 트랙을 읽지도 않는다
        S.can_listen = lambda: True
        S.find = lambda y: ([], None, "기본: 메모리가 모자람")
        assert not S.renew_beats(st, d) and not S.renew_beats(st, d) and len(asked) == 2  # 잠깐 못 들은 것은 다음에 다시 해 본다
        S.find = lambda y: ([], None, "BeatThis")
        assert not S.renew_beats(st, d) and not S.renew_beats(st, d) and len(asked) == 3  # 들었지만 박이 없는 곡은 한 번만
        s = S.load_score(st, d)
        assert s["beats"] == old["beats"] and s["bar"] == 2 and s["notes"] == notes
        S._save(dict(old), st, d)
        S.find = lambda y: ([0.5 * i for i in range(40)], 1, "BeatThis")
        assert S.renew_beats(st, d)
        s = S.load_score(st, d)
        assert s["beats"][2] == 1.0 and s["bar"] == 1 and s["notes"] == notes
        assert not S.renew_beats(st, d)
        S._save(dict(old), st, d)
        S.edit_beats(st, d, "first", 1.0)
        assert not S.renew_beats(st, d)
    finally:
        (S.find, S.can_listen), S._all = keep, read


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
    at = [b + x for b in range(40) for x in ((0, 1 / 3, 5 / 6) if b % 2 else (0, 1 / 3, 1 / 2, 5 / 6))]
    got = model([("drums", a + rng.normal(0, .005), a + .1, 36) for a in at])["drums"]["notes"]
    assert sorted({n["start"] for n in got}) == [round(a * 24) for a in at]
    assert all(n["start"] // 24 == (n["start"] + n["dur"] - 1) // 24 for n in got)
    assert all(len(N.split_at(n["start"], n["dur"])) == 1 for n in got)   # 붙임줄 없음
    at = [b + x for b in range(40) for x in (0, .25, .5, .75)]
    got = model([("drums", a + rng.normal(0, .02), a + .1, 36) for a in at])["drums"]["notes"]
    assert np.mean([n["start"] % 6 == 0 for n in got]) > .97


def test_late():
    """늘 늦게 잡힌 트랙은 악보에서만 그만큼 당긴다. 제때 친 트랙과 드럼, 저장된 음표는 그대로."""
    rng = np.random.default_rng(2)
    beats = [i * .6 for i in range(80)]
    at = [b + x for b in range(60) for x in (0, .5, .75)]
    notes = [{"t": t, "s": a * .6 + lag + rng.normal(0, .015), "e": a * .6 + lag + .12, "p": 45, "v": .8}
             for t, lag in (("bass", .08), ("piano", 0), ("drums", .08)) for a in at]
    score = {"notes": notes, "beats": beats, "bar": 0, "meter": 4, "tracks": ["bass", "piano", "drums"]}
    before = [dict(n) for n in notes]
    new = N.on_time(score)["notes"]
    move = {t: np.mean([a["s"] - b["s"] for a, b in zip(notes, new) if a["t"] == t]) for t in ("bass", "piano", "drums")}
    assert abs(move["bass"] - .08) < .01 and move["piano"] == move["drums"] == 0 and notes == before
    m = N.build([n for n in S.neat(N.on_time(score))["notes"] if n["t"] == "bass"], beats, easy=True)
    got = {n["start"] for n in m["parts"][0]["notes"]}
    assert len(got & {round(a * 24) for a in at}) / len(at) > .97
    # 마디를 통째로 앞당겨 친 것처럼 보이는 늦음(알 수 없음)은 손대지 않는다
    assert N.late(np.array(at) + .24, .6) == 0 and N.late([0, 1.1], .6) == 0


def test_apart():
    """노래에서 잇달아 부른 두 음이 한 칸에 놓이면 옆 칸으로 가르고, 함께 부른 화음은 화음으로 둔다."""
    v = model([("vocals", 0, .98, 60), ("vocals", .9, 1.1, 64), ("vocals", 1.1, 2, 62), ("vocals", 4, 5, 60), ("vocals", 4.02, 5, 64)])["vocals"]["notes"]
    assert [(n["start"], n["p"]) for n in v] in ([(0, 60), (18, 64), (24, 62), (96, 60), (96, 64)], [(0, 60), (24, 64), (30, 62), (96, 60), (96, 64)])
    assert len({n["voice"] for n in v}) == 1


def test_triplet_pieces():
    """어느 자리에서 시작하고 끝나도 셋잇단은 반 박이나 한 박마다 짝이 맞고, 화면과 파일이 같은 값으로 쪼갠다."""
    spots = [b * 24 + x for b in range(3) for x in (0, 8, 12, 16, 20, 4)]
    for a in spots:
        for b in spots:
            if b > a:
                cur, run = a, 0
                for d, _, _, trip in N.split_at(a, b - a):
                    # 셋잇단 값은 박을 넘지 않고, 보통 값은 셋잇단 자리에 놓이지 않는다
                    assert cur // 24 == (cur + d - 1) // 24 if trip else cur % 6 == 0 and d % 6 == 0, (a, b)
                    cur += d
                assert cur == b
    assert [x[0] for x in N.split_at(8, 12)] == [4, 8] and [x[0] for x in N.split_at(8, 16)] == [16]
    js = (Path(N.__file__).parent / "assets" / "staff.js").read_text(encoding="utf-8")
    code = js[js.index("  const VALUES"):js.index("  const FLAGS")] + js[js.index("  const memo"):js.index("  const clefsOf")]
    import json
    import shutil
    import subprocess
    if shutil.which("node"):
        pairs = [(a, n) for a in range(96) for n in range(1, 97)]
        out = subprocess.run(["node", "-"], input=code + f";console.log(JSON.stringify({json.dumps(pairs)}.map(([a, n]) => splitAt(a, n).map(v => v[0]))))", encoding="utf-8", capture_output=True, check=True).stdout
        assert json.loads(out) == [[v[0] for v in N.split_at(a, n)] for a, n in pairs]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("통과:", name)
