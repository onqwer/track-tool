"""곡을 말한 길이로 줄이기(shorten.py, tasks.shorten) 시험. python tests/test_shorten.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import score, shorten, tasks  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR, BAR = 22050, 2.0   # 120BPM 4박
ROOTS = {"I": [45, 45, 45, 45], "V": [45, 41, 48, 43], "C": [41, 43, 45, 48], "O": [45, 45, 45, 45]}
FORM = "I" + "VC" * 2 + "VCO"   # 글자마다 4마디, 모두 32마디 64초


def song(folder: Path) -> dict[str, str]:
    """노래는 V와 C에만, C가 가장 크다. 마디 끝 반 박은 숨을 쉰다."""
    rng, n = np.random.default_rng(1), int(BAR * SR)
    t = np.arange(n) / SR
    parts = {"vocals": [], "synth": [], "drums": []}
    hit = np.exp(-t[:n // 4] * 30) * rng.standard_normal(n // 4)
    for f in FORM:
        for r in ROOTS[f]:
            hz = lambda m: 440 * 2 ** ((m - 69) / 12)  # noqa: E731
            loud = {"I": .05, "V": .08, "C": .2, "O": .04}[f]
            parts["synth"].append(loud * sum(np.sin(2 * np.pi * hz(r + k) * t) for k in (12, 16, 19)))
            parts["vocals"].append((loud * np.sin(2 * np.pi * hz(r + 31) * t) * (t < BAR * .87)) if f in "VC" else t * 0)
            parts["drums"].append(loud * np.tile(hit, 4))
    (folder / "stems").mkdir()
    return {k: str(save_audio(np.stack([np.concatenate(v)] * 2).astype("f4"), SR, folder / "stems" / f"{k}.wav", "float")) for k, v in parts.items()}


def made(folder: Path) -> dict[str, str]:
    stems = song(folder)
    beats = [round(i * .5, 3) for i in range(len(FORM) * 16)]
    score._save({"notes": [{"t": "synth", "s": i * BAR, "e": i * BAR + 1.9, "p": 60, "v": .8} for i in range(len(FORM) * 4)], "maybe": [], "peaks": {k: [50] * 100 for k in stems},
                 "seconds": len(FORM) * 4 * BAR, "beats": beats, "bar": 0, "meter": 4, "chords": [], "easy": [], "tracks": list(stems), "hits": {}, "beats_by": "시험", "beats_tried": 99}, stems, folder)
    return stems


def test_song():
    """말한 길이에 맞고, 마디에서 잇고, 노래 중간을 자르지 않고, 후렴이 남고, 한 번에 되돌아온다."""
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        stems = made(folder)
        was = {k: load_audio(p)[0] for k, p in stems.items()}
        rows, joins = tasks.shorten(stems, folder, 32, lambda f, m: None)
        now, s = {k: load_audio(p)[0] for k, p in stems.items()}, score.load_score(stems, folder)
        size = now["synth"].shape[1] / SR
        assert abs(size - 32) <= 3.3 and abs(s["seconds"] - size) < .05 and joins, (size, joins)
        assert all(abs(j / BAR - round(j / BAR)) < .01 for j in joins), joins
        keep = [tuple(sum(int(x) * y for x, y in zip(c.split(":"), (60, 1))) for c in q.split("~")) for q in rows[0].split(": ", 1)[1].split(", ")]
        assert keep[0][0] == 0 and keep[-1][1] == 64, keep   # 처음과 끝
        bars = {b for a, e in keep for b in range(int(a / BAR), int(e / BAR))}
        assert {b % 4 for b in bars if FORM[b // 4] == "C"} == {0, 1, 2, 3}, keep   # 후렴이 처음부터 끝까지 들린다(앞뒤 절반을 다른 후렴에서 이어도 된다)
        a = now["synth"][:, :int(keep[0][1] * SR) - 200]
        assert np.array_equal(a, was["synth"][:, :a.shape[1]])   # 남긴 소리는 그대로
        assert abs(len(s["beats"]) - size * 2) <= 2 and max(n["e"] for n in s["notes"]) <= size + .05
        score.undo(stems, folder)
        assert all(np.array_equal(load_audio(p)[0], was[k]) for k, p in stems.items()) and score.load_score(stems, folder)["seconds"] == 64


def test_again():
    """조금만 줄이기, 줄인 것을 또 줄이기, 두 번 되돌리기. 새 악기 트랙이 섞여 있어도 된다."""
    with tempfile.TemporaryDirectory() as d:
        stems = made(Path(d))
        was = load_audio(stems["synth"])[0]
        say = lambda f, m: None  # noqa: E731
        sizes = []
        for sec in (59, 32):
            tasks.shorten(stems, d, sec, say)
            s = score.load_score(stems, d)
            sizes.append(s["seconds"])
            assert abs(s["seconds"] - sec) <= sec * .1 + 1 and max(s["beats"]) <= s["seconds"] + .01 and load_audio(stems["synth"])[0].shape[1] == round(s["seconds"] * SR), (sec, s["seconds"])
        assert sizes[0] < 63 and sizes[1] < sizes[0]
        score.undo(stems, d)
        assert score.load_score(stems, d)["seconds"] == sizes[0]
        score.undo(stems, d)
        assert np.array_equal(load_audio(stems["synth"])[0], was)
        s = score.load_score(stems, d)
        score._save({**s, "made": ["synth"]}, stems, d)
        tasks.shorten(stems, d, 32, say)
        s = score.load_score(stems, d)
        assert abs(s["seconds"] - 32) < 4
        score._save({**s, "made": list(stems)}, stems, d)
        try:
            tasks.shorten(stems, d, 20, say)
            raise AssertionError
        except ValueError as e:
            assert "녹음된 트랙" in str(e), e


def test_refuse():
    with tempfile.TemporaryDirectory() as d:
        stems = made(Path(d))
        for sec, word in ((62, "줄일 것이 없어요"), (300, "줄일 것이 없어요"), (5, "15초보다")):
            try:
                tasks.shorten(stems, d, sec, lambda f, m: None)
                raise AssertionError(sec)
            except ValueError as e:
                assert word in str(e), e
        assert not score.can_undo(stems, d)


def test_path():
    """되풀이되는 곳끼리 잇는다: 8마디가 네 번 되풀이되면 8마디의 배수만큼 건너뛴다."""
    one = np.random.default_rng(0).random((8, 6))
    x = np.tile(one, (4, 1))
    far = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    S, E = np.exp(-far), np.vstack([far[1:], np.full((1, 32), np.inf)])
    got = shorten.path(S, E, np.full(32, 2.0), 32)
    assert got and got[0][0] == 0 and got[-1][1] == 32 and sum(b - a for a, b in got) == 16, got
    assert all((q[0] - p[1]) % 8 == 0 for p, q in zip(got, got[1:])), got
    assert shorten.path(S, E, np.full(32, 2.0), 32, [(8, 16)]) is not None
    got = shorten.path(S, E, np.full(32, 2.0), 28, [(12, 16)])
    assert all(b - a >= shorten.RUN for a, b in got) and any(a <= 12 and b >= 16 for a, b in got), got
    assert shorten.path(S, E, np.full(32, 2.0), 20, [(12, 16)]) is None   # 처음·후렴·끝을 모두 넣을 수 없는 길이


if __name__ == "__main__":
    for f in (test_path, test_song, test_again, test_refuse):
        f()
        print("통과:", f.__name__)
