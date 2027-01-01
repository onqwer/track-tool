"""박자·화음 고치기(docs/LOGIC_PLAN.md 9단계) 테스트. python tests/test_beats.py"""
import atexit
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import arrange as A, beats as B, score as S  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR = 44100
TMP = Path(tempfile.mkdtemp(prefix="tracktool_beats_"))
atexit.register(shutil.rmtree, TMP, True)


def band(bpm, meter=4, sec=30, first=.31, sr=B.SR, seed=0):
    """첫 박이 센 킥, 박마다 스네어 잡음, 반 박마다 하이햇 → (소리, 박 시각)"""
    rng, x = np.random.default_rng(seed), np.zeros(int(sec * sr), np.float32)
    T = np.arange(first, sec - .5, 60 / bpm)

    def put(t, y, g):
        a = int(round(t * sr))
        y = y[:len(x) - a]
        x[a:a + len(y)] += (g * y).astype("f4")
    n = np.arange(int(.2 * sr)) / sr
    kick, snare, hat = np.sin(2 * np.pi * 60 * n) * np.exp(-n / .05), rng.normal(size=len(n)) * np.exp(-n / .04), np.diff(rng.normal(size=len(n) + 1)) * np.exp(-n / .012)
    for i, t in enumerate(T):
        put(t, kick if i % meter % 2 == 0 else snare, .8 if i % meter == 0 else .5)
        put(t, hat, .15), put(t + 30 / bpm, hat, .12)
    return x, T


def off(got, true):
    got = np.array(got)
    return max(np.abs(got - t).min() for t in true[2:-2])


def test_tempo():
    """9-1 두 배·절반을 고친 뒤 박 오차 20ms 이하."""
    for i, (bpm, meter) in enumerate(((60, 4), (76, 4), (97, 3), (118, 4), (145, 4), (187, 4))):
        y, T = band(bpm, meter, first=.2 + .07 * i, seed=i)
        b, step = B.find(y)[0], 60 / bpm
        ratio = step / np.median(np.diff(b))
        bar, turns = 0, []
        for _ in range(2):
            ratio = step / np.median(np.diff(b))
            how = "half" if ratio > 1.5 else "double" if ratio < .7 else ""
            if how:
                # 절반으로 줄일 때 남길 쪽은 사람이 듣는 첫 박이 정한다
                b, bar, _ = B.change(*B.change(b, bar, meter, "first", T[meter * 2]), how, seconds=30)
                turns.append(how)
        b, bar, _ = B.change(b, bar, meter, "first", T[meter * 3])
        print(f"  {bpm} BPM: {turns or '그대로'}, 가장 큰 오차 {1000 * off(b, T):.1f}ms, 잰 빠르기 {B.tempo(b):.2f}")
        assert off(b, T) < .02 and abs(B.tempo(b) - bpm) < .1
        assert abs(b[bar] - T[np.abs(T - b[bar]).argmin()]) < .02 and np.abs(T - b[bar]).argmin() % meter == 0
        for x, y_ in (("double", "half"), ("half", "double")):  # 두 배 했다가 절반, 절반 했다가 두 배도 제자리다
            c = B.change(*B.change(b, bar, meter, x, seconds=30), y_, seconds=30)
            assert off(c[0], T) < .02 and abs(B.tempo(c[0]) - bpm) < .1, (bpm, x)


def test_rules():
    b = [i * .5 for i in range(40)]
    assert B.change(b, 0, 4, "meter", 6.6, 3)[1:] == (16 % 3, 3)          # 6.6초의 다음 마디 줄(8.0초)을 지킨다
    assert B.change(b, 1, 4, "double", seconds=20)[1] == 2 and len(B.change(b, 1, 4, "double", seconds=20)[0]) == 80
    assert B.change(b, 1, 4, "half")[0][0] == .5 and B.change(b, 1, 4, "half")[1] == 0
    got = B.change(b, 0, 4, "pull", 5.2)[0]
    assert got[10] == 5.2 and [x for i, x in enumerate(got) if i != 10] == [x for i, x in enumerate(b) if i != 10]
    got = B.change(b, 1, 4, "shift", value=-.01)
    assert abs(got[0][0] - .49) < 1e-9 and got[1] == 0
    rough = [x + .01 * (-1) ** i for i, x in enumerate(b)]
    flat, bar, _ = B.change(rough, 2, 4, "steady", seconds=20)
    assert np.allclose(np.diff(flat), .5, atol=1e-3) and abs(flat[bar] - 1.0) < .011
    late = [x + 1 for x in b]
    flat, bar, _ = B.change(late, 0, 4, "steady", seconds=21)     # 앞의 빈 곳까지 박을 채워도 마디 줄은 그대로
    assert flat[0] < .01 and abs((flat[bar] - 1.0) % 2) < .01
    for bad in (("meter", 0, 9), ("??", 0, 0)):
        try:
            B.change(b, 0, 4, *bad)
            raise AssertionError(bad)
        except ValueError:
            pass


def job(name):
    """박을 아는 곡에 맞춘 작업: 기타는 박마다 화음 밖 음이 섞인 가락. 박은 고치기 전 librosa처럼 28ms 늦고 두 배 빠르다."""
    bpm, sec = 90, 20
    y, T = band(bpm, 4, sec, sr=SR)
    x, g, notes = np.arange(sec * SR) / SR, np.zeros(sec * SR, np.float32), []
    for i, t in enumerate(T):
        p, s = 60 + [0, 2, 4, 6, 7, 1, 11, 9][i % 8], t + (.03 if i % 3 else -.025)
        m = (x >= s) & (x < s + .5)
        g[m] += (.3 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * (x[m] - s)) * np.minimum((x[m] - s) / .003, 1) * np.exp(-(x[m] - s) / .25)).astype("f4")
        notes.append({"t": "guitar", "s": round(s, 3), "e": round(s + .5, 3), "p": p, "v": .8})
    d = TMP / name
    st = {k: str(save_audio(np.stack([v, v]), SR, d / "stems" / f"{k}.wav", "float")) for k, v in {"guitar": g, "drums": y}.items()}
    fast = sorted([*T, *(T + 30 / bpm)])
    S._save({"notes": notes, "maybe": [], "peaks": {k: [1] for k in st}, "seconds": sec, "beats": [round(t + .028, 3) for t in fast], "bar": 0,
             "chords": [{"s": 0.0, "e": 10.0, "n": "C"}, {"s": 10.0, "e": 20.0, "n": "G7"}], "easy": [{"s": 0.0, "e": 10.0, "n": "C"}, {"s": 10.0, "e": 20.0, "n": "G"}],
             "tracks": list(st), "hits": 1}, st, d)
    return d, st, T


def test_edit():
    """9-2 고친 박에 퀀타이즈가 맞고, 소리는 안 바뀌며, 되돌아간다."""
    d, st, T = job("edit")
    start, first = {k: Path(p).read_bytes() for k, p in st.items()}, S.load_score(st, d)
    S.edit_beats(st, d, "fine")
    s = S.edit_beats(st, d, "half")
    s = S.edit_beats(st, d, "first", float(T[4]) + .05)
    assert off(s["beats"], T) < .02 and abs(s["beats"][s["bar"]] - T[s["bar"]]) < .02 and s["bar"] == 0
    assert {k: Path(p).read_bytes() for k, p in st.items()} == start
    ids = [i for i, n in enumerate(s["notes"]) if n["t"] == "guitar"][3:9]
    s = S.change_notes(st, d, ids, snap=1)
    assert max(np.abs(T - s["notes"][i]["s"]).min() for i in ids) < .008
    g = np.abs(load_audio(st["guitar"])[0][0])
    for i in ids:  # 소리도 그 자리에서 시작한다
        a = int(s["notes"][i]["s"] * SR)
        assert g[a + 300:a + 1500].max() > .1
    s = S.edit_beats(st, d, "meter", 0, 3)
    s = A.edit_part(st, d, "cut", s["beats"][s["bar"]], s["beats"][s["bar"] + 3])   # 3박 마디 하나를 빼도 마디 줄이 맞는다
    assert s["meter"] == 3 and abs(s["beats"][s["bar"]] - T[0]) < .02 and abs(len(s["beats"]) - (len(T) - 3)) <= 1
    s = S.edit_beats(st, d, "found")
    assert "found" not in s and s["meter"] == 4 and abs(np.median(np.diff(s["beats"])) - 1 / 3) < .002
    while S.can_undo(st, d):
        S.undo(st, d)
    now = S.load_score(st, d)
    assert {k: now.get(k) for k in first} == first and {k: Path(p).read_bytes() for k, p in st.items()} == start


def test_chords():
    """9-3 화음에 맞춘 음은 모두 화음 안에 있고, 고친 음 앞뒤 0.5초 밖은 비트까지 그대로다."""
    d, st, T = job("chords")
    s = S.set_chord(st, d, 4, 6, "F#m7")
    assert [(c["s"], c["e"], c["n"]) for c in s["chords"]] == [(0, 4, "C"), (4, 6, "F#m7"), (6, 10, "C"), (10, 20, "G7")] and s["easy"][1]["n"] == "F#m"
    s = S.set_chord(st, d, 4, 6, "")
    assert [(c["s"], c["e"]) for c in s["chords"]] == [(0, 4), (6, 10), (10, 20)]
    S.undo(st, d), S.undo(st, d)
    before, s = load_audio(st["guitar"])[0], S.load_score(st, d)
    ids = [i for i, n in enumerate(s["notes"]) if 6 < n["s"] < 9 or 11 < n["s"] < 14]
    was = {i: s["notes"][i] for i in ids}
    s = S.fit_chords(st, d, ids)
    after, moved = load_audio(st["guitar"])[0], []
    for i in ids:
        n = s["notes"][i]
        assert n["p"] % 12 in ({0, 4, 7} if n["s"] < 10 else {7, 11, 2, 5}), n
        assert abs(n["p"] - was[i]["p"]) <= 2 and (n["s"], n["e"]) == (was[i]["s"], was[i]["e"])
        if n["p"] != was[i]["p"]:
            moved.append(n)
            a = int((n["s"] + .05) * SR)
            f = np.abs(np.fft.rfft(after[0, a:a + 12000] * np.hanning(12000), 1 << 18)).argmax() * SR / (1 << 18)
            assert abs(12 * np.log2(f / 440) + 69 - n["p"]) < .1, (n, f)
    assert moved
    out = np.ones(before.shape[1], bool)
    for n in moved:
        out[max(int((n["s"] - .5) * SR), 0):int((n["e"] + .5) * SR)] = False
    assert out.any() and np.array_equal(before[:, out], after[:, out])
    try:
        S.fit_chords(st, d, ids)
        raise AssertionError("이미 맞은 음을 또 옮김")
    except ValueError:
        pass
    for name, want in (("Bb", (10, "")), ("C#dim", (1, "dim")), ("Gsus4", (7, "sus4"))):
        assert S.parse_chord(name) == want


def test_files():
    """MIDI에 고친 박자표와 빠르기가 적힌다."""
    import pretty_midi

    from tracktool.notes import write_notes
    mid = pretty_midi.PrettyMIDI(str(write_notes({"bass": [(0.5, 1, 40, .8)]}, TMP / "m", 93.7, meter=3)[0]))
    assert mid.time_signature_changes[0].numerator == 3 and abs(mid.get_tempo_changes()[1][0] - 93.7) < .01 and abs(mid.instruments[0].notes[0].start - .5) < 1e-3


if __name__ == "__main__":
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        fn()
        print("통과:", fn.__name__)
    print("\n모든 테스트 통과.")
