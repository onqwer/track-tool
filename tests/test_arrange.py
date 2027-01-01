"""구간 편집(docs/LOGIC_PLAN.md 8단계) 테스트. python tests/test_arrange.py"""
import atexit
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import os  # noqa: E402
os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import arrange as A, drums as D, score as S  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR = 44100
TMP = Path(tempfile.mkdtemp(prefix="tracktool_arrange_"))
atexit.register(shutil.rmtree, TMP, True)


def song(name, sec=16, extra=None):
    """박 0.5초, 마디 2초. 음마다 높이가 다른 기타, 쉬지 않는 베이스, 드럼 자리 잡음."""
    d, n, rng = TMP / name, SR * sec, np.random.default_rng(1)
    x = np.arange(n) / SR
    guitar, notes = np.zeros(n, np.float32), []
    for i in range(sec):
        s, p = i + 0.0, 60 + i
        m = (x >= s) & (x < s + .8)
        guitar[m] += (.3 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * (x[m] - s)) * np.minimum((x[m] - s) / .002, 1) * np.minimum((s + .8 - x[m]) / .01, 1)).astype("f4")
        notes.append({"t": "guitar", "s": s, "e": s + .8, "p": p, "v": .8})
    bass = (.3 * np.sin(2 * np.pi * 110.3 * x)).astype("f4")
    notes.append({"t": "bass", "s": 0.0, "e": float(sec), "p": 45, "v": .7})
    y = {"guitar": guitar, "bass": bass, "drums": (rng.normal(size=n) * .05).astype("f4")} | (extra or {})
    stems = {k: str(save_audio(np.stack([v, v * .5]), SR, d / "stems" / f"{k}.wav", "float")) for k, v in y.items()}
    beats = [i * .5 for i in range(sec * 2)]
    names = ["C", "Am", "F", "G"]
    chords = [{"s": i * 2.0, "e": i * 2 + 2.0, "n": names[i % 4]} for i in range(sec // 2)]
    S._save({"notes": notes, "maybe": [], "peaks": {k: [1] for k in y}, "seconds": sec, "beats": beats, "bar": 0, "chords": chords, "easy": [dict(c) for c in chords],
             "tracks": list(stems), "hits": 1, "marks": [{"s": 0.0, "n": "A"}, {"s": 8.0, "n": "B"}]}, stems, d)
    return d, stems


wav = lambda p: load_audio(p)[0]  # noqa: E731
raw = lambda stems: {k: Path(p).read_bytes() for k, p in stems.items()}  # noqa: E731


def test_same():
    """8-1 편집하지 않은 목록은 비트까지 같다. 잘랐다가 그대로 이어도 같다."""
    x = np.random.default_rng(0).normal(size=(2, SR * 3)).astype("f4")
    assert np.array_equal(A.render(x, [(0, x.shape[1])], SR), x)
    assert A.tidy_runs([(0, 1000), (1000, 0), (1000, x.shape[1] - 1000)]) == [(0, x.shape[1])]
    n = x.shape[1]
    # 뺐다가 같은 자리에 도로 넣은 것과 같은 목록은 원본이다
    assert A.compose(A.plan("move", n, 5000, 9000, 20000), A.plan("move", n, 16000, 20000, 5000)) == [(0, n)]
    # 두 번 고친 것을 한 목록으로 합쳐도 놓이는 조각이 같다
    one, two = A.plan("cut", n, 5000, 9000), A.plan("repeat", n - 4000, 20000, 30000, times=2)
    marks = np.arange(n, dtype=np.float32)[None] + 1
    twice = np.concatenate([marks[:, s:s + m] for s, m in A.compose(one, two)], 1)
    step = np.concatenate([marks[:, s:s + m] for s, m in one], 1)
    assert np.array_equal(twice, np.concatenate([step[:, s:s + m] for s, m in two], 1))


def test_place():
    """8-2 옮긴 구간은 샘플까지 제자리, 이음매는 -50dB 아래."""
    rng = np.random.default_rng(3)
    n, a, b, to = SR * 6, 61234, 112345, 200001
    x = rng.normal(size=(2, n)).astype("f4")
    fade = int(A.FADE * SR) + 1
    y = A.render(x, A.plan("copy", n, a, b, to), SR)
    assert y.shape[1] == n + b - a and np.array_equal(y[:, to:to + b - a - fade], x[:, a:b - fade]) and np.array_equal(y[:, to + b - a:], x[:, to:])
    y = A.render(x, A.plan("copy", n, a, b, to, whole=False), SR)
    assert y.shape[1] == n and np.array_equal(y[:, to:to + b - a - fade], x[:, a:b - fade]) and np.array_equal(y[:, to + b - a:], x[:, to + b - a:])
    y = A.render(x, A.plan("move", n, a, b, to), SR)
    assert y.shape[1] == n and np.array_equal(y[:, to - (b - a):to - fade], x[:, a:b - fade])

    # 끊김: 이음매 둘레 40ms에서 원래 소리에 없던 5kHz 위 소리가 차지하는 에너지. 자르는 자리를 바꿔 가며 가장 나쁜 것
    t = np.arange(n) / SR
    worst = {True: -200.0, False: -200.0}
    for f in (110.3, 441.7, 1318.5):
        s = (.5 * np.sin(2 * np.pi * f * t))[None].astype("f4")
        for cut in rng.integers(1000, 60000, 8):
            for soft in (True, False):
                runs = A.plan("cut", n, 70000, 70000 + int(cut))
                y = A.render(s, runs, SR) if soft else np.concatenate([s[:, p:p + m] for p, m in runs], 1)
                w = y[0, 70000 - 1764:70000 + 1764] * np.hanning(3528)
                e = np.abs(np.fft.rfft(w)) ** 2
                worst[soft] = max(worst[soft], 10 * np.log10(e[int(5000 * 3528 / SR):].sum() / e.sum()))
    print(f"  이음매 끊김: 겹치면 {worst[True]:.1f}dB, 그냥 붙이면 {worst[False]:.1f}dB")
    assert worst[True] < -50 < worst[False]


def test_together():
    """8-3 소리·음표·박·화음·표시·MIDI가 함께 움직인다. 8-4 되돌리면 처음과 같다."""
    import mido

    from tracktool.notes import write_notes
    d, st = song("whole")
    start, first = raw(st), S.load_score(st, d)

    def onsets(path):
        """소리에서 직접 잰 기타 음의 (시작, 음높이)."""
        x = wav(path)[0]
        e = np.abs(x).reshape(-1, 441).max(1) if len(x) % 441 == 0 else np.abs(x[:len(x) // 441 * 441]).reshape(-1, 441).max(1)
        at = [i for i in range(len(e)) if e[i] > .1 and (i < 4 or e[i - 4:i].max() < .02 or i == 0)]
        out = []
        for i in at:
            if out and i * .01 - out[-1][0] < .3:
                continue
            w = x[i * 441 + 2000:i * 441 + 2000 + 16384]
            out.append((i * .01, round(69 + 12 * np.log2(np.abs(np.fft.rfft(w * np.hanning(len(w)), 1 << 18)).argmax() * SR / (1 << 18) / 440))))
        return out

    def agree(score, bars):
        g = sorted((n["s"], n["p"]) for n in score["notes"] if n["t"] == "guitar")
        heard = onsets(st["guitar"])
        assert len(g) == len(heard) and all(abs(a - c) < .02 and b == p for (a, b), (c, p) in zip(g, heard)), (g, heard)
        assert np.allclose(np.diff(score["beats"]), .5, atol=.0021) and score["bar"] == 0 and len(score["beats"]) == bars * 4
        assert abs(score["seconds"] - bars * 2) < 1e-3 and all(load_audio(p)[0].shape[1] == bars * 2 * SR for p in st.values())
        # 화음이 바뀌는 자리의 음: 원래 마디 m의 화음은 names[m % 4], 첫 음은 60 + 2m
        for c in score["easy"]:
            for s, p in g:
                if c["s"] - .01 <= s < c["e"] - .01:
                    assert ["C", "Am", "F", "G"][(p - 60) // 2 % 4] == c["n"], (c, s, p)
        midi = next(p for p in write_notes({k: v for k, v in S.notes_by_track(score).items() if k == "guitar"}, d / "m", 120) if p.suffix == ".mid")
        t, got = 0.0, []
        for m in mido.MidiFile(str(midi)):
            t += m.time
            if m.type == "note_on" and m.velocity:
                got.append((t, m.note))
        assert len(got) == len(g) and all(abs(a - c) < .003 and b == p for (a, b), (c, p) in zip(g, sorted(got)))

    s = A.edit_part(st, d, "cut", 4, 8)             # 3·4마디를 뺀다
    agree(s, 6)
    assert [m["s"] for m in s["marks"]] == [0, 4] and [c["n"] for c in s["easy"]] == ["C", "Am", "C", "Am", "F", "G"]
    s = A.edit_part(st, d, "repeat", 0, 4, times=2)  # 앞의 두 마디를 두 번 더
    agree(s, 10)
    s = A.edit_part(st, d, "move", 12, 16, 0)       # 뒤의 두 마디를 맨 앞으로
    agree(s, 10)
    s = A.edit_part(st, d, "blank", 4, 6)           # 빈 마디
    agree(s, 11)
    assert not np.abs(wav(st["bass"])[:, int(4.0 * SR):int(5.99 * SR)]).any()
    assert not [n for n in s["notes"] if 4.01 < n["s"] < 5.9]
    assert [tuple(r) for r in S.load_score(st, d)["time"]] == s["time"]
    for _ in range(4):
        S.undo(st, d)
    now = S.load_score(st, d)
    assert raw(st) == start and {k: now.get(k) for k in first} == first
    for _ in range(4):
        S.redo(st, d)
    agree(S.load_score(st, d), 11)


def test_tracks_only():
    """고른 트랙만: 길이와 다른 트랙은 그대로, 놓는 자리를 덮어쓴다."""
    d, st = song("some")
    start = raw(st)
    s = A.edit_part(st, d, "copy", 0, 2, 6, names=["guitar"])
    assert {k for k, v in raw(st).items() if v != start[k]} == {"guitar"} and s["seconds"] == 16 and s["beats"][-1] == 15.5
    a, b = wav(st["guitar"]), load_audio(st["guitar"])[0]
    assert np.array_equal(a[:, 6 * SR:8 * SR - 300], b[:, 0:2 * SR - 300])
    assert [n["p"] for n in s["notes"] if n["t"] == "guitar" and 5.9 < n["s"] < 8] == [60, 61]
    s = A.edit_part(st, d, "cut", 10, 12, names=["guitar", "bass"])
    assert not wav(st["bass"])[:, 10 * SR:12 * SR - 300].any() and len([n for n in s["notes"] if n["t"] == "bass"]) == 1
    S.undo(st, d), S.undo(st, d)
    assert raw(st) == start
    for bad in (dict(op="blank", start=0, end=2, names=["bass"]), dict(op="cut", start=0, end=16), dict(op="cut", start=3, end=3), dict(op="copy", start=0, end=2, at=16, names=["bass"]),
                dict(op="move", start=0, end=4, at=2), dict(op="cut", start=0, end=2, names=[]), dict(op="move", start=2, end=4, at=4)):
        try:
            A.edit_part(st, d, **bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert raw(st) == start and not list(d.glob("stems/*.part"))


def test_drums_follow():
    """구간을 고친 뒤에도 드럼 원자료가 같은 자리로 따라가, 타격을 옮긴 소리가 정답과 같다."""
    rng, n = np.random.default_rng(5), SR * 12
    hit = lambda f, tau: (np.sin(2 * np.pi * f * np.arange(int(.3 * SR)) / SR) + .3 * rng.normal(size=int(.3 * SR))) * np.exp(-np.arange(int(.3 * SR)) / tau / SR) * .4  # noqa: E731
    kick, snare = hit(60, .08), hit(200, .06)
    parts = {"kick": np.zeros(n), "snare": np.zeros(n)}
    for i in range(24):
        a, v = int((i * .5 + .02) * SR), 1 - .02 * (i % 5)
        one = (kick if i % 2 == 0 else snare) * v
        m = min(len(one), n - a)
        parts["kick" if i % 2 == 0 else "snare"][a:a + m] += one[:m]
    d, st = song("drums", 12, {"drums": (parts["kick"] + parts["snare"]).astype("f4")})
    for k, v in parts.items():
        save_audio(np.stack([v, v * .5]).astype("f4") / D.RAW_GAIN ** -1, SR, d / "stems" / "raw" / f"{k}.flac", "flac")
    s = S.load_score(st, d)
    s["notes"] += D.hits_in({"drums": st["drums"]})
    S._save(s, st, d)
    hits = lambda s: [(i, x) for i, x in enumerate(s["notes"]) if x["t"] == "drums"]  # noqa: E731
    assert len(hits(s)) >= 22
    s = A.edit_part(st, d, "cut", 2, 5)
    s = A.edit_part(st, d, "move", 1, 2, 0, names=["drums"])
    fresh = D.hits_in({"drums": st["drums"]}, s)
    assert len(fresh) == len(hits(s)) and all(abs(a["s"] - b["s"]) < .012 and a["p"] == b["p"] for a, (_, b) in zip(sorted(fresh, key=lambda x: x["s"]), hits(s)))
    i, note = next((i, x) for i, x in hits(s) if x["s"] > 6 and x["p"] == 38)
    before = wav(st["drums"])
    S.change_notes(st, d, [i], later=.2)
    after = wav(st["drums"])
    gone = after[0, int((note["s"] - .005) * SR):int((note["s"] + .15) * SR)]
    was = before[0, int((note["s"] - .005) * SR):int((note["s"] + .15) * SR)]
    left = 10 * np.log10((gone ** 2).sum() / (was ** 2).sum())
    assert left < -10, left
    # 옮긴 타격의 조각이 구간 안에 온전하면 계속 쓰고, 잘리면 버린다
    s = A.edit_part(st, d, "cut", 0, 1)
    moved = [x for _, x in hits(s) if x.get("w")]
    assert len(moved) == 1 and abs(moved[0]["s"] - (note["s"] + .2 - 1)) < .002
    s = A.edit_part(st, d, "cut", moved[0]["s"] + .05, moved[0]["s"] + .4)
    assert not [x for _, x in hits(s) if x.get("w")]
    assert A.again({"drums": str(save_audio(np.stack([parts["kick"] + parts["snare"]] * 2).astype("f4"), SR, d / "new.wav", "float"))}, d)
    assert load_audio(d / "new.wav")[0].shape[1] == wav(st["drums"]).shape[1]


def test_marks():
    d, st = song("marks", 64)
    s = S.load_score(st, d)
    s = A.set_marks(st, d, [{"s": 32, "n": "  후렴 "}, {"s": 0, "n": "절"}, {"s": 5, "n": ""}])
    assert s["marks"] == [{"s": 0, "n": "절"}, {"s": 32, "n": "후렴"}]
    assert S.can_undo(st, d) == "note" and S.undo(st, d)["marks"][1]["n"] == "B"


def test_swing():
    g = S._grid([0, 1, 2], 2, True)
    assert np.allclose(sorted(g), [0, 2 / 3, 1, 5 / 3, 2])
    assert np.allclose(sorted(S._grid([0, 1], 4, True)), [0, 1 / 3, .5, 5 / 6, 1])


def test_keys_follow():
    """N5 구간마다의 조(keys)가 화음처럼 옮겨지고, 곡 전체의 조(key)는 남은 구간에서 가장 긴 조가 된다. 되돌리면 처음과 같다."""
    d, st = song("keys")
    s = S.load_score(st, d)
    s |= {"key": "C major", "keys": [{"s": 0.0, "e": 8.0, "n": "C major"}, {"s": 8.0, "e": 16.0, "n": "A minor"}]}
    S._save(s, st, d)
    s = A.edit_part(st, d, "cut", 0, 6)              # 앞 세 마디를 뺀다: C장조 2초, A단조 8초가 남는다
    assert s["keys"] == [{"s": 0.0, "e": 2.0, "n": "C major"}, {"s": 2.0, "e": 10.0, "n": "A minor"}] and s["key"] == "A minor"
    assert S.load_score(st, d)["key"] == "A minor"
    s = A.edit_part(st, d, "repeat", 0, 2, times=4)  # C장조 마디를 네 번 더: C장조 10초, A단조 8초
    assert s["keys"] == [{"s": 0.0, "e": 10.0, "n": "C major"}, {"s": 10.0, "e": 18.0, "n": "A minor"}] and s["key"] == "C major"
    s = A.edit_part(st, d, "move", 16, 18, 0)        # 끝의 A단조 한 마디를 맨 앞으로
    assert [(k["s"], k["e"], k["n"]) for k in s["keys"]] == [(0.0, 2.0, "A minor"), (2.0, 12.0, "C major"), (12.0, 18.0, "A minor")]
    assert s["key"] == "C major"
    s = A.edit_part(st, d, "blank", 2, 4)            # 빈 마디에는 조가 없다
    assert [(k["s"], k["e"]) for k in s["keys"]] == [(0.0, 2.0), (4.0, 14.0), (14.0, 20.0)] and s["seconds"] == 20
    for _ in range(4):
        S.undo(st, d)
    now = S.load_score(st, d)
    assert now["key"] == "C major" and now["keys"] == [{"s": 0.0, "e": 8.0, "n": "C major"}, {"s": 8.0, "e": 16.0, "n": "A minor"}]
    # 조가 없는 예전 노트: 편집해도 key·keys가 생기지 않는다
    d, st = song("nokeys")
    s = A.edit_part(st, d, "cut", 0, 2)
    assert "keys" not in s and "key" not in s and len(s["chords"]) == 7
    # 남은 구간에 조가 하나도 없으면 둘 다 뺀다(악보가 음으로 조를 어림한다)
    d, st = song("shortkeys")
    s = S.load_score(st, d)
    s |= {"key": "D major", "keys": [{"s": 0.0, "e": 2.0, "n": "D major"}]}
    S._save(s, st, d)
    s = A.edit_part(st, d, "cut", 0, 2)
    assert "keys" not in s and "key" not in s


if __name__ == "__main__":
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        fn()
        print("통과:", fn.__name__)
    print("\n모든 테스트 통과.")
