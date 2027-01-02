"""AI에게 맡기는 일(tasks.py·mix_ai.py). 분리 모델은 가짜, 소리는 직접 만든다. python tests/test_tasks.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import effects, mix_ai, score, session, tasks  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.remaster import tone  # noqa: E402
from tracktool.separate import find_in  # noqa: E402

SR = 44100
LABEL = {"vocals": "보컬", "synth": "신스", "drums": "드럼", "bass": "베이스"}.get


def tune(hz, sec, on=((0, 1e9),), amp=0.2):
    t = np.arange(int(sec * SR)) / SR
    gate = sum(((t >= a) & (t < b)).astype(float) for a, b in on)
    return (np.tile(amp * np.sin(2 * np.pi * hz * t) * gate, (2, 1))).astype(np.float32)


class HighIsVoice:
    """1kHz 위를 보컬로 듣는 가짜 분리 모델."""
    names, over = ["vocal", "synth", "drums"], 1000

    def separate_chunk(self, wav, *a, **k):
        x = torch.fft.rfft(wav.float())
        f = torch.fft.rfftfreq(wav.shape[-1], 1 / SR)
        v = torch.fft.irfft(x * (f > self.over), n=wav.shape[-1])
        return torch.stack([v, wav - v, torch.zeros_like(wav)])


def song(d, tracks, notes):
    stems = {k: str(save_audio(a, SR, Path(d) / "stems" / f"{k}.wav", "float")) for k, a in tracks.items()}
    sc = {"notes": notes, "maybe": [], "beats": [i * .5 for i in range(40)], "bar": 0, "meter": 4, "chords": [], "seconds": 20.0, "tracks": list(stems), "peaks": {}, "marks": []}
    score._save(sc, stems, d)
    return stems


def make(d):
    (Path(d) / "stems").mkdir()
    leak = tune(1760, 20, [(5, 8), (12, 14)])
    return song(d, {"vocals": tune(1760, 20, [(0, 3)]), "synth": tune(220, 20) + leak, "drums": tune(100, 20)}, [
        {"t": "vocals", "s": 0.0, "e": 3.0, "p": 93, "v": .8}, {"t": "synth", "s": 0.0, "e": 9.0, "p": 57, "v": .8},
        {"t": "synth", "s": 5.0, "e": 8.0, "p": 93, "v": .7}, {"t": "synth", "s": 12.0, "e": 14.0, "p": 93, "v": .7}]), leak


def test_give():
    """신스에 섞인 보컬의 소리와 음표만 보컬로 간다. 트랙의 합은 그대로이고, 한 번에 되돌아온다."""
    with tempfile.TemporaryDirectory() as d:
        stems, leak = make(d)
        was = {k: load_audio(p)[0] for k, p in stems.items()}
        rows = tasks.give(stems, d, ["synth"], "vocals", LABEL, lambda f, m: None, "cpu", HighIsVoice())
        now = {k: load_audio(p)[0] for k, p in stems.items()}
        assert np.abs(sum(now.values()) - sum(was.values())).max() < 1e-5
        far = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()))  # noqa: E731
        assert far(now["synth"], tune(220, 20)) < 0.004 and far(now["vocals"], was["vocals"] + leak) < 0.004
        ns = [(n["t"], n["s"]) for n in score.load_score(stems, d)["notes"]]
        assert sorted(ns) == [("synth", 0.0), ("vocals", 0.0), ("vocals", 5.0), ("vocals", 12.0)], ns
        assert "5초를 찾아 보컬" in rows[0] and "0:05~0:08" in rows[0] and "음표 2개" in rows[1], rows
        score.undo(stems, d)
        assert all(np.array_equal(load_audio(p)[0], was[k]) for k, p in stems.items())
        assert sum(n["t"] == "synth" for n in score.load_score(stems, d)["notes"]) == 3


def test_give_warn():
    """트랙의 절반 넘게 옮겨 가면 알린다. 신스를 찾을 때는 덜 찾을 수 있다고 적는다."""
    with tempfile.TemporaryDirectory() as d:
        stems, _ = make(d)
        rows = tasks.give(stems, d, ["synth"], "vocals", LABEL, lambda f, m: None, "cpu", HighIsVoice())
        assert not any("절반 넘게" in r or "가지각색" in r for r in rows), rows
        score.undo(stems, d)
        rows = tasks.give(stems, d, ["drums"], "synth", LABEL, lambda f, m: None, "cpu", HighIsVoice())   # 드럼 트랙을 통째로 신스로 듣는다
        assert any("드럼 소리의 절반 넘게" in r for r in rows) and any("가지각색" in r for r in rows), rows
        score.undo(stems, d)


def test_give_all():
    """트랙을 말하지 않으면 모두 살피고, 섞이지 않은 트랙은 비트까지 그대로다. 찾지 못하면 아무것도 바꾸지 않는다."""
    with tempfile.TemporaryDirectory() as d:
        stems, _ = make(d)
        drums = Path(stems["drums"]).read_bytes()
        rows = tasks.give(stems, d, None, "vocals", LABEL, lambda f, m: None, "cpu", HighIsVoice())
        assert "드럼에는 섞인 것이 없었어요" in rows[-1] and Path(stems["drums"]).read_bytes() == drums
        for froms, to, why in ((["drums"], "vocals", "찾지 못했어요"), (["vocals"], "vocals", "살펴볼 다른 트랙")):
            rev = (Path(d) / "score.json").read_bytes()
            try:
                tasks.give(stems, d, froms, to, LABEL, lambda f, m: None, "cpu", HighIsVoice())
            except ValueError as e:
                assert why in str(e), e
            else:
                raise AssertionError(froms)
            assert (Path(d) / "score.json").read_bytes() == rev
        assert find_in(stems["drums"], "vocals", "cpu", model=HighIsVoice()) is None


def band(seed, lo, hi, db, sec=30):
    """lo~hi 음역의 잡음."""
    from scipy.signal import butter, sosfilt
    x = np.random.default_rng(seed).normal(size=(2, sec * SR))
    return (sosfilt(butter(2, (lo, hi), "band", fs=SR, output="sos"), x) * 10 ** (db / 20)).astype(np.float32)


def parts():
    return {"vocals": band(1, 200, 6000, -24), "drums": band(2, 50, 12000, -24), "bass": band(3, 40, 300, -14), "synth": band(4, 150, 8000, -24)}


def test_find():
    """말하지 않은 것은 범위 밖일 때만, 말한 것은 그 방향으로만 옮긴다."""
    span = {k: [-6, -5, -3, 0, 3, 5, 6] for k in (*mix_ai.CHECK, *(w[0] for w in mix_ai.WISHES.values()))}
    assert mix_ai.find({"drums.level": 5.9}, (), span) == [] and mix_ai.find({"drums.level": 9}, (), span)[0]["to"] == 6
    assert mix_ai.find({"vocals.uneven": -20}, (), span) == []   # 고른 보컬은 탈이 아니다
    for now, way, to in ((-10, 1, 0), (1, 1, 3), (4.5, 1, 6), (5.5, 1, 5.5), (10, -1, 0), (-1, -1, -3), (-5.5, -1, -5.5)):
        assert mix_ai.aim(now, span["drums.level"], way) == to, (now, way, mix_ai.aim(now, span["drums.level"], way))
    assert set(mix_ai.CHECK) | {w[0] for w in mix_ai.WISHES.values()} <= set(mix_ai.usual())


def test_balance():
    """보컬이 묻혔다고 하면 보컬 볼륨이 오르고, 다시 잰 값이 목표에 간다. 진단만 시키면 아무것도 바꾸지 않는다."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "stems").mkdir()
        p = parts()
        p["vocals"] = p["vocals"] * np.float32(.4)
        stems = song(d, p, [])
        rows, clips, steps = tasks.balance(stems, d, p, SR, ["vocal_up"], False, LABEL, lambda f, m: None)
        assert not clips and not steps and "보컬 크기: 지금" in rows[-1] and not session.load(d)["tracks"], rows
        rows, clips, steps = tasks.balance(stems, d, p, SR, ["vocal_up"], True, LABEL, lambda f, m: None)
        v = session.values(d, stems)
        assert v["vocals"]["gain"] > 2 and v["bass"]["gain"] == 0 and "보컬이 묻힘 →" in rows[0], (v, rows)
        got = mix_ai.measure({mix_ai.part_of(k): x * np.float32(10 ** (v[k]["gain"] / 20)) for k, x in p.items()}, SR)["vocals.over"]
        was = mix_ai.measure({mix_ai.part_of(k): x for k, x in p.items()}, SR)["vocals.over"]
        want = was + np.clip(mix_ai.aim(was, mix_ai.usual()["vocals.over"], 1) - was, -9, 9)
        assert abs(got - want) < 0.5, (was, got, want)
        a, b = (load_audio(c)[0] for c in clips)
        assert abs(mix_ai.lufs(a, SR) - mix_ai.lufs(b, SR)) < 1 and a.shape[1] > 11 * SR   # 크기를 맞춰 들려준다
        assert steps == 1
        session.step(stems, d)
        assert session.values(d, stems)["vocals"]["gain"] == 0


def test_balance_eq():
    """웅웅거린다고 하면 그 음역을 가장 많이 내는 부분의 효과를 깎고, 이미 건 효과와 볼륨 위에 더한다. 보컬이 들쭉날쭉하면 자동화를 그린다."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "stems").mkdir()
        p = parts()
        p["synth"] = effects.apply(p["synth"], SR, {"mid": 12, "midf": 280})
        stems = song(d, p, [])
        session.put(d, {"synth": {**session.PLAIN, "gain": -1.0, "fx": {"verb": .3}}})
        tasks.balance(stems, d, p, SR, ["less_mud"], True, LABEL, lambda f, m: None)
        fx = session.values(d, stems)["synth"]
        assert fx["fx"]["mid"] < -1 and fx["fx"]["midf"] == 280 and fx["fx"]["verb"] == .3 and fx["gain"] == -1, fx
        shape = np.repeat(10 ** (np.array([0, -12, 0, -12, 0, -12, 0, -12, 0, -12]) / 20), 3 * SR).astype(np.float32)
        q = {**p, "vocals": p["vocals"] * shape}
        rows, _, steps = tasks.balance(stems, d, q, SR, ["vocal_even"], True, LABEL, lambda f, m: None)
        ride = score.load_score(stems, d)["auto"]["vocals"]["gain"]
        y = effects.ride(q["vocals"], SR, {"gain": ride})
        spread = lambda v: mix_ai.measure({"vocals": v, "other": p["synth"]}, SR)["vocals.uneven"]  # noqa: E731
        assert steps == 1 and score.can_undo(stems, d)
        assert spread(y) < spread(q["vocals"]) - 1, (spread(q["vocals"]), spread(y), rows)


def test_balance_edges():
    """이미 걸어 둔 효과를 옮기지 않고, 막대 끝을 넘기지 않고, 견줄 수 없으면 바꾸지 않는다."""
    say = lambda f, m: None  # noqa: E731

    def refuses(tracks, want):
        try:
            tasks.balance(stems, d, tracks, SR, want, True, LABEL, say)
        except ValueError:
            return True
        return False

    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "stems").mkdir()
        p = parts()
        p["synth"] = effects.apply(p["synth"], SR, {"mid": 12, "midf": 280})
        stems = song(d, p, [])
        mine = {"mid": 3.0, "midf": 2000.0}
        session.put(d, {"synth": {**session.PLAIN, "fx": mine}, "vocals": {**session.PLAIN, "gain": 11.0}})
        rows, clips, steps = tasks.balance(stems, d, p, SR, ["less_mud"], True, LABEL, say)
        assert session.values(d, stems)["synth"]["fx"] == mine and not clips and not steps and "그대로 두었어요" in rows[-1], rows
        q = {**p, "vocals": p["vocals"] * np.float32(.2)}
        rows, clips, steps = tasks.balance(stems, d, q, SR, ["vocal_up"], True, LABEL, say)
        assert session.values(d, stems)["vocals"]["gain"] == 12 and steps == 1 and "+1.0dB" in " ".join(rows) and "막대 끝" in rows[-1], rows
        assert refuses({k: x * 0 for k, x in p.items()}, []) and refuses({"drums": p["drums"]}, ["drums_up"])
        tasks.balance(stems, d, {"drums": p["drums"]}, SR, [], False, LABEL, say)
        try:
            score.give_sound(stems, d, {"synth": p["synth"]}, "gone")
            raise AssertionError
        except ValueError:
            pass


def test_polish():
    """늘 15ms 늦게 치는 연주는 그대로 두고, 튀는 음만 그 버릇의 자리로 옮긴다. 다른 악기와 함께 당긴 음과 꾸밈음은 둔다."""
    from tracktool import polish
    beats = np.arange(0, 40, .5)
    good = np.arange(1, 37, .5) + .015
    assert polish.late(good, beats) == {} and polish.late(good[:8], beats) == {} and polish.late(np.sort(np.random.default_rng(0).uniform(1, 38, 70)), beats) == {}
    bad = good.copy()
    bad[20], bad[41] = bad[20] + .09, bad[41] - .08
    got = polish.late(bad, beats)
    assert set(got) == {20, 41} and all(abs(got[i] - good[i]) < .003 for i in got), got
    assert set(polish.late(bad, beats, [bad[20] + .01])) == {41}   # 다른 악기와 함께 친 음
    assert 0 not in polish.late(np.r_[good[30] - .08, good], beats)   # 꾸밈음
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "stems").mkdir()
        n, x = 40 * SR, np.zeros(40 * SR, np.float32)
        t = np.arange(int(.35 * SR)) / SR
        for s in bad:
            i = int(s * SR)
            x[i:i + len(t)] += (.3 * np.sin(2 * np.pi * 110 * t) * np.exp(-t * 6)).astype("f4")
        p = {"bass": np.stack([x, x]), "vocals": np.stack([x, x]) * 0 + np.float32(.05) * np.sin(2 * np.pi * 440 * np.arange(n) / SR).astype("f4")}
        stems = {k: str(save_audio(a, SR, Path(d) / "stems" / f"{k}.wav", "float")) for k, a in p.items()}
        score._save({"notes": [{"t": "bass", "s": float(s), "e": float(s) + .3, "p": 45, "v": .8} for s in bad], "maybe": [], "peaks": {k: [50] * 100 for k in stems}, "seconds": 40.0,
                     "beats": beats.tolist(), "bar": 0, "meter": 4, "chords": [], "easy": [], "tracks": list(stems), "hits": {}, "beats_by": "시험", "beats_tried": 99}, stems, d)
        rows, clips, steps = tasks.polish(stems, d, None, LABEL, lambda f, m: None)
        now = sorted(z["s"] for z in score.load_score(stems, d)["notes"])
        assert np.abs(np.array(now) - good).max() < .004 and steps == 1 and len(clips) == 2 and "2개가 튀어" in rows[0] and any("노래는" in r for r in rows), rows
        y, loud = load_audio(stems["bass"])[0][0], lambda a, s: float((a[int(s * SR):int((s + .03) * SR)] ** 2).mean())  # noqa: E731
        assert loud(y, good[20]) > 50 * loud(x, good[20]) and np.array_equal(load_audio(stems["vocals"])[0], p["vocals"])   # 소리도 그 자리로
        rows, clips, steps = tasks.polish(stems, d, None, LABEL, lambda f, m: None)
        assert not steps and not clips and "바꾼 것은 없어요." in rows
        for k in ("vocals",):
            try:
                tasks.polish(stems, d, [k], LABEL, lambda f, m: None)
                raise AssertionError
            except ValueError as e:
                assert "노래는" in str(e)
        score.undo(stems, d)
        assert np.array_equal(load_audio(stems["bass"])[0], p["bass"])


def test_low():
    """저음을 올릴 때는 저음이 모자란 부분을, 줄일 때는 저음을 가장 많이 내는 부분을 고른다."""
    p = {mix_ai.part_of(k): x for k, x in parts().items()}
    p["bass"] = effects.apply(p["bass"], SR, {"low": -15}) * np.float32(.3)
    p["drums"] = effects.apply(p["drums"], SR, {"low": 15})
    span = {**mix_ai.usual(), "mix.low": [-90, -80, -70, 90, 95, 98, 99]}   # 아직 올릴 데가 있는 곡으로 본다
    assert list(mix_ai.prescribe(p, SR, ["more_low"], span)["eq"]) == ["bass"]
    assert list(mix_ai.prescribe(p, SR, ["less_low"], span)["eq"]) == ["drums"]


def test_parts():
    assert [tasks.josa(w, "으로/로") for w in ("보컬", "베이스", "저음", "Lead")] == ["보컬로", "베이스로", "저음으로", "Lead으로(로)"] and tasks.josa("크기", "이/가") == "크기가"
    assert [mix_ai.part_of(k) for k in ("lead-vocal", "kick", "bass", "synth", "other-ai-piano", "drums-1")] == ["vocals", "drums", "bass", "other", "other", "drums"]
    m = mix_ai.measure({"vocals": parts()["vocals"], "other": np.zeros((2, 30 * SR), np.float32)}, SR)
    assert "other.level" not in m and np.isfinite(list(m.values())).all()
    assert len(tone(parts()["vocals"], SR)[0]) == len(mix_ai.BANDS) and np.allclose(tone(parts()["vocals"], SR)[0], mix_ai.BANDS)


if __name__ == "__main__":
    for t in (test_parts, test_give, test_give_warn, test_give_all, test_find, test_balance, test_balance_eq, test_balance_edges, test_polish, test_low):
        t()
        print("통과:", t.__name__)
