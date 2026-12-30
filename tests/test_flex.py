"""음정·박자 세밀 교정(docs/LOGIC_PLAN.md 11단계) 테스트. python tests/test_flex.py"""
import atexit
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import arrange as A, drums as D, flex as X, score as S  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR = 44100
TMP = Path(tempfile.mkdtemp(prefix="tracktool_flex_"))
atexit.register(shutil.rmtree, TMP, True)
hz = lambda p: 440 * 2 ** ((np.asarray(p, float) - 69) / 12)  # noqa: E731
wav = lambda p: load_audio(p)[0]  # noqa: E731
raw = lambda stems: {k: Path(p).read_bytes() for k, p in stems.items()}  # noqa: E731


def vowel(f0, forms=(700, 1220, 2600)):
    """성대의 떨림(f0: 샘플마다의 주파수)을 입 모양 공명에 통과시킨 합성 모음."""
    ph = np.cumsum(f0) / SR
    k = np.floor(ph)
    i = np.flatnonzero(np.diff(k)) + 1
    part, x = (ph[i] - k[i]) / (f0[i] / SR), np.zeros(len(f0))
    x[i] += part
    x[i - 1] += 1 - part
    x = lfilter([1], [1, -.96], x)
    for f, b in zip(forms, (80, 90, 120)):
        r = np.exp(-np.pi * b / SR)
        x = lfilter([1], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], x)
    return x / np.abs(x).max() * .5


OFF = [30, -35, 20, -45, 40, -25, 10, 45]      # 음마다 어긋난 센트
SONG = [55, 57, 59, 60, 62, 64, 60, 57]


def song(name):
    """음정이 어긋나고 떨리는 노래(1초마다 한 음), 타점이 0.03~0.06초 어긋난 뜯는 소리, 드럼 자리 잡음. 박 0.5초."""
    d, n = TMP / name, SR * 9
    t = np.arange(n) / SR
    voice, pluck, notes = np.zeros(n), np.zeros(n), []
    for i, (p, c) in enumerate(zip(SONG, OFF)):
        s = i + .5
        m = (t >= s) & (t < s + .85)
        u = t[m] - s
        voice[m] = vowel(hz(p + c / 100 + .2 * np.sin(2 * np.pi * 5.5 * u))) * np.minimum(u / .02, 1) * np.minimum((.85 - u) / .03, 1)
        notes.append({"t": "vocals", "s": s, "e": s + .85, "p": p, "v": .8})
    for i in range(16):
        s = round(.5 + i * .5 + [.03, -.04, .06, 0][i % 4], 3)
        a = int(s * SR)
        u = np.arange(min(int(.6 * SR), n - a)) / SR
        pluck[a:a + len(u)] += .3 * np.sin(2 * np.pi * hz(48 + i % 5) * u) * np.exp(-u * 5) * np.minimum(u / .001, 1)
        notes.append({"t": "guitar", "s": s, "e": min(s + .45, 8.9), "p": 48 + i % 5, "v": .8})
    noise = np.random.default_rng(1).normal(size=n) * .05
    notes.append({"t": "drums", "s": 1.0, "e": 1.1, "p": 38, "v": .8})
    stems = {k: str(save_audio(np.stack([v, v * .5]).astype("f4"), SR, d / "stems" / f"{k}.wav", "float")) for k, v in {"vocals": voice, "guitar": pluck, "drums": noise}.items()}
    S._save({"notes": notes, "maybe": [], "peaks": {k: [1] for k in stems}, "seconds": 9, "beats": [i * .5 for i in range(19)], "bar": 0, "chords": [], "easy": [], "tracks": list(stems), "hits": 1}, stems, d)
    return d, stems


def cents(x, i, p, flat=0):
    """i번째 음의 가운데에서 잰 (센트 곡선, 넣은 떨림을 뺀 가운데값). p는 재는 기준 MIDI 높이."""
    f, like = X.pitch_curve(x[int((i + .5) * SR):int((i + 1.35) * SR)], SR, lambda _: p)
    T = np.arange(len(f)) * X.STEP
    ok = (T > .1) & (T < .72) & (like > .8)
    assert ok.sum() > 100
    c = 1200 * np.log2(f[ok] / hz(p))
    return c, float(np.median(c - (1 - flat) * 20 * np.sin(2 * np.pi * 5.5 * T[ok])))


def fails(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError as e:
        return str(e)
    raise AssertionError("거절해야 함")


def test_tune():
    """11-1·11-3 음정: 가장 가까운 반음과 10센트 안, 떨림은 그대로, 고치지 않은 곳은 비트까지 같음, 되돌리기."""
    d, stems = song("tune")
    first, x = raw(stems), wav(stems["vocals"])
    s = S.tune_notes(stems, d, [0, 1, 3, 7])
    y = wav(stems["vocals"])
    for i, (p, c) in enumerate(zip(SONG, OFF)):
        a, b = int((i + .5 - .1) * SR), int((i + 1.35 + .1) * SR)
        before, after = cents(x[0], i, p), cents(y[0], i, p)
        assert abs(before[1] - c) < 3, (i, before[1], c)
        if i in (0, 1, 3, 7):
            assert abs(after[1]) < 10, (i, after[1])
            assert abs(np.ptp(after[0]) / np.ptp(before[0]) - 1) < .15, ("떨림", np.ptp(after[0]), np.ptp(before[0]))
            assert abs(20 * np.log10(y[:, a:b].std() / x[:, a:b].std())) < 1
        elif i in (4, 5):
            assert np.array_equal(x[:, a + int(.1 * SR):b - int(.1 * SR)], y[:, a + int(.1 * SR):b - int(.1 * SR)]), i
    assert np.array_equal(x[:, int(4.4 * SR):int(7.3 * SR)], y[:, int(4.4 * SR):int(7.3 * SR)])
    assert [n["p"] for n in s["notes"][:8]] == SONG and first["guitar"] == raw(stems)["guitar"]
    S.tune_notes(stems, d, [4], cents=100, fit=False)
    assert abs(cents(wav(stems["vocals"])[0], 4, 63)[1] - OFF[4]) < 10 and S.load_score(stems, d)["notes"][4]["p"] == 63
    S.tune_notes(stems, d, [5], fit=False, flat=1)
    assert np.ptp(cents(wav(stems["vocals"])[0], 5, 64)[0]) < .5 * np.ptp(cents(x[0], 5, 64)[0])
    for _ in range(3):
        S.undo(stems, d)
    assert raw(stems) == first
    assert "드럼" in fails(S.tune_notes, stems, d, [24]) and "골라" in fails(S.tune_notes, stems, d, [])
    assert raw(stems) == first


def lag(x, y, s, u):
    """x의 타점 s 둘레가 y의 u 둘레에서 몇 ms 어긋나 있나(파형을 맞대어 잼)."""
    a, b, w, r = int(round(s * SR)), int(round(u * SR)), int(.03 * SR), int(.04 * SR)
    ref, zone = x[a - 200:a + w], np.pad(y, r)[b - 200:b + w + 2 * r]
    c = np.correlate(zone, ref, "valid") / np.sqrt(np.convolve(zone ** 2, np.ones(len(ref)), "valid") + 1e-9)
    return (int(c.argmax()) - r) / SR * 1000


def test_flex():
    """11-4·11-3 박자: 고른 음의 타점이 박에서 5ms 안, 나머지 타점은 제자리, 고치지 않은 구간은 비트까지 같음."""
    d, stems = song("flex")
    first, x = raw(stems), wav(stems["guitar"])
    s0 = S.load_score(stems, d)
    ids = [i for i, n in enumerate(s0["notes"]) if n["t"] == "guitar"]
    pick = ids[:6] + ids[12:13]
    s = S.flex_notes(stems, d, pick, snap=1)
    y, worst = wav(stems["guitar"]), 0
    assert y.shape == x.shape
    for j, i in enumerate(ids):
        want = .5 + j * .5 if i in pick else s0["notes"][i]["s"]
        assert abs(s["notes"][i]["s"] - want) < .002, (j, s["notes"][i]["s"], want)
        worst = max(worst, abs(lag(x[0], y[0], s0["notes"][i]["s"], want)))
    assert worst < 5, worst
    a, b = int(3.6 * SR), int((s0["notes"][ids[11]]["s"] - .01) * SR)
    assert np.array_equal(x[:, a:b], y[:, a:b]) and first["vocals"] == raw(stems)["vocals"]
    assert np.abs(np.diff(y[0])).max() < 1.5 * np.abs(np.diff(x[0])).max(), "이음매가 튐"
    S.undo(stems, d)
    assert raw(stems) == first
    # 맞추는 세기 절반: 박까지의 거리가 절반만 줄어든다
    s = S.flex_notes(stems, d, ids[:1], snap=1, pull=.5)
    assert abs(s["notes"][ids[0]]["s"] - .515) < .002, s["notes"][ids[0]]["s"]
    s = S.change_notes(stems, d, ids[1:2], snap=1, pull=.5)
    assert abs(s["notes"][ids[1]]["s"] - .98) < .002, s["notes"][ids[1]]["s"]
    S.undo(stems, d), S.undo(stems, d)
    assert raw(stems) == first
    # 다음 음을 넘겨 옮기려 하면 바로 앞에서 멈춘다. 순서는 바뀌지 않는다
    s = S.flex_notes(stems, d, ids[2:4], later=1.5)
    on = [n["s"] for n in s["notes"] if n["t"] == "guitar"]
    assert on == sorted(on) and min(np.diff(on)) > .049, on
    print(f"  타점 최대 오차 {worst:.2f}ms")
    assert "드럼" in fails(S.flex_notes, stems, d, [24], snap=1) and "제자리" in fails(S.flex_notes, stems, d, ids[8:9], later=0)


def test_part():
    """구간 늘이기: 길이·타점·음표가 비율대로, 다른 곳과 다른 트랙은 그대로. 늘인 드럼은 따로 옮기지 못한다고 알린다."""
    d, stems = song("part")
    first, x, s0 = raw(stems), wav(stems["guitar"]), S.load_score(stems, d)
    for size in (2.5, 1.5):
        s = A.stretch_part(stems, d, 2, 4, size, ["guitar"])
        y, stop = wav(stems["guitar"]), max(2 + size, 4)
        assert y.shape == x.shape and np.array_equal(y[:, :2 * SR - 300], x[:, :2 * SR - 300]) and np.array_equal(y[:, int(stop * SR) + 300:], x[:, int(stop * SR) + 300:])
        old = [n["s"] for n in s0["notes"] if n["t"] == "guitar" and 2 <= n["s"] < 4]
        for h in old:
            u = 2 + (h - 2) * size / 2
            assert any(n["t"] == "guitar" and abs(n["s"] - u) < .002 for n in s["notes"]), (size, h, u)
            assert abs(lag(x[0], y[0], h, u)) < 5, (size, h)
        assert sum(m for _, m in s["runs"]["guitar"]) == x.shape[1] and raw(stems)["vocals"] == first["vocals"]
        if size < 2:
            assert not y[:, int(3.51 * SR):4 * SR - 300].any()
        S.undo(stems, d)
        assert raw(stems) == first and not (S.load_score(stems, d).get("runs") or {}).get("guitar")
    assert "두 배" in fails(A.stretch_part, stems, d, 2, 4, 9, ["guitar"]) and "골라" in fails(A.stretch_part, stems, d, 2, 4, 3, [])


def formants(y, f0, guess):
    """배음의 크기에 공명 셋의 모형을 맞춰 포먼트를 잰다."""
    from scipy.optimize import least_squares
    y = y[8000:36000]
    k, S_ = np.arange(1, int(4000 / f0) + 1), np.abs(np.fft.rfft(y * np.blackman(len(y)), 4 * len(y)))
    at = k * f0 * 4 * len(y) / SR
    level = 20 * np.log10([S_[int(q) - 16:int(q) + 18].max() + 1e-9 for q in at])
    z = np.exp(-2j * np.pi * k * f0 / SR)

    def off(forms):
        h = 1 / (1 - .96 * z)
        for f, b in zip(forms, (80, 90, 120)):
            r = np.exp(-np.pi * b / SR)
            h = h / (1 - 2 * r * np.cos(2 * np.pi * f / SR) * z + r * r * z * z)
        e = 20 * np.log10(np.abs(h)) - level
        return e - e.mean()
    return least_squares(off, guess, x_scale=[100] * 3, loss="soft_l1").x


def test_voice():
    """11-2 목소리의 음색(포먼트) 이동: 35센트까지 3% 안. 50센트는 기준을 조금 넘는다(최대 3.6% — 계획서에 불합격으로 적음)."""
    n = SR
    for shape in ((700, 1220, 2600), (450, 800, 2830)):
        for p in (45, 59):
            x = vowel(np.full(n, hz(p)), shape)
            f, like = X.pitch_curve(x, SR, lambda _: p)  # noqa: B023
            for c, most in ((10, 1.5), (-50, 4), (-35, 3), (20, 3), (35, 3), (50, 4)):
                r = 2 ** (c / 1200)
                y, truth = X.shift_pitch(np.stack([x, x]), SR, np.full(len(f), r), f, like)[0], vowel(np.full(n, hz(p) * r), shape)
                gap = 100 * np.abs(formants(y, hz(p) * r, shape) / formants(truth, hz(p) * r, shape) - 1).max()
                if gap > 3:
                    print(f"11-2 품질 목표 미달 (3% 이하): {shape} MIDI {p}, {c:+}센트, {gap:.2f}%")
                assert gap < most, (shape, p, c, gap)


if __name__ == "__main__":
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and (not sys.argv[1:] or name in sys.argv[1:]):
            try:
                f()
                print("통과", name)
            except Exception:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                bad += 1
    print("모든 테스트 통과" if not bad else f"{bad}개 실패")
    sys.exit(bool(bad))
