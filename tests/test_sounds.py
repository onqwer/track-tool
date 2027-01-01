"""소리 바꾸기(docs/LOGIC_PLAN.md 12단계) 테스트. python tests/test_sounds.py"""
import atexit
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import os  # noqa: E402
os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import arrange as A, drums as D, play as P, score as S, sounds as SO  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402

SR = 44100
TMP = Path(tempfile.mkdtemp(prefix="tracktool_sounds_"))
atexit.register(shutil.rmtree, TMP, True)
rng = np.random.default_rng(3)


def hit(kind, n=SR // 3):
    t = np.arange(n) / SR
    if kind == "kick":
        return np.sin(2 * np.pi * (50 * t + 3 * (1 - np.exp(-t * 40)))) * np.exp(-t * 14) * .8
    if kind == "snare":
        return (np.random.default_rng(1).normal(size=n) * .25 + .3 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 22)
    return np.diff(np.random.default_rng(2).normal(size=n + 1)) * .12 * np.exp(-t * 60)


def song(name):
    """박 0.5초. 킥 1·3박, 스네어 2·4박, 하이햇 반 박마다. 분리 원자료까지 갖춘 드럼 트랙. 시각은 1ms 단위로 흔든다."""
    d, n = TMP / name, SR * 13
    times = {"kick": [i + .5 for i in range(12)], "snare": [i + 1.0 for i in range(12)], "hh": [i * .25 + .5 for i in range(48)]}
    parts, at = {}, {}
    for k, ts in times.items():
        x, h = np.zeros(n), hit(k)
        at[k] = [round(t + float(rng.integers(-6, 7)) / 1000, 3) for t in ts]
        for t in at[k]:
            a = int(round(t * SR))
            m = min(len(h), n - a)
            x[a:a + m] += h[:m] * float(rng.uniform(.6, 1))
        parts[k] = x
    whole = sum(parts.values())
    stems = {"drums": str(save_audio(np.stack([whole, whole]).astype("f4"), SR, d / "stems" / "drums.wav", "float"))}
    for k, x in parts.items():
        save_audio((np.stack([x, x]) * D.RAW_GAIN).astype("f4"), SR, d / "stems" / "raw" / f"{k}.flac", "flac")
    S._save({"notes": D.hits_in(stems), "maybe": [], "peaks": {"drums": [1]}, "seconds": 13, "beats": [i * .5 for i in range(27)], "bar": 0, "chords": [], "easy": [], "tracks": ["drums"], "hits": 1}, stems, d)
    return d, stems, parts, at


def file(name, x):
    return str(save_audio(np.stack([x, x]).astype("f4"), SR, TMP / "files" / f"{name}.wav", "float"))


def wav(p):
    from tracktool.audio_io import load_audio
    return load_audio(p)[0]


def test_dress():
    """12-1 내 소리로 바꾼 스네어가 원래 친 때에서 5ms 안. 다른 타격은 남고 크기는 원래 연주를 따른다."""
    d, stems, parts, at = song("dress")
    before = Path(stems["drums"]).read_bytes()
    t = np.arange(SR // 5) / SR
    key = SO.keep(d, file("클랩 소리", np.concatenate([np.zeros(SR // 2), np.sin(2 * np.pi * 3000 * t) * np.exp(-t * 30) * .9])))
    assert SO.names(d) == {key: "클랩 소리"} and SO.keep(d, TMP / "files" / "클랩 소리.wav") == key
    x, notes = wav(stems["drums"]), S.load_score(stems, d)["notes"]
    y = SO.dress(stems, d, "drums", x, SR, notes, {38: key})
    new, tone = (y - (parts["kick"] + parts["hh"]))[0], wav(d / "own" / f"{key}.wav")[0]
    assert abs(len(tone) - SR // 5) < .01 * SR, "앞의 빈 소리를 잘라 냄"
    worst, sizes = 0, []
    for s in at["snare"]:
        a = int(s * SR) - 800
        c = np.correlate(new[a:a + 1600 + 1500], tone[:1500], "valid")
        worst = max(worst, abs(int(c.argmax()) - 800 + 88) / SR * 1000)  # 앞에 0.002초를 남겨 둔다
        sizes.append((np.abs(parts["snare"][a:a + 4000]).max(), c.max()))
    assert worst < 5, worst
    assert np.corrcoef(np.array(sizes).T)[0, 1] > .9, "세게 친 타격은 세게"
    left = 10 * np.log10(np.mean((y[0] - parts["kick"] - parts["hh"] - _ideal(parts["snare"], at["snare"], tone, len(x[0]))) ** 2) / np.mean(parts["snare"] ** 2))
    assert left < -6, left
    assert Path(stems["drums"]).read_bytes() == before
    print(f"  시작 오차 최대 {worst:.1f}ms")


def _ideal(part, times, tone, n):
    out, body = np.zeros(n), int(.05 * SR)
    for s in times:
        a = int(round(s * SR))
        m = min(len(tone), n - a)
        out[a - 88:a - 88 + m] += tone[:m] * np.sqrt((part[a:a + body] ** 2).mean() / (tone[88:88 + body] ** 2).mean())
    return out


def test_values():
    """적힌 값 읽기: 없는 소리와 이상한 값은 원래 소리로."""
    d, stems, *_ = song("values")
    key = SO.keep(d, file("탐", hit("kick")))
    for bad in ("", None, "kit999", "own_000000000000", "hits:", "hits:36=../x", "hits:99=kit0", "own_../../a"):
        assert SO.usable(bad, d) == "", bad
    assert SO.usable(f"hits:36={key},38=own_000000000000", d) == f"hits:36={key}" and SO.usable(key, d) == key
    assert SO.label(f"hits:36={key}", d) == "킥 → 탐"
    for bad in (np.zeros(SR), np.ones(SR * 25) * .5):
        try:
            SO.keep(d, file("나쁨", bad))
            raise AssertionError("거절해야 함")
        except ValueError:
            pass
    (TMP / "files" / "글.wav").write_text("소리가 아님")
    try:
        SO.keep(d, TMP / "files" / "글.wav")
        raise AssertionError("거절해야 함")
    except ValueError:
        pass
    # 늘인 구간의 타격은 원래 소리로 남고, 바꾸기는 멈추지 않는다
    A.stretch_part(stems, d, 2, 4, 2.4, ["drums"])
    x, notes = wav(stems["drums"]), S.load_score(stems, d)["notes"]
    y = SO.dress(stems, d, "drums", x, SR, notes, {36: key})
    a, b = int(2.05 * SR), int(4.3 * SR)
    assert not np.array_equal(x, y) and np.abs(y - x)[:, a:b].max() < .75 * np.abs(y - x).max()


def test_own_instrument():
    """내 소리로 음 연주: 원래 높이가 어긋나 있어도 적힌 높이로 10센트 안, 높이 없는 소리는 그대로."""
    from tracktool.flex import pitch_curve
    d = TMP / "inst"
    t = np.arange(int(1.2 * SR)) / SR
    f0 = 440 * 2 ** ((57.3 - 69) / 12)  # 반음의 3할만큼 높은 A3
    key = SO.keep(d, file("신스", sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 7)) * np.exp(-t) * .3))
    v = SO.instrument(d, key, SR)
    notes = [(i * .6, i * .6 + .5, p, .8) for i, p in enumerate((52, 57, 60, 64))]
    y = P.play_new(notes, 3, SR, key, v)
    for s, _, p, _ in notes:
        f, like = pitch_curve(y[0, int(s * SR):int((s + .5) * SR)], SR, lambda _: p)  # noqa: B023
        c = 1200 * np.log2(np.median(f[like > .8]) / (440 * 2 ** ((p - 69) / 12)))
        assert abs(c) < 10, (p, c)
    noise = SO.instrument(d, SO.keep(d, file("박수", hit("snare") * 0 + rng.normal(size=SR // 3) * np.exp(-np.arange(SR // 3) / 3000))), SR)
    assert np.array_equal(noise.tone(50, 5000), noise.tone(70, 5000))


def test_match_tone():
    """다른 악기로 바꿔 연주할 때 원래 트랙의 톤에 가까워진다. 소리가 없으면 그대로 둔다."""
    t, notes = np.arange(SR * 4) / SR, [(i * 1.0, i + .9, 57, .8) for i in range(4)]
    make = lambda fall: np.stack([sum(np.sin(2 * np.pi * 220 * k * t) / k ** fall for k in range(1, 20)) * .1] * 2).astype("f4")  # noqa: E731
    dull, bright = make(2.0), make(.8)
    out = P.match_tone(bright, dull, notes, sr=SR)
    far = lambda x: float(np.abs(10 * np.log10(P._avg_spec(x, notes, SR)[20:400:20] / P._avg_spec(dull, notes, SR)[20:400:20])).mean())  # noqa: E731
    assert out.shape == bright.shape and far(out / out.std() * dull.std()) < .5 * far(bright / bright.std() * dull.std())
    assert np.array_equal(P.match_tone(bright, dull * 0, notes, sr=SR), bright) and np.array_equal(P.match_tone(bright, dull, [], sr=SR), bright)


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
