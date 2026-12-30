"""악기 특성으로 주인 찾기(tracktool/traits.py, E3) 동작 시험. python tests/test_traits.py (1분 안)

합성 소리는 동작(합 보존·같은 결과·애매하면 그대로·뚜렷하면 고침)을 보는 데만 쓴다. 품질의 근거가 아니다.
품질은 실제 녹음으로 잰다: python tests/measure_real.py score 저장폴더 --part 짝 --method tests/method_traits.py"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracktool import traits as T  # noqa: E402

SR = 44100
N = SR * 4
rng = np.random.default_rng(7)


def hit(kind, n=SR // 2):
    t = np.arange(n) / SR
    r = np.random.default_rng({"kick": 1, "snare": 2, "hh": 3}[kind])
    if kind == "kick":
        return np.sin(2 * np.pi * (50 * t + 3 * (1 - np.exp(-t * 40)))) * np.exp(-t * 14) * .8
    if kind == "snare":
        return (r.normal(size=n) * .25 + .3 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 22)
    return np.diff(r.normal(size=n + 1)) * .12 * np.exp(-t * 60)


def line(kind, every, start):
    x, h = np.zeros(N), hit(kind)
    for a in np.arange(start, N / SR - .5, every):
        i = int(a * SR)
        x[i:i + len(h)] += h[:N - i] * rng.uniform(.7, 1)
    return np.stack([x, x * .9]).astype(np.float32)


def bass():
    t = np.arange(N) / SR
    x = sum(np.sin(2 * np.pi * 55 * k * t) / k for k in range(1, 9)) * .25
    return np.stack([x, x]).astype(np.float32)


KICK, SNARE, HH, BASS = line("kick", 1.0, .25), line("snare", 1.0, .75), line("hh", .25, .25), bass()
MIX = KICK + SNARE + HH + BASS


def low(x):
    X = np.abs(np.fft.rfft(x.mean(0)))
    f = np.fft.rfftfreq(x.shape[1], 1 / SR)
    return float((X[f < 250] ** 2).sum())


def err(a, b):
    return float(((a - b) ** 2).sum() / ((b ** 2).sum() + 1e-12))


def test_fill_missing_kick():
    """drums에 킥이 빠지고 kick에만 있으면 고친 drums에 킥이 들어온다."""
    d, g = T.merge_drums(SNARE + HH, {"kick": KICK, "snare": SNARE, "hh": HH}, MIX, SR, "fill")
    assert low(d) > 0.5 * low(KICK), (low(d), low(KICK))
    assert err(d, KICK + SNARE + HH) < err(SNARE + HH, KICK + SNARE + HH) * 0.6


def test_leaked_bass_not_taken():
    """kick 트랙에 든 것이 지속되는 베이스(배음 간격 뚜렷, 천천히 줄어듦)면 drums에 넣지 않는다."""
    D = SNARE + HH
    d, g = T.merge_drums(D, {"kick": BASS, "snare": SNARE, "hh": HH}, MIX, SR, "fill")
    assert low(d) < 0.1 * low(BASS), (low(d), low(BASS))


def test_clean_removes_bass_in_drums():
    """clean: drums에 베이스가 샜고 세부 드럼에는 없으면 그 칸은 세부 드럼을 믿는다. 킥은 지킨다."""
    D = KICK + SNARE + HH + BASS * .5
    d, g = T.merge_drums(D, {"kick": KICK, "snare": SNARE, "hh": HH}, MIX, SR, "clean")
    assert err(d, KICK + SNARE + HH) < err(D, KICK + SNARE + HH) * 0.5, (err(d, KICK + SNARE + HH), err(D, KICK + SNARE + HH))
    assert low(d) > 0.7 * low(KICK)


def test_same_content_unchanged():
    """두 쪽이 같은 소리를 담으면(애매할 것 없음) drums는 그대로."""
    D = KICK + SNARE + HH
    for mode in ("fill", "clean", "both"):
        d, g = T.merge_drums(D, {"kick": KICK, "snare": SNARE, "hh": HH}, MIX, SR, mode)
        assert err(d, D) < 1e-3, (mode, err(d, D))  # 본보기 음역 밖(25Hz 아래)만 조금 바뀐다


def test_ambiguous_unchanged():
    """차이가 3dB 안팎(조금 작게 나온 세부 트랙)이면 판정하지 않는다."""
    D = KICK + SNARE + HH
    d, g = T.merge_drums(D, {"kick": KICK * 1.2, "snare": SNARE * 1.2, "hh": HH * 1.2}, MIX, SR, "both")
    assert err(d, D) < 0.01, err(d, D)


def test_sum_and_determinism():
    """split은 drums + rest == mix, 같은 입력엔 같은 결과. 방법 파일을 거친 최종 트랙의 합도 원곡."""
    parts = {"kick": KICK, "snare": SNARE, "hh": HH}
    d1, r1 = T.split(MIX, SNARE + HH, parts, SR, "both")
    d2, r2 = T.split(MIX, SNARE + HH, parts, SR, "both")
    assert np.array_equal(d1, d2) and np.array_equal(r1, r2)
    assert np.abs(d1 + r1 - MIX).max() < 1e-5
    import measure_real as MR
    import method_traits as MT
    # 돌려주기(restore.give_back)는 이 일의 범위 밖이고 NMF라 느리다(2초 곡에 20초). 합을 바꾸지 않는 자리라 여기서는 건너뛴다
    MR.give_back = lambda tracks, rest, sr, rivals: rest
    raw = {"drums": SNARE + HH, "kick": KICK, "snare": SNARE, "hh": HH, "bass": BASS}
    MT.GUARD = False
    for mode in ("fill", "only"):
        MT.MODE = mode
        out = MR.finish(MT.raw(dict(raw), MIX), MIX)
        assert np.abs(sum(out.values()) - MIX).max() < 1e-4, mode
    MT.MODE, MT.GUARD = "fill", True
    assert MT.raw(dict(raw), MIX)["drums"] is raw["drums"] or "drums" in MR.finish(raw, MIX)
    assert set(MT.raw({"vocals": BASS}, MIX)) == {"vocals"}  # 드럼이 없으면 손대지 않는다


def test_classify():
    """본보기: 킥·스네어·하이햇 타격 하나와 지속음의 주인 점수."""
    def top(x):
        s = T.classify(x, SR)
        return max(s, key=s.get)
    h = lambda k: np.pad(hit(k), (2048, 2048))[None]  # noqa: E731
    assert top(h("kick")) == "kick", T.classify(h("kick"), SR)
    assert top(h("hh")) == "hh", T.classify(h("hh"), SR)
    assert top(h("snare")) == "snare", T.classify(h("snare"), SR)
    assert top(BASS[:, :SR]) == "tonal", T.classify(BASS[:, :SR], SR)


def test_feat_parts_and_agreement():
    """feat="parts"도 빠진 킥을 채우고 샌 베이스는 들이지 않는다. 세부가 '언제 치는지'가 drums와 다르면 agreement가 낮고,
    agree 문턱을 주면 그 곡은 그대로다."""
    parts = {"kick": KICK, "snare": SNARE, "hh": HH}
    d, _ = T.merge_drums(SNARE + HH, parts, MIX, SR, "fill", feat="parts")
    assert low(d) > 0.5 * low(KICK), (low(d), low(KICK))
    d2, _ = T.merge_drums(SNARE + HH, {"kick": BASS, "snare": SNARE, "hh": HH}, MIX, SR, "fill", feat="parts")
    assert low(d2) < 0.2 * low(BASS), "샌 베이스는 들이지 않는다"
    good = T.agreement(KICK + SNARE + HH, parts, SR)
    shifted = {k: np.roll(x, SR // 8, 1) for k, x in parts.items()}
    bad = T.agreement(KICK + SNARE + HH, shifted, SR)
    assert good > .5 and bad < good - .3, (good, bad)
    same, g = T.merge_drums(SNARE + HH, shifted, MIX, SR, "fill", agree=good - .1)
    assert np.array_equal(same, SNARE + HH) and not g.any()


if __name__ == "__main__":
    t0, bad = time.time(), 0
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        try:
            fn()
            print("ok  ", name)
        except Exception:
            bad += 1
            print("FAIL", name)
            traceback.print_exc()
    print(f"{time.time() - t0:.1f}초, 실패 {bad}")
    sys.exit(1 if bad else 0)
