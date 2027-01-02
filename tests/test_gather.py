"""E1 추적 도구(tracktool/gather.py)의 계산이 맞는지만 본다. 합성 자료라 품질의 근거는 아니다. python tests/test_gather.py"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import gather as G  # noqa: E402

SR, N = 44100, 44100 * 2
RNG = np.random.default_rng(3)
F = np.fft.rfftfreq(N, 1 / SR)


def band(x, lo, hi):
    X = np.fft.rfft(x, axis=-1)
    X[..., (F < lo) | (F >= hi)] = 0
    return np.fft.irfft(X, N, axis=-1).astype(np.float32)


def noise(lo, hi, g=0.1):
    return band(RNG.standard_normal((2, N)).astype(np.float32) * g, lo, hi)


def fixture():
    """정답 넷과, 나머지를 알려진 비율로 다른 출력에 보낸 모델 출력."""
    T = {"d": noise(40, 12000), "v": noise(200, 8000), "b": noise(30, 400, .2), "o": noise(60, 16000)}
    hi_o, lo_o = band(T["o"], 2500, 22050), band(T["o"], 0, 150)
    R = {"vocals": T["v"] + .3 * hi_o, "lead-vocal": .8 * (T["v"] + .3 * hi_o), "drums": T["d"],
         "bass": T["b"] + .5 * lo_o, "guitar": T["o"] - .3 * hi_o - .5 * lo_o - .2 * band(T["o"], 400, 1000)}
    mix = sum(T.values())
    return T, R, mix


class Z(dict):
    files = property(lambda self: list(self))


def npz(T, R, mix, name="합성"):
    return Z(mix=mix, name=np.array(name), **{"T_" + k: v for k, v in T.items()}, **{"R_" + k: v for k, v in R.items()})


def direct(raw, mix):  # 앱 처리 없이 출력 그대로를 최종 트랙으로
    return {k: raw[k] for k in ("drums", "vocals", "bass")}


def test_raw_shares():
    T, R, mix = fixture()
    r = G.analyse(npz(T, R, mix), G.load_measure(), finish=direct)
    sh = {k: np.array(v) for k, v in r["raw"].items()}
    assert np.allclose(sh["vocals"][4:], .3, atol=.03), sh["vocals"]
    assert np.allclose(sh["vocals"][:3], 0, atol=.03), sh["vocals"]
    assert abs(sh["bass"][0] - .5) < .05 and abs(sh["bass"][3]) < .03, sh["bass"]
    assert abs(sh["guitar"][2] - .8) < .05 and abs(sh["guitar"][3] - 1) < .03, sh["guitar"]
    # 세부 트랙(lead-vocal)은 묶음(vocals)과 겹치므로 '어디에도 없음' 계산에서 빠진다: 400~1000Hz의 20%만 없다
    none = np.array(r["raw_none"])
    assert abs(none[2] - .2) < .05 and np.all(np.abs(none[[0, 1, 3, 4, 5]]) < .05), none
    assert abs(r["raw_part"]["v"][5] - .3) < .03
    # 빈 몫(원곡 - 묶음 출력 합)은 400~1000Hz의 나머지 20%뿐이다
    assert abs(r["gap_owner"]["o"][2] - 1) < .05 and abs(r["gap_owner"]["d"][2]) < .05
    assert r["gap_energy"][2] > 10 * r["gap_energy"][4] + 1e-9


def test_final_sum_and_causes():
    T, R, mix = fixture()
    r = G.analyse(npz(T, R, mix), G.load_measure(), finish=direct)
    s = sum(np.array(r["final"][p]) for p in G.PARTS)
    assert np.allclose(s, 1, atol=1e-4), s  # 합이 원곡인 최종 트랙 넷은 정답 나머지를 정확히 100% 나눠 갖는다
    assert abs(r["final"]["o"][5] - .7) < .03 and abs(r["final"]["v"][5] - .3) < .03
    c = {k: np.array(v) for k, v in r["cause"].items()}
    assert c["나머지→보컬"][4:].sum() > 5 * c["나머지→드럼"].sum() + 1e-6
    assert c["나머지→베이스"][0] > 0 and c["나머지→베이스"][3] < 1e-4
    assert sum(v.sum() for v in c.values() if v is not c["찌꺼기"]) > 0
    assert abs(r["sdr_o"] - r["sdr_o_from_causes"]) < 1.0, (r["sdr_o"], r["sdr_o_from_causes"])
    # 가장 큰 갈래 순서: 이 자료에선 다른 악기가 새어 든 것이 없다
    assert c["보컬→나머지"].sum() < 1e-3 and c["드럼→나머지"].sum() < 1e-3


def test_app_finish_runs():
    T, R, mix = fixture()
    cut = lambda d: {k: v[:, :SR * 2 // 5] for k, v in d.items()}  # noqa: E731  앱 처리는 CPU에서 느려 0.4초만
    T, R, mix = cut(T), cut(R), mix[:, :SR * 2 // 5]
    r = G.analyse(npz(T, R, mix), G.load_measure())  # 앱과 같은 처리(choose_stems·give_back·clean_tracks)
    s = sum(np.array(r["final"][p]) for p in G.PARTS)
    assert np.allclose(s, 1, atol=1e-4), s
    assert np.isfinite(r["sdr_o"])


def test_wiener_raw():
    T, R, mix = fixture()
    R = {**R, "guitar": .5 * R["guitar"]}  # 출력 합이 원곡보다 작다
    out = G.raw(R, mix)
    assert set(out) == set(R) and all(out[k].shape == mix.shape for k in R)
    tops = G.top_level(out)
    assert "lead-vocal" not in tops
    gap_before = np.abs(sum(R[k] for k in tops) - mix).mean()
    gap_after = np.abs(sum(out[k] for k in tops)[:, 4096:-4096] - mix[:, 4096:-4096]).mean()
    assert gap_after < .05 * gap_before, (gap_before, gap_after)
    # 세부 트랙은 묶음과 같은 비율로 바뀐다
    v = (out["vocals"] ** 2).sum()
    assert abs((out["lead-vocal"] ** 2).sum() / v - .64) < .05


def test_cli():
    T, R, mix = fixture()
    d = Path(tempfile.mkdtemp(prefix="tracktool_gather_"))
    try:
        for i in (0, 1):
            np.savez(d / f"{i:02d}.npz", mix=mix, name=f"곡{i}", **{"T_" + k: v for k, v in T.items()},
                     **{"R_" + k: v for k, v in R.items()})
        import contextlib
        import io
        buf, real = io.StringIO(), G.load_measure
        MR = real()
        MR.finish = direct  # 앱 처리는 test_app_finish_runs에서 본다. 여기서는 명령줄만
        G.load_measure = lambda: MR
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            G.main([str(d), "--part", "짝", "--json", str(d / "r.jsonl")])
        text = buf.getvalue()
        assert "## 00 곡0" in text and "곡1" not in text and "1곡 평균" in text and "잃은 양이 큰 순서" in text, text
        assert len((d / "r.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    finally:
        G.load_measure = real
        shutil.rmtree(d, True)


if __name__ == "__main__":
    t0 = time.time()
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("ok", name, f"{time.time() - t0:.1f}s")
    print("all ok")
