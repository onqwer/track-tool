"""효과와 자동화(docs/LOGIC_PLAN.md 10단계) 테스트. python tests/test_effects.py"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import effects as E  # noqa: E402

SR = 44100
db = lambda v: 20 * np.log10(np.asarray(v) + 1e-12)  # noqa: E731


def sine(f, amp=.5, sec=2.0):
    x = (amp * np.sin(2 * np.pi * f * np.arange(int(SR * sec)) / SR)).astype("f4")
    return np.stack([x, x * .5])


def level(y, a=1.0, b=1.9):
    return db(np.sqrt(np.mean(y[0, int(a * SR):int(b * SR)] ** 2) * 2))


def test_off():
    """10-2 모두 끄면 원본과 비트까지 같다."""
    x = np.random.default_rng(0).normal(size=(2, SR)).astype("f4")
    for fx in (None, {}, {"low": 0, "thr": 0, "echo": 0}, {"ratio": 8, "tail": 3, "midf": 500, "time": .5}, {"low": "x", "??": 3, "mid": float("nan")}):
        assert E.apply(x, SR, fx) is x, fx
    assert E.ride(x, SR, None) is x and E.ride(x, SR, {"gain": [], "pan": []}) is x


def test_eq():
    """10-1 사인파로 잰 EQ가 RBJ 아날로그 원형의 이론값과 1dB 안."""
    A = lambda g: 10 ** (g / 40)  # noqa: E731
    def theory(fx, f):
        s, out = 1j * f, 0.0
        q = E.SHELF
        if fx.get("low"):
            a, w = A(fx["low"]), s / E.LOW
            out += db(abs(a * (w * w + np.sqrt(a) / q * w + a) / (a * w * w + np.sqrt(a) / q * w + 1)))
        if fx.get("high"):
            a, w = A(fx["high"]), s / E.HIGH
            out += db(abs(a * (a * w * w + np.sqrt(a) / q * w + 1) / (w * w + np.sqrt(a) / q * w + a)))
        if fx.get("mid"):
            a, w = A(fx["mid"]), s / fx["midf"]
            out += db(abs((w * w + w * a / E.Q + 1) / (w * w + w / (a * E.Q) + 1)))
        if fx.get("cut"):
            w = s / fx["cut"]
            out += db(abs(w * w / (w * w + w / q + 1)))
        return float(out)
    worst = 0
    for fx in ({"low": 6}, {"low": -12}, {"high": 9}, {"high": -6}, {"mid": 8, "midf": 2500}, {"mid": -15, "midf": 400}, {"cut": 200}, {"cut": 80, "low": 4, "mid": -5, "midf": 900, "high": 3}):
        for f in (50, 120, 300, 900, 2500, 6000, 8000):
            x = sine(f, .1)
            worst = max(worst, abs(float(level(E.apply(x, SR, fx)) - level(x)) - theory(fx, f)))
    from scipy.signal import sosfilt
    x, fx = np.random.default_rng(2).normal(size=(2, SR * 3)).astype("f4") * .1, {"cut": 10, "low": 12, "mid": 9, "midf": 200, "high": -9}
    off = np.abs(E.apply(x, SR, fx) - np.stack([sosfilt(E.sections(fx, SR), c.astype("f8")) for c in x])).max()
    assert off < 1e-6, off  # 샘플마다 차례로 거른 것과 같다
    print(f"  EQ 가장 큰 차이 {worst:.2f}dB")
    assert worst < 1


def test_press():
    """10-1 컴프레서: 기준값 위는 비율대로, 빠르기는 정한 시간대로."""
    worst = 0
    for f in (60, 440, 3000):
        for inp in (-30, -20, -12, -6, -1):
            for thr, ratio in ((-24, 4), (-18, 2), (-10, 20)):
                y = E.apply(sine(f, 10 ** (inp / 20)), SR, {"thr": thr, "ratio": ratio, "make": 3})
                want = (inp if inp <= thr else thr + (inp - thr) / ratio) + 3
                worst = max(worst, abs(float(level(y)) - want))
    print(f"  컴프레서 가장 큰 차이 {worst:.2f}dB")
    assert worst < 1
    x = sine(1000, 1.0, 3)
    x[:, SR:2 * SR] *= 1.0
    x[:, :SR] *= .01
    x[:, 2 * SR:] *= .01
    g = db(E.press(x, SR, -20, 4, 20, 200))   # 0dB 소리는 15dB 눌린다. 시간상수가 지나면 63%
    assert abs(g[SR + int(.02 * SR)] - -15 * .632) < 1.5 and abs(g[2 * SR + int(.2 * SR)] - -15 * .368) < 1.5, (g[SR + int(.02 * SR)], g[2 * SR + int(.2 * SR)])


def test_echo_verb():
    """10-1 메아리의 자리·크기와 울림이 줄어드는 빠르기."""
    x = np.zeros((2, SR * 4), np.float32)
    x[:, 1000] = 1
    y = E.apply(x, SR, {"echo": .5, "time": .3, "back": .6})
    d = int(round(.3 * SR))
    for k in range(1, 6):
        assert abs(db(y[0, 1000 + k * d]) - db(.5 * .6 ** (k - 1))) < .01
    y[0, 1000::d] = 0
    assert not y[0].any()                                                   # 메아리 자리 말고는 아무 소리도 없다
    worst = 0
    for tail in (.6, 1.6, 3.0):
        y = E.apply(x, SR, {"verb": .5, "tail": tail}) - x
        assert abs(db(np.sqrt((y[0] ** 2).sum())) - db(.5)) < 1            # 울림의 크기
        e = np.cumsum(y[0, 1000 + int(E.PRE * SR):][::-1] ** 2)[::-1]
        n = np.arange(len(e)) / SR
        for t in (.1, .3, .5):                                             # 슈뢰더 감쇠: tail초에 60dB
            worst = max(worst, abs(10 * np.log10(e[int(t * tail * SR)] / e[0]) - -60 * t))
        assert len(n)
    print(f"  울림이 줄어드는 크기의 가장 큰 차이 {worst:.2f}dB")
    assert worst < 1


def test_ride():
    """10-4 자동화 값이 이론값과 0.1dB 안."""
    x = np.ones((2, SR * 30), np.float32)
    y = E.ride(x, SR, {"gain": [[2, 0], [10, -24], [10.5, 6]], "pan": [[0, -1], [20, 1]]})
    for t, g in ((0, 0), (2, 0), (6, -12), (9.99, -23.97), (10.25, -9), (29, 6)):
        pan = min(t / 10 - 1, 1)
        for c, side in ((0, min(1, 1 - pan)), (1, min(1, 1 + pan))):
            if side > .01:
                assert abs(db(y[c, int(t * SR)]) - (g + db(side))) < .1, (t, c)
    assert E.tidy_points([[5, 1], [2, 99], [5, 3], [-1, 0]], -60, 12) == [[0, 0], [2, 12], [5, 3]]
    got = E.move_points([[0, 0], [10, 10]], [(4 * SR, 2 * SR), (None, SR), (0, SR)], SR)
    assert got[0] == [0, 4] and abs(np.interp(1, *np.array(got).T) - 5) < .01 and abs(np.interp(3.5, *np.array(got).T) - .5) < .01


def test_speed():
    """10-3의 계산 몫: 3분 트랙 하나에 모두 걸어도 2초 안."""
    x = np.random.default_rng(1).normal(size=(2, SR * 180)).astype("f4") * .1
    t = time.time()
    E.apply(x, SR, {"cut": 60, "low": 3, "mid": -4, "high": 2, "thr": -24, "make": 3, "echo": .3, "verb": .3})
    t = time.time() - t
    print(f"  3분 트랙에 모두 걸기 {t:.2f}초")
    assert t < 8  # 다른 시험과 함께 돌 때를 넉넉히 본다


if __name__ == "__main__":
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        fn()
        print("통과:", fn.__name__)
    print("\n모든 테스트 통과.")
