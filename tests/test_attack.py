"""노트 시작·끝 판정(attack.py): 이어진 소리는 출렁여도 한 음, 다시 친 소리는 나뉘고, 두 트랙이 같은 음을 쳐도 둘 다 남는다."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import attack as A  # noqa: E402

SEC = 8
t = np.arange(SEC * A.SR) / A.SR
FT = A.frame_times(int(SEC * 22050 / 256))


def tone(p, env):
    f = 440 * 2 ** ((p - 69) / 12)
    return sum(np.sin(2 * np.pi * f * h * t) / h ** 1.3 for h in range(1, 7)) * env * .1


def model(notes):
    """(시작, 끝, 음, 시작값) → 모델이 낼 법한 울림·시작 값"""
    n, o = np.full((len(FT), 88), .02), np.full((len(FT), 88), .01)
    for s, e, p, v in notes:
        n[(FT >= s) & (FT < e), p - 21] = .7
        i = int(np.searchsorted(FT, s))
        o[i:i + 2, p - 21] = v
    return n, o


def test_wave_and_strike():
    pluck = sum(np.where(t >= s, np.exp(-(t - s) * 5) * np.minimum((t - s) / .004, 1), 0) for s in (.5, 1.5, 2.5, 3.5, 4.5, 5.5))
    pad = np.clip((t - .5) / .05, 0, 1) * np.clip((7 - t) / .05, 0, 1) * (1 + .35 * np.sin(2 * np.pi * 1.3 * t))
    noise = np.random.default_rng(0).standard_normal(len(t)) * 1e-4
    marks = [(.5, 7, 58, .7)] + [(s, 7, 58, .5) for s in (1.4, 2.1, 2.9, 3.7, 4.5, 5.2)]  # 모델은 출렁일 때마다 다시 친 것으로 본다
    tracks = {"synth": A.Track(tone(58, pad) + noise, *model(marks)),
              "guitar": A.Track(tone(58, pluck) + noise, *model([(s, s + .8, 58, .7) for s in (.5, 1.5, 2.5, 3.5, 4.5, 5.5)]))}
    got = A.find_notes(tracks)
    held, hits = [n for n in got["synth"] if n[2] == 58], [n for n in got["guitar"] if n[2] == 58]
    assert len(held) <= 2 and abs(held[0][0] - .5) < .06 and sum(e - s for s, e, *_ in held) > 6, held
    assert len(hits) == 6 and all(abs(a[0] - s) < .05 and a[1] - a[0] < 1.01 for a, s in zip(hits, (.5, 1.5, 2.5, 3.5, 4.5, 5.5))), hits


def test_edges():
    quiet = A.Track(np.zeros(len(t)), np.zeros((len(FT), 88)), np.zeros((len(FT), 88)))
    assert A.find_notes({"a": quiet}) == {"a": []} and A.find_notes({}) == {}
    odd = A.Track(tone(108, 1.0) * (t > 7.9), *model([(7.9, 8, 108, .9), (0, .1, 21, .9)]))  # 곡의 맨 앞과 맨 끝, 건반의 양 끝
    for ns in A.find_notes({"a": odd}).values():
        assert all(0 <= s < e <= SEC + .1 and 21 <= p <= 108 and 0 < v <= 1 for s, e, p, v in ns), ns


if __name__ == "__main__":
    for fn in (test_wave_and_strike, test_edges):
        fn()
        print("통과", fn.__name__)
    print("모든 테스트 통과")
