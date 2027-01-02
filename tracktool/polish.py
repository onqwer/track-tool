"""연주 다듬기: 모든 음을 박에 붙이면 연주가 기계처럼 된다. 제 연주자의 버릇에서 벗어난 음만 찾는다.

- 박: 그 트랙이 치는 가장 성긴 눈금(박, 반 박, 셋잇단, 반의 반 박)을 찾고, 음마다 눈금에서 벗어난 만큼에서 둘레 음들의
  버릇(가운데값. 늘 조금 늦게 치는 연주)을 뺀 나머지가 큰 음만 고른다. 옮길 곳은 눈금이 아니라 눈금 + 버릇이다.
- 노래의 음정은 여기서 고르지 않는다. 프로가 부른 노래도 음의 10%가 반음에서 41센트 넘게 벗어나(MUSDB18-HQ 6곡), 틀린 음과
  일부러 그렇게 부른 음을 가를 수 없었다(망친 46음 가운데 11음을 찾고 멀쩡한 269음 가운데 52음을 틀렸다고 함)."""
from __future__ import annotations

import numpy as np

GRIDS = (1, 2, 3, 4)   # 한 박을 나누는 수
FIT = 0.85             # 음의 이만큼이 눈금 가까이 있으면 그 눈금으로 친 것으로 본다
LATE = 0.05            # 버릇에서 이만큼(초) 넘게 벗어나면 어긋난 음. 음표를 찾는 오차보다 커야 한다
AROUND = 8             # 버릇을 재는 앞뒤 음의 수
TOGETHER = 0.02        # 다른 악기와 이만큼 안에서 함께 나면 일부러 맞춰 친 것
GRACE = 0.11           # 다음 음과 이보다 가까우면 꾸밈음
WIDE = 4.0             # 들쭉날쭉한 연주는 그 흩어짐의 이만큼까지 봐준다


def _off(times: np.ndarray, beats: np.ndarray, parts: int) -> tuple[np.ndarray, np.ndarray]:
    """(눈금에서 벗어난 초, 눈금 간격)"""
    grid = np.concatenate([beats[:-1] + np.diff(beats) * j / parts for j in range(parts)] + [beats[-1:]])
    grid.sort()
    i = np.clip(np.searchsorted(grid, times), 1, len(grid) - 1)
    i = np.where(times - grid[i - 1] < grid[i] - times, i - 1, i)
    return times - grid[i], np.interp(times, beats[:-1], np.diff(beats)) / parts


def late(starts, beats, others=()) -> dict[int, float]:
    """한 트랙의 음 시작들(초) → {번호: 옮길 시각}. 눈금을 모르겠으면 빈 dict. others: 다른 트랙의 음 시작들.
    다른 악기와 함께 친 음(당겨 치기·맞춰 치기)과 바로 다음 음에 붙은 꾸밈음은 일부러 그렇게 친 것으로 보고 둔다."""
    t, b = np.asarray(starts, float), np.asarray(beats, float)
    if len(t) < 12 or len(b) < 8:
        return {}
    for parts in GRIDS:
        d, step = _off(t, b, parts)
        near = np.minimum(LATE, step * 0.25)
        if (np.abs(d - np.median(d)) < near).mean() >= FIT:
            break
    else:
        return {}
    order, out, rest = np.argsort(t), {}, np.sort(np.asarray(others, float))
    near = lambda x, v: len(x) and np.abs(x - v).min() < TOGETHER  # noqa: E731
    d, step, t = d[order], step[order], t[order]
    for i in range(len(t)):
        if not b[0] - 0.1 <= t[i] <= b[-1]:
            continue
        side = np.r_[d[max(i - AROUND, 0):i], d[i + 1:i + 1 + AROUND]]
        own = float(np.median(side))
        spread = 1.4826 * float(np.median(np.abs(side - own)))
        if abs(d[i] - own) > max(LATE, WIDE * spread) and abs(d[i] - own) < step[i] * 0.5:
            ahead = t[i + 1:][t[i + 1:] - t[i] > 0.02]
            grace = len(ahead) and ahead[0] - t[i] < GRACE
            if not near(rest, t[i]) and not grace:
                out[int(order[i])] = float(t[i] - d[i] + own)
    return out

