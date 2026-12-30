"""쉬는 트랙에 새어 든 다른 악기 소리를 주인 트랙으로 옮긴다. 지우지 않고 옮기므로 모두 더하면 그대로 원곡이다.

 1. 트랙마다 평소 큰 소리(위에서 10%)를 재고, 그보다 REST dB 넘게 작은 때를 쉬는 곳으로 본다.
 2. 작더라도 그 순간 곡의 주인공이거나(전체와 LEAD dB 이내), 다른 트랙에 묻히지 않는 주파수에서 울리면 조용한 연주이므로
    그대로 둔다. 새어 든 소리는 주인 트랙이 훨씬 크게 울리는 바로 그 주파수에 몰려 있다.
 3. 소리의 앞뒤 0.2초는 남겨 여운을 자르지 않는다.
 4. 쉬는 곳의 소리는 주파수마다 그 순간 크게 울리는 트랙들에 크기대로 나눠 준다.
기준값은 정답을 아는 시험 곡 3개로 정하고 다른 3개로 확인했다(docs/LOGIC_PLAN.md 3단계).
2의 묻힘 기준(OVER, HIDDEN)은 실제 모델로 나눈 깨끗한 정답 곡 2개로 정하고 다른 2개로 확인했다(보완 7).
트랙끼리 전부 비율로 다시 나누는 방법(위너 필터)은 정확도가 1.4~4.4dB 떨어져서 쓰지 않는다."""
from __future__ import annotations

import numpy as np

NFFT, HOP = 4096, 1024
REST, LEAD, FLOOR = 28.0, 8.0, 45.0  # dB
OVER, HIDDEN = 10.0, 0.5             # 다른 트랙이 이만큼(dB) 더 큰 주파수에 소리의 이 비율 이상이 있으면 샌 소리로 본다
HOLD = 8                             # 소리의 앞뒤로 남겨 둘 칸(한 칸 0.023초)
BLOCK, EDGE = 1300, 8                # 한 번에 다루는 칸 수(약 30초)와 앞뒤 여유


def clean_tracks(tracks: dict[str, np.ndarray], sr: int, home: str = "other", device: str | None = None) -> dict[str, np.ndarray]:
    """{이름: (2, 샘플)} → 새 트랙들. home은 어느 트랙과도 맞지 않는 소리가 모인 트랙이라 치우지 않는다."""
    import torch
    names = list(tracks)
    n = tracks[names[0]].shape[1]
    if len([k for k in names if k != home]) < 1 or len(names) < 2 or n < NFFT * 4:
        return dict(tracks)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        with torch.inference_mode():
            return _clean(torch, tracks, names, n, home, device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return clean_tracks(tracks, sr, home, "cpu")


def _clean(torch, tracks, names, n, home, dev):
    win = torch.hann_window(NFFT, device=dev)
    pool = torch.nn.functional
    frames = n // HOP + 1

    def spec(k, a, b):
        """a~b칸의 스펙트럼. 곡 밖은 무음으로 채운다."""
        lo, hi = a * HOP - NFFT // 2, (b - 1) * HOP + NFFT // 2
        x = np.pad(tracks[k][:, max(lo, 0):min(hi, n)], ((0, 0), (max(-lo, 0), max(hi - n, 0))))
        return torch.stft(torch.as_tensor(np.ascontiguousarray(x), device=dev).float(), NFFT, HOP, window=win, center=False, return_complex=True)

    cuts = [(a, min(a + BLOCK, frames)) for a in range(0, frames, BLOCK)]
    level, hidden = [], []
    for a, b in cuts:
        p = torch.stack([(spec(k, a, b).abs() ** 2).mean(0) for k in names])
        rest = p.sum(0) - p
        level.append(p.sum(1))
        hidden.append((p * (rest > p * 10 ** (OVER / 10))).sum(1) / (p.sum(1) + 1e-20))
    level, hidden = torch.cat(level, 1), torch.cat(hidden, 1)
    total, gates = level.sum(0), []
    for k, l, hid in zip(names, level, hidden):
        if k == home:
            gates.append(torch.ones_like(l))
            continue
        usual = torch.quantile(l[:: max(len(l) // 100000, 1)], 0.9)
        on = ((l > usual * 10 ** (-REST / 10)) | ((l > total * 10 ** (-LEAD / 10)) | (hid < HIDDEN)) & (l > usual * 10 ** (-FLOOR / 10))).float()
        on = pool.max_pool1d(on[None, None], 2 * HOLD + 1, 1, HOLD)
        gates.append(pool.avg_pool1d(on, 5, 1, 2, count_include_pad=False)[0, 0])
    gates = torch.stack(gates)
    if float(gates.min()) >= 1:
        return dict(tracks)

    # 바뀌는 만큼만 계산해 더한다. 쉬는 곳이 아닌 때는 원래 샘플이 그대로 남는다
    out = {k: v.copy() for k, v in tracks.items()}
    power = win.cpu().numpy() ** 2
    for a, b in cuts:
        if float(gates[:, a:b].min()) >= 1:
            continue
        Z = {k: spec(k, a, b) for k in names}
        G = {k: gates[i, a:b] for i, k in enumerate(names)}
        share = {k: (Z[k].abs() ** 2).mean(0) * G[k] ** 2 + (1e-9 if k == home else 1e-12) for k in names}
        whole, give = sum(share.values()), sum(Z[k] * (1 - G[k]) for k in names)
        busy = (gates[:, a:b].min(0).values < 1).float()
        lo, size = a * HOP - NFFT // 2, (b - a - 1) * HOP + NFFT
        for k in names:
            d = (give * (share[k] / whole) - Z[k] * (1 - G[k])) * busy
            y = torch.fft.irfft(d, n=NFFT, dim=1) * win[None, :, None]
            y = pool.fold(y, (1, size), (1, NFFT), stride=(1, HOP))[:, 0, 0].cpu().numpy() / (power.sum() / HOP)
            s, e = max(lo, 0), min(lo + size, n)
            out[k][:, s:e] += y[:, s - lo:e - lo].astype(np.float32)
    return out
