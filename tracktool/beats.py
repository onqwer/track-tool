"""박 찾기와 고치기.

박은 공개 모델 Beat This!(CPJKU, MIT)가 들은 "지금이 박일 가능성"에서, 빠르기가 고르게 이어지는 줄을 골라 찾는다(listen → path).
빠르기가 일정한 곡이면 한 빠르기로 곧게 편다(straight). 값은 박을 아는 곡(Slakh2100 test 앞 40곡)으로 정하고 뒤 40곡으로 한 번 확인했다:
박 0.825 → 0.928, 끊기지 않고 이어진 비율 0.675 → 0.889(librosa → 지금). 모델을 못 쓰면 librosa로 찾는다.

librosa의 박은 실제 치는 순간보다 약 28ms 늦고 23ms 칸에 묶인다(빠르기를 아는 합성곡 12개로 잼). 소리가 커지는 순간을
3ms 칸으로 다시 보고, 앞뒤 박과 고르게 이어지도록 다듬어 제자리에 놓는다.
고치기는 처음 찾은 박에 규칙(첫 박, 두 배·절반, 박자, 한 박 끌기)을 차례로 적용한 결과를 저장한다."""
from __future__ import annotations

import gc
import importlib.util
import os

import numpy as np

SR = 22050
HOP, WIN = 64, 512
LATE = 0.028     # librosa 박의 늦은 정도(초). 여기부터 찾기 시작한다
REACH = 0.045    # 그 앞뒤로 살펴볼 시간(초)
AROUND = 4       # 앞뒤로 함께 보는 박 수
MODEL, REVISION = "safe-models/beat-this-final0", "39ec64821baf38aa16fafa500a91379c16db0062"
FPS = 50
STEPS = np.arange(15, 76)   # 박 간격으로 볼 범위(칸). 200~40BPM
EVEN = 1000.0    # 박 간격이 바뀌는 것을 꺼리는 정도
MODEL_LATE = 0.01
_trouble = ""     # 모델을 못 불러온 까닭. 앱을 켠 동안 곡을 열 때마다 다시 받으려고 기다리지 않게 한다
METERS = (2, 3, 4, 5, 6, 7)


def _attack(y: np.ndarray) -> np.ndarray:
    """칸마다 소리가 새로 커진 양. i번째 값은 i * HOP / SR초."""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=WIN, hop_length=HOP, window="hann"))
    L = np.log1p(S / (np.percentile(S, 99) + 1e-9) * 30)
    lag = WIN // HOP // 2
    up = np.maximum(L[:, lag:] - L[:, :-lag], 0).mean(0)
    return np.pad(up, (lag // 2, lag - lag // 2))  # 견준 두 칸의 한가운데 시각


def settle(beats, y: np.ndarray, late: float = LATE) -> np.ndarray:
    b = np.asarray(beats, float)
    if len(b) < 4:
        return b
    up, n = _attack(y), int(REACH * SR / HOP)
    b = b - late
    at, w = b.copy(), np.zeros(len(b))
    tilt = 1 - 0.3 * np.abs(np.arange(-n, n + 1)) / n  # 비슷하면 가까운 쪽
    for i, t in enumerate(b):
        c = int(round(t * SR / HOP))
        if c - n < 0 or c + n + 1 > len(up):
            continue
        part = up[c - n:c + n + 1] * tilt
        j = int(part.argmax())
        at[i], w[i] = (c - n + j) * HOP / SR, part[j]
    w = w / (np.percentile(w, 90) + 1e-9)
    out = b.copy()
    for i in range(len(b)):
        lo, hi = max(i - AROUND, 0), min(i + AROUND + 1, len(b))
        x, v, k = np.arange(lo, hi) - i, at[lo:hi], np.clip(w[lo:hi], 0, 1) + 1e-3
        for _ in range(3):  # 박에서 벗어난 소리(당김음)에 끌리지 않게 되풀이하며 덜 믿는다
            if (k > 0).sum() < 3:
                break
            p = np.polyfit(x, v, 1, w=np.sqrt(k))
            k = k / (1 + (np.abs(v - np.polyval(p, x)) / 0.008) ** 2)
        out[i] = np.polyval(p, 0)
    return np.maximum(out, 0)


class BeatsUnavailable(Exception):
    pass


def can_listen() -> bool:
    """박 모델을 불러 볼 만한가. 트랙을 읽기 전에 싸게 물어본다."""
    return not os.environ.get("TRACKTOOL_BASIC_CHORDS") and not _trouble and importlib.util.find_spec("beat_this") is not None


def _load(device: str):
    """Beat This! 모델. 없으면 받는다(81MB, 처음 한 번)."""
    if os.environ.get("TRACKTOOL_BASIC_CHORDS"):  # 테스트가 모델을 받거나 부르지 않게
        raise BeatsUnavailable("박 모델을 꺼 두었습니다(TRACKTOOL_BASIC_CHORDS).")
    global _trouble
    if _trouble:
        raise BeatsUnavailable(_trouble)
    try:
        from beat_this.model.beat_tracker import BeatThis
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
    except (ImportError, OSError) as e:
        raise BeatsUnavailable("박 모델에 필요한 것이 없습니다. install_extra.bat을 실행해 주세요.") from e
    try:
        from .mega import default_folder
        got = load_file(hf_hub_download(MODEL, "model.safetensors", revision=REVISION, cache_dir=str(default_folder() / "beat_this"),
                                        local_files_only=bool(os.environ.get("TRACKTOOL_NO_DOWNLOAD"))))
        m = BeatThis()
        miss = m.load_state_dict(got, strict=False)
        if miss.unexpected_keys or any(not k.endswith("rotary_embed.freqs") for k in miss.missing_keys):  # freqs는 늘 같은 값이라 파일에 없다
            raise ValueError("모델 파일이 맞지 않음")
        return m.eval().to(device)
    except Exception as e:
        if "out of memory" in str(e).lower():
            raise
        _trouble = f"박 모델을 불러오지 못했습니다. [{str(e)[:200]}]"
        raise BeatsUnavailable(_trouble) from e


def listen(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y: 22.05kHz 모노 → 1/50초마다 (박일 가능성, 마디 첫 박일 가능성). 0보다 크면 그쪽."""
    import torch

    from .separate import pick_device
    for device in dict.fromkeys((pick_device("auto"), "cpu")):
        m = None
        try:
            m = _load(device)
            from beat_this.inference import split_predict_aggregate
            from beat_this.preprocessing import LogMelSpect
            with torch.inference_mode():
                spec = LogMelSpect(device=device)(torch.tensor(y, dtype=torch.float32, device=device))
                got = split_predict_aggregate(spec, 1500, 6, "keep_first", m)
                return got["beat"].float().cpu().numpy(), got["downbeat"].float().cpu().numpy()
        except torch.cuda.OutOfMemoryError:  # 다른 프로그램이 그래픽카드를 쓰는 중이면 CPU로 듣는다
            continue
        except BeatsUnavailable:
            raise
        except Exception as e:
            raise BeatsUnavailable(f"박 모델이 이 곡을 듣지 못했습니다. [{str(e)[:200]}]") from e
        finally:
            del m
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    raise BeatsUnavailable("박 모델을 쓸 메모리가 모자랍니다.")


def path(near: np.ndarray) -> np.ndarray:
    """박일 가능성의 합이 가장 크면서 간격이 고르게 이어지는 박(초). 가능성이 낮은 자리에 박을 놓으면 손해라 두 배·절반 빠르기도 걸러진다."""
    a, n, D = np.clip(near, -6, 6).astype(np.float32), len(near), STEPS
    cost = EVEN * np.abs(np.log(D[:, None] / D[None, :]))
    cost[np.abs(D[:, None] - D[None, :]) <= 1] *= 0.1   # 1/50초 칸이라 한 칸은 오르내린다
    off, row = int(D[-1]), np.arange(len(D))
    best, back = np.full((n + off, len(D)), -1e9, np.float32), np.full((n + off, len(D)), -1, np.int16)
    for t in range(n):
        c = best[off + t - D] - cost
        j = c.argmax(1)
        first = np.where(t < D, 0.0, -4.0)   # 여기서 시작할 때의 값
        go = c[row, j] > first
        best[off + t], back[off + t] = a[t] + np.where(go, c[row, j], first), np.where(go, j, -1)
    t, d = np.unravel_index(best[off:].argmax(), (n, len(D)))
    out = []
    while True:
        out.append(t)
        j = back[off + t, d]
        if j < 0:
            return np.array(out[::-1]) / FPS
        t, d = t - D[d], j


def straight(b: np.ndarray, tol: float = 0.04, need: float = 0.96) -> np.ndarray:
    """박의 거의 모두가 한 빠르기에 맞으면 그 빠르기로 곧게 편 박. 빠르기가 흔들리는 곡이면 그대로."""
    if len(b) < 16:
        return b
    step, rng, best = float(np.median(np.diff(b))), np.random.default_rng(0), (0.0, 0.0, 0.0)
    for _ in range(400):  # 두 박을 뽑아 이은 빠르기 가운데 가장 많은 박이 맞는 것
        i = int(rng.integers(0, len(b) - 8))
        j = min(len(b) - 1, i + int(rng.integers(8, max(len(b) // 2, 9))))
        s = (b[j] - b[i]) / max(round((b[j] - b[i]) / step), 1)
        u = (b - b[i]) / s
        best = max(best, (float((np.abs(u - np.round(u)) * s < tol).mean()), s, float(b[i])))
    _, s, p = best
    for _ in range(5):
        u = np.round((b - p) / s)
        ok = np.abs(b - (p + u * s)) < tol
        if ok.sum() < 8:
            return b
        s, p = np.polyfit(u[ok], b[ok], 1)
    if (np.abs(b - (p + np.round((b - p) / s) * s)) < tol).mean() < need:
        return b
    u = np.arange(np.round((b[0] - p) / s), np.round((b[-1] - p) / s) + 1)
    return p + u * s


def reach(b: np.ndarray, seconds: float) -> np.ndarray:
    """곡의 처음과 끝까지 같은 간격으로 박을 잇는다."""
    if len(b) < 4:
        return b
    a, z = float(np.median(np.diff(b[:9]))), float(np.median(np.diff(b[-9:])))
    return np.concatenate([np.maximum(b[0] - a * np.arange(int((b[0] + 0.02) / a), 0, -1), 0), b, np.arange(b[-1] + z, seconds, z)])


def first_beat(b: np.ndarray, down: np.ndarray, meter: int = 4) -> int:
    """마디 첫 박의 번호(0~meter-1): 모델이 첫 박이라고 들은 정도가 가장 큰 자리."""
    if len(b) < meter:
        return 0
    at, pad = np.clip(np.round(np.asarray(b) * FPS).astype(int), 0, len(down) - 1), np.pad(down, 2, constant_values=-9)
    v = np.clip(np.max([pad[at + k] for k in range(5)], 0), -6, 6)
    return int(np.argmax([v[o::meter].mean() for o in range(meter)]))


def find(y: np.ndarray) -> tuple[list[float], int | None, str]:
    """y: 22.05kHz 모노 → (박, 마디 첫 박 번호, 찾은 방법). 모델을 못 쓰면 librosa로 찾고 첫 박 번호는 None."""
    try:
        near, down = listen(y)
        b = path(near)
        if len(b) >= 4:
            b = reach(straight(settle(b, y, MODEL_LATE)), len(y) / SR)
            return b.tolist(), first_beat(b, down), "BeatThis"
        return [], None, "BeatThis"
    except BeatsUnavailable as e:
        import librosa
        f = librosa.beat.beat_track(y=y, sr=SR, trim=False)[1]
        return settle(librosa.frames_to_time(f, sr=SR), y).tolist(), None, f"기본: {e}"


def tempo(beats) -> float | None:
    """박 전체에 맞춘 빠르기(BPM)."""
    b = np.asarray(beats, float)
    if len(b) < 8:
        return None
    step = float(np.median(np.diff(b)))
    n = np.concatenate([[0], np.cumsum(np.maximum(np.round(np.diff(b) / step), 1))])  # 빠진 박이 있어도 센다
    return round(60 / float(np.polyfit(n, b, 1)[0]), 3)


def change(beats: list[float], bar: int, meter: int, how: str, at: float = 0.0, value: float = 0.0, seconds: float = 1e9) -> tuple[list[float], int, int]:
    """(박, 마디 첫 박 번호, 한 마디의 박 수)에 규칙 하나를 적용한다."""
    b = [float(x) for x in beats]
    if len(b) < 4:
        raise ValueError("박자를 찾지 못한 곡이라 고칠 수 없어요.")
    near = int(np.abs(np.array(b) - at).argmin())
    if how == "first":
        return b, near % meter, meter
    if how == "meter":
        if int(value) not in METERS:
            raise ValueError("한 마디는 2박에서 7박까지예요.")
        first = next((i for i in range(len(b)) if i >= near and (i - bar) % meter == 0), bar)  # 지금 보는 곳의 마디 줄을 지킨다
        return b, first % int(value), int(value)
    if how == "double":
        if np.median(np.diff(b)) < 0.15:
            raise ValueError("더 빠르게 할 수 없어요.")
        out = [x for p, q in zip(b, b[1:]) for x in (p, (p + q) / 2)] + [b[-1]]
        last = b[-1] + (b[-1] - b[-2]) / 2
        return out + ([last] if last < seconds else []), bar * 2 % meter, meter
    if how == "half":
        if len(b) < 8 or np.median(np.diff(b)) > 2:
            raise ValueError("더 느리게 할 수 없어요.")
        keep = near % 2 if at else bar % 2
        return b[keep::2], (bar - keep + (meter if (bar - keep) % 2 else 0)) // 2 % meter, meter
    if how == "pull":
        lo, hi = b[near - 1] + 0.05 if near else 0.0, b[near + 1] - 0.05 if near + 1 < len(b) else seconds
        if not lo <= at <= hi:
            raise ValueError("옆 박을 넘어갈 수 없어요.")
        b[near] = at
        return b, bar, meter
    if how == "shift":
        b = [x + float(np.clip(value, -1, 1)) for x in b]
        cut = sum(x < 0 for x in b)
        return [x for x in b if 0 <= x < seconds], (bar - cut) % meter, meter
    if how == "steady":
        step = float(np.median(np.diff(b)))
        n = np.concatenate([[0], np.cumsum(np.maximum(np.round(np.diff(b) / step), 1))])
        p = np.polyfit(n, b, 1)
        if np.abs(np.polyval(p, n) - b).max() > 0.35 * step:
            raise ValueError("빠르기가 바뀌는 곡이라 한 빠르기로 맞출 수 없어요.")
        i = np.arange(int(np.ceil(-p[1] / p[0] - 1e-6)), int((seconds - p[1]) / p[0]) + 1)
        out = np.polyval(p, i)
        return [float(x) for x in out if 0 <= x < seconds], int((np.round(n[bar % len(n)]) - i[0]) % meter), meter
    raise ValueError("알 수 없는 박자 편집이에요.")
