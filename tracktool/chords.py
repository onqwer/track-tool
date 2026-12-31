"""박자에 맞춘 화음 진행. 드럼·보컬을 뺀 반주의 음이름 분포와 베이스 음을 박마다 화음 틀과 비교하고,
화음이 자주 바뀌지 않는다는 조건으로 곡 전체에서 가장 그럴듯한 길(비터비)을 고른다."""
from __future__ import annotations

import numpy as np

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
# 이름: (음 간격, 조금 불리하게 줄 점수 — 음이 많은 화음이 우연히 이기지 않게)
SHAPES = {"": ((0, 4, 7), 0.0), "m": ((0, 3, 7), 0.0), "7": ((0, 4, 7, 10), 0.03), "maj7": ((0, 4, 7, 11), 0.03),
          "m7": ((0, 3, 7, 10), 0.03), "dim": ((0, 3, 6), 0.03), "sus4": ((0, 5, 7), 0.04)}
# 화음 모델(chord_ai.py)만 알아듣는 이름. 아래 find_chords의 틀에는 넣지 않는다
MORE = {"6": (0, 4, 7, 9), "m6": (0, 3, 7, 9), "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9), "aug": (0, 4, 8), "sus2": (0, 2, 7), "7sus4": (0, 5, 7, 10)}
TONES = {k: v[0] for k, v in SHAPES.items()} | MORE
CHANGE = 0.35      # 화음을 바꿀 때 드는 값. 클수록 덜 바뀐다
BASS = 0.25        # 베이스 음이 근음과 같을 때 주는 점수
SR = 22050
HOP = 512


def _templates():
    names, mat, pen = [], [], []
    for r in range(12):
        for shape, (steps, p) in SHAPES.items():
            v = np.zeros(12)
            v[[(r + s) % 12 for s in steps]] = 1
            names.append((r, shape))
            mat.append(v / np.linalg.norm(v))
            pen.append(p)
    return names, np.array(mat), np.array(pen)


def _by_beat(x: np.ndarray, beats: np.ndarray) -> np.ndarray:
    f = np.clip(np.round(beats * SR / HOP).astype(int), 0, x.shape[1])
    return np.stack([x[:, a:max(b, a + 1)].mean(1) if a < x.shape[1] else np.zeros(len(x)) for a, b in zip(f[:-1], f[1:])], 1)


def chord_name(root: int, shape: str, flats: bool = False) -> str:
    return (FLAT if flats else SHARP)[root] + shape


def find_chords(harmony: np.ndarray, bass: np.ndarray | None, beats) -> list[dict]:
    """harmony·bass: 22.05kHz 모노. beats: 박 시작 시각(초). 반환 [{start, end, root, shape, sure}] (소리 없는 곳은 빠짐)."""
    import librosa

    beats = np.asarray(beats, dtype=float)
    if len(beats) < 3 or np.abs(harmony).max() < 1e-4:
        return []
    chroma = librosa.feature.chroma_cqt(y=harmony, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C2"), n_octaves=6, tuning=0.0,
                                        norm=None)
    C = _by_beat(chroma, beats)
    # 음이름 분포는 저음에서 앞뒤로 번지므로 조용한 박은 소리 자체의 음량으로 가린다
    at = np.clip((beats * SR).astype(int), 0, len(harmony))
    loud = np.array([np.sqrt(np.mean(harmony[a:b] ** 2)) if b > a else 0.0 for a, b in zip(at[:-1], at[1:])])
    names, T, pen = _templates()
    N = C / (np.linalg.norm(C, axis=0) + 1e-9)
    score = T @ N - pen[:, None]
    if bass is not None and np.abs(bass).max() > 1e-4:
        B = _by_beat(librosa.feature.chroma_cqt(y=bass, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"), n_octaves=3, tuning=0.0,
                                                norm=None), beats)
        B = B / (B.sum(0) + 1e-9) * (B.sum(0) > B.sum(0).max() * 0.02)
        score += BASS * B[[r for r, _ in names]]
    n, best = score.shape[1], score[:, 0].copy()
    back = np.zeros((n, len(names)), int)
    for t in range(1, n):
        j = int(best.argmax())
        stay = best >= best[j] - CHANGE
        back[t] = np.where(stay, np.arange(len(names)), j)
        best = np.where(stay, best, best[j] - CHANGE) + score[:, t]
    path = [int(best.argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    path = path[::-1]
    quiet = loud < np.median(loud) * 0.03
    out = []
    for t, k in enumerate(path):
        if quiet[t]:
            continue
        r, shape = names[k]
        if out and out[-1]["end"] == beats[t] and (out[-1]["root"], out[-1]["shape"]) == (r, shape):
            out[-1]["end"] = float(beats[t + 1])
            out[-1]["_s"].append(score[k, t])
        else:
            out.append({"start": float(beats[t]), "end": float(beats[t + 1]), "root": r, "shape": shape, "_s": [score[k, t]]})
    for c in out:
        c["sure"] = round(float(np.clip(np.mean(c.pop("_s")), 0, 1)), 2)
    return out


def bar_offset(chords: list[dict], beats, per_bar: int = 4) -> int:
    """마디 첫 박이 몇 번째 박인지: 화음이 가장 자주 바뀌는 자리로 정한다."""
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 3:  # 짧은 곡: 화음 모델은 박이 없어도 화음을 내지만 마디를 가릴 근거가 없다
        return 0
    votes = np.zeros(per_bar)
    for c in chords[1:]:
        votes[int(np.abs(beats - c["start"]).argmin()) % per_bar] += 1
    return int(votes.argmax())
