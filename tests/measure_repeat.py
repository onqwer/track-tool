"""곡 전체에서 똑같이 되풀이되는 소리를 찾아, 나눈 트랙의 오차를 줄일 수 있는지 잰다(CPU).
되풀이마다 다른 악기가 겹치므로 새어 든 소리도 저마다 다르다. 같은 연주를 여러 번 모아 평균하면 새어 든 소리만 줄어든다.
사람이 다시 친 연주는 파형이 달라 문턱을 넘지 못하고 그대로 남는다.
python measure_repeat.py <정답·결과 폴더> <저장 jsonl> [곡 수]
폴더 안: 곡마다 이름.npz (mix, T_d T_v T_b T_o 정답, d v b 나눈 결과. 모두 2×샘플, 44.1kHz, 곡 전체)
python measure_repeat.py probe <MUSDB18-HQ test 폴더> <저장 jsonl>
   그래픽카드를 쓰기 전에: 짝수 곡의 정답 트랙에서 되풀이되는 창의 비율(닮음 문턱마다)만 센다. 이것이 이 방법이 손댈 수 있는 몫의 한계다.
여러 번 실행하면 이미 잰 곡은 건너뛴다. 곡마다 문턱 네 가지의 점수를 적고, 문턱은 재는 곡을 뺀 나머지 곡으로 고른다."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import resample_poly

SR, DOWN, WIN, HOP, MAX = 44100, 8, 2 * 44096, 44096, 6  # WIN과 HOP은 DOWN의 배수여야 자리가 어긋나지 않는다
THR = (.8, .9, .95, .98)
sdr = lambda a, b: float(10 * np.log10((a ** 2).sum() / (((a - b) ** 2).sum() + 1e-9) + 1e-9))  # noqa: E731


def matches(x):
    """x(2×n)의 창마다 [(시작, 닮음)]. 거친 소리로 자리를 찾고 원래 소리로 다시 맞춘다."""
    n = x.shape[1]
    lo = resample_poly(x.mean(0).astype(np.float64), 1, DOWN)
    w, h = WIN // DOWN, HOP // DOWN
    N = next_fast_len(len(lo) + w, real=True)
    F = rfft(lo, N)
    acc = np.concatenate([[0], np.cumsum(lo ** 2)])
    size = np.sqrt(np.maximum(acc[w:] - acc[:-w], 0)) + 1e-9
    loud, out = np.sqrt((lo ** 2).mean()), []
    for s in range(0, len(lo) - w, h):
        t = lo[s:s + w]
        if np.sqrt((t ** 2).mean()) < .05 * loud:
            out.append([])
            continue
        c = irfft(F * rfft(t, N).conj(), N)[:len(size)] / (size * size[s])
        c[max(0, s - w // 2):s + w // 2] = -1
        got, a = [], x[:, s * DOWN:s * DOWN + WIN].astype(np.float64)
        for _ in range(MAX):
            p = int(c.argmax())
            if c[p] < min(THR) - .1:
                break
            c[max(0, p - w // 2):p + w // 2] = -1
            best = (-1., 0)
            for q in range(max(0, p * DOWN - DOWN), min(n - WIN, p * DOWN + DOWN) + 1):
                b = x[:, q:q + WIN]
                r = float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b.astype(np.float64) ** 2).sum()) + 1e-9))
                best = max(best, (r, q))
            if best[0] >= min(THR):
                got.append((best[1], best[0]))
        out.append(got)
    return out


def merge(x, found, thr):
    n = x.shape[1]
    win = np.hanning(WIN + 1)[:WIN]
    y, w, used = np.zeros_like(x, np.float64), np.full(n, 1e-9), 0
    for i, got in enumerate(found):
        s = i * HOP
        a = x[:, s:s + WIN].astype(np.float64)
        others = [x[:, q:q + WIN] for q, r in got if r >= thr]
        used += bool(others)
        y[:, s:s + WIN] += win * (a + sum(others)) / (1 + len(others))
        w[s:s + WIN] += win
    body = w > 1e-3
    return np.where(body, y / w, x).astype(np.float32), used


def song(z):
    est = {k: z[k] for k in "dvb"}
    found = {k: matches(est[k]) for k in "dvb"}
    T = {k: z["T_" + k] for k in "dvbo"}
    row = {"0": [sdr(T[k], est[k]) for k in "dvb"] + [sdr(T["o"], z["mix"] - sum(est.values()))]}
    for t in THR:
        new = {k: merge(est[k], found[k], t) for k in "dvb"}
        row[str(t)] = [sdr(T[k], new[k][0]) for k in "dvb"] + [sdr(T["o"], z["mix"] - sum(a for a, _ in new.values()))]
        row[f"창{t}"] = [new[k][1] for k in "dvb"] + [len(found["d"])]
    return row


def probe(folder, save):
    import soundfile as sf
    done = {}
    if Path(save).exists():
        done = {r["name"]: r for r in map(json.loads, Path(save).read_text(encoding="utf-8").splitlines())}
    for i, d in enumerate(sorted(p for p in Path(folder).iterdir() if p.is_dir())):
        if i % 2 or d.name in done:  # 홀수 곡은 확인용
            continue
        row = {"name": d.name}
        for k in ("drums", "bass", "vocals", "other"):
            got = matches(sf.read(d / f"{k}.wav", dtype="float32", always_2d=True)[0].T)
            row[k] = [round(float(np.mean([any(r >= t for _, r in g) for g in got])), 3) if got else 0. for t in THR]
        done[d.name] = row
        with open(save, "a", encoding="utf-8") as o:
            o.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
    for k in ("drums", "bass", "vocals", "other"):
        r = np.array([v[k] for v in done.values()])
        print(k, "되풀이되는 창의 평균 비율, 닮음", THR, r.mean(0).round(3), "절반 넘게 되풀이되는 곡", (r > .5).sum(0), "/", len(r))


def main(folder, save, limit=None):
    done = {}
    if Path(save).exists():
        done = {r["name"]: r for r in map(json.loads, Path(save).read_text(encoding="utf-8").splitlines())}
    for f in sorted(Path(folder).glob("*.npz"))[:int(limit) if limit else None]:
        if f.stem not in done:
            done[f.stem] = {"name": f.stem} | song(np.load(f))
            with open(save, "a", encoding="utf-8") as o:
                o.write(json.dumps(done[f.stem], ensure_ascii=False) + "\n")
            print(json.dumps(done[f.stem], ensure_ascii=False), flush=True)
    rows = list(done.values())
    gain = {t: np.array([np.subtract(r[str(t)], r["0"]) for r in rows]) for t in THR}
    print(len(rows), "곡. 처음 평균", np.mean([r["0"] for r in rows], 0).round(2))
    for t in THR:
        print(f"닮음 {t} 이상: 차이", gain[t].mean(0).round(3), "가장 나쁜 곡", gain[t].min(0).round(2))
    if len(rows) > 2:
        for j, k in enumerate(("드럼", "보컬", "베이스", "나머지")):
            r = np.array([gain[max(THR, key=lambda t: np.delete(gain[t], i, 0).mean())][i, j] for i in range(len(rows))])
            lo, hi = np.percentile(r[np.random.default_rng(0).integers(0, len(r), (4000, len(r)))].mean(1), [2.5, 97.5])
            print(f"한 곡 빼고 고르기, {k}: {r.mean():+.3f} [95% {lo:+.3f} ~ {hi:+.3f}]")


if __name__ == "__main__":
    probe(*sys.argv[2:]) if sys.argv[1] == "probe" else main(*sys.argv[1:])
