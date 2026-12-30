"""드럼 타격 옮기기(5-3 기준)를 정답을 아는 새 시험 곡으로 잰다. 합격/불합격 테스트가 아니라 재는 도구.

   python tests/measure_drumfit.py                  # 확인용 새 곡(씨앗 41·42·43), 지금 방식(drums._fit)과 drumfit 비교. 44~46도 확인용, 21~23은 방식을 정할 때 씀
   python tests/measure_drumfit.py --seeds 31,32    # 다른 새 곡
   python tests/measure_drumfit.py --only base      # base | drumfit

시험 곡(합성, 녹음 소리가 아님): 씨앗마다 다른 키트(킥 · 스네어 · 닫힌/열린 하이햇의 음색과 크기 비율)를 만들고,
같은 소리를 세기만 바꿔 되풀이한다(검증 곡과 같은 방식). 열린 하이햇은 다음 하이햇이 치면 울림이 끊긴다(초크).
분리 모델 흉내: 정답 트랙의 크기 비율 마스크(제곱이 아닌 크기 비율이라 더 샘)를 주파수·시간으로 번지게 하고
흔들어서 kick·snare·hh 원자료를 만든다. '드럼' 트랙은 정답 드럼의 합이다.

재는 것(5-3): 타격 하나를 0.2초 뒤로 옮긴 결과와 정답(그 타격의 정답 소리만 옮긴 것)의 차이 / 그 타격 크기(dB).
곡마다 킥·스네어 10개, 하이햇 24개(고르게 고름, 열린 하이햇 포함, 모든 타격). 가운데값. 기준 킥·스네어 ≤ -10, 하이햇 ≤ -6.
'하이햇 모두 지우기': 하이햇 타격을 한꺼번에 지운 뒤 남는 소리(결과 - (드럼 - 정답 하이햇)) / 정답 하이햇 전체 크기(dB).
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracktool import drums as D  # noqa: E402
from tracktool import drumfit as F  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402

SR = 44100
SHIFT = 0.2
HAT_N, OTHER_N = 24, 10


def _kit(rng):
    """씨앗마다 다른 드럼 소리. 돌려주는 값: {이름: (2, 길이) 소리}"""
    u = np.arange(int(0.9 * SR)) / SR
    pan = lambda x, p: np.stack([x * (1 - p), x * (1 + p)])  # noqa: E731
    f0, fall = rng.uniform(45, 65), rng.uniform(8, 16)
    kick = np.sin(2 * np.pi * (f0 * u + rng.uniform(3, 8) * (1 - np.exp(-35 * u)))) * np.exp(-fall * u)
    kick[:200] += 0.3 * rng.standard_normal(200) * np.exp(-np.arange(200) / 40)
    tone = rng.uniform(160, 230)
    from scipy.signal import butter, sosfilt
    sn = sosfilt(butter(2, [rng.uniform(1500, 3000), 9000], "band", fs=SR, output="sos"), rng.standard_normal(len(u)))
    snare = (0.4 * np.sin(2 * np.pi * tone * u) * np.exp(-30 * u) + rng.uniform(0.3, 0.6) * sn * np.exp(-rng.uniform(15, 28) * u))
    # 하이햇: 금속성 부분음(808식 비율) + 높은 대역 잡음. 닫힌 것과 열린 것은 다른 녹음(다른 잡음, 다른 감쇠)
    base = rng.uniform(300, 420)
    ratios = np.array([1.0, 1.4471, 1.6170, 1.9265, 2.5028, 2.6637]) * rng.uniform(0.95, 1.05, 6)

    def hat(fall, seed):
        r = np.random.default_rng(seed)
        metal = sum(np.sign(np.sin(2 * np.pi * base * q * u + r.uniform(0, 6.3))) for q in ratios)
        noise = r.standard_normal(len(u))
        x = sosfilt(butter(4, rng.uniform(5000, 8000), "high", fs=SR, output="sos"), 0.15 * metal + noise)
        return x * np.exp(-fall * u) * (1 - np.exp(-u * 3000))

    # 치는 법 네 가지: 닫힌(끝·몸통), 반쯤 열린, 열린. 실제 하이햇도 치는 법마다 다른 소리다
    fast = rng.uniform(35, 70)
    hats = {"shut": hat(fast, rng.integers(1 << 30)), "shank": hat(fast * rng.uniform(0.7, 0.9), rng.integers(1 << 30)),
            "half": hat(rng.uniform(12, 20), rng.integers(1 << 30)), "open": hat(rng.uniform(3, 7), rng.integers(1 << 30))}
    hh_db = rng.uniform(-28, -8)  # 킥에 대한 하이햇 크기(킥이 하이햇보다 25dB 큰 키트까지)
    norm = lambda x, db: x / np.abs(x).max() * 10 ** (db / 20)  # noqa: E731
    return {"kick": pan(norm(kick, -3), 0.0), "snare": pan(norm(snare, -6), rng.uniform(-.1, .1)),
            **{k: pan(norm(x, hh_db + (1 if k in ("half", "open") else 0)), rng.uniform(-.3, .3)) for k, x in hats.items()}}


def make_song(seed, sec=24.0):
    """정답 트랙 {kick, snare, hh}, 타격 목록 {kick·snare·hh: [(시작 샘플, 세기, 열림)]}"""
    rng = np.random.default_rng(seed)
    kit = _kit(rng)
    beat = 60 / rng.uniform(88, 132)
    human = rng.uniform(0, 0.006)
    n = int(sec * SR)
    hits = {"kick": [], "snare": [], "hh": []}
    t = 0.3
    sixteen = rng.random() < 0.4
    while t < sec - 4 * beat - 1.0:
        for b in range(4):  # 한 마디 = 4박
            at = t + b * beat
            if b % 2 == 0 or rng.random() < 0.15:
                hits["kick"].append((int((at + (beat / 2 if b % 2 else 0) + rng.normal(0, human)) * SR), rng.uniform(0.7, 1.0), False))
            if b % 2 == 1:
                hits["snare"].append((int((at + rng.normal(0, human)) * SR), rng.uniform(0.7, 1.0), False))
        # 하이햇: 8분음표(또는 16분), 가끔 열린 것
        step = beat / (4 if sixteen else 2)
        for s in range(16 if sixteen else 8):
            at = t + s * step
            q = rng.random()
            kind = "open" if q < 0.12 and s % 2 == 1 else "half" if q > 0.92 else "shank" if rng.random() < 0.4 else "shut"
            hits["hh"].append((int((at + rng.normal(0, human)) * SR), rng.uniform(0.4, 1.0), kind))
        t += 4 * beat
    truth = {k: np.zeros((2, n)) for k in hits}
    one = {k: [] for k in hits}  # 타격마다의 정답 소리 (시작 샘플, 소리)
    for k in ("kick", "snare"):
        for a, v, _ in hits[k]:
            w = kit[k][:, :min(kit[k].shape[1], n - a)] * v
            truth[k][:, a:a + w.shape[1]] += w
            one[k].append((a, w))
    hh = sorted(hits["hh"])
    for i, (a, v, kind) in enumerate(hh):
        w, op = kit[kind] * v, kind in ("open", "half")
        nxt = hh[i + 1][0] if i + 1 < len(hh) else n
        m = min(w.shape[1], n - a, nxt - a + int(0.004 * SR))  # 다음 하이햇이 울림을 끊는다(4ms에 걸쳐)
        w = w[:, :m].copy()
        if op and nxt - a < kit["open"].shape[1]:
            f = min(int(0.004 * SR), m)
            w[:, -f:] *= np.linspace(1, 0, f)
        truth["hh"][:, a:a + m] += w
        one["hh"].append((a, w))
    hits["hh"] = hh
    return truth, hits, one


def fake_raw(truth, seed):
    """모델 흉내: 크기 비율 마스크를 번지게 하고 흔든다. 원자료를 더하면 드럼 전체가 된다."""
    import torch
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(seed + 500)
    win = torch.hann_window(2048)
    Z = {k: torch.stft(torch.from_numpy(v).float(), 2048, 512, window=win, return_complex=True) for k, v in truth.items()}
    X = sum(Z.values())
    mag = {k: (uniform_filter(z.abs().numpy(), (1, 9, 5)) + 0.06 * X.abs().numpy()) * np.exp(rng.normal(0, 0.5, z.shape[1:]))[None] for k, z in Z.items()}
    tot = sum(mag.values()) + 1e-9
    n = next(iter(truth.values())).shape[1]
    return {k: torch.istft(torch.from_numpy(m / tot).float() * X, 2048, 512, window=win, length=n).numpy() for k, m in mag.items()}


def song_dir(seed, d: Path):
    truth, hits, one = make_song(seed)
    raw = fake_raw(truth, seed)
    whole = sum(truth.values()).astype(np.float32)
    for k, v in raw.items():
        save_audio(v * 0.5, SR, d / "stems" / "raw" / f"{k}.flac", "flac")
    stems = {"drums": str(save_audio(whole, SR, d / "stems" / "drums.wav", "float"))}
    return stems, whole, truth, hits, one


def _db(a, b):
    return float(10 * np.log10((a ** 2).sum() / max((b ** 2).sum(), 1e-20)))


def measure(seed, method, d: Path):
    stems, whole, truth, hits, one = song_dir(seed, d)
    D._shapes.clear()
    D._fit = BASE_FIT if method == "base" else F.fit
    notes = D.hits_in(stems)
    out = {}
    t0 = time.time()
    for k, p in (("kick", 36), ("snare", 38), ("hh", 42)):
        idx = [i for i, x in enumerate(notes) if x["p"] == p]
        at = np.array([round(notes[i]["s"] * SR) for i in idx])
        want_n = HAT_N if k == "hh" else OTHER_N
        pick = np.linspace(0, len(one[k]) - 1, min(want_n, len(one[k]))).round().astype(int)
        errs, opens = [], []
        for j in pick:
            a, w = one[k][j]
            if k == "hh":
                opens.append(hits["hh"][j][2] in ("open", "half"))
            if not len(at) or np.abs(at - a).min() > 0.025 * SR:
                errs.append(np.nan)  # 타점을 못 찾음
                continue
            i = idx[int(np.argmin(np.abs(at - a)))]
            to = {**notes[i], "s": round(notes[i]["s"] + SHIFT, 3)}
            got = D.edit_hits(stems, d, "drums", whole, SR, [dict(x) for x in notes], {i: to})
            sh = D._place(to, SR) - D._place(notes[i], SR)
            want = whole.copy()
            want[:, a:a + w.shape[1]] -= w
            b = min(a + sh + w.shape[1], want.shape[1])
            want[:, a + sh:b] += w[:, :b - a - sh]
            errs.append(_db(got - want, w))
        out[k] = (np.array(errs), np.array(opens, bool))
    hh = [i for i, x in enumerate(notes) if x["p"] == 42]
    got = D.edit_hits(stems, d, "drums", whole, SR, [dict(x) for x in notes], dict.fromkeys(hh))
    out["clear"] = _db(got - (whole - truth["hh"]), truth["hh"])
    out["sec"] = time.time() - t0
    return out


BASE_FIT = D._fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="41,42,43")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    methods = [a.only] if a.only else ["base", "drumfit"]
    seeds = [int(s) for s in a.seeds.split(",")]
    print(f"새 시험 곡 씨앗 {seeds}, 옮기는 거리 {SHIFT}초, 하이햇 곡마다 {HAT_N}개")
    print("방식     | 곡 | 킥    | 스네어 | 하이햇 | 닫힌 | 열린·반열린(개수) | 하이햇 모두 지우기 | 초")
    allv = {m: {"kick": [], "snare": [], "hh": [], "open": []} for m in methods}
    for s in seeds:
        for m in methods:
            with tempfile.TemporaryDirectory(prefix=f"drumfit{s}_") as d:
                r = measure(s, m, Path(d))
            hh, op = r["hh"]
            med = lambda x: float(np.nanmedian(x)) if len(x) and not np.all(np.isnan(x)) else float("nan")  # noqa: E731
            allv[m]["kick"] += list(r["kick"][0]); allv[m]["snare"] += list(r["snare"][0])  # noqa: E702
            allv[m]["hh"] += list(hh); allv[m]["open"] += list(op)  # noqa: E702
            print(f"{m:8} | {s} | {med(r['kick'][0]):5.1f} | {med(r['snare'][0]):6.1f} | {med(hh):6.1f} | {med(hh[~op]):5.1f} | "
                  f"{med(hh[op]):5.1f}({int(op.sum())}) | {r['clear']:+6.1f} | {r['sec']:.0f}")
    for m in methods:
        v = {k: np.array(x, float) for k, x in allv[m].items()}
        op = v["open"].astype(bool)
        ok = np.nanmedian(v["kick"]) <= -10 and np.nanmedian(v["snare"]) <= -10 and np.nanmedian(v["hh"]) <= -6
        print(f"{m:8} | 모두 | {np.nanmedian(v['kick']):5.1f} | {np.nanmedian(v['snare']):6.1f} | {np.nanmedian(v['hh']):6.1f} | "
              f"{np.nanmedian(v['hh'][~op]):5.1f} | {np.nanmedian(v['hh'][op]) if op.any() else float('nan'):5.1f}({int(op.sum())}) | 5-3 {'합격' if ok else '불합격'}")


if __name__ == "__main__":
    main()
