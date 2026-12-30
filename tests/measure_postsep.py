"""분리 뒤 보정(키우기·되찾기·노이즈 치우기)이 노이즈·음 소실·음량 편차를 어떻게 바꾸는지 정답과 견줘 잰다.
(합격/불합격 테스트가 아니라 재는 도구)

   python tests/measure_postsep.py                       # 합성 곡 + 분리 모델 흉내, 시험 곡 1·2·3, 상황 3가지
   python tests/measure_postsep.py --seeds 4,5,6         # 검증용 시험 곡
   python tests/measure_postsep.py --songs 곡1 곡2 …     # 정답을 아는 곡 폴더로 잰다(실제 모델)

정답 곡 폴더(--songs)의 모양:
   곡\\truth\\vocals.wav, drums.wav …   원본 트랙(정답). 파일 이름 = 악기 이름(TrackTool 트랙 이름: vocals, drums, bass, keys …)
   곡\\stems\\raw\\…                     그 트랙들을 더한 곡을 TrackTool로 분리한 결과. 없으면 이 도구가 분리해서 만든다
                                        (처음엔 모델 약 1.4GB. --fake 를 붙이면 가짜 모델로 동작만 확인)
분리 결과를 정답으로 쓰지 않으므로, 모델이 흘린 소리가 조용한 연주로 잘못 세지지 않는다.
정답에 있지만 따로 나오지 않은 트랙은 '나머지'로 가므로 재지 않고 이름만 알린다.

재는 것(트랙마다, 0.05초 칸):
- 쉼잡음%: 정답이 완전히 쉬는 칸 중 결과가 평소 크기(위에서 10%)보다 45dB 작은 소리를 넘는 비율
- 쉼잡음dB: 그 칸들의 결과 크기 중앙값(평소 크기 대비)
- 소실%: 정답이 연주하는 칸 중 결과가 6dB 넘게 작은 비율 / 조용소실%: 그중 조용한 연주(평소보다 25~45dB 작음)
- 크기dB: 연주하는 칸에서 결과 에너지 / 정답 에너지 / 3dB밖%: 1초 단위로 3dB 넘게 어긋난 비율
- SDR: 정확도(dB)
단계 끄기: raw(보정 없이 모델 결과), full(지금 코드), nogrow(작은 트랙 키우기 끔), nogive(되찾기 끔), noclean(노이즈 치우기 끔)
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tracktool.clean as C  # noqa: E402
import tracktool.plan as P  # noqa: E402
import tracktool.restore as R  # noqa: E402

SR = 44100
VARIANTS = ["raw", "full", "nogrow", "nogive", "noclean"]


# ---------- 합성 정답 곡 ----------
def _notes(dur, items, fn):
    y = np.zeros(int(dur * SR))
    for t0, length, f, v in items:
        i = int(t0 * SR)
        n = min(int(length * SR), len(y) - i)
        if n > 0:
            y[i:i + n] += v * fn(n, f)
    return y


def _harm(k, decay, d):
    def fn(n, f):
        t = np.arange(n) / SR
        return sum((decay ** h) * np.sin(2 * np.pi * f * (h + 1) * t + h) for h in range(k)) * np.minimum(1, t / 0.01) * np.exp(-t / d)
    return fn


def make_song(seed, dur=40.0):
    """보컬·드럼·베이스·건반·기타. 트랙마다 다른 때 5초씩 완전히 쉬고, 보컬·건반에는 조용한 구간이 있다."""
    rng = np.random.default_rng(seed)
    beat = 60 / rng.choice([92, 100, 110, 120])
    roots = [110 * 2 ** (s / 12) for s in rng.choice([0, 2, 3, 5, 7, 9], 8)]
    root = lambda t: roots[int(t / 4) % 8]  # noqa: E731
    v, t = [], 0.0
    while t < dur - 1:
        length = rng.uniform(0.4, 1.2)
        v.append((t, length, root(t) * 4 * 2 ** (rng.choice([0, 3, 5, 7]) / 12), 0.06 if 22 < t < 28 else 1.0))
        t += length + rng.uniform(0.05, 0.3)

    def vox(n, f):
        tt = np.arange(n) / SR
        ph = 2 * np.pi * np.cumsum(f * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * tt))) / SR
        return sum((0.7 ** h) * np.sin((h + 1) * ph) for h in range(12)) * np.minimum(1, tt / 0.05) * np.minimum(1, tt[::-1] / 0.05)

    d = np.zeros(int(dur * SR))
    for k in np.arange(0, dur, beat):
        i = int(k * SR)
        n = min(int(0.25 * SR), len(d) - i)
        tt = np.arange(n) / SR
        d[i:i + n] += np.sin(2 * np.pi * (50 + 100 * np.exp(-tt * 40)) * tt) * np.exp(-tt * 12)
        j = int((k + beat / 2) * SR)
        m = min(int(0.05 * SR), len(d) - j)
        if m > 0:
            d[j:j + m] += 0.15 * rng.standard_normal(m) * np.exp(-np.arange(m) / SR * 60)
        if int(k / beat) % 2:
            m = min(int(0.2 * SR), len(d) - i)
            d[i:i + m] += 0.4 * rng.standard_normal(m) * np.exp(-np.arange(m) / SR * 18)

    def pluck(n, f):
        p = int(SR / f)
        buf, out = rng.uniform(-1, 1, p), np.zeros(n)
        for i in range(n):
            out[i] = buf[i % p]
            buf[i % p] = 0.5 * (buf[i % p] + buf[(i + 1) % p]) * 0.996
        return out

    S = {"vocals": _notes(dur, v, vox), "drums": d,
         "bass": _notes(dur, [(t0, beat * 0.9, root(t0) / 2, 1.0) for t0 in np.arange(0, dur, beat)], _harm(5, 0.5, 0.5)),
         "piano": _notes(dur, [(t0, beat * 2, root(t0) * r, 0.03 if 30 < t0 < 33 else 0.5) for t0 in np.arange(0, dur, beat * 2)
                               for r in (2, 2.52, 3)], _harm(10, 0.55, 1.2)),
         "guitar": _notes(dur, [(t0, beat * 0.5, root(t0) * 3, 0.6) for t0 in np.arange(beat / 4, dur, beat)], pluck)}
    pans = {"vocals": 0.0, "drums": 0.1, "bass": 0.0, "piano": -0.4, "guitar": 0.5}
    level = {"vocals": 1.2, "drums": 1.0, "bass": 1.0, "piano": 0.6, "guitar": 0.5}
    out = {}
    for i, (k, y) in enumerate(S.items()):
        y = y.copy()
        y[int((3 + i * 7) * SR):int((8 + i * 7) * SR)] = 0
        y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.06 * level[k]
        out[k] = np.stack([y * np.sqrt(1 - pans[k]), y * np.sqrt(1 + pans[k])]).astype(np.float32)
    return out


def add_pad(truth, seed):
    """따로 두지 않는 악기(패드). 분리 모델 흉내는 이 소리를 비슷한 트랙에 흩어 넣는다."""
    rng = np.random.default_rng(seed + 7)
    t = np.arange(truth["vocals"].shape[1]) / SR
    f = 110 * 2 ** (rng.choice([0, 3, 7]) / 12)
    y = sum(np.sin(2 * np.pi * f * r * t + r) for r in (2, 3, 4, 5)) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.1 * t))
    return {**truth, "pad": np.stack([y, y]).astype(np.float32) / np.sqrt(np.mean(y ** 2)) * 0.04}


def fake_separate(truth, seed, gains=None, bleed=0.02):
    """마스크 방식 분리 흉내: 겹치는 주파수에서 새고, 쉬는 트랙에도 원곡이 약 -34dB 새며, 조용한 연주를 덜 내고(0.3배),
    보컬을 2초 놓치고(0.1배), 트랙을 작게 낸다(건반 0.55배)."""
    import torch
    rng = np.random.default_rng(seed + 100)
    gains = gains or {"vocals": 1.0, "drums": 0.9, "bass": 1.0, "piano": 0.55, "guitar": 0.8, "pad": 1.0}
    n = next(iter(truth.values())).shape[1]
    win = torch.hann_window(2048)
    Z = {k: torch.stft(torch.from_numpy(v), 2048, 512, window=win, return_complex=True) for k, v in truth.items()}
    X = sum(Z.values())
    power = {k: z.abs() ** 2 for k, z in Z.items()}
    total = sum(power.values()) + 1e-10
    times = np.arange(X.shape[-1]) * 512 / SR
    out = {}
    for k in truth:
        m = power[k] / total * torch.from_numpy(np.exp(rng.normal(0, 0.25, X.shape[-1]))).float()
        lvl = power[k].mean((0, 1))
        m = m * torch.where(lvl < torch.quantile(lvl, 0.9) * 10 ** -3, 0.3, 1.0)
        if k == "vocals":
            m[..., (times > 12) & (times < 14)] *= 0.1
        out[k] = torch.istft((m + bleed).clamp(0, 1) * gains[k] * X, 2048, 512, window=win, length=n).numpy().astype(np.float32)
    return out


def simulate(seed, case):
    truth = make_song(seed)
    if case == "pad":
        truth = add_pad(truth, seed)
        est = fake_separate(truth, seed)
        pad = est.pop("pad")
        for k, a in {"piano": 0.5, "guitar": 0.2, "vocals": 0.1}.items():
            est[k] = est[k] + a * pad
    elif case == "vary":  # 곡 뒷부분에서 건반·기타를 덜 냄
        est = fake_separate(truth, seed, gains=dict.fromkeys(truth, 1.0) | {"drums": 0.9})
        n = est["piano"].shape[1]
        g = np.ones(n, np.float32)
        g[n // 2:] = 0.35
        for k in ("piano", "guitar"):
            est[k] = est[k] * g
    else:
        est = fake_separate(truth, seed)
    return truth, est


# ---------- 재기 ----------
def _frames(x, f=int(0.05 * SR)):
    m = x.mean(0)
    k = len(m) // f
    return (m[:k * f].reshape(k, f).astype(np.float64) ** 2).mean(1)


def metrics(y, s):
    n = min(y.shape[1], s.shape[1])
    y, s = y[:, :n], s[:, :n]
    ft, fo = _frames(s), _frames(y)
    usual = np.quantile(ft, 0.9)
    silent, active = ft < usual * 1e-7, ft > usual * 10 ** -4.5
    quiet = active & (ft < usual * 10 ** -2.5)
    w = 20
    k = len(ft) // w
    Et, Eo = ft[:k * w].reshape(k, w).sum(1), fo[:k * w].reshape(k, w).sum(1)
    act = Et > usual * w * 0.05
    dev = 10 * np.log10((Eo[act] + 1e-15) / Et[act])
    return {"쉼잡음%": 100 * float(np.mean(fo[silent] > usual * 10 ** -4.5)) if silent.any() else float("nan"),
            "쉼잡음dB": float(10 * np.log10(np.median(fo[silent]) / usual + 1e-15)) if silent.any() else float("nan"),
            "소실%": 100 * float(np.mean(fo[active] < ft[active] * 10 ** -0.6)),
            "조용소실%": 100 * float(np.mean(fo[quiet] < ft[quiet] * 10 ** -0.6)) if quiet.any() else float("nan"),
            "크기dB": float(10 * np.log10(fo[active].sum() / ft[active].sum())),
            "3dB밖%": 100 * float(np.mean(np.abs(dev) > 3)),
            "SDR": float(10 * np.log10(np.sum(s ** 2) / np.sum((y - s) ** 2)))}


def post(raw: dict, keep, out_dir, variant):
    """raw 트랙 파일로 apply_plan을 한 단계씩 끄고 돌린다."""
    if variant == "raw":
        parts = P.folded(P.load_stats(raw), keep)  # 앱이 드럼에 합쳐 두는 세부 드럼도 같이 합친다
        res = {k: sf.read(str(raw[k]), dtype="float32", always_2d=True)[0].T / P.RAW_GAIN for k in [*keep, *parts]}
        P.fold_drums(res, parts)
        return res
    saved = (P._grow, R.give_back, C.clean_tracks)
    try:
        if variant == "nogrow":
            P._grow = lambda t, m: None
        if variant == "nogive":
            R.give_back = lambda t, r, sr, rv=None, device=None: r
        if variant == "noclean":
            C.clean_tracks = lambda t, sr, home="other", device=None: dict(t)
        res = P.apply_plan(raw, keep, out_dir)
    finally:
        P._grow, R.give_back, C.clean_tracks = saved
    return {k: sf.read(str(res[k]), dtype="float32", always_2d=True)[0].T for k in keep}


def write_raw(est, mix, d):
    (d / "raw").mkdir(parents=True, exist_ok=True)
    raw = {}
    for k, v in est.items():
        raw[k] = d / "raw" / f"{k}.flac"
        sf.write(str(raw[k]), np.clip(v * P.RAW_GAIN, -1, 1).T, SR, format="FLAC", subtype="PCM_24")
    sf.write(str(d / "raw" / P.MIX_FILE), mix.T, SR, subtype="FLOAT")
    return raw


ALIAS = {"vocal": "vocals", "voice": "vocals", "drum": "drums", "keyboard": "keys", "bowed_strings": "strings"}


def group(name: str) -> str:
    """잴 때 같은 악기로 묶는 이름: kick·snare·hh·toms→drums, piano→keys, bowed_strings·violin→strings 처럼."""
    name = ALIAS.get(name.lower(), name.lower())
    up = P.PARENT.get(name, name)
    return "strings" if up == "bowed_strings" else up


def song_case(folder, fake=False):
    """정답 곡 폴더 하나 → (정답 {묶음: 소리}, raw 트랙 {이름: 파일}, 보정할 트랙, {묶음: [잴 때 더할 트랙]}, 재지 못한 정답).
    보정은 앱처럼 따로 두기로 한 트랙 모두로 하고(apply_plan), 잴 때만 같은 악기 트랙을 더한다."""
    from tracktool.audio_io import load_audio
    folder = Path(folder)
    files = sorted((folder / "truth").glob("*.wav")) + sorted((folder / "truth").glob("*.flac"))
    if len(files) < 2:
        raise SystemExit(f"{folder}\\truth 에 정답 트랙이 2개 이상 있어야 해요.")
    truth = {}
    for f in files:
        name = group(f.stem)
        a = load_audio(f, sr=SR)[0]
        a = np.repeat(a, 2, 0) if a.shape[0] == 1 else a[:2]
        truth[name] = truth[name] + a if name in truth else a
    n = min(a.shape[1] for a in truth.values())
    truth = {k: a[:, :n] for k, a in truth.items()}
    sep = folder / "stems"
    raw_dir = sep / "raw"
    if not (raw_dir / P.MIX_FILE).is_file():
        from tracktool.separate import separate
        mixf = folder / "_truth_mix.wav"
        sf.write(str(mixf), sum(truth.values()).T, SR, subtype="FLOAT")
        model = None
        if fake:
            from fake_model import FakeModel
            model = FakeModel()
        try:
            separate(mixf, sep, model=model)
        finally:
            mixf.unlink(missing_ok=True)
    raw = {f.stem: f for f in sorted(raw_dir.glob("*.flac"))}
    keep = [s.name for s in P.load_stats(raw) if s.keep]
    groups = {}
    for k in keep:
        if group(k) in truth:
            groups.setdefault(group(k), []).append(k)
    missing = [k for k in truth if k not in groups]
    if not groups:
        raise SystemExit(f"{folder}: 따로 나온 트랙({keep})과 정답 트랙({list(truth)})에 같은 악기가 없어요.")
    return truth, raw, keep, groups, missing


def measure_song(truth, raw, keep, groups, variant):
    """보정을 돌리고(임시 폴더는 바로 지움) 묶음마다 더해서 잰다."""
    with tempfile.TemporaryDirectory(prefix="measure_") as work:
        out = post(raw, keep, Path(work) / "stems", variant)
    return {g: metrics(sum(out[m] for m in ms), truth[g]) for g, ms in groups.items()}


def table(title, rows):
    cols = list(next(iter(rows.values())))
    print(f"\n== {title}")
    print(f"{'트랙':8s}" + "".join(f"{c:>9s}" for c in cols))
    for k, m in rows.items():
        print(f"{k:8s}" + "".join(f"{m[c]:9.1f}" for c in cols))


def selftest():
    """모델이 드럼을 kick·snare·hh로 낸 가짜 분리 결과: 보정에는 네 트랙을 다 넘기고, 드럼은 셋을 더해 재야 한다."""
    import glob
    import os
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "measure_*")))
    rng = np.random.default_rng(0)
    n = 6 * SR
    part = lambda: (rng.standard_normal((2, n)) * 0.05).astype(np.float32)  # noqa: E731
    kick, snare, hh, vox = part(), part(), part(), part()
    with tempfile.TemporaryDirectory() as d:
        song = Path(d) / "p0"
        (song / "truth").mkdir(parents=True)
        for k, a in {"drums": kick + snare + hh, "vocals": vox}.items():
            sf.write(str(song / "truth" / f"{k}.wav"), a.T, SR, subtype="FLOAT")
        raw = write_raw({"kick": kick, "snare": snare, "hh": hh, "vocals": vox}, kick + snare + hh + vox, song / "stems")
        P.save_stats([P.StemStat(k, 0.25, 1.0, -20, True, "") for k in raw], song / "stems" / "raw")
        truth, raw, keep, groups, missing = song_case(song)
        assert sorted(keep) == ["hh", "kick", "snare", "vocals"], keep
        assert {g: sorted(m) for g, m in groups.items()} == {"drums": ["hh", "kick", "snare"], "vocals": ["vocals"]}, groups
        assert not missing
        seen, real = [], P.apply_plan
        P.apply_plan = lambda r, k, o: (seen.append(list(k)), real(r, k, o))[1]
        try:
            res = {v: measure_song(truth, raw, keep, groups, v) for v in ("raw", "full")}
        finally:
            P.apply_plan = real
        assert seen and sorted(seen[0]) == ["hh", "kick", "snare", "vocals"], seen  # 보정에는 모든 트랙
        assert set(res["raw"]) == {"drums", "vocals"}
        assert res["raw"]["drums"]["SDR"] > 60, res["raw"]["drums"]  # 셋을 더하면 정답 그대로
        assert abs(res["raw"]["drums"]["크기dB"]) < 0.01
    left = set(glob.glob(os.path.join(tempfile.gettempdir(), "measure_*"))) - before
    assert not left, left  # 임시 폴더를 남기지 않음
    print("자체 점검 통과: 보정에 kick·snare·hh·vocals를 모두 넘기고, 드럼은 셋을 더해 잼 "
          f"(raw 드럼 SDR {res['raw']['drums']['SDR']:.0f}dB, 보정 뒤 {res['full']['drums']['SDR']:.1f}dB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--cases", default="base,pad,vary")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--songs", nargs="*")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--selftest", action="store_true", help="이 도구 자체 점검(드럼 세부 트랙을 합쳐 재는지)")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    variants = a.variants.split(",")
    result = {}
    if a.songs:
        cases = [(Path(f), *song_case(f, a.fake)) for f in a.songs]
        for f, _, _, keep, groups, missing in cases:
            print(f"{f.name}: 보정 {keep} · 잴 묶음 " + ", ".join(f"{g}={'+'.join(ms)}" for g, ms in groups.items())
                  + (f" · 따로 나오지 않아 재지 않음 {missing}" if missing else ""))
        for v in variants:
            per = []
            for f, truth, raw, keep, groups, _ in cases:
                per.append(measure_song(truth, raw, keep, groups, v))
                result[f"{f.name}/{v}"] = per[-1]
            names = sorted({k for r in per for k in r})
            result[f"평균/{v}"] = {k: {m: float(np.nanmean([r[k][m] for r in per if k in r])) for m in next(r[k] for r in per if k in r)}
                                 for k in names}
            table(f"정답 곡 {len(cases)}개 평균 · {v}", result[f"평균/{v}"])
    else:
        for case in a.cases.split(","):
            for v in variants:
                runs = []
                for seed in [int(s) for s in a.seeds.split(",")]:
                    truth, est = simulate(seed, case)
                    keep = [k for k in est if k in truth]
                    with tempfile.TemporaryDirectory(prefix=f"measure_{case}{seed}_") as d:
                        raw = write_raw(est, sum(truth.values()), Path(d))
                        out = post(raw, keep, Path(d) / "stems", v)
                    runs.append({k: metrics(out[k], truth[k]) for k in keep})
                result[f"{case}/{v}"] = {k: {m: float(np.nanmean([r[k][m] for r in runs])) for m in runs[0][k]} for k in runs[0]}
                table(f"{case} · {v} (시험 곡 {a.seeds})", result[f"{case}/{v}"])
    if a.json:
        Path(a.json).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
