"""루프 맞춰 넣기(docs/LOGIC_PLAN.md 12단계 ④, 기준 12-2) 테스트. python tests/test_loops.py

합성 루프(드럼·음 있는 것, 70~170BPM, 1·2·4마디, 아는 조)와 박 목록을 아는 곡(고른 빠르기, 점점 빨라짐, 출렁임 + 사람 손 떨림)으로 잰다.
루프는 둘로 나눠 고른 쪽(짝수 번)에서 빠르기 선호·낮은 소리 무게·드럼 판정 값을 정하고, 확인 쪽(홀수 번)에서만 합격을 본다."""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import loops as L  # noqa: E402

RATE = 22050
T0 = time.time()
rng = np.random.default_rng(7)


def tone(f, dur, sr, parts=6, decay=3.0):
    t = np.arange(int(dur * sr)) / sr
    y = sum(np.sin(2 * np.pi * f * k * t) / k ** 1.3 for k in range(1, parts + 1))
    return y * np.exp(-decay * t) * np.minimum(t / 0.002, 1)


def drum(name, sr, r):
    if name == "kick":
        t = np.arange(int(0.25 * sr)) / sr
        f = 50 + 90 * np.exp(-t / 0.03)
        return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.09) * np.minimum(t / 0.001, 1)
    n = int((0.18 if name == "snare" else 0.06) * sr)
    t = np.arange(n) / sr
    noise = r.standard_normal(n)
    if name == "snare":
        body = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
        y = sosfilt(butter(2, [1200, 6000], "band", fs=sr, output="sos"), noise) * 0.8 + body * 0.7
        return y * np.exp(-t / 0.06)
    return sosfilt(butter(4, 7000, "high", fs=sr, output="sos"), noise) * np.exp(-t / 0.012) * 0.35


PATTERNS = {   # 16칸(16분음표) 마디의 (소리, 칸) — 하이햇이 박을 잘게 나눈다
    "rock": [("kick", 0), ("kick", 8), ("kick", 10), ("snare", 4), ("snare", 12)] + [("hat", s) for s in range(0, 16, 2)],
    "house": [("kick", s) for s in (0, 4, 8, 12)] + [("snare", 4), ("snare", 12)] + [("hat", s) for s in (2, 6, 10, 14)],
    "half": [("kick", 0), ("kick", 3), ("snare", 8)] + [("hat", s) for s in range(0, 16, 2)],   # 하프타임: 스네어가 셋째 박
    "busy": [("kick", 0), ("kick", 7), ("kick", 8), ("snare", 4), ("snare", 12)] + [("hat", s) for s in range(16)],
}
PROG = {"major": [(0, 4), (7, 4), (9, 3), (5, 4)],     # 마디마다의 (화음 뿌리(으뜸음에서 반음), 3음)
        "minor": [(0, 3), (8, 4), (3, 4), (10, 4)]}


def make_loop(kind, bpm, bars, sr, r, root=0, mode="major", style="rock", loose=0.0):
    """(소리, 한 바퀴 안의 타점(박 단위) 목록). style "swing"은 rock의 8분 뒤 박을 셋잇단으로 민다.
    loose(초)는 타점마다 ±loose의 손 떨림."""
    beat = 60 / bpm
    n = int(round(bars * 4 * beat * sr))
    y, hits = np.zeros(n + sr), []

    def put(p, s, g):
        if style == "swing" and abs(p * 2 % 2 - 1) < 1e-9:
            p += 1 / 6
        p = max(p + (r.uniform(-loose, loose) / beat if loose and p > 0 else 0), 0)
        a = int(round(p * beat * sr))
        y[a:a + len(s)] += g * s
        hits.append(p)
    for b in range(bars):
        if kind == "drum":
            for name, s in PATTERNS["rock" if style == "swing" else style]:
                put(b * 4 + s / 4, drum(name, sr, r), {"kick": 1.0, "snare": 0.8, "hat": 0.5}[name])
        else:
            step, third = PROG[mode][b % 4]
            c = (root + step) % 12
            chord = [c, c + third, c + 7]
            for q in range(4 if style != "even" else 0):     # 베이스는 박마다("even"은 베이스 없이 고른 8분음표만)
                put(b * 4 + q, tone(440 * 2 ** ((36 + chord[0] - 57) / 12), beat * 0.95, sr, 4, 2.5), 0.9)
            for e in range(8):     # 아르페지오는 8분음표
                note = 60 + chord[[0, 1, 2, 1][e % 4]] + (12 if e % 4 == 2 else 0)
                put(b * 4 + e / 2, tone(440 * 2 ** ((note - 69) / 12), beat * 0.6, sr, 6, 5), 0.35)
    tail = y[n:]
    y = y[:n]
    y[:len(tail)] += tail[:n]          # 끝을 넘친 울림은 처음에 겹친다(이어 도는 루프)
    y = y / np.abs(y).max() * 0.7
    return y.astype(np.float32), np.unique(np.round(hits, 6))


def loop_set():
    out = []
    for i in range(40):
        kind = "drum" if i % 4 < 2 else "pitched"
        bpm = float(rng.uniform(70, 170))
        bars = int(rng.choice([1, 2, 4]))
        root, mode = int(rng.integers(12)), str(rng.choice(["major", "minor"]))
        if kind == "drum":
            style = str(rng.choice(["rock", "house", "busy", "half"] if bpm < 120 else ["rock", "house", "half"]))
        else:
            style = str(rng.choice(["bass", "bass", "even"]))
        y, hits = make_loop(kind, bpm, bars, RATE, rng, root, mode, style)
        out.append(dict(i=i, kind=kind, bpm=bpm, bars=bars, root=root, mode=mode, style=style, y=y, hits=hits,
                        part="고름" if i % 2 == 0 else "확인", song=bpm * float(rng.uniform(0.8, 1.25))))
    return out


def verdict(got, true):
    r = got / true
    if abs(np.log2(r)) < 0.02:
        return "맞음"
    if abs(np.log2(r) - 1) < 0.02:
        return "두 배"
    if abs(np.log2(r) + 1) < 0.02:
        return "절반"
    return "다름"


def tempo_rates(items, prior=None, tilt=None, near=False):
    for it in items:
        if "up" not in it:
            it["up"] = L.rises(it["y"])
    got = [verdict(L.find_tempo(it["y"], prior=prior, tilt=tilt, up=it["up"], song_bpm=it["song"] if near else None)[0], it["bpm"])
           for it in items]
    return {k: got.count(k) for k in ("맞음", "두 배", "절반", "다름")}, got


def test_measure(items):
    tune = [it for it in items if it["part"] == "고름"]
    check = [it for it in items if it["part"] == "확인"]
    best = None
    for c in (90, 100, 110, 120, 130):
        for w in (0.5, 1.0, 2.0):
            for t in (0.0, 1.0, 2.0):
                ok = tempo_rates(tune, (c, w), t)[0]["맞음"]
                if best is None or ok > best[0]:
                    best = (ok, (c, w), t)
    mine = tempo_rates(tune)[0]["맞음"]
    print(f"고른 쪽에서 가장 좋은 값: 선호 {best[1]}, 무게 {best[2]} → {best[0]}/{len(tune)} 맞음. "
          f"모듈 값(선호 {L.PRIOR}, 무게 {L.TILT})은 {mine}/{len(tune)}")
    assert mine >= best[0] - 1, "모듈 값이 고른 쪽의 가장 좋은 값보다 두 개 넘게 나쁘다: 다시 정할 것"
    for name, part in (("고름", tune), ("확인", check)):
        rate, got = tempo_rates(part)
        wrong = [f"{it['kind']}/{it['style']} {it['bpm']:.0f}BPM {it['bars']}마디→{g}"
                 for it, g in zip(part, got) if g != "맞음"]
        print(f"빠르기({name} {len(part)}개): {rate} 틀린 것: {wrong}")
    rate, _ = tempo_rates(check)
    near, got = tempo_rates(check, near=True)
    wrong = ["%s %.0fBPM→%s" % (it["kind"], it["bpm"], g) for it, g in zip(check, got) if g != "맞음"]
    print(f"빠르기(확인, 넣을 곡의 빠르기를 알 때 — 곡은 루프의 0.8~1.25배): {near} 틀린 것: {wrong}")
    assert rate["맞음"] >= 0.6 * len(check), rate     # 모르고 재면 확인 쪽 13/20(65%)이었다
    assert near["맞음"] >= 0.9 * len(check), near
    # 파일 이름의 빠르기는 그대로 믿는다
    it = check[0]
    assert abs(L.find_tempo(it["y"], name=f"loop_{it['bpm']:.2f}bpm.wav")[0] - it["bpm"]) < 0.01

    # 드럼 판정과 조
    shares = [(L.harmonic_share(it["y"]), it["kind"]) for it in tune]
    print("화음 몫(고름): 드럼", sorted(round(s, 2) for s, k in shares if k == "drum"),
          "음", sorted(round(s, 2) for s, k in shares if k != "drum"))
    drum_ok = sum((L.harmonic_share(it["y"]) < L.DRUMMY) == (it["kind"] == "drum") for it in check)
    print(f"드럼 판정(확인): {drum_ok}/{len(check)}")
    assert drum_ok >= len(check) - 1
    exact = rel = 0
    pitched = [it for it in check if it["kind"] == "pitched"]
    for it in pitched:
        root, mode, _ = L.find_key(it["y"])
        exact += (root, mode) == (it["root"], it["mode"])
        rel += L.key_shift((root, mode), (it["root"], it["mode"])) == 0
    print(f"조(확인 {len(pitched)}개): 으뜸음·장단까지 {exact}, 나란한조까지(이조 반음이 맞음) {rel}")
    assert rel >= len(pitched) - 1


def song_beats(kind, bpm, n=72):
    """곡의 박 목록. steady: 고름, ramp: 72박 동안 12% 빨라짐, wave: ±4% 출렁임 + 손 떨림 ±4ms."""
    i = np.arange(n)
    if kind == "steady":
        period = np.full(n, 60 / bpm)
    elif kind == "ramp":
        period = 60 / (bpm * (1 + 0.12 * i / n))
    else:
        period = 60 / (bpm * (1 + 0.04 * np.sin(2 * np.pi * i / 32)))
    b = 0.5 + np.concatenate([[0], np.cumsum(period[:-1])])
    if kind == "wave":
        b = b + rng.uniform(-0.004, 0.004, n)
    return b


def landed(src, t, out, want, sr, reach=0.045):
    """원본 t초의 타점(앞 3ms~뒤 30ms 조각)이 결과의 어디에 놓였는지: 정규화한 맞대기 상관이 가장 큰 자리 - want(초)."""
    a, n, r = int((t - 0.003) * sr), int(0.033 * sr), int(reach * sr)
    piece = src[a:a + n].astype(np.float64)
    c0 = int((want - 0.003) * sr)
    lo, hi = max(c0 - r, 0), min(c0 + r + n, len(out))
    zone = out[lo:hi].astype(np.float64)
    if len(zone) < n + 1 or not np.any(piece):
        return np.nan
    c = np.correlate(zone, piece, "valid")
    e = np.sqrt(np.convolve(zone ** 2, np.ones(n), "valid")) + 1e-9
    return (lo + int((c / e).argmax()) - c0) / sr


def test_fit(items):
    sr = 44100
    picks = [it for it in items if it["part"] == "확인"][:8]
    rows, worst = [], 0.0
    for k, it in enumerate(picks):
        style, loose = (("swing", 0.008) if it["kind"] == "drum" else (it["style"], 0.008)) if k % 4 >= 2 else (it["style"], 0.0)
        y, hits = make_loop(it["kind"], it["bpm"], it["bars"], sr, np.random.default_rng(k), it["root"], it["mode"], style, loose)
        info = L.measure(y, sr, drum=None)
        info.update(bpm=it["bpm"], bars=it["bars"], beats=it["bars"] * 4)   # 빠르기 재기와 떼어 맞추기만 본다
        per = info["beats"]
        song_bpm = float(np.clip(it["bpm"] * rng.uniform(0.75, 1.3), 75, 160))
        shift = 0 if info["drum"] else 3
        src = np.tile(L._resample(y[None], 2 ** (-shift / 12))[0], 3)
        span = len(src) / 3 / sr        # 이조 뒤 한 바퀴. 가운데 바퀴의 타점을 조각으로 쓴다
        for song in ("steady", "ramp", "wave"):
            beats = song_beats(song, song_bpm)
            at, count = 4, 48            # 둘째 마디부터 12마디
            out, start = L.fit(y, sr, info, beats, at, count, shift=shift)
            errs, late = [], []
            for rep in range(int(np.ceil(count / per))):
                for h in hits:
                    p = rep * per + h
                    if p >= count - 0.05 or p == 0:   # 0박은 앞 소리가 없어 맞대기로 잴 수 없다
                        continue
                    want = float(L.beat_time(beats, at + p)) - start
                    e = landed(src, span + h * span / per, out[0], want, sr)
                    errs.append(e)
                    if p >= 32:              # 8마디 뒤
                        late.append(e)
            errs, late = np.abs(errs) * 1000, np.abs(late) * 1000
            worst = max(worst, np.nanmax(late))
            rows.append((it["kind"] + ("/" + style if style in ("swing", "even") else "") + (" 손떨림" if loose else ""), round(it["bpm"]), it["bars"], round(song_bpm), song, len(late),
                         round(float(np.nanpercentile(late, 95)), 1), round(float(np.nanmax(late)), 1), round(float(np.nanmax(errs)), 1)))
    print("루프 | 루프BPM | 마디 | 곡BPM | 곡 | 8마디 뒤 타점 수 | 95%(ms) | 최대(ms) | 전체 최대(ms, 0박 뺌)")
    for r in rows:
        print(" | ".join(map(str, r)))
    within = np.mean([r[7] <= 20 for r in rows])
    print(f"8마디 뒤 모든 타점이 20ms 안인 경우: {within * 100:.0f}% ({len(rows)}개), 가장 큰 어긋남 {worst:.1f}ms")
    assert worst <= 20, worst


def test_shift(items):
    sr = 22050
    it = next(x for x in items if x["kind"] == "drum")
    info = L.measure(it["y"], sr)
    assert info["drum"] and info["key"] is None
    beats = song_beats("steady", 120)
    a, _ = L.fit(it["y"], sr, info, beats, 0, 16, song_key="F# 장조")
    b, _ = L.fit(it["y"], sr, info, beats, 0, 16, shift=0)
    assert np.array_equal(a, b), "드럼 루프는 이조하지 않는다"
    # C장조 루프 → D장조 곡: +2반음. A단조 루프 → D장조 곡: 나란한조 B단조로 +2
    assert L.key_shift("C 장조", "D 장조") == 2 and L.key_shift("A minor", "D") == 2 and L.key_shift("Am", "Bbm") == 1
    assert L.key_shift("C", "B") == -1 and L.key_shift("C", "F#") == -6
    y, _ = make_loop("pitched", 100, 4, sr, rng, 0, "major")
    info = L.measure(y, sr)
    out, _ = L.fit(y, sr, info, song_beats("steady", 100), 0, 16, song_key="D 장조")
    root, mode, _ = L.find_key(out[0])
    print(f"C장조 루프를 D장조 곡에: 잰 조 {L.NOTES[root]} {mode}, 길이 {out.shape[1] / sr:.2f}초")
    assert L.key_shift((root, mode), "D major") == 0
    # 곡의 0초부터 놓기
    whole = L.place(y, sr, info, song_beats("steady", 100), 4, 16, shift=0, length=sr * 20)
    assert whole.shape == (1, sr * 20) and np.abs(whole[:, :int(0.5 * sr)]).max() == 0


def wide():
    """넓은 배율(기본 시험에는 넣지 않음): python tests/test_loops.py --wide"""
    sr = 44100
    print("루프 | 루프BPM | 곡BPM | 반음 | 배율 | 곡 | 8마디 뒤 최대(ms)")
    for kind, lb, bars, style, sb, sh in (("pitched", 165, 2, "bass", 90, 0), ("pitched", 150, 2, "bass", 100, 2),
                                          ("pitched", 100, 2, "bass", 140, 0), ("pitched", 72, 2, "even", 130, 0), ("pitched", 72, 2, "even", 140, 0),
                                          ("drum", 170, 2, "rock", 90, 0), ("drum", 72, 2, "busy", 130, 0), ("drum", 120, 2, "swing", 90, 0), ("drum", 90, 2, "swing", 120, 0)):
        y, hits = make_loop(kind, lb, bars, sr, np.random.default_rng(1), 0, "major", style)
        per = bars * 4
        info = dict(L.measure(y, sr), bpm=lb, bars=bars, beats=per)
        ratio = 2 ** (-sh / 12)
        src = np.tile(L._resample(y[None], ratio)[0], 3)
        span = len(src) / 3 / sr
        for song in ("steady", "ramp"):
            beats = song_beats(song, sb)
            try:
                out, start = L.fit(y, sr, info, beats, 4, 48, shift=sh)
            except ValueError as ex:
                print(kind, lb, sb, sh, round(60 / sb / (60 / lb * ratio), 2), song, "멈춤:", ex)
                continue
            e = [abs(landed(src, span + h * span / per, out[0], float(L.beat_time(beats, 4 + r * per + h)) - start, sr)) * 1000
                 for r in range(48 // per) for h in hits if 32 <= r * per + h < 48]
            print(kind, lb, sb, sh, round(60 / sb / (60 / lb * ratio), 2), song, round(float(np.nanmax(e)), 1))


if __name__ == "__main__":
    if "--wide" in sys.argv:
        wide()
        sys.exit()
    items = loop_set()
    test_measure(items)
    test_shift(items)
    test_fit(items)
    print(f"모두 통과 ({time.time() - T0:.0f}초)")
