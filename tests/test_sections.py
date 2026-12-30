"""비슷한 구간 찾기(tracktool/sections.py) 테스트와 지금 방법(arrange.find_sections)과의 비교. python tests/test_sections.py

구간을 아는 합성 곡을 만든다. 구간마다 화음 진행·건반 음색·드럼 모양·선율 유무가 다르고, 같은 구간이 되풀이될 때도 선율과
세기는 새로 뽑는다. 곡마다 빠르기(78~142 BPM)·구간 길이(2~12마디)·구성이 다르고, 어떤 곡은 두 구간이 화음 진행을 같이 쓰고
(음색만 다름) 어떤 곡은 음색을 같이 쓴다(화음만 다름).
- TRAIN(정하기) 곡에서만 sections.py의 값을 정했다(python tests/test_sections.py --tune).
- TEST(확인) 곡은 그 뒤에 한 번 재기만 했다.
경계가 정답에서 한 마디 안에 있으면 맞춘 것(한 정답에 한 경계만). 찾음 = 맞춘 정답 / 정답 수, 맞음 = 맞춘 경계 / 낸 경계 수.
같은 글자(되풀이) 맞추기는 마디 쌍으로 잰다: 같은 구간인 마디 쌍을 몇 % 찾았고(찾음) 같다고 한 쌍이 몇 % 맞았나(맞음)."""
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import arrange as A, sections as SEC  # noqa: E402
from tracktool.chords import find_chords  # noqa: E402
from tracktool.score import _named, _peaks  # noqa: E402

SR = SEC.SR
TRAIN = list(range(6))
TEST = list(range(100, 108))
# (글자, 마디 수) 구성 틀. 곡마다 하나를 고르고 길이를 조금 바꾼다
FORMS = [
    [("I", 4), ("V", 8), ("C", 8), ("V", 8), ("C", 8), ("B", 4), ("C", 8), ("O", 4)],
    [("V", 8), ("C", 8), ("V", 8), ("C", 8), ("B", 8), ("C", 8)],
    [("I", 2), ("V", 12), ("P", 4), ("C", 8), ("V", 12), ("P", 4), ("C", 8), ("O", 2)],
    [("I", 4), ("V", 8), ("V2", 8), ("C", 8), ("B", 6), ("C", 8), ("C2", 8)],
    [("V", 8), ("P", 4), ("C", 8), ("I", 4), ("V", 8), ("P", 4), ("C", 8), ("C", 8)],
]
ROOTS = {"": (0, 4, 7), "m": (0, 3, 7)}
DEGREES = [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"), (10, "")]


def _note(f, n, harm, roll, attack, decay):
    t = np.arange(n) / SR
    k = np.arange(1, harm + 1, dtype=float)[:, None]
    k = k[(k[:, 0] * f) < SR / 2 - 500]
    w = (k ** -roll) / (k ** -roll).sum()
    env = np.minimum(t / attack, 1) * np.exp(-t / decay) * np.minimum((n - np.arange(n)) / (0.005 * SR), 1)
    return (w * np.sin(2 * np.pi * f * k * t)).sum(0) * env


def _add(x, at, y):
    a = int(at * SR)
    b = min(a + len(y), len(x))
    if b > a:
        x[a:b] += y[:b - a]


def _hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def make_song(seed):
    """반환 (stems{keys,bass,vocals,drums}, 박 시각, 마디별 정답 글자, 경계 시각)."""
    rng = np.random.default_rng(seed)
    form = [(n, max(2, L + int(rng.choice([0, 0, 0, -2, 2, 4])))) for n, L in FORMS[seed % len(FORMS)]]
    bpm, meter = float(rng.uniform(78, 142)), 4
    beat = 60 / bpm
    key = int(rng.integers(0, 12))
    kinds = sorted({n for n, _ in form})
    look = {}
    for n in kinds:
        prog = [DEGREES[i] for i in rng.choice(len(DEGREES), int(rng.choice([2, 4])), replace=False)]
        look[n] = dict(prog=prog, harm=int(rng.integers(2, 12)), roll=float(rng.uniform(0.6, 2.2)), octave=int(rng.choice([48, 60])),
                       style=str(rng.choice(["pad", "stab", "arp"])), drums=int(rng.integers(0, 4)), lead=bool(rng.random() < 0.7),
                       gain=float(rng.uniform(0.5, 1.0)), bass=str(rng.choice(["whole", "beat", "eighth"])))
    # 헷갈리게: 곡마다 한 쌍은 화음을, 다른 한 쌍은 음색을 같이 쓴다
    a, b, c = rng.permutation(kinds)[:3] if len(kinds) >= 3 else (kinds[0], kinds[-1], kinds[0])
    look[b]["prog"] = look[a]["prog"]
    look[c] = {**look[c], **{k: look[a][k] for k in ("harm", "roll", "octave", "style")}}
    bars = sum(L for _, L in form)
    n = int((bars * meter * beat + 2) * SR)
    st = {k: np.zeros(n) for k in ("keys", "bass", "vocals", "drums")}
    truth, cuts, at = [], [], 0
    kick = _note(1, int(0.25 * SR), 1, 1, 0.001, 0.08) * np.sin(2 * np.pi * np.cumsum(np.linspace(120, 45, int(0.25 * SR))) / SR)
    for name, L in form:
        s = look[name]
        cuts.append(at * meter * beat)
        for i in range(L):
            t0 = (at + i) * meter * beat
            deg, q = s["prog"][i % len(s["prog"])]
            root = key + deg
            tones = [root + x for x in ROOTS[q]]
            vel = s["gain"] * rng.uniform(0.85, 1.0)
            if s["style"] == "pad":
                for p in tones:
                    _add(st["keys"], t0, 0.15 * vel * _note(_hz(s["octave"] + p % 12), int(meter * beat * SR), s["harm"], s["roll"], 0.08, 3.0))
            else:
                step = beat if s["style"] == "stab" else beat / 2
                for j in range(int(meter * beat / step + 1e-6)):
                    ps = tones if s["style"] == "stab" else [tones[j % 3]]
                    for p in ps:
                        _add(st["keys"], t0 + j * step, 0.18 * vel * _note(_hz(s["octave"] + p % 12), int(step * SR), s["harm"], s["roll"], 0.004, 0.3))
            bstep = {"whole": meter * beat, "beat": beat, "eighth": beat / 2}[s["bass"]]
            for j in range(int(meter * beat / bstep + 1e-6)):
                _add(st["bass"], t0 + j * bstep, 0.35 * vel * _note(_hz(36 + root % 12), int(bstep * SR), 3, 1.5, 0.005, 1.0))
            if s["lead"]:
                for j in range(meter * 2):
                    if rng.random() < 0.6:
                        p = 72 + int(rng.choice(tones)) % 12 + int(rng.choice([0, 0, 2, -1]))
                        _add(st["vocals"], t0 + j * beat / 2, 0.12 * _note(_hz(p), int(beat / 2 * SR * rng.uniform(0.8, 2)), 6, 1.2, 0.02, 0.6))
            d = s["drums"]
            for j in range(meter):
                tb = t0 + j * beat
                if d >= 1 and j % 2 == 0:
                    _add(st["drums"], tb, 0.5 * kick)
                if d >= 2 and j % 2 == 1:
                    _add(st["drums"], tb, 0.25 * rng.standard_normal(int(0.15 * SR)) * np.exp(-np.arange(int(0.15 * SR)) / (0.04 * SR)))
                if d >= 3:
                    for h in (0, 0.5):
                        z = rng.standard_normal(int(0.05 * SR))
                        _add(st["drums"], tb + h * beat, 0.08 * np.diff(z, prepend=0) * np.exp(-np.arange(len(z)) / (0.01 * SR)))
            truth.append(name)
        at += L
    beats = (np.arange(bars * meter) * beat).tolist()
    for k in st:
        st[k] = (st[k] + 1e-4 * rng.standard_normal(n)).astype(np.float32)
    return st, beats, truth, cuts[1:], meter * beat


def _parts(st):
    harmony = st["keys"] + st["bass"]
    return harmony, harmony + st["vocals"] + st["drums"]


def old_way(st, beats):
    harmony, full = _parts(st)
    step = beats[1] - beats[0]
    edges = beats + [min(beats[-1] + step, len(full) / SR)]
    score = {"beats": beats, "bar": 0, "meter": 4, "seconds": len(full) / SR,
             "easy": _named(find_chords(harmony, st["bass"], edges), True), "peaks": {k: _peaks(v, SR) for k, v in st.items()}}
    return A.find_sections(score)


def per_bar(marks, nbars, bar_sec):
    out, k = [], 0
    for i in range(nbars):
        while k + 1 < len(marks) and marks[k + 1]["s"] <= i * bar_sec + 1e-3:
            k += 1
        out.append(marks[k]["n"])
    return out


def score_marks(marks, truth, cuts, bar_sec):
    """(맞춘 정답 수, 정답 수, 맞춘 경계 수, 낸 경계 수, 같은 쌍 둘 다, 정답 같은 쌍, 낸 같은 쌍)."""
    got = [m["s"] for m in marks if m["s"] > 1e-3]
    used, hit = set(), 0
    for c in cuts:
        near = [(abs(g - c), i) for i, g in enumerate(got) if i not in used and abs(g - c) <= bar_sec + 1e-3]
        if near:
            used.add(min(near)[1])
            hit += 1
    lab = per_bar(marks, len(truth), bar_sec)
    tp = ts = ps = 0
    for i, j in itertools.combinations(range(len(truth)), 2):
        t, p = truth[i] == truth[j], lab[i] == lab[j]
        tp, ts, ps = tp + (t and p), ts + t, ps + p
    return np.array([hit, len(cuts), len(used), len(got), tp, ts, ps], float)


def table(rows):
    s = rows.sum(0)
    r, p = s[0] / max(s[1], 1), s[2] / max(s[3], 1)
    lr, lp = s[4] / max(s[5], 1), s[4] / max(s[6], 1)
    return r, p, lr, lp


def _prepared(seeds):
    out = []
    for sd in seeds:
        st, beats, truth, cuts, bar_sec = make_song(sd)
        h, f = _parts(st)
        starts, chord, tone = SEC.features(h, f, beats)
        out.append((sd, st, beats, truth, cuts, bar_sec, starts, chord, tone))
    return out


def tune():
    """TRAIN 곡에서만 값을 고른다(경계 F1 + 같은 글자 F1의 평균이 가장 큰 것)."""
    data = _prepared(TRAIN)
    best = []
    for w, k, lag, peak, same in itertools.product([0.1, 0.2, 0.3, 0.5, 0.7], [2, 4, 6, 8], [0.0, 0.5, 1.0], [0.15, 0.2, 0.25, 0.35, 0.5], [0.45, 0.5, 0.55, 0.62, 0.7, 0.8]):
        rows = []
        for sd, st, beats, truth, cuts, bar_sec, starts, chord, tone in data:
            S = SEC.similarity(chord, tone, w)
            cut = SEC.boundaries(S, k, lag, peak)
            names = SEC.labels(S, cut, same)
            marks = [{"s": float(starts[i]), "n": n} for i, n in zip(cut, names)]
            marks = [m for x, m in enumerate(marks) if x == 0 or marks[x - 1]["n"] != m["n"]]
            rows.append(score_marks(marks, truth, cuts, bar_sec))
        r, p, lr, lp = table(np.array(rows))
        f = 2 * r * p / max(r + p, 1e-9) / 2 + 2 * lr * lp / max(lr + lp, 1e-9) / 2
        best.append((f, dict(weight=w, kernel=k, lag=lag, peak=peak, same=same), (r, p, lr, lp)))
    best.sort(key=lambda b: -b[0])
    for b in best[:8]:
        print(f"{b[0]:.3f}", b[1], " ".join(f"{v:.2f}" for v in b[2]))


def compare(seeds, title):
    new, old = [], []
    for sd in seeds:
        st, beats, truth, cuts, bar_sec = make_song(sd)
        h, f = _parts(st)
        a = SEC.find_sections(h, f, beats)
        b = old_way(st, beats)
        new.append(score_marks(a, truth, cuts, bar_sec))
        old.append(score_marks(b, truth, cuts, bar_sec))
    print(f"\n[{title}] 곡 {len(seeds)}개, 정답 경계 {int(sum(r[1] for r in new))}개")
    print("방법                     경계 찾음  경계 맞음  되풀이 찾음  되풀이 맞음")
    for name, rows in (("sections.find_sections", new), ("arrange.find_sections", old)):
        r, p, lr, lp = table(np.array(rows))
        print(f"{name:24s} {r:8.0%} {p:9.0%} {lr:11.0%} {lp:11.0%}")
    return table(np.array(new)), table(np.array(old))


def test_shapes():
    """같은 소리를 되풀이하면 같은 글자, 다른 소리면 경계와 새 글자."""
    rng = np.random.default_rng(0)
    beat, n = 0.5, 48 * 4
    y = np.zeros(int(n * beat * SR) + SR)
    for i in range(n):
        part = (i // 32) % 2  # 8마디씩 A B A B ... 아니고 A B A B A B (32박 = 8마디)
        f = [220, 277, 330][i % 32 % 3] if part == 0 else [196, 247, 294, 349][i % 4]
        harm = 2 if part == 0 else 9
        _add(y, i * beat, 0.3 * _note(f, int(beat * SR), harm, 1.0, 0.005, 0.4) + 0.01 * rng.standard_normal(int(beat * SR)))
    beats = list(np.arange(n) * beat)
    marks = SEC.find_sections(y, y, beats)
    got = [(round(m["s"]), m["n"]) for m in marks]
    assert [s for s, _ in got] == [0, 16, 32, 48, 64, 80], got
    assert [m for _, m in got] == list("ABABAB"), got
    try:
        SEC.find_sections(y[:SR * 4], y[:SR * 4], beats[:8])
        raise AssertionError("짧은 곡은 거절해야 한다")
    except ValueError:
        pass


def test_from_stems():
    """앱에서 부르는 길: 트랙 파일 + score 자료(박·마디)."""
    import tempfile
    from tracktool.audio_io import save_audio
    st, beats, *_ = make_song(TEST[0])
    with tempfile.TemporaryDirectory() as d:
        stems = {k: save_audio(np.stack([v, v]), SR, Path(d) / f"{k}.wav", "float") for k, v in st.items()}
        got = SEC.from_stems(stems, {"beats": beats, "bar": 0, "meter": 4})
    assert got == SEC.find_sections(*_parts(st), beats), got


def test_compare():
    t0 = time.time()
    compare(TRAIN, "정하기 곡(TRAIN)")
    (r, p, lr, lp), (orr, op, olr, olp) = compare(TEST, "확인 곡(TEST)")
    print(f"걸린 시간 {time.time() - t0:.0f}초")
    assert r >= 0.5 and p >= 0.5, (r, p)


if __name__ == "__main__":
    if "--tune" in sys.argv:
        tune()
        sys.exit()
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        fn()
        print("통과:", fn.__name__)
    print("\n모든 테스트 통과.")
