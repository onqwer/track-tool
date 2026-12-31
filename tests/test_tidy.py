"""박자·길이 정리(tracktool/tidy.py, CLOUD_TASKS F1) 테스트. python tests/test_tidy.py

정답 악보를 만들고 뽑힌 음표처럼 망가뜨린다: 시작 흔들림(곡마다 ±10~40ms), 길이 50~120%, 빠진 음 20%, 가짜 음 20%,
다른 트랙에서 새어 든 음 5%, 끊긴 음 8%, 트랙마다 음표 찾기의 치우침(-10~+20ms), 박 오차(박마다 표준편차 8ms, ±20ms까지), 빠르기 흔들림(±5%).
값은 '정하는 곡'(씨앗 0~9)에서 정했고, 합격은 '확인하는 곡'(씨앗 100~119)에서만 본다."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import tidy as T  # noqa: E402
from tracktool.score import _grid, _toward  # noqa: E402

TOL = 0.015   # 이만큼 안이면 이미 맞는 자리(초)
SLOT = 0.04   # 옮긴 자리(박 번호)가 정답과 이만큼 안이면 같은 자리. 16분과 셋잇단 자리는 0.083박 떨어져 있다. 스윙 r은 재는 값이라 조금 다르다
DEV, CHECK = range(10), range(100, 120)


def song(seed, bars=24, jit=(.01, .04), mix=0.0):
    """mix: 16분 구간에서 이 몫의 박을 셋잇단으로 친다(한 마디 안에 섞임). 합격은 기본값으로만 본다."""
    rng = np.random.default_rng(seed)
    bpm, bar = rng.uniform(80, 140), int(rng.integers(0, 4))
    n = bar + 4 * bars + 4
    step = 60 / bpm * (1 + .05 * np.sin(2 * np.pi * np.arange(n) / rng.uniform(16, 48) + rng.uniform(0, 6)))
    true_b = .5 + np.concatenate([[0], np.cumsum(step[:-1])])
    given = true_b + np.clip(rng.normal(0, .008, n), -.02, .02)
    r = rng.uniform(.6, .7)
    feels = [rng.choice(["straight", "triplet", "swing"], p=[.5, .25, .25]) for _ in range(bars // 4)]
    pos = {"straight": [[0], [0, .5], [0, .75], [0, .5, .75], [0, .25, .5, .75], [.5]],
           "triplet": [[0], [0, 2 / 3], [0, 1 / 3, 2 / 3], [2 / 3], [0, 1 / 3]],
           "swing": [[0], [0, r], [r], [0, r]]}
    hats = {"straight": [0, .5], "triplet": [0, 1 / 3, 2 / 3], "swing": [0, r]}
    tb = lambda q: float(np.interp(q, np.arange(n), true_b))  # noqa: E731
    truth = []

    def add(t, p, qs, qe, feel):
        truth.append(dict(id=len(truth), t=t, p=int(p), qs=qs, qe=qe, s=tb(qs), e=tb(qe), feel=feel, v=.7))
    for k in range(bars):
        feel = feels[k // 4]
        b0 = bar + 4 * k
        for j in range(4):
            for h in hats[feel]:
                add("drums", 42, b0 + j + h, b0 + j + h + .1, feel)
            add("drums", 36 if j % 2 == 0 else 38, b0 + j, b0 + j + .2, feel)
        for line, lo, hi, rest in (("bass", 36, 52, .1), ("guitar", 60, 76, .3), ("lead-vocal", 62, 79, .4)):
            ons = []
            for j in range(4):
                if rng.random() > rest:
                    f = "triplet" if mix and feel == "straight" and rng.random() < mix else feel
                    ons += [b0 + j + q for q in pos[f][rng.integers(len(pos[f]))]]
            ps = np.clip(rng.integers(lo, hi) + np.cumsum(rng.integers(-3, 4, len(ons))), lo, hi)
            for a, (q, p) in enumerate(zip(ons, ps)):
                nxt = ons[a + 1] if a + 1 < len(ons) else b0 + 4
                end = nxt if rng.random() < .7 or line == "bass" else q + (nxt - q) / 2 if feel == "straight" and (nxt - q) % .5 == 0 else nxt
                add(line, p, q, end, feel)
        chord = rng.integers(48, 60) + np.array([0, 4, 7])
        hits = [0, 2] if rng.random() < .6 else [0, 1.5, 3] if feel == "straight" else [0, 1 + (2 / 3 if feel == "triplet" else r), 3]
        for a, h in enumerate(hits):
            for p in chord:
                add("piano", p, b0 + h, b0 + (hits[a + 1] if a + 1 < len(hits) else 4), feel)
    # 망가뜨리기
    J = rng.uniform(*jit)
    late = {t: rng.uniform(-.01, .02) for t in ("drums", "bass", "guitar", "lead-vocal", "piano")}  # 트랙마다 음표 찾기가 늦거나 이른 정도
    notes = []
    for x in truth:
        if rng.random() < .2:
            continue
        s = x["s"] + rng.uniform(-J, J) + late[x["t"]]
        L = (x["e"] - x["s"]) * rng.uniform(.5, 1.2)
        if x["t"] != "drums" and L > .25 and rng.random() < .08:
            cut, gap = L * rng.uniform(.3, .7), rng.uniform(.01, .04)
            notes.append(dict(t=x["t"], s=s, e=s + cut, p=x["p"], v=.7, id=x["id"]))
            notes.append(dict(t=x["t"], s=s + cut + gap, e=s + L, p=x["p"], v=.5, id=x["id"], frag=1))
        else:
            notes.append(dict(t=x["t"], s=s, e=s + L, p=x["p"], v=.7, id=x["id"]))
    real = len(notes)
    lines = {"bass": (36, 52), "guitar": (60, 76), "lead-vocal": (62, 79), "piano": (48, 67), "drums": (36, 43)}
    for _ in range(int(.2 * real)):
        t = list(lines)[rng.integers(len(lines))]
        s = rng.uniform(true_b[bar], true_b[-4])
        notes.append(dict(t=t, s=s, e=s + rng.uniform(.05, .3), p=int(rng.integers(*lines[t])), v=.3, fake=1))
    for x in rng.choice([x for x in notes[:real] if x["t"] != "drums"], int(.05 * real)):
        other = [t for t in lines if t not in ("drums", x["t"])][rng.integers(3)]
        notes.append(dict(x, t=other, s=x["s"] + rng.uniform(-.015, .015), fake=1))
        notes[-1].pop("frag", None)
    order = rng.permutation(len(notes))
    return dict(truth=truth, notes=[notes[i] for i in order], beats=list(given), bar=bar, meter=4)


def check(sg, out):
    """→ 음마다 (느낌, 이미 맞음, 맞음)과 그 밖의 셈"""
    truth = {x["id"]: x for x in sg["truth"]}
    raw = {n["id"]: n for n in sg["notes"] if "id" in n and not n.get("frag") and not n.get("fake")}
    got = {}
    for n in out:
        if "id" in n and not n.get("fake") and not n.get("frag"):
            got.setdefault(n["id"], n)
    rows = []
    for i, n in raw.items():
        x, o = truth[i], got.get(i)
        right_before = abs(n["s"] - x["s"]) <= TOL
        if o is None:
            rows.append((x["feel"], right_before, False))
            continue
        ok = abs(o["q"] - x["qs"]) < SLOT if "q" in o else abs(o["s"] - x["s"]) <= TOL
        rows.append((x["feel"], right_before, ok))
    frags = [n for n in sg["notes"] if n.get("frag")]
    left_frag = sum(1 for n in out if n.get("frag"))
    lost = sum(1 for i in raw if i not in got)
    lens = [(abs(o["ql"] - (truth[i]["qe"] - truth[i]["qs"])) < SLOT) for i, o in got.items() if "ql" in o]
    return rows, dict(frags=len(frags), joined=len(frags) - left_frag, lost=lost, lens=lens)


def baseline(sg):
    """지금 앱의 '16분에 맞추기'(score._grid + _toward)"""
    g = _grid(sg["beats"], 4)
    out = []
    for n in sg["notes"]:
        m = dict(n)
        m["s"] = _toward(g, n["s"], 1.0)
        b = np.asarray(sg["beats"])
        u = np.interp(m["s"], b, np.arange(len(b)))
        m["q"] = round(u * 4) / 4
        ue = np.interp(n["e"], b, np.arange(len(b)))
        m["ql"] = max(.25, round((ue - u) * 4) / 4)
        out.append(m)
    return out


def table(seeds, run, **kw):
    allrows, extra = [], dict(frags=0, joined=0, lost=0, lens=[])
    for sd in seeds:
        sg = song(sd, **kw)
        rows, ex = check(sg, run(sg))
        allrows += rows
        for k in ("frags", "joined", "lost"):
            extra[k] += ex[k]
        extra["lens"] += ex["lens"]
    res = {}
    for feel in (None, "straight", "triplet", "swing"):
        rs = [r for r in allrows if feel is None or r[0] == feel]
        before = [r for r in rs if r[1]]
        res[feel or "all"] = (np.mean([r[2] for r in rs]), np.mean([not r[2] for r in before]) if before else 0.0, len(rs))
    return res, extra


def show(name, res, extra=None):
    print(f"  {name}: " + ", ".join(f"{k} 맞음 {a * 100:.1f}% 망침 {b * 100:.2f}% ({n}음)" for k, (a, b, n) in res.items()))
    if extra:
        print(f"    끊긴 조각 {extra['frags']}개 중 이음 {extra['joined']}, 진짜 음을 잘못 이어 잃음 {extra['lost']}, "
              f"길이 음표값 맞음 {np.mean(extra['lens']) * 100:.1f}% ({len(extra['lens'])}음)")


def feels(seeds):
    """마디마다 가린 자리 종류: 정답 느낌별로 몇 %가 16 / 3 / swing으로 나왔나"""
    count = {}
    for sd in seeds:
        sg = song(sd)
        got = T.tidy_notes(sg["notes"], sg["beats"], sg["bar"], 4, 1.0)
        bar_feel = {}
        for x in sg["truth"]:
            bar_feel[int((x["qs"] - sg["bar"]) // 4)] = x["feel"]
        for f in got["feel"]:
            if f["bar"] in bar_feel:
                c = count.setdefault(bar_feel[f["bar"]], {})
                c[f["grid"]] = c.get(f["grid"], 0) + 1
    for k, c in count.items():
        n = sum(c.values())
        print(f"    정답 {k} 마디 {n}개 → " + ", ".join(f"{g} {v / n * 100:.0f}%" for g, v in sorted(c.items())))
    return count


def test_score():
    sg = song(3)
    score = {"notes": [dict(n) for n in sg["notes"]], "beats": sg["beats"], "bar": sg["bar"], "meter": 4}
    new = T.tidy_score(score, 1.0, tracks={"bass"})
    assert score["notes"] == [dict(n) for n in sg["notes"]], "넘겨받은 자료는 그대로"
    assert new["beats"] == score["beats"] and "tidy_beats" in new and new["feel"]
    other = sorted((n["s"], n["p"]) for n in new["notes"] if n["t"] != "bass")
    assert other == sorted((n["s"], n["p"]) for n in score["notes"] if n["t"] != "bass"), "고르지 않은 트랙은 그대로"
    assert any("q" in n for n in new["notes"] if n["t"] == "bass")
    print("tidy_score 시험 통과")


def tidy_run(sg, strength=1.0):
    return T.tidy_notes(sg["notes"], sg["beats"], sg["bar"], sg["meter"], strength)["notes"]


def test_rules():
    sg = song(7)
    same = T.tidy_notes(sg["notes"], sg["beats"], sg["bar"], 4, 0.0)["notes"]
    assert same == [dict(n) for n in sg["notes"]], "0%면 그대로"
    got = T.tidy_notes(sg["notes"], sg["beats"], sg["bar"], 4, 1.0)
    bass = sorted((n for n in got["notes"] if n["t"] == "bass"), key=lambda n: n["s"])
    over = sum(1 for a, c in zip(bass, bass[1:]) if a["e"] > c["s"] + 1e-6 and c["s"] - a["s"] >= T.MINLEN)
    assert over == 0, f"베이스 겹침 {over}"
    for tr in ("guitar", "piano"):
        ns = sorted((n for n in got["notes"] if n["t"] == tr), key=lambda n: (n["p"], n["s"]))
        bad = sum(1 for a, c in zip(ns, ns[1:]) if a["p"] == c["p"] and a["e"] > c["s"] + 1e-6 and c["s"] - a["s"] >= T.MINLEN)
        assert bad == 0, f"{tr} 같은 음 겹침 {bad}"
    half = T.tidy_notes(sg["notes"], sg["beats"], sg["bar"], 4, 0.5)["notes"]
    real = lambda ns: {n["id"]: n for n in ns if "id" in n and not n.get("fake") and not n.get("frag")}  # noqa: E731
    raw, h, f = real(sg["notes"]), real(half), real(got["notes"])
    ok = [abs(h[i]["s"] - (raw[i]["s"] + f[i]["s"]) / 2) < 2e-4 for i in h if "q" in h[i] and i in f and i in raw]
    assert np.mean(ok) > .95, "50%면 반만 옮긴다"
    # 화음: 정답이 한 자리인 피아노 음은 한 시각에 모인다
    trq = {x["id"]: x["qs"] for x in sg["truth"]}
    groups = {}
    for n in got["notes"]:
        if n["t"] == "piano" and "id" in n and not n.get("fake") and "q" in n:
            groups.setdefault(trq[n["id"]], set()).add(n["s"])
    many = [g for g in groups.values()]
    assert np.mean([len(g) == 1 for g in many]) > .9, "화음 모으기"
    assert all(f["grid"] in T.FEELS for f in got["feel"])
    print("규칙 시험 통과: 0%는 그대로, 50%는 반, 베이스 한 음씩, 같은 음 안 겹침, 화음 한 시각")


def mixed_triplets(seeds, mix=.15):
    """16분 마디 안에서 셋잇단으로 친 박의 음만: (맞음, 이미 맞던 음을 망침, 음 수)"""
    rows = []
    for sd in seeds:
        sg = song(sd, mix=mix)
        out = T.tidy_notes(sg["notes"], sg["beats"], sg["bar"], 4, 1.0, join=False)["notes"]
        truth = {x["id"]: x for x in sg["truth"]}
        got = {n["id"]: n for n in out if "id" in n and not n.get("fake") and not n.get("frag")}
        for n in sg["notes"]:
            if "id" not in n or n.get("fake") or n.get("frag"):
                continue
            x, o = truth[n["id"]], got.get(n["id"])
            if x["t"] == "drums" or x["feel"] != "straight" or min(abs(x["qs"] % 1 - 1 / 3), abs(x["qs"] % 1 - 2 / 3)) > 1e-6:
                continue
            ok = o is not None and (abs(o["q"] - x["qs"]) < SLOT if "q" in o else abs(o["s"] - x["s"]) <= TOL)
            rows.append((ok, abs(n["s"] - x["s"]) <= TOL))
    hit = np.mean([r[0] for r in rows])
    before = [r for r in rows if r[1]]
    return hit, np.mean([not r[0] for r in before]), len(rows)


def spread_chords(seeds, sp):
    """피아노 화음의 음마다 시작을 -sp/2~+sp/2 흩는다(0.21.0 음표의 성질). → (한 자리로 모인 화음 몫, 피아노 시작 자리 맞음)"""
    one, hit = [], []
    for sd in seeds:
        sg = song(sd)
        rng = np.random.default_rng(sd + 999)
        for n in sg["notes"]:
            if n["t"] == "piano" and not n.get("fake"):
                n["s"] += rng.uniform(-sp / 2, sp / 2)
        out = T.tidy_notes(sg["notes"], sg["beats"], sg["bar"], 4, 1.0, join=False)["notes"]
        truth = {x["id"]: x for x in sg["truth"]}
        g = {}
        for n in out:
            if n["t"] == "piano" and "id" in n and not n.get("fake") and not n.get("frag"):
                x = truth[n["id"]]
                hit.append("q" in n and abs(n["q"] - x["qs"]) < SLOT)
                if "q" in n:
                    g.setdefault(x["qs"], set()).add(round(n["q"], 3))
        one += [len(v) == 1 for v in g.values()]
    return np.mean(one), np.mean(hit)


def test_mixed_and_spread():
    """F1 보완: 한 마디 안에 16분과 셋잇단이 섞인 곳, 시작이 0.1초까지 흩어진 화음. 값은 정하는 곡에서 정했다."""
    a, b, n = mixed_triplets(CHECK)
    print(f"  16분 마디 안 셋잇단 박의 음 {n}개(확인하는 곡): 맞음 {a * 100:.1f}% 망침 {b * 100:.2f}% (고치기 전 13.7% / 74.81%)")
    assert a >= .45 and b <= .2, (a, b)
    one, hit = spread_chords(CHECK, .1)
    print(f"  화음 시작 ±0.05초 흩어짐: 한 자리로 모임 {one * 100:.1f}%, 시작 자리 맞음 {hit * 100:.1f}% (고치기 전 97.6% / 88.6%)")
    assert one >= .98 and hit >= .9, (one, hit)


def main():
    test_rules()
    test_score()
    print("정하는 곡(씨앗 0~9):")
    res, ex = table(DEV, tidy_run)
    show("정리", res, ex)
    show("지금 앱의 16분 맞추기", *table(DEV, baseline))
    print("확인하는 곡(씨앗 100~119):")
    res, ex = table(CHECK, tidy_run)
    show("정리", res, ex)
    show("지금 앱의 16분 맞추기", *table(CHECK, baseline))
    print("  마디마다 가린 자리 종류(확인하는 곡):")
    fc = feels(CHECK)
    a, b, _ = res["all"]
    assert a >= .95, f"시작 자리 맞음 {a:.3f} < 0.95"
    assert b <= .01, f"이미 맞던 음을 망침 {b:.4f} > 0.01"
    for feel in ("straight", "triplet", "swing"):
        assert res[feel][0] >= .95, f"{feel} {res[feel][0]:.3f}"
        assert res[feel][1] <= .01, f"{feel} 망침 {res[feel][1]:.4f}"
    assert fc["straight"].get("16", 0) / sum(fc["straight"].values()) > .9
    print("참고(합격에 넣지 않음, 확인하는 곡):")
    show("흔들림 ±40~60ms", table(CHECK, tidy_run, jit=(.04, .06))[0])
    show("16분 마디 안에 셋잇단 박 15%", table(CHECK, tidy_run, mix=.15)[0])
    test_mixed_and_spread()
    print("합격")


if __name__ == "__main__":
    main()
