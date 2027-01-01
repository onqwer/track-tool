"""measure_drums.py(드럼 타점 채점) 시험. 소리 없이, 정답을 일부러 옮기고 빼고 더한 자료로 숫자를 본다.   python tests/test_measure_drums.py"""
import itertools
import random
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_drums as M  # noqa: E402

TRUTH = {"kick": [0.0, 1.0, 2.0, 3.0], "snare": [0.5, 1.5, 2.5, 3.5], "hh": [0.0, 0.25, 0.5, 0.75], "toms": [3.75],
         "cymbal": [0.0, 2.0], "other": [1.25]}


def rates(est, ref=TRUTH, tol=0.05):
    return M.summary({tol: M.count(est, ref, tol)})[tol]


def found(**move):
    """앱이 찾는 네 악기만 정답 그대로 낸 것. move: {악기: 시각을 옮길 초}"""
    return {g: [t + move.get(g, 0.0) for t in TRUTH[g]] for g in M.FOUND}


def test_exact():
    r = rates(found())
    for g in M.FOUND:
        assert r[g]["P"] == r[g]["R"] == r[g]["F1"] == 1.0 and r[g]["miss"] == r[g]["extra"] == 0, (g, r[g])
    # 앱이 찾지 않는 악기는 빠지지 않고 모두 놓침
    assert r["cymbal"]["R"] == 0 and r["cymbal"]["miss"] == 2 and r["cymbal"]["P"] is None and r["cymbal"]["F1"] == 0
    assert r["other"]["miss"] == 1
    assert r["all"]["ref"] == sum(map(len, TRUTH.values())) and r["all"]["miss"] == 3 and r["all"]["extra"] == 0


def test_edges():
    """50ms와 20ms 경계: 경계의 값은 맞음, 넘으면 놓침 하나와 헛것 하나."""
    for shift, ok50, ok20 in ((0.05, True, False), (-0.05, True, False), (0.0501, False, False), (0.02, True, True),
                              (-0.02, True, True), (0.0201, True, False), (0.049, True, False)):
        est = {"kick": [t + shift for t in TRUTH["kick"]]}
        for tol, ok in ((0.05, ok50), (0.02, ok20)):
            k = rates(est, tol=tol)["kick"]
            want = 4 if ok else 0
            assert k["hit"] == want and k["miss"] == 4 - want and k["extra"] == 4 - want, (shift, tol, k)


def test_drop_add():
    """정답에서 둘을 빼고 헛것 셋을 더하면 P = 2/5, R = 2/4."""
    est = {"snare": TRUTH["snare"][:2] + [0.1, 1.1, 2.1]}
    s = rates(est)["snare"]
    assert (s["hit"], s["miss"], s["extra"]) == (2, 2, 3)
    assert abs(s["P"] - 2 / 5) < 1e-12 and abs(s["R"] - 2 / 4) < 1e-12 and abs(s["F1"] - 2 * 2 / 9) < 1e-12


def test_double():
    """한 타격에 둘이 붙은 경우: 하나만 맞고 하나는 헛것. 두 타격 사이의 하나는 하나에만 짝짓는다."""
    k = rates({"kick": [0.0, 0.01, 1.0, 2.0, 3.0]})["kick"]
    assert (k["hit"], k["extra"], k["miss"]) == (4, 1, 0)
    near = {"hh": [0.0, 0.03]}  # 0.03은 정답 0.0과 0.06 둘 다에 붙는다. 0.0이 먼저 짝을 가져가도 0.06과 짝지어져야 한다
    h = rates(near, ref={"hh": [0.0, 0.06]})["hh"]
    assert (h["hit"], h["extra"], h["miss"]) == (2, 0, 0), h  # 0.0↔0.0, 0.03↔0.06
    h = rates({"hh": [0.03]}, ref={"hh": [0.0, 0.06]})["hh"]
    assert (h["hit"], h["extra"], h["miss"]) == (1, 0, 1), h


def test_empty():
    """빈 정답·빈 결과."""
    r = rates({}, ref={g: [] for g in M.GROUPS})
    assert r["all"]["P"] is None and r["all"]["R"] is None and r["all"]["F1"] is None
    r = rates({"kick": [1.0]}, ref={g: [] for g in M.GROUPS})
    assert r["kick"]["P"] == 0 and r["kick"]["extra"] == 1 and r["kick"]["R"] is None and r["kick"]["F1"] == 0
    r = rates({})
    assert r["kick"]["miss"] == 4 and r["kick"]["P"] is None and r["all"]["hit"] == 0


def best(est, ref, tol):
    """짝을 모두 따져 본 가장 많은 짝의 수(작은 자료용)."""
    pairs = [(i, j) for i, e in enumerate(est) for j, r in enumerate(ref) if abs(e - r) <= tol + M.EPS]
    for n in range(min(len(est), len(ref)), 0, -1):
        for pick in itertools.combinations(pairs, n):
            if len({i for i, _ in pick}) == n and len({j for _, j in pick}) == n:
                return n
    return 0


def test_match_is_best():
    """앞에서부터 짝짓기가 가장 많은 짝을 찾는지 무작위 자료로 확인."""
    rnd = random.Random(7)
    for _ in range(300):
        est = sorted(round(rnd.uniform(0, 0.4), 3) for _ in range(rnd.randint(0, 5)))
        ref = sorted(round(rnd.uniform(0, 0.4), 3) for _ in range(rnd.randint(0, 5)))
        assert M.match(est, ref, 0.05) == best(est, ref, 0.05), (est, ref)


def test_read_truth():
    """MDB Drums 두 모양(빈칸+탭+빈칸, 탭만)과 표에 없는 이름."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x_subclass.txt"
        p.write_text("0.000000 \t KD \n0.020000 \t CHH \n0.5\tSST\n0.6\tRDB\n0.7\tTMB\n0.8\tCOWBELL\n\n", encoding="utf-8")
        ref, odd = M.read_truth(p)
        assert ref["kick"] == [0.0] and ref["hh"] == [0.02] and ref["snare"] == [0.5] and ref["cymbal"] == [0.6]
        assert ref["other"] == [0.7, 0.8] and odd == {"COWBELL": 1}
        q = Path(d) / "x_class.txt"
        q.write_text("0.1\tKD\n0.2\tSD\n0.3\tHH\n0.4\tTT\n0.5\tCY\n0.6\tOT\n", encoding="utf-8")
        ref, odd = M.read_truth(q)
        assert [ref[g] for g in M.GROUPS] == [[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]] and not odd
    assert set(M.GROUP.values()) == set(M.GROUPS)


def test_folders():
    """폴더 읽기와 곡 짝짓기: subclass를 먼저 쓰고, 나눈 소리가 없는 곡은 빼고 센다. find_hits는 가짜."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for sub, label in (("subclass", "CHH"), ("class", "HH")):
            (d / "ann" / sub).mkdir(parents=True)
            for song in ("A", "B"):
                (d / "ann" / sub / f"{song}_{sub}.txt").write_text(f"0.0\tKD\n0.5\t{label}\n1.0\tCRC\n", encoding="utf-8")
        (d / "parts" / "A").mkdir(parents=True)
        for k in ("kick", "hh"):
            sf.write(d / "parts" / "A" / f"{k}.wav", np.zeros(4410, np.float32), 44100)
        seen = []

        def fake(parts, sr):
            seen.append((sorted(parts), sr))
            return {"kick": [(0.01, 0.9)], "hh": [(0.53, 0.5), (0.8, 0.4)]}

        res = M.measure(d / "parts", d / "ann", find=fake)
        assert res["songs"] == 1 and res["skipped"] == 1 and seen == [(["hh", "kick"], 44100)]
        s = M.summary(res["counts"])
        assert s[0.05]["kick"]["hit"] == 1 and s[0.05]["hh"]["hit"] == 1 and s[0.05]["hh"]["extra"] == 1
        assert s[0.02]["kick"]["hit"] == 1 and s[0.02]["hh"]["hit"] == 0 and s[0.02]["hh"]["miss"] == 1
        assert s[0.05]["cymbal"]["miss"] == 1 and s[0.05]["all"]["ref"] == 3
        assert "| 심벌 (앱이 찾지 않음) |" in M.report(res)
        assert set(M.truth_files(d / "ann")) == {"A", "B"} and all(p.parent.name == "subclass" for p in M.truth_files(d / "ann").values())


def test_hits_folder():
    """--hits: 소리 대신 곡마다 타점 글자 파일(run_adtof.py가 내는 꼴). 심벌도 낸 것을 그대로 센다."""
    import run_adtof as R
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "ann" / "subclass").mkdir(parents=True)
        for song in ("A", "B"):
            (d / "ann" / "subclass" / f"{song}_subclass.txt").write_text("0.0\tKD\n0.5\tCHH\n1.0\tCRC\n1.5\tRDB\n", encoding="utf-8")
        (d / "hits").mkdir()
        n = R.write_hits(d / "hits" / "A.txt", {"KD": [0.01], "HH": [0.53], "CY": [1.0, 1.51, 3.0], "SD": [], "TT": []})
        assert n == 5 and (d / "hits" / "A.txt").read_text(encoding="utf-8").splitlines()[0] == "0.010\tKD"
        res = M.measure(d / "hits", d / "ann", hits=True)
        assert res["songs"] == 1 and res["skipped"] == 1
        s = M.summary(res["counts"])
        assert s[0.05]["cymbal"]["hit"] == 2 and s[0.05]["cymbal"]["extra"] == 1 and s[0.05]["cymbal"]["ref"] == 2
        assert s[0.02]["hh"]["hit"] == 0 and s[0.05]["all"]["hit"] == 4
        assert "앱이 찾지 않음" not in M.report(res, hits=True)
        table = R.side_by_side(res, res)
        assert "| 심벌 | 80.0% |" in table and table.count("\n") == 1 + len(M.GROUPS) + 1


def test_adtof_inputs():
    """run_adtof의 곡 찾기: 완성곡 파일(_MIX 떼기), 앱 폴더의 drums(+raw/), 더할 트랙 여러 개."""
    import run_adtof as R
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        z = np.zeros(441, np.float32)
        (d / "mix").mkdir()
        sf.write(d / "mix" / "MusicDelta_Rock_MIX.wav", z, 44100)
        (d / "mix" / "notes.txt").write_text("x", encoding="utf-8")
        assert {k: [p.name for p in v] for k, v in R.find_inputs(d / "mix", "mix", ["drums"]).items()} == {"MusicDelta_Rock": ["MusicDelta_Rock_MIX.wav"]}
        (d / "app" / "S1" / "raw").mkdir(parents=True)
        (d / "app" / "S2").mkdir(parents=True)
        (d / "app" / "S3").mkdir(parents=True)
        sf.write(d / "app" / "S1" / "raw" / "drums.flac", z, 44100)
        sf.write(d / "app" / "S1" / "kick.wav", z, 44100)
        sf.write(d / "app" / "S2" / "drums.wav", z, 44100)
        got = R.find_inputs(d / "app", "drums", ["drums"])
        assert sorted(got) == ["S1", "S2"] and got["S1"][0].parent.name == "raw"
        got = R.find_inputs(d / "app", "drums", ["drums", "kick", "snare"])
        assert [p.name for p in got["S1"]] == ["drums.flac", "kick.wav"] and len(got["S2"]) == 1
        one = np.full(441, 0.25, np.float32)
        sf.write(d / "app" / "S1" / "kick.wav", one, 44100)
        sf.write(d / "app" / "S1" / "raw" / "drums.flac", one, 44100)
        x, sr = sf.read(str(R.mono(got["S1"], d)), dtype="float32")
        assert sr == 44100 and abs(float(x.mean()) - 0.75) < 1e-3  # raw/의 FLAC은 절반 크기로 저장돼 있어 0.25 → 0.5로 되돌린다


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("통과", name)
            except Exception:
                bad += 1
                print("실패", name)
                traceback.print_exc()
    print("모든 테스트 통과" if not bad else f"{bad}개 실패")
    sys.exit(1 if bad else 0)
