"""오선 악보·MusicXML(docs/CLOUD_TASKS.md F2) 시험. python tests/test_notation.py

환경변수 TRACKTOOL_MUSICXML_XSD 에 MusicXML 4.0 스키마(musicxml.xsd) 경로를 주면 lxml 로 스키마 검사까지 한다.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import notation as N  # noqa: E402

FAIL = []


def ok(cond, what):
    print(("  ok  " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def grid_beats(n=80, bpm=100.0, wobble=0.03, seed=0):
    """빠르기가 흔들리는 박 시각."""
    rng = np.random.default_rng(seed)
    d = 60 / bpm * (1 + wobble * np.sin(np.arange(n) / 5) + rng.normal(0, 0.005, n))
    return np.concatenate([[0.4], 0.4 + np.cumsum(d[:-1])])


def song(seed=1, jitter=0.012, triplets=False):
    """정답(박 번호 단위 시작·길이)과 흔들린 음표. 박 번호 b의 초 = beats 보간."""
    rng = np.random.default_rng(seed)
    beats = grid_beats(seed=seed)
    sec = lambda b: float(N._seconds([b], beats)[0])  # noqa: E731
    truth, notes = [], []

    def add(t, b, length, p, v=0.7):
        truth.append((t, p, b, length))
        s = sec(b) + rng.uniform(-jitter, jitter)
        e = sec(b + length) + rng.uniform(-jitter, jitter)
        notes.append({"t": t, "s": round(s, 3), "e": round(e, 3), "p": p, "v": v})
    step = 1 / 3 if triplets else 0.5
    # 건반: 왼손 화음(단 2), 오른손 선율(단 1), 마디 줄을 넘는 긴 음, 겹치는 음(두 번째 성부)
    for bar in range(12):
        b0 = 1 + bar * 4  # bar=1: 첫 박은 못갖춘마디 앞
        for k, p in enumerate((48, 52, 55)):
            add("piano", b0, 2, p)
        add("piano", b0 + 2, 2, 43)
        for i in range(int(round(4 / step))):
            add("piano", b0 + i * step, step, int(rng.choice([67, 69, 71, 72, 74, 76, 70, 63])))
    add("piano", 3.5, 3, 79)  # 마디를 넘고 다른 성부와 겹침
    # 기타: 16분 리프, 붙임줄
    for i in range(64):
        if i % 5 != 4:
            add("electric-guitar", 9 + i * 0.25, 0.25 if i % 7 else 0.75, int(rng.choice([52, 55, 57, 59, 62, 64])))
    # 베이스: 한 음씩, 점음표
    for i in range(20):
        add("bass", 1 + i * 2, 1.5, int(rng.choice([28, 33, 35, 38, 40, 43])))
    # 드럼
    for i in range(96):
        b = 1 + i * 0.5
        add("drums", b, 0.05, 42)
        if i % 4 == 0:
            add("drums", b, 0.05, 36)
        if i % 4 == 2:
            add("drums", b, 0.05, 38)
        if i % 16 == 15:
            add("drums", b, 0.05, 49)
    add("vocals", 5.75, 0.75, 66)  # 당김음
    add("vocals", 6.5, 5.5, 64)    # 두 마디를 넘는 음
    return notes, beats, truth


def roundtrip(model):
    xml = N.to_musicxml(model)
    back = N.read_musicxml(xml)
    want = {p["id"]: sorted((n["p"], n["start"], n["dur"], n["staff"], n["voice"]) for n in p["notes"]) for p in model["parts"]}
    return xml, back, want


def test_main():
    print("기본 곡: 건반·기타·베이스·드럼·보컬, 흔들린 박, 못갖춘마디 앞박")
    notes, beats, truth = song()
    model = N.build(notes, beats, bar=1, meter=4, tracks=["vocals", "piano", "electric-guitar", "bass", "drums"], key="C major")
    xml, back, want = roundtrip(model)
    problems = N.check(xml)
    ok(problems == [], f"형식 점검 통과 (문제 {len(problems)}개{': ' + problems[0] if problems else ''})")
    ok(back == want, "다시 읽은 음·자리·길이·단·성부가 모두 같음")
    ok(model["grid"] == 4, "16분 격자를 고름")
    # 시작 자리가 정답 격자에 맞음(드럼 길이는 읽기 쉽게 늘이므로 시작만)
    origin = model["origin"]
    got = {(p["track"], n["p"], n["start"]) for p in model["parts"] for n in p["notes"]}
    exp = {(t, p, int(round((b - origin) * N.DIV))) for t, p, b, _ in truth}
    ok(exp <= got and len(got) == len(exp), f"흔들린 시작 ±12ms가 모두 정답 자리로 ({len(exp & got)}/{len(exp)})")
    lens = {(p["track"], n["p"], n["start"]): n["dur"] for p in model["parts"] if p["kind"] != "drums" for n in p["notes"]}
    exp_len = {(t, p, int(round((b - origin) * N.DIV))): int(round(d * N.DIV)) for t, p, b, d in truth if t != "drums"}
    ok(lens == exp_len, "음 길이가 정답 음표 값으로")
    # 다시 연주할 초도 원래 자리 가까이
    err = max(abs(N.to_seconds(model, n["start"], n["dur"])[0] - min(o["s"] for o in notes if o["t"] == p["track"] and o["p"] == n["p"] and abs(o["s"] - N.to_seconds(model, n["start"], n["dur"])[0]) < 0.05))
              for p in model["parts"] for n in p["notes"][:50])
    ok(err <= 0.0125, f"악보 칸 → 초가 원래 시작에서 {err * 1000:.1f}ms 안")

    root = ET.fromstring(N._strip_doctype(xml))
    parts = {sp.get("id"): sp.findtext("part-name") for sp in root.iter("score-part")}
    ok(list(parts.values())[:3] == ["보컬", "피아노", "일렉 기타"] or list(parts.values())[:3] == ["vocals", "piano", "electric-guitar"], f"파트 이름 {list(parts.values())}")
    pid = {p["track"]: p["id"] for p in model["parts"]}
    att = lambda t: root.find(f"part[@id='{pid[t]}']/measure/attributes")  # noqa: E731
    ok(att("piano").findtext("staves") == "2" and [c.findtext("sign") for c in att("piano").findall("clef")] == ["G", "F"], "건반은 높은음·낮은음 두 단")
    staffs = {(n["p"] >= 60, n["staff"]) for n in model["parts"][1]["notes"]}
    ok(staffs == {(True, 1), (False, 2)}, "가온 다(C4) 이상은 위 단, 아래는 아래 단")
    g = att("electric-guitar")
    ok(g.find("clef").findtext("clef-octave-change") == "-1" and g.find("transpose").findtext("octave-change") == "-1", "기타: 높은음자리표 8vb, 한 옥타브 올려 적음")
    first = root.find(f"part[@id='{pid['electric-guitar']}']//pitch")
    gnote = min((n for n in model["parts"][2]["notes"]), key=lambda n: n["start"])
    written = (int(first.findtext("octave")) + 1) * 12 + N.STEP[first.findtext("step")] + int(first.findtext("alter") or 0)
    ok(written == gnote["p"] + 12, f"기타 첫 음: 소리 {gnote['p']} → 적은 음 {written}")
    b = att("bass")
    ok(b.find("clef").findtext("sign") == "F", "베이스: 낮은음자리표(8vb, 한 옥타브 올려 적음)")
    d = att("drums")
    ok(d.find("clef").findtext("sign") == "percussion", "드럼: 타악기 자리표")
    dpart = root.find(f"part[@id='{pid['drums']}']")
    ok(all(n.find("pitch") is None for n in dpart.iter("note")), "드럼은 음높이 없이(unpitched) 적음")
    mids = sorted(int(x.text) - 1 for x in root.iter("midi-unpitched"))
    ok(mids == [36, 38, 42, 49], f"GM 드럼 번호가 midi-unpitched 로 {mids}")
    heads = {n.findtext("notehead") for n in dpart.iter("note") if n.find("unpitched") is not None}
    ok("x" in heads, "하이햇·심벌은 x 머리")
    voices = {n.findtext("voice") for n in dpart.iter("note")}
    ok({"1", "5"} <= voices, "드럼: 손(위 기둥)과 발(아래 기둥) 성부 따로")
    ties = len(root.findall(".//tie"))
    ok(ties > 0, f"마디를 넘는 음은 붙임줄로 ({ties}개)")
    ok(root.find(".//metronome/per-minute") is not None, "빠르기 표시")
    return xml


def test_measures(xml):
    print("마디 길이 합: check()와 별도로 한 번 더 센다")
    root = ET.fromstring(N._strip_doctype(xml))
    bad = 0
    for part in root.findall("part"):
        for me in part.findall("measure"):
            sums = {}
            for n in me.findall("note"):
                if n.find("chord") is None:
                    v = n.findtext("voice")
                    sums[v] = sums.get(v, 0) + int(n.findtext("duration"))
            bad += any(s != 4 * N.DIV for s in sums.values())
    ok(bad == 0, f"모든 마디·성부의 길이 합 = 4/4 ({bad}곳 틀림)")


def test_broken():
    print("일부러 망친 파일은 잡아낸다")
    notes, beats, _ = song(seed=3)
    xml = N.to_musicxml(N.build(notes, beats, bar=1))
    i = xml.index("<duration>")
    j = xml.index("</duration>", i)
    bad_len = xml[:i] + "<duration>" + str(int(xml[i + 10:j]) + 1) + xml[j:]
    ok(any("길이 합" in p for p in N.check(bad_len)), "길이를 1칸 늘리면 마디 합 오류")
    bad_order = xml.replace("<divisions>24</divisions><key>", "<key>", 1).replace("</key>", "</key><divisions>24</divisions>", 1)
    ok(any("순서" in p for p in N.check(bad_order)), "attributes 원소 순서를 바꾸면 순서 오류")
    k = xml.index('<tie type="start" />') if '<tie type="start" />' in xml else xml.index('<tie type="start"/>')
    ok(any("붙임줄" in p or "tie" in p for p in N.check(xml[:k] + xml[k:].replace('<tie type="start" />', "", 1).replace('<tie type="start"/>', "", 1))), "붙임줄 짝이 깨지면 오류")
    ok(N.check("<score-partwise") != [], "XML이 아니면 오류")


def test_triplets_and_keys():
    print("셋잇단, 조표")
    notes, beats, truth = song(seed=5, triplets=True)
    model = N.build(notes, beats, bar=1, key=None)
    xml, back, want = roundtrip(model)
    ok(model["grid"] == 12, "셋잇단 자리가 많으면 셋잇단 격자")
    ok(N.check(xml) == [] and back == want, "셋잇단 악보도 형식 통과·다시 읽기 같음")
    ok("<actual-notes>3</actual-notes>" in xml, "time-modification 3:2 로 적음")
    o = model["origin"]
    got = {(p["track"], n["p"], n["start"]) for p in model["parts"] for n in p["notes"]}
    exp = {(t, p, int(round((b - o) * N.DIV))) for t, p, b, _ in truth}
    ok(exp == got, f"셋잇단 시작 자리 {len(exp & got)}/{len(exp)}")
    # 조: Bb 장조 음계만 쓰면 플랫 2개, 음이름도 플랫으로
    scale = [58, 60, 62, 63, 65, 67, 69]
    bb = [{"t": "piano", "s": 0.5 * i, "e": 0.5 * i + 0.45, "p": scale[i % 7] + (12 if i % 3 == 0 else 0), "v": .7} for i in range(56)]
    bb += [{"t": "piano", "s": 0.5 * i, "e": 0.5 * i + 1.9, "p": p, "v": .7} for i in range(0, 56, 8) for p in (46, 53)]
    m = N.build(bb, list(np.arange(0, 40, 0.5)), bar=0)
    ok(m["key"] == (-2, "major"), f"음으로 고른 조 {m['key']} = Bb 장조(플랫 2)")
    x = N.to_musicxml(m)
    ok("<step>B</step><alter>-1</alter>" in x and "<alter>1</alter>" not in x, "플랫 조에서는 Bb 으로 적음")
    ok(N.check(x) == [] and N.read_musicxml(x) == roundtrip(m)[2], "조표 있는 악보도 통과·다시 읽기 같음")
    ok(N.parse_key("A 단조") == (0, "minor") and N.parse_key("F# major") == (6, "major") and N.parse_key("Eb 장조") == (-3, "major"), "조 이름 읽기")


def test_edges():
    print("가장자리: 빈 곡, 박 없음, 3/4, 복제 트랙, 화음 겹침")
    ok(N.check(N.score_to_musicxml({"notes": [], "beats": [], "bar": 0, "meter": 4, "tracks": ["piano"]})) == [], "음이 없어도 형식 통과")
    no_beats = [{"t": "synth", "s": 0.1 * i, "e": 0.1 * i + 0.3, "p": 60 + i % 12, "v": .5} for i in range(40)]
    xml, back, want = roundtrip(N.build(no_beats, [], 0))
    ok(N.check(xml) == [] and back == want, "박이 없으면 120bpm 으로 (겹치는 음 = 여러 성부)")
    w = N.build([{"t": "piano-copy2", "s": 0.0, "e": 2.9, "p": 64, "v": .5}, {"t": "piano-copy2", "s": 0.0, "e": 2.9, "p": 67, "v": .5},
                 {"t": "piano-copy2", "s": 0.0, "e": 2.9, "p": 67, "v": .5}], list(np.arange(0, 10, 0.5)), bar=0, meter=3)
    x = N.to_musicxml(w)
    ok(N.check(x) == [] and "<beats>3</beats>" in x and N.read_musicxml(x) == roundtrip(w)[2], "3/4, 같은 음 두 번은 하나로, 마디 넘는 화음 붙임줄")
    ok(w["parts"][0]["kind"] == "keys" and w["parts"][0]["name"].endswith("2"), f"복제 트랙 이름 '{w['parts'][0]['name']}'")


def test_big():
    print("6,500음 곡의 속도")
    rng = np.random.default_rng(9)
    beats = grid_beats(n=600, bpm=120)
    tr = ["piano", "electric-guitar", "bass", "drums", "vocals", "synth"]
    notes = []
    for i in range(6500):
        s = float(rng.uniform(0.5, beats[-1] - 1))
        notes.append({"t": tr[i % 6], "s": s, "e": s + float(rng.uniform(0.05, 1.5)), "p": int(rng.integers(36, 84)) if i % 6 != 3 else int(rng.choice([36, 38, 42, 46])), "v": .6})
    t0 = time.time()
    model = N.build(notes, beats, bar=2)
    xml, back, want = roundtrip(model)
    problems = N.check(xml)
    dt = time.time() - t0
    ok(problems == [] and back == want, f"마구 겹친 6,500음도 형식 통과·다시 읽기 같음 (문제 {len(problems)}개)")
    ok(dt < 20, f"만들기+쓰기+점검+읽기 {dt:.1f}초, 파일 {len(xml) / 1e6:.1f}MB")
    return xml


def test_tools(xml):
    print("외부 점검(있을 때만)")
    tmp = Path(tempfile.mkdtemp(prefix="tracktool_notation_"))
    try:
        p = N.write_musicxml({"notes": song()[0], "beats": list(grid_beats()), "bar": 1, "meter": 4}, tmp / "곡.musicxml")
        ok(p.exists() and N.check(p.read_text(encoding="utf-8")) == [], "write_musicxml 파일 저장")
        if shutil.which("xmllint"):
            r = subprocess.run(["xmllint", "--noout", "--nonet", str(p)], capture_output=True, text=True)
            ok(r.returncode == 0, f"xmllint: 잘 짜인 XML {r.stderr.strip()[:200]}")
        else:
            print("  -- xmllint 없음: 건너뜀")
        xsd = os.environ.get("TRACKTOOL_MUSICXML_XSD")
        if xsd:
            from lxml import etree
            schema = etree.XMLSchema(etree.parse(xsd))
            for name, text in (("기본 곡", p.read_text(encoding="utf-8")), ("6,500음", xml)):
                doc = etree.fromstring(N._strip_doctype(text).encode("utf-8"))
                good = schema.validate(doc)
                ok(good, f"MusicXML 4.0 XSD 검사({name}) {'' if good else str(schema.error_log.last_error)[:300]}")
        else:
            print("  -- TRACKTOOL_MUSICXML_XSD 없음: 스키마 검사 건너뜀(구조 점검은 check()로 함)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def mixed_song(seed, frac):
    """16분 곡에 셋잇단 박을 frac만큼 섞은 합성 곡(M6). 베이스·건반, 박 흔들림, 시작·끝 ±8ms."""
    rng = np.random.default_rng(seed)
    bpm = rng.uniform(90, 130)
    n = 4 * 24 + 1
    d = 60 / bpm * (1 + 0.02 * np.sin(np.arange(n) / 7) + rng.normal(0, 0.004, n))
    beats = np.concatenate([[0.5], 0.5 + np.cumsum(d[:-1])])
    sec = lambda b: float(N._seconds([b], beats)[0])  # noqa: E731
    notes = []
    trip = rng.random(n - 1) < frac
    for k in range(n - 1):
        for t, pp in (("bass", (36, 48)), ("piano", (60, 76))):
            slots = [0, 1 / 3, 2 / 3] if trip[k] else [0, .25, .5, .75]
            chosen = [x for x in slots if x == 0 or rng.random() < .6]
            for j, x in enumerate(chosen):
                nxt = chosen[j + 1] if j + 1 < len(chosen) else 1.0
                notes.append({"t": t, "s": sec(k + x) + rng.normal(0, .008), "e": sec(k + nxt) - .02 + rng.normal(0, .008),
                              "p": int(rng.integers(*pp)), "v": .8})
    return notes, beats.tolist()


def test_tidy_triplets():
    print("tidy가 셋잇단·16분에 놓은 음이 악보에 남음(M6)")
    from tracktool import tidy as T
    for frac in (0, .05, .15, .30):
        kept = {"3": [0, 0], "4": [0, 0]}
        bad = 0
        for seed in range(10):
            notes, beats = mixed_song(seed, frac)
            got = T.tidy_notes(notes, beats, 0, 4)["notes"]
            model = N.build(got, beats, 0, 4, ["bass", "piano"])
            have = {(p["track"], n["p"], n["start"]) for p in model["parts"] for n in p["notes"]}
            for n in got:
                q = n.get("q")
                if q is None:
                    continue
                k = "3" if N._on(q, 3) and not N._on(q, 4) else "4" if N._on(q, 4) and not N._on(q, 3) else None
                if k:
                    kept[k][1] += 1
                    kept[k][0] += (n["t"], n["p"], int(round((q - model["origin"]) * N.DIV))) in have
            if seed < 3:
                xml, back, want = roundtrip(model)
                bad += (N.check(xml) != []) + (back != want)
            if frac == 0:
                ok(model["grid"] == 4, f"16분만 있는 곡 {seed}: 16분 격자") if seed < 2 else None
        for k, name in (("3", "셋잇단"), ("4", "16분")):
            a, b = kept[k]
            if b:
                ok(a >= 0.99 * b, f"셋잇단 박 {frac:.0%}: {name} 자리 {a}/{b}")
        ok(bad == 0, f"셋잇단 박 {frac:.0%}: 형식 통과·다시 읽기 같음")
    # 셋잇단과 16분이 한 박에 함께 있으면 둘 다 남는다
    beats = list(np.arange(9) * 0.5)
    q = [{"t": "piano", "s": 0, "e": 0, "p": 60, "q": 1 + x, "ql": 0.25} for x in (0, 1 / 3, 0.5, 0.75)]
    for n in q:
        n["s"], n["e"] = float(N._seconds([n["q"]], beats)[0]), float(N._seconds([n["q"] + n["ql"]], beats)[0])
    m = N.build(q, beats, 0, 4)
    starts = sorted(n["start"] for n in m["parts"][0]["notes"])
    ok(starts == [24, 32, 36, 42], f"한 박의 셋잇단·16분 자리 그대로 {starts}")


if __name__ == "__main__":
    t0 = time.time()
    x = test_main()
    test_measures(x)
    test_broken()
    test_triplets_and_keys()
    test_tidy_triplets()
    test_edges()
    big = test_big()
    test_tools(big)
    print(f"{time.time() - t0:.1f}초, 실패 {len(FAIL)}개")
    sys.exit(1 if FAIL else 0)
