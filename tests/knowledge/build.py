"""공개 자료에서 음악 지식 표를 만든다. 쓰는 법: python -I tests/knowledge/build.py <자료 폴더> <나갈 폴더>
자료 폴더: choco/x(ChoCo 1.0.0 푼 것), chordo(Chordonomicon v2 csv), harmonix/f, groove(zip), ms(MuseScore instruments.xml).
자료의 출처와 이용 조건은 docs/MUSIC_KNOWLEDGE.md."""
import collections
import csv
import glob
import io
import json
import re
import sys
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
TONES = {"maj": (0, 4, 7), "min": (0, 3, 7)}


def pc(s):
    m = re.match(r"([A-G])(#+|b+|s(?!us))?", s)
    return None if not m else (PC[m[1]] + (m[2] or "").count("#") + (m[2] or "").count("s") - (m[2] or "").count("b")) % 12


def quality(s):
    """Harte 표기의 화음을 장·단으로. 셋째 음을 모르면 None."""
    q = s.split("/")[0].split(":")[1] if ":" in s else "maj"
    if q.startswith(("min", "dim", "hdim")):
        return "min"
    return "maj" if q.startswith(("maj", "7", "9", "11", "13", "aug", "6")) else None


def keyed(root):
    """(출처, 곡, [(시작, 길이, 근음, 장단)], 으뜸음, 장단 또는 None). 곡 전체에서 가장 오래 이어진 조."""
    for src in ("billboard", "isophonics"):
        for f in sorted(glob.glob(f"{root}/{src}/choco/jams/*.jams")):
            j = json.load(open(f, encoding="utf-8"))
            ch, ks = [], collections.Counter()
            for a in j["annotations"]:
                for d in a["data"]:
                    v = str(d["value"])
                    if a["namespace"] == "chord" and v not in "NX" and pc(v) is not None:
                        ch.append((d["time"], d["duration"], pc(v), quality(v)))
                    if a["namespace"] == "key_mode" and pc(v) is not None:
                        mode = "min" if "min" in v.lower() else None if ":" in v and "maj" not in v.lower() else "maj"
                        ks[pc(v), mode] += d["duration"]
            if ch and ks:
                (t, m), _ = ks.most_common(1)[0]
                yield src, f"{src}:{Path(f).stem}", ch, t, (m if src == "isophonics" else None)  # Billboard는 중심음만 적혀 있다


def harmony(root, big):
    songs = list(keyed(root))
    deg = np.zeros((12, 3))
    for _, _, ch, t, _ in songs:
        w = np.zeros((12, 3))
        for _, d, r, q in ch:
            w[(r - t) % 12, {"maj": 0, "min": 1, None: 2}[q]] += d
        deg += w / w.sum()
    deg /= deg.sum()
    trans, n = np.zeros((2, 12, 2)), 0
    with open(big, encoding="utf-8", newline="") as f:
        csv.field_size_limit(10 ** 9)
        for i, row in enumerate(csv.DictReader(f)):
            if i % 8:  # 8곡마다 하나씩, 약 8만 곡
                continue
            prev, n = None, n + 1
            for c in row["chords"].split():
                if c[0] == "<":
                    continue
                r = pc(c)
                if r is None:
                    continue
                body = c.split("/")[0]
                q = 1 if re.match(r"[A-G](b|s(?!us))?(min|dim)", body) else 0
                if prev and prev != (r, q):
                    trans[prev[1], (r - prev[0]) % 12, q] += 1
                prev = (r, q)
    return songs, {"화음_자리_비율": deg.round(5).tolist(), "키가_적힌_곡": len(songs), "화음_옮김_확률": (trans / trans.sum((1, 2), keepdims=True)).round(5).tolist(),
                   "옮김을_센_곡": n, "읽는_법": "자리: [으뜸음에서 반음 거리][장,단,모름]. 옮김: [앞 화음 장,단][근음이 올라간 반음][뒤 화음 장,단]"}


def key_test(songs):
    """화음 이름만 보고 중심음 찾기. 한 자료로 배우고 다른 자료로 잰다(같은 곡이 양쪽에 있을 수 있어 비틀스가 많은 쪽과 나눈다)."""
    def vec(ch):
        w = np.zeros((12, 3))
        for _, d, r, q in ch:
            w[r, {"maj": 0, "min": 1, None: 2}[q]] += d
        w = w / w.sum()
        edge = np.zeros((2, 12))
        edge[0, ch[0][2]] = edge[1, ch[-1][2]] = 1
        return w, edge
    out = {}
    for tr, te in (("billboard", "isophonics"), ("isophonics", "billboard")):
        W, E = np.full((12, 3), 1e-4), np.full((2, 12), 1e-3)
        for s, _, ch, t, _ in songs:
            if s == tr:
                w, e = vec(ch)
                W += np.roll(w, -t, 0)
                E += np.roll(e, -t, 1)
        W, E = np.log(W / W.sum()), np.log(E / E.sum(1, keepdims=True))
        for name, k in (("화음 비율만", 0.0), ("처음·끝 화음까지", 0.1)):
            ok = []
            for s, _, ch, t, _ in songs:
                if s == te:
                    w, e = vec(ch)
                    ok.append(int(np.argmax([(np.roll(w, -i, 0) * W).sum() + k * (np.roll(e, -i, 1) * E).sum() for i in range(12)])) == t)
            out[f"{tr}→{te}, {name}"] = [round(float(np.mean(ok)), 4), len(ok)]
    return out


def form(root):
    bpm, meter = [], collections.Counter()
    for r in csv.DictReader(open(f"{root}/metadata.csv", encoding="utf-8")):
        bpm.append(float(r["BPM"]))
        meter[r["Time Signature"]] += 1
    return {"빠르기_백분위(5,25,50,75,95)": np.percentile(bpm, (5, 25, 50, 75, 95)).round(1).tolist(), "박자": meter.most_common(6), "곡": len(bpm)}


def sections(root):
    """구간 이름마다 길이(마디). 파일이 두 폴더에서 같은 이름이라 beats/와 segments/로 나눠 둔 것을 읽는다."""
    lens, nxt = collections.defaultdict(list), collections.defaultdict(collections.Counter)
    for f in glob.glob(f"{root}/segments/*.txt"):
        b = Path(root) / "beats" / Path(f).name
        if not b.exists():
            continue
        down = np.array([float(x.split()[0]) for x in open(b) if x.split() and x.split()[1] == "1"])
        seg = [x.split() for x in open(f) if x.strip()]
        for (a, n), (c, m) in zip(seg, seg[1:]):
            lens[n].append(int(((down >= float(a) - .1) & (down < float(c) - .1)).sum()))
            nxt[n][m] += 1
    return {n: {"개수": len(v), "마디_중앙값": float(np.median(v)), "8의_배수": round(float(np.mean([x and x % 8 == 0 for x in v])), 3),
                "4의_배수": round(float(np.mean([x and x % 4 == 0 for x in v])), 3), "다음": nxt[n].most_common(4)}
            for n, v in sorted(lens.items(), key=lambda z: -len(z[1])) if len(v) >= 40}


def drums(path):
    import mido
    names = {36: "킥", 38: "스네어", 40: "스네어", 37: "림", 42: "닫힌 하이햇", 22: "닫힌 하이햇", 44: "페달 하이햇", 46: "열린 하이햇", 26: "열린 하이햇", 51: "라이드", 59: "라이드", 53: "라이드 벨"}
    z = zipfile.ZipFile(path)
    info = {r["midi_filename"]: r for r in csv.DictReader(io.TextIOWrapper(z.open("groove/info.csv"), "utf-8"))}
    vel, off = collections.defaultdict(list), collections.defaultdict(list)
    n = 0
    for f, r in info.items():
        if r["beat_type"] != "beat" or r["time_signature"] != "4-4":
            continue
        n += 1
        m, bpm = mido.MidiFile(file=io.BytesIO(z.read("groove/" + f))), float(r["bpm"])
        for t in m.tracks:
            k = 0
            for e in t:
                k += e.time
                if e.type == "note_on" and e.velocity and e.note in names:
                    p = k / m.ticks_per_beat * 4  # 16분음표 자리
                    who, at = names[e.note], round(p)
                    vel[who, at % 4].append(e.velocity)
                    off[who].append((p - at) * 15 / bpm * 1000)
    return {"연주": n, "세기(16분 자리 0~3의 중앙값)": {w: [float(np.median(vel[w, i])) if len(vel[w, i]) > 30 else None for i in range(4)] for w in sorted({k[0] for k in vel})},
            "격자에서_벗어남_ms(중앙값, 가운데 80% 폭)": {w: [round(float(np.median(v)), 1), round(float(np.percentile(v, 90) - np.percentile(v, 10)), 1)] for w, v in off.items() if len(v) > 100}}


def ranges(path):
    out = {}
    for i in ET.parse(path).getroot().iter("Instrument"):
        p, a, pr = i.findtext("pPitchRange"), i.findtext("aPitchRange"), i.find("Channel/program")
        if i.get("id") and p and i.findtext("longName"):
            out[i.get("id")] = {"이름": i.findtext("longName"), "낼_수_있는_음": [int(x) for x in p.split("-")], "흔한_음": [int(x) for x in (a or p).split("-")],
                                "GM": int(pr.get("value")) if pr is not None else None, "옮김": int(i.findtext("transposeChromatic") or 0)}
    return out


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    root = glob.glob(f"{src}/choco/x/*/partitions")[0]
    songs, h = harmony(root, src / "chordo/chordonomicon_v2.csv")
    h["화음만으로_중심음_찾기_정답률"] = key_test(songs)
    parts = {"화음": h, "구간과_빠르기": {**form(src / "harmonix/f"), "구간": sections(src / "harmonix")}, "드럼": drums(src / "groove/groove-v1.0.0-midionly.zip"),
             "악기_음역": ranges(glob.glob(f"{src}/ms/x/**/instruments.xml", recursive=True)[0])}
    for k, v in parts.items():
        (dst / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")
