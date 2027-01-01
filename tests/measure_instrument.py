"""악기 알아내기(J16)를 잰다: 정답 트랙 하나하나를 앱이 그 소리를 담은 트랙에 붙인 이름과 견준다. 앱 코드는 고치지 않는다.

    python tests/measure_instrument.py --slakh D:/data/babyslakh_16k --jobs output            # 정하는 반(calib)
    python tests/measure_instrument.py --slakh ... --jobs ... --half check                    # 확인하는 반
    python tests/measure_instrument.py --slakh ... --jobs ... --half all --json out.json

자료: BabySlakh(곡마다 Track00001/ 안에 mix, stems/S00…, metadata.yaml). 앱의 작업 폴더는 그 곡의 mix를 앱에서 나눈 것이다.
작업과 곡은 작업 폴더 이름에 든 TrackNNNNN으로 잇고, 이름에 없으면 작업의 stems/raw/_mix.wav와 곡의 mix가 가장 닮은 것으로 잇는다.

앱이 트랙 이름을 붙이는 방법(0.26.0 코드에서 찾은 것):
- 트랙 이름 = 분리 모델(MegaStem)이 낸 소리의 이름이다(separate.STEM_KO의 키: piano, electric-guitar, drums, bass…).
  plan.choose_stems가 그중 따로 둘 것을 고르고, 나머지는 모두 'other'(나머지)에 모인다. 따로 소리를 듣고 이름을 다시 붙이는 단계는 없다.
- 묶음 이름(keys, guitar, wind, bowed_strings, percussion, vocals, drums)은 그 안의 악기가 하나뿐이거나 가를 수 없을 때 남는다(plan._split_mixed).
- 더 나눈 트랙은 꼬리가 붙는다: synth-1, piano-melody(plan.SPLIT_NAME), other-ai-piano(separate.kind). 꼬리를 떼고 본다.
- 분석 화면의 '악기 추정'(insight.classify, AST)은 보여 주기만 하고 트랙 이름을 바꾸지 않는다. 그래서 여기서는 재지 않는다.

맞음의 정의(미리 정한 것, 자료를 보기 전):
- 정답 트랙이 어느 앱 트랙에 들었나: 앱 트랙 a마다 c_a = <정답, a>를 구하고(16kHz 모노), 가장 큰 트랙을 고른다.
  앱 트랙을 모두 더하면 원곡이라 c_a를 모두 더하면 <정답, 원곡>이 된다. 그 몫(c_a / 합)을 '담긴 몫'으로 함께 적는다.
- 그 트랙의 이름이 정답의 갈래에 맞으면 맞음. 'other'에 들었으면 이름이 없는 것이라 틀림(이름 없음).
- 엄격: 이름이 정확히 한 갈래를 가리킬 때만 맞음. 너그러움: 묶음 이름(keys → 피아노·오르간·신스·건반 타악기)도 그 안의 갈래면 맞음.
- 원곡 에너지의 0.2%(plan.MIN_LISTED, 앱이 직접 고를 수 있게 남기는 문턱) 미만인 정답 트랙은 '작아서 뺌'으로 따로 센다.
- 소리 파일이 없는 트랙은 뺀다. metadata의 audio_rendered는 믿지 않는다: 공개된 BabySlakh 16k는 소리가 있는 트랙까지 226개 모두 false로 적혀 있다(2027-01-02 확인)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool.audio_io import load_audio  # noqa: E402
from tracktool.plan import MIN_LISTED, MIX_FILE, SPLIT_NAME  # noqa: E402
from tracktool.separate import kind  # noqa: E402

SR = 16000

# 갈래. GM 악기 번호(0부터, Slakh의 program_num과 같음)를 갈래로 잇는 표. 드럼은 is_drum으로 본다
FAMILIES = ("드럼", "베이스", "기타", "피아노", "오르간", "건반 타악기", "현악기", "금관", "목관", "신스", "보컬", "타악기", "효과음")


def gm_family(program: int, is_drum: bool = False) -> str:
    """GM 악기 번호 → 갈래. 근거: GM 1 악기 표의 8개씩 묶음. 묶음 안에서 앱의 이름과 갈래가 갈리는 것만 따로 둔다."""
    if is_drum:
        return "드럼"
    p = int(program)
    if p < 8:
        return "피아노"
    if p < 16:
        return "건반 타악기"      # 첼레스타·글로켄슈필·오르골·비브라폰·마림바·실로폰·튜블러 벨·덜시머
    if p < 24:
        return "목관" if p == 22 else "오르간"   # 22 하모니카(앱은 wind 묶음에 둔다), 21·23 아코디언은 오르간 갈래(앱은 keys 묶음)
    if p < 32:
        return "기타"
    if p < 40:
        return "베이스"
    if p < 46:
        return "현악기"          # 바이올린·비올라·첼로·콘트라베이스·트레몰로·피치카토
    if p == 46:
        return "기타"            # 하프: 앱은 발현악기(guitar 쪽 이름 harp)로 본다
    if p == 47:
        return "타악기"          # 팀파니
    if p < 52:
        return "현악기"          # 현악 합주, 신스 스트링
    if p < 55:
        return "보컬"            # 합창 아, 보이스 우, 신스 보이스
    if p == 55:
        return "효과음"          # 오케스트라 히트
    if p < 64:
        return "금관"
    if p < 80:
        return "목관"            # 64~71 리드(색소폰·오보에·바순·클라리넷), 72~79 파이프(플루트 등)
    if p < 104:
        return "신스"            # 80~87 리드, 88~95 패드, 96~103 효과
    if p < 112:
        return {104: "기타", 105: "기타", 106: "기타", 107: "기타", 108: "건반 타악기", 109: "목관", 110: "현악기", 111: "목관"}[p]
    if p < 120:
        return "타악기"
    return "효과음"


# 앱의 트랙 이름(꼬리를 뗀 것) → 가리키는 갈래. 앞의 것이 정확히 가리키는 갈래, 묶음 이름은 여러 갈래
APP = {
    "drums": {"드럼"}, "kick": {"드럼"}, "snare": {"드럼"}, "hh": {"드럼"}, "toms": {"드럼"},
    "bass": {"베이스"}, "double-bass": {"베이스", "현악기"},
    "guitar": {"기타"}, "acoustic-guitar": {"기타"}, "electric-guitar": {"기타"}, "ukulele": {"기타"}, "mandolin": {"기타"},
    "banjo": {"기타"}, "dobro": {"기타"}, "sitar": {"기타"}, "harp": {"기타"},
    "piano": {"피아노"}, "digital-piano": {"피아노"}, "organ": {"오르간"}, "harpsichord": {"피아노"}, "accordion": {"오르간"},
    "synth": {"신스"}, "keys": {"피아노", "오르간", "신스", "건반 타악기"},
    "violin": {"현악기"}, "viola": {"현악기"}, "cello": {"현악기"}, "bowed_strings": {"현악기"},
    "brass": {"금관"}, "trumpet": {"금관"}, "trombone": {"금관"}, "french-horn": {"금관"}, "tuba": {"금관"},
    "woodwind": {"목관"}, "saxophone": {"목관"}, "flute": {"목관"}, "clarinet": {"목관"}, "oboe": {"목관"}, "bassoon": {"목관"},
    "harmonica": {"목관"}, "wind": {"금관", "목관"},
    "vocals": {"보컬"}, "lead-vocal": {"보컬"}, "back-vocal": {"보컬"},
    "percussion": {"타악기", "건반 타악기"}, "congas": {"타악기"}, "tambourine": {"타악기"}, "triangle": {"타악기"},
    "timpani": {"타악기"}, "bells": {"건반 타악기"}, "glockenspiel": {"건반 타악기"}, "marimba": {"건반 타악기"},
    "wind-chimes": {"타악기"},
    "other": set(),
}


def base_name(track: str) -> str:
    """synth-1 → synth, other-ai-piano → piano, piano-melody → piano"""
    return SPLIT_NAME.sub("", kind(track))


def app_families(track: str) -> set[str] | None:
    """None: 표에 없는 이름(새 악기 트랙 part1, loop1 같은 것)"""
    return APP.get(base_name(track))


def read_meta(path: Path) -> dict:
    """metadata.yaml의 stems 절만 → {S00: {inst_class, program_num, is_drum, audio_rendered, midi_program_name}}"""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
        return {k: v for k, v in (yaml.safe_load(text).get("stems") or {}).items()}
    except ImportError:
        pass
    stems, cur, inside = {}, None, False
    for line in text.splitlines():  # PyYAML이 없을 때: 이 파일의 단순한 모양만 읽는다
        if re.match(r"^stems:\s*$", line):
            inside = True
            continue
        if inside and re.match(r"^\S", line):
            inside = False
        if not inside:
            continue
        m = re.match(r"^ {2}(\S+):\s*$", line)
        if m:
            cur = stems.setdefault(m[1], {})
            continue
        m = re.match(r"^ {4}(\w+):\s*(.*)$", line)
        if m and cur is not None:
            v = m[2].strip()
            cur[m[1]] = {"true": True, "false": False}.get(v.lower(), int(v) if re.fullmatch(r"-?\d+", v) else v)
    return stems


def half_of(name: str) -> str:
    """곡 이름의 SHA-256 차례로 반씩: 앞 반은 정하는 곡(calib), 뒤 반은 확인하는 곡(check). 차례는 곡 목록 전체에서 정한다."""
    return hashlib.sha256(name.encode()).hexdigest()


def split_halves(names: list[str]) -> dict[str, str]:
    order = sorted(names, key=half_of)
    cut = len(order) // 2
    return {n: ("calib" if i < cut else "check") for i, n in enumerate(order)}


def _find(folder: Path, stem: str) -> Path | None:
    for ext in (".wav", ".flac"):
        if (folder / f"{stem}{ext}").is_file():
            return folder / f"{stem}{ext}"
    return None


def _mono(path) -> np.ndarray:
    a, _ = load_audio(path, sr=SR)
    return a.mean(0).astype(np.float64)


def app_tracks(job: Path) -> dict[str, Path]:
    """작업 폴더의 트랙들(stems/*.wav). 'listen' 같은 하위 폴더와 숨은 파일은 뺀다"""
    return {p.stem: p for p in sorted((job / "stems").glob("*.wav")) if not p.name.startswith("_")}


def match_jobs(songs: dict[str, Path], jobs: list[Path]) -> dict[str, Path]:
    out, rest = {}, []
    for j in jobs:
        m = re.search(r"Track\d{5}", j.name)
        if m and m[0] in songs and m[0] not in out:
            out[m[0]] = j
        else:
            rest.append(j)
    if rest:  # 이름에 없으면 원곡의 앞 30초가 가장 닮은 곡
        heads = {k: _mono(_find(p, "mix"))[:SR * 30] for k, p in songs.items() if k not in out and _find(p, "mix")}
        for j in rest:
            mix = j / "stems" / "raw" / MIX_FILE
            if not mix.is_file() or not heads:
                continue
            x = _mono(mix)[:SR * 30]
            score = {k: abs(float(np.dot(x[:len(h)], h[:len(x)]))) / (np.linalg.norm(x[:len(h)]) * np.linalg.norm(h[:len(x)]) + 1e-12)
                     for k, h in heads.items()}
            best = max(score, key=score.get)
            if score[best] > .9:
                out[best] = j
                heads.pop(best)
    return out


def score_song(song: Path, job: Path) -> list[dict]:
    """정답 트랙마다 한 줄: 정답 갈래, 담긴 앱 트랙, 담긴 몫, 엄격·너그러움 판정"""
    meta = read_meta(song / "metadata.yaml")
    tracks = {k: _mono(p) for k, p in app_tracks(job).items()}
    mix_path = _find(song, "mix")
    mix = _mono(mix_path) if mix_path else None
    rows = []
    for sid, m in sorted(meta.items()):
        row = {"곡": song.name, "트랙": sid, "정답": m.get("midi_program_name") or m.get("inst_class"), "inst_class": m.get("inst_class"),
               "갈래": gm_family(m.get("program_num", 0), bool(m.get("is_drum")))}
        path = _find(song / "stems", sid)
        if path is None:
            rows.append(row | {"판정": "소리 없음"})
            continue
        x = _mono(path)
        if mix is not None and float(x @ x) < MIN_LISTED * float(mix @ mix):
            rows.append(row | {"판정": "작아서 뺌"})
            continue
        n = min([len(x), *map(len, tracks.values())])
        c = {k: float(x[:n] @ a[:n]) for k, a in tracks.items()}
        total = sum(v for v in c.values() if v > 0) or 1e-12
        top = max(c, key=c.get)
        fam = app_families(top)
        strict = fam is not None and fam == {row["갈래"]}
        loose = fam is not None and row["갈래"] in fam
        why = "맞음" if strict else "묶음 이름으로 맞음" if loose else "이름 없음(나머지)" if base_name(top) == "other" else \
            "표에 없는 이름" if fam is None else "다른 악기로 부름"
        rows.append(row | {"앱 트랙": top, "앱 이름": base_name(top), "담긴 몫": round(max(c[top], 0) / total, 3),
                           "엄격": strict, "너그러움": loose, "판정": why})
    return rows


def summary(rows: list[dict]) -> dict:
    scored = [r for r in rows if "엄격" in r]
    by = defaultdict(list)
    for r in scored:
        by[r["갈래"]].append(r)
    fams = {f: {"트랙": len(rs), "엄격 %": round(100 * sum(r["엄격"] for r in rs) / len(rs), 1),
                "너그러움 %": round(100 * sum(r["너그러움"] for r in rs) / len(rs), 1),
                "앱이 부른 이름": dict(Counter(r["앱 이름"] for r in rs).most_common())}
            for f, rs in sorted(by.items(), key=lambda kv: FAMILIES.index(kv[0]) if kv[0] in FAMILIES else 99)}
    n = max(len(scored), 1)
    return {"잰 트랙": len(scored), "엄격 %": round(100 * sum(r["엄격"] for r in scored) / n, 1),
            "너그러움 %": round(100 * sum(r["너그러움"] for r in scored) / n, 1),
            "판정": dict(Counter(r["판정"] for r in rows).most_common()), "갈래별": fams}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slakh", required=True, help="BabySlakh 폴더(Track00001… 가 든 곳)")
    ap.add_argument("--jobs", required=True, nargs="+", help="앱의 작업 폴더들 또는 그것들이 든 output 폴더")
    ap.add_argument("--half", choices=("calib", "check", "all"), default="calib")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    songs = {p.name: p for p in sorted(Path(a.slakh).iterdir()) if (p / "metadata.yaml").is_file()}
    halves = split_halves(list(songs))
    jobs = []
    for p in map(Path, a.jobs):
        jobs += [p] if (p / "stems").is_dir() else sorted(q for q in p.iterdir() if (q / "stems").is_dir())
    pairs = match_jobs(songs, jobs)
    rows = []
    for name in sorted(songs):
        if a.half != "all" and halves[name] != a.half:
            continue
        if name not in pairs:
            print(f"{name}: 앱 작업을 찾지 못함")
            continue
        rows += score_song(songs[name], pairs[name])
    out = {"반": a.half, "곡": sorted({r["곡"] for r in rows}), **summary(rows)}
    print(f"곡 {len(out['곡'])}개, 잰 트랙 {out['잰 트랙']}개: 엄격 {out['엄격 %']}%, 너그러움 {out['너그러움 %']}%  (목표 99%)")
    print("판정:", out["판정"])
    for f, s in out["갈래별"].items():
        print(f"- {f}: {s['트랙']}개, 엄격 {s['엄격 %']}%, 너그러움 {s['너그러움 %']}%, 앱이 부른 이름 {s['앱이 부른 이름']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out | {"트랙별": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return out | {"트랙별": rows}


if __name__ == "__main__":
    main()
