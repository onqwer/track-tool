"""악기 알아내기를 재는 도구(tests/measure_instrument.py) 시험. 가짜 BabySlakh 두 곡과 가짜 작업 폴더로 돈다. python tests/test_measure_instrument.py"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import measure_instrument as M  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402
from tracktool.plan import MIX_FILE  # noqa: E402

META = """UUID: abc
audio_dir: stems
stems:
  S00:
    audio_rendered: true
    inst_class: Piano
    is_drum: false
    midi_program_name: Acoustic Grand Piano
    program_num: 0
  S01:
    audio_rendered: true
    inst_class: Guitar
    is_drum: false
    midi_program_name: Distortion Guitar
    program_num: 30
  S02:
    audio_rendered: true
    inst_class: Drums
    is_drum: true
    midi_program_name: Drums
    program_num: 0
  S03:
    audio_rendered: true
    inst_class: Reed
    is_drum: false
    midi_program_name: Alto Sax
    program_num: 65
  S04:
    audio_rendered: false
    inst_class: Bass
    is_drum: false
    midi_program_name: Fingered Bass
    program_num: 33
target_peak: -1.0
"""


def tone(f, n, sr, seed=0):
    t = np.arange(n) / sr
    if f == 0:
        return .3 * np.random.default_rng(seed).standard_normal(n) * ((t % .5) < .05)
    return .2 * np.sin(2 * np.pi * f * t)


def make(tmp: Path, song: str, names: dict[str, list[str]], quiet=False):
    """정답 곡과 앱 작업을 만든다. names: 앱 트랙 이름 → 그 트랙에 든 정답 트랙(S00…)"""
    sr, n = M.SR, M.SR * 4
    src = {"S00": tone(261.6, n, sr), "S01": tone(196, n, sr), "S02": tone(0, n, sr), "S03": tone(523.3, n, sr) * (.02 if quiet else 1)}
    d = tmp / "slakh" / song
    for k, x in src.items():
        save_audio(x[None].astype("f4"), sr, d / "stems" / f"{k}.wav", "wav")
    mix = sum(src.values())
    save_audio(mix[None].astype("f4"), sr, d / "mix.wav", "wav")
    (d / "metadata.yaml").write_text(META, encoding="utf-8")
    job = tmp / "output" / f"{song} · 2027-01-01"
    import librosa
    up = lambda x: librosa.resample(np.asarray(x, np.float32), orig_sr=sr, target_sr=44100)  # noqa: E731  앱은 44.1kHz로 낸다
    src, mix = {k: up(x) for k, x in src.items()}, up(mix)
    left = mix.copy()
    for name, inside in names.items():
        x = sum(src[k] for k in inside)
        left = left - x
        save_audio(np.stack([x, x]).astype("f4"), 44100, job / "stems" / f"{name}.wav", "wav")
    save_audio(np.stack([left, left]).astype("f4"), 44100, job / "stems" / "other.wav", "wav")
    save_audio(np.stack([mix, mix]).astype("f4"), 44100, job / "stems" / "raw" / MIX_FILE, "float")
    return job


def test_families_cover_gm():
    fams = {M.gm_family(p) for p in range(128)} | {M.gm_family(0, True)}
    assert fams <= set(M.FAMILIES), fams - set(M.FAMILIES)
    assert [M.gm_family(p) for p in (0, 11, 16, 30, 33, 40, 48, 52, 56, 65, 73, 81, 90, 118)] == \
        ["피아노", "건반 타악기", "오르간", "기타", "베이스", "현악기", "현악기", "보컬", "금관", "목관", "목관", "신스", "신스", "타악기"]
    for fam in M.APP.values():
        assert fam <= set(M.FAMILIES)


def test_names():
    assert M.base_name("synth-1") == "synth" and M.base_name("piano-melody") == "piano" and M.base_name("other-ai-piano") == "piano"
    assert M.app_families("electric-guitar-2") == {"기타"} and M.app_families("part1") is None and M.app_families("other") == set()


def test_meta_without_yaml():
    tmp = Path(tempfile.mkdtemp())
    try:
        p = tmp / "metadata.yaml"
        p.write_text(META, encoding="utf-8")
        real = sys.modules.get("yaml")
        sys.modules["yaml"] = None  # PyYAML이 없는 PC
        try:
            plain = M.read_meta(p)
        finally:
            if real is None:
                sys.modules.pop("yaml", None)
            else:
                sys.modules["yaml"] = real
        assert plain["S01"] == {"audio_rendered": True, "inst_class": "Guitar", "is_drum": False, "midi_program_name": "Distortion Guitar",
                                "program_num": 30}, plain
        try:
            import yaml  # noqa: F401
            assert M.read_meta(p) == plain
        except ImportError:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_halves():
    names = [f"Track{i:05d}" for i in range(1, 21)]
    h = M.split_halves(names)
    assert sorted(h.values()).count("calib") == 10 and h == M.split_halves(list(reversed(names)))


def test_score():
    tmp = Path(tempfile.mkdtemp())
    try:
        make(tmp, "Track00001", {"piano": ["S00"], "electric-guitar": ["S01"], "drums": ["S02"]})   # 색소폰은 나머지로
        make(tmp, "Track00002", {"keys": ["S00"], "bass": ["S01"], "drums": ["S02"], "saxophone": ["S03"]}, quiet=True)
        out = M.main(["--slakh", str(tmp / "slakh"), "--jobs", str(tmp / "output"), "--half", "all"])
        rows = {(r["곡"], r["트랙"]): r for r in out["트랙별"]}
        assert rows["Track00001", "S00"]["판정"] == "맞음" and rows["Track00001", "S03"]["판정"] == "이름 없음(나머지)"
        assert rows["Track00001", "S04"]["판정"] == "소리 없음" and rows["Track00002", "S03"]["판정"] == "작아서 뺌"
        assert rows["Track00002", "S00"]["판정"] == "묶음 이름으로 맞음" and rows["Track00002", "S01"]["판정"] == "다른 악기로 부름"
        assert rows["Track00001", "S02"]["담긴 몫"] > .95
        # 곡1: 4개 중 엄격 3개, 곡2: 3개 중 엄격 1개(드럼), 너그러움 2개
        assert out["잰 트랙"] == 7 and out["엄격 %"] == round(100 * 4 / 7, 1) and out["너그러움 %"] == round(100 * 5 / 7, 1), out
        assert out["갈래별"]["기타"]["앱이 부른 이름"] == {"electric-guitar": 1, "bass": 1}
        halves = [M.main(["--slakh", str(tmp / "slakh"), "--jobs", str(tmp / "output"), "--half", h])["곡"] for h in ("calib", "check")]
        assert sorted(halves[0] + halves[1]) == ["Track00001", "Track00002"] and len(halves[0]) == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_match_by_sound():
    """작업 폴더 이름에 곡 번호가 없으면 원곡 소리로 잇는다"""
    tmp = Path(tempfile.mkdtemp())
    try:
        job = make(tmp, "Track00003", {"piano": ["S00"]})
        other = make(tmp, "Track00004", {"piano": ["S01"]})
        a, b = job.rename(job.parent / "노래 A"), other.rename(other.parent / "노래 B")
        songs = {p.name: p for p in (tmp / "slakh").iterdir()}
        # 두 곡의 원곡이 같으면 가를 수 없으니 한 곡의 mix를 바꿔 둔다
        sr, n = M.SR, M.SR * 4
        x = tone(330, n, sr)
        save_audio(x[None].astype("f4"), sr, songs["Track00004"] / "mix.wav", "wav")
        import librosa
        y = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=44100)
        save_audio(np.stack([y, y]), 44100, b / "stems" / "raw" / MIX_FILE, "float")
        got = M.match_jobs(songs, [a, b])
        assert got == {"Track00003": a, "Track00004": b}, got
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for fn in (test_families_cover_gm, test_names, test_meta_without_yaml, test_halves, test_score, test_match_by_sound):
        fn()
        print("통과", fn.__name__)
    print("모든 테스트 통과")
