"""드럼 타점 모델(ADTOF, N6) 시험. python tests/test_adtof.py

- 옮긴 계산이 원본 패키지(ADTOF-pytorch)와 스펙트럼·모델 출력·타점까지 같은가: 패키지와 가중치가 있을 때만(없으면 건너뜀).
  패키지: .venv\\Scripts\\python.exe -m pip install pretty_midi git+https://github.com/xavriley/ADTOF-pytorch@85c192e78f716ea0b111cc8a5ee4a8f6a3a4f8a9
- 나머지는 모델 없이: 봉우리 찾기, 드럼 트랙을 넣는 크기와 갈래, 하이햇 거르기, 못 쓸 때 예전 방법, 심벌이 편집·소리 바꾸기·악보·MIDI를 지나가는가."""
import atexit
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

os.environ.pop("TRACKTOOL_BASIC_HITS", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import adtof as M, drums as D, score as S  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402

SR = 44100
TMP = Path(tempfile.mkdtemp(prefix="tracktool_adtof_"))
atexit.register(shutil.rmtree, TMP, True)


def kit(sec=8, sr=SR, seed=0):
    """킥 1·3박, 스네어 2·4박, 하이햇 반 박, 2마디마다 크래시. 박 0.5초."""
    rng, n = np.random.default_rng(seed), int(sec * sr)
    t = np.arange(int(0.6 * sr)) / sr
    sounds = {"kick": np.sin(2 * np.pi * (50 * t + 3 * (1 - np.exp(-t * 40)))) * np.exp(-t * 14) * .8,
              "snare": (rng.normal(size=len(t)) * .25 + .3 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 22),
              "hh": np.diff(rng.normal(size=len(t) + 1)) * .12 * np.exp(-t * 60),
              "cymbal": np.diff(rng.normal(size=len(t) + 1)) * .2 * np.exp(-t * 4)}
    times = {"kick": np.arange(0, sec, 1.0), "snare": np.arange(.5, sec, 1.0), "hh": np.arange(0, sec, .25), "cymbal": np.arange(0, sec, 4.0)}
    parts = {}
    for k, ts in times.items():
        x = np.zeros(n)
        for s in ts:
            a = int(round(s * sr))
            m = min(len(t), n - a)
            x[a:a + m] += sounds[k][:m]
        parts[k] = x.astype(np.float32)
    return parts, times


def test_peaks():
    """봉우리: 앞 0.1초 평균보다 크고 문턱을 넘는 가장 큰 칸, 0.02초 안의 봉우리는 하나로."""
    a = np.zeros(300, np.float32)
    a[[50, 51, 120, 200]] = [.6, .9, .4, .1]
    assert M.peaks(a, .22) == [0.51, 1.2] and M.peaks(a, .5) == [0.51] and M.peaks(np.zeros(0), .2) == []
    assert M._filterbank().shape == (84, 1024) and np.allclose(M._filterbank().sum(1), 1)


def test_same_as_package():
    """옮긴 계산이 원본 패키지와 스펙트럼·출력·타점이 모두 같다(44.1kHz와 48kHz)."""
    try:
        import adtof_pytorch as A
        import soundfile as sf
        import torch
        M.load()
    except (ImportError, M.Unavailable) as e:
        print(f"  건너뜀: {e}")
        return
    parts, _ = kit()
    x = sum(parts.values())
    for sr in (44100, 48000):
        y = x if sr == SR else __import__("librosa").resample(x, orig_sr=SR, target_sr=sr)
        path = TMP / f"kit{sr}.wav"
        sf.write(str(path), np.stack([y, y * .5], 1), sr, subtype="FLOAT")
        mono = sf.read(str(path), dtype="float32", always_2d=True)[0].mean(1)
        ref = A.load_audio_for_model(str(path))
        assert np.array_equal(ref[0, :, :, 0].numpy(), M.spectrogram(mono, sr)), "스펙트럼"
        net = A.create_frame_rnn_model(A.calculate_n_bins())
        A.load_pytorch_weights(net, A.get_default_weights_path(), strict=True)
        with torch.no_grad():
            act = net.eval()(ref).numpy()
        assert np.abs(act[0] - M.activations(mono, sr)).max() < 1e-5, "모델 출력"
        want = A.PeakPicker(thresholds=A.FRAME_RNN_THRESHOLDS, fps=100).pick(act, labels=A.LABELS_5)[0]
        got = M.hear(mono, sr)
        assert [want[p] for p in A.LABELS_5] == [got[k] for k in M.NAMES], "타점"
        print(f"  {sr}Hz: 타점 {sum(map(len, got.values()))}개 모두 같음")


def folder(name, parts, stems_as="wav", split=(), raw=("kick", "snare", "hh", "toms")):
    """드럼 트랙(원래 크기 wav 또는 절반 크기 raw flac)과 원자료(절반 크기)를 갖춘 작업 폴더."""
    d = TMP / name
    drum = sum(v for k, v in parts.items() if k not in split)
    if stems_as == "wav":
        stems = {"drums": str(save_audio(np.stack([drum, drum]), SR, d / "stems" / "drums.wav", "float"))}
    else:
        stems = {"drums": str(save_audio(np.stack([drum, drum]) * D.RAW_GAIN, SR, d / "stems" / "raw" / "drums.flac", "flac"))}
    for k in raw:
        x = parts.get(k, np.zeros_like(drum))
        save_audio(np.stack([x, x]) * D.RAW_GAIN, SR, d / "stems" / "raw" / f"{k}.flac", "flac")
    for k in split:
        stems[k] = str(save_audio(np.stack([parts[k], parts[k]]), SR, d / "stems" / f"{k}.wav", "float"))
    return d, stems


def fake(times, seen):
    """모델 대신: 받은 소리를 적어 두고 정해 둔 시각을 낸다."""
    def hear(x, sr, model_dir=None):
        seen.append((float(np.abs(x).max()), sr))
        return {k: list(times.get(k, [])) for k in M.NAMES}
    return hear


def test_hits_in():
    """드럼 트랙을 원래 크기로 넣고, 다섯 갈래를 음표로(심벌 49), 세기는 0~1, 따로 꺼낸 갈래는 그 트랙에서 찾는다."""
    parts, times = kit()
    seen, real = [], M.hear
    M.hear = fake({k: [round(float(t), 3) for t in v] for k, v in times.items()}, seen)
    try:
        peak = float(np.abs(sum(parts.values())).max())
        for how in ("wav", "flac"):
            d, stems = folder(f"in_{how}", parts, how)
            seen.clear()
            notes = D.hits_in(stems)
            assert len(seen) == 1 and abs(seen[0][0] - peak) < 2e-3 * peak, (how, seen, peak)  # raw FLAC도 절반 크기로 넣지 않는다
            by = {p: sorted(n["s"] for n in notes if n["p"] == p) for p in (36, 38, 42, 45, 49)}
            assert by[49] == [0.0, 4.0] and len(by[36]) == 8 and len(by[38]) == 8 and len(by[42]) == 32 and not by[45], {p: len(v) for p, v in by.items()}
            assert all(0.05 <= n["v"] <= 1 and n["e"] > n["s"] and n["t"] == "drums" for n in notes)
        # 킥을 따로 꺼낸 구성: 드럼 트랙(킥 없음)에서 찾은 킥은 버리고, 킥 트랙에서 예전 방법으로 찾는다
        d, stems = folder("split", parts, split=("kick",))
        notes = D.hits_in(stems)
        assert not [n for n in notes if n["t"] == "drums" and n["p"] == 36]
        kicks = sorted(n["s"] for n in notes if n["t"] == "kick")
        assert len(kicks) >= 7 and all(min(abs(a - b) for b in times["kick"]) < .03 for a in kicks), kicks  # 예전 방법은 곡 첫 칸의 타격을 못 본다
        assert [n["s"] for n in notes if n["t"] == "drums" and n["p"] == 49] == [0.0, 4.0]
    finally:
        M.hear = real


def test_hh_check():
    """하이햇 거르기(기본은 끔, 재기용): 켜면 하이햇 원자료가 조용한 자리의 하이햇은 버린다. 끄면 남는다. 무음이라 남기지 않았으면 모두 버린다."""
    parts, times = kit()
    ghost = [0.1, 0.35, 2.6]  # 하이햇이 없는 자리(킥·스네어만 울리거나 아무것도 없는 곳)
    want = {"hh": [float(t) for t in times["hh"]] + ghost, "kick": [0.0]}
    seen, real = [], M.hear
    M.hear = fake(want, seen)
    try:
        quiet = dict(parts, hh=np.zeros_like(parts["hh"]))
        quiet["hh"][:] = 0
        d, stems = folder("hh", parts)
        assert len([n for n in D.hits_in(stems) if n["p"] == 42]) == len(want["hh"])  # 기본: 거르지 않는다
        os.environ["TRACKTOOL_HH_CHECK"] = "1"
        hh = sorted(round(n["s"] - n["late"], 3) for n in D.hits_in(stems) if n["p"] == 42)
        assert hh == sorted(round(float(t), 3) for t in times["hh"]), hh  # 정말 친 것은 모두 남고 지어낸 것은 빠진다
        # PR 43 전에 나눈 작업(raw/hits 폴더가 없음): 들리는 하이햇의 원자료도 지웠으므로 없다고 단정하지 않는다
        d, stems = folder("hh_old", parts, raw=("kick", "snare", "toms"))
        assert len([n for n in D.hits_in(stems) if n["p"] == 42]) == len(want["hh"])
        # raw/hits 폴더가 있는데 거기에도 하이햇이 없으면 무음이었던 것: 모두 없는 하이햇
        d, stems = folder("hh_gone", parts, raw=("kick", "snare", "toms"))
        (d / "stems" / "raw" / "hits").mkdir()
        assert not [n for n in D.hits_in(stems) if n["p"] == 42]
        # 원자료가 하나도 없으면 알 길이 없어 거르지 않는다
        d, stems = folder("hh_unknown", parts, raw=())
        assert len([n for n in D.hits_in(stems) if n["p"] == 42]) == len(want["hh"])
        # PR 43의 raw/hits/hh.flac도 본다
        d, stems = folder("hh_hits", parts, raw=("kick", "snare", "toms"))
        x = parts["hh"]
        save_audio(np.stack([x, x]) * D.RAW_GAIN, SR, d / "stems" / "raw" / "hits" / "hh.flac", "flac")
        assert len([n for n in D.hits_in(stems) if n["p"] == 42]) == len(times["hh"])
    finally:
        M.hear = real
        os.environ.pop("TRACKTOOL_HH_CHECK", None)


def test_fallback():
    """모델을 못 쓰면 예전 방법으로 찾고 까닭을 알린다."""
    parts, times = kit()
    d, stems = folder("fallback", parts)
    os.environ["TRACKTOOL_BASIC_HITS"] = "1"
    try:
        why = []
        notes = D.hits_in(stems, None, why)
        assert why and "TRACKTOOL_BASIC_HITS" in why[0]
        assert {n["p"] for n in notes} <= {36, 38, 42, 45} and len([n for n in notes if n["p"] == 36]) >= 6
    finally:
        del os.environ["TRACKTOOL_BASIC_HITS"]
    real = M.hear

    def broken(*a, **k):
        raise M.Unavailable("드럼 타점 모델을 받지 못했어요.")
    M.hear = broken
    try:
        why = []
        assert D.hits_in(stems, None, why) and why == ["드럼 타점 모델을 받지 못했어요."]
    finally:
        M.hear = real


def test_cymbal_passes():
    """심벌(49)이 옮기기·지우기·새 타격·소리 바꾸기·악보·MIDI를 오류 없이 지나간다."""
    from tracktool import notation, sounds
    from tracktool.notes import write_notes
    parts, times = kit()
    real = M.hear
    M.hear = fake({k: [round(float(t), 3) for t in v] for k, v in times.items()}, [])
    try:
        d, stems = folder("cym", parts)
        notes = D.hits_in(stems)
    finally:
        M.hear = real
    S._save({"notes": notes, "maybe": [], "peaks": {"drums": [1]}, "seconds": 8, "beats": [i * .5 for i in range(17)], "bar": 0, "chords": [],
             "easy": [], "tracks": ["drums"], "hits": 1}, stems, d)
    x = load_audio(stems["drums"])[0]
    cym = [i for i, n in enumerate(notes) if n["p"] == 49]
    moved = [dict(n) for n in notes]
    y = D.edit_hits(stems, d, "drums", x, SR, moved, {cym[0]: {**notes[cym[0]], "s": 0.5, "e": 0.62}, cym[1]: None})
    assert y.shape == x.shape and moved[cym[0]]["s"] == 0.5 and moved[cym[0]].get("w")
    y, new = D.new_hit(stems, d, "drums", x, SR, notes, 6.0, 49)
    assert new["p"] == 49 and y.shape == x.shape
    key = sounds.keep(d, save_audio(np.stack([parts["snare"][SR // 2:SR // 2 + SR // 3]] * 2), SR, TMP / "files" / "s.wav", "float"))
    y = sounds.dress(stems, d, "drums", x, SR, [dict(n) for n in notes], {38: key})
    assert y.shape == x.shape
    score = S.load_score(stems, d)
    xml = notation.score_to_musicxml(score)
    assert not notation.check(xml) and "Crash Cymbal 1" in xml
    mid = next(p for p in write_notes(S.notes_by_track(score), d / "midi", 120) if p.suffix == ".mid")
    import mido
    assert 49 in {m.note for m in mido.MidiFile(str(mid)) if m.type == "note_on"}
    assert D.NAMES[49] == "심벌" and D.PART[49] == "cymbal"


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
