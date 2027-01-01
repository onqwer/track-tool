"""음표 분석(실제 Basic Pitch 모델), 유사 샘플 검색·추천(학습 안 된 작은 CLAP 모델로 코드 경로),
DAWproject 내보내기 구조 점검 테스트.   python tests/test_extras.py"""
import json
import os
import sys
import atexit
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"  # 화음 모델은 test_chord_ai가 본다

os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.dawproject import check_dawproject, export_dawproject  # noqa: E402
from tracktool.edit import EditOptions, Session, TrackSettings  # noqa: E402
from tracktool.notes import NotesUnavailable, transcribe  # noqa: E402
from tracktool.score import build_score, load_score, move_notes, notes_by_track  # noqa: E402
from tracktool.samples import (ClapEmbedder, bpm_match, build_index, key_match, load_index,  # noqa: E402
                               recommend, search)

SR = 44100


def tone(freqs, sec, sr=SR, step=0.5):
    t = np.arange(int(sr * step)) / sr
    out = np.concatenate([0.3 * np.sin(2 * np.pi * f * t) * np.exp(-t * 3) for f in freqs])
    return np.stack([out, out])[:, : int(sr * sec)]


def run():
    tmp = Path(tempfile.mkdtemp(prefix="tracktool_extra_"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # 시험 결과가 디스크에 쌓이지 않게
    # 1) 음표 분석: A3 C4 E4 G4 A4 순서
    mel = tmp / "melody.wav"
    save_audio(tone([220.0, 261.63, 329.63, 392.0, 440.0] * 2, 5.0), SR, mel, "wav")
    try:
        r = transcribe(mel, tmp / "notes", bpm=120)
        got = [p for _, _, p, _ in r["notes"]]
        print(r["summary"].splitlines()[3:6])
        assert {57, 60, 64, 67, 69} <= set(got), got
        assert r["midi"].stat().st_size > 50 and r["png"].exists()
        notes = r["notes"]
    except NotesUnavailable:
        print("Basic Pitch 미설치 → 음표 분석 건너뜀 (install_extra.bat)")
        notes = [(0.0, 0.5, 57, 0.8), (0.5, 1.0, 60, 0.7), (1.5, 2.0, 64, 0.7)]

    # 1-2) 노트 보기: 자료 만들기 → 음표 하나를 다른 트랙으로 옮기기
    d = tmp / "song"
    tt = np.arange(SR * 8) / SR
    note = lambda f, a, b: 0.25 * np.sin(2 * np.pi * f * tt) * ((tt >= a) & (tt < b)) * np.exp(-np.maximum(tt - a, 0))  # noqa: E731
    lead, stray = sum(note(f, i, i + 0.9) for i, f in enumerate([440.0, 523.25, 659.25, 523.25] * 2)), note(1046.5, 2, 2.9)
    low = sum(note(f, i * 2, i * 2 + 1.9) for i, f in enumerate([220.0, 174.61, 130.81, 196.0]))
    song = {"synth": lead, "bass": low + stray, "drums": 0.2 * np.sin(2 * np.pi * 60 * tt) * np.exp(-(tt % 0.5) * 25)}
    paths = {k: str(save_audio(np.stack([v, v]), SR, d / "stems" / f"{k}.wav", "float")) for k, v in song.items()}
    try:
        s = build_score(paths, d)
        assert load_score(paths, d) == s and list(d.glob("score_mix.*.mp3")) and not notes_by_track(s).get("drums")
        pick = [i for i, n in enumerate(s["notes"]) if n["t"] == "bass" and n["p"] == 84 and abs(n["s"] - 2) < 0.1]
        assert pick, s["notes"]
        s2, changed = move_notes(paths, d, pick, "synth")
        assert changed == {"synth", "bass"} and s2["notes"][pick[0]]["t"] == "synth" and load_score(paths, d) == s2
        now = {k: load_audio(p)[0][0] for k, p in paths.items()}
        assert np.abs(now["synth"] + now["bass"] - lead - low - stray).max() < 1e-4  # 합은 그대로
        left = np.sum((now["bass"] - low) ** 2) / np.sum(stray ** 2)
        assert left < 0.1 and np.sum((now["synth"] - lead - stray) ** 2) / np.sum(stray ** 2) < 0.1, left
        for bad in (([], "synth"), (pick, "synth"), ([0], "없음")):
            try:
                move_notes(paths, d, *bad)
            except ValueError:
                continue
            raise AssertionError(bad)
        from tracktool import app
        from tracktool.score import EAR, FILE, old_ear
        st = {"dir": str(d), "stems": paths}
        def older():  # 예전 방식으로 찾은 노트처럼 만든다
            x = json.loads((d / FILE).read_text(encoding="utf-8"))
            del x["ear"]
            (d / FILE).write_text(json.dumps(x), encoding="utf-8")
        older()
        assert old_ear(paths, d) == "edited"
        app.do_score(st)  # 고친 노트는 저절로 바꾸지 않는다
        assert "ear" not in load_score(paths, d) and load_score(paths, d)["notes"] == s2["notes"]
        gone, _ = move_notes(paths, d, pick, None)  # 지우기
        after = load_audio(paths["synth"])[0][0]
        assert len(gone["notes"]) == len(s["notes"]) - 1 and np.sum((after - lead) ** 2) / np.sum(stray ** 2) < 0.1
        app.do_score(st, again=True)  # 직접 누르면 처음부터 다시 찾는다
        assert old_ear(paths, d) == "" and load_score(paths, d)["ear"] == EAR and not any(n["p"] == 84 for n in load_score(paths, d)["notes"])
        older()
        assert old_ear(paths, d) == "fresh"
        app.do_score(st)  # 고친 적이 없으면 열 때 새 방식으로 바뀐다
        assert load_score(paths, d)["ear"] == EAR
        print(f"노트 보기: 음표 {len(s['notes'])}개, 화음 {[c['n'] for c in s['easy']]}, 옮기고 남은 소리 {left:.1%}")
    except NotesUnavailable:
        print("Basic Pitch 미설치 → 노트 보기 건너뜀")

    # 2) 샘플 색인·검색·추천 (작은 시험 CLAP 모델: 결과 품질이 아니라 코드 경로 검증)
    from transformers import ClapAudioConfig, ClapConfig, ClapFeatureExtractor, ClapModel, ClapTextConfig
    cfg = ClapConfig(text_config=ClapTextConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                                intermediate_size=64, vocab_size=100, projection_dim=16).to_dict(),
                     audio_config=ClapAudioConfig(depths=[1, 1, 1, 1], num_attention_heads=[1, 1, 1, 1],
                                                  patch_embeds_hidden_size=16, hidden_size=128,
                                                  projection_dim=16).to_dict(), projection_dim=16)
    emb = ClapEmbedder(model=ClapModel(cfg), processor=ClapFeatureExtractor(truncation="rand_trunc"))
    sd = tmp / "samples"
    t = np.arange(int(SR * 4)) / SR
    kick = np.zeros_like(t)
    for k in np.arange(0, 4, 0.5):
        i = int(k * SR); n = int(0.12 * SR); tt = np.arange(n) / SR
        kick[i:i + n] += np.sin(2 * np.pi * (50 + 90 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 20)
    save_audio(np.stack([kick, kick]) * 0.6, SR, sd / "Drums" / "kick_loop_120.wav", "wav")
    save_audio(tone([220.0, 261.63, 329.63, 392.0] * 2, 4.0), SR, sd / "Keys" / "piano_Am_120.wav", "wav")
    save_audio(tone([440.0], 0.5), SR, sd / "pluck_oneshot.wav", "wav")
    save_audio(tone([155.56, 185.0, 233.08] * 3, 4.0), SR, sd / "pad_Ebm.wav", "wav")
    infos, vecs = build_index(sd, tmp / "out", embedder=emb)
    print("색인:", [(i.name, i.role, i.role_by, i.kind, i.bpm, i.key) for i in infos])
    assert len(infos) == 4 and vecs.shape == (4, 16)
    roles = {i.name: i.role for i in infos}
    assert roles["kick_loop_120.wav"] == "drums" and roles["piano_Am_120.wav"] == "keys" and roles["pad_Ebm.wav"] == "pad"
    infos2, _ = build_index(sd, tmp / "out", embedder=emb)  # 다시 해도 바뀐 파일만 계산
    assert [i.path for i in infos2] == [i.path for i in infos]
    li, lv = load_index(sd, tmp / "out")
    res = search(sd / "Keys" / "piano_Am_120.wav", li, lv, embedder=emb, top_n=2)
    assert res[0][0].name == "piano_Am_120.wav" and res[0][1] > 0.99, res  # 자기 자신이 1등
    print("검색 1등:", res[0][0].name, f"{res[0][1]:.3f}")
    assert key_match("A 단조", "C 장조")[0] == 0.85 and key_match("A 단조", "A 단조")[0] == 1.0
    assert bpm_match(120, 60, "loop")[0] == 1.0 and bpm_match(120, 97, "loop")[0] == 0.0
    recs = recommend(120, "A 단조", {"drums", "bass", "vocals"}, li, lv, song_clip=mel, embedder=emb)
    for c in recs[:4]:
        print(f"  추천 {c['sample'].name:22s} {c['score']:.2f}  {c['reason']}")
    names = [c["sample"].name for c in recs]
    assert names.index("piano_Am_120.wav") < names.index("pad_Ebm.wav"), "키가 맞는 건반이 다른 키 패드보다 앞"

    # 3) DAWproject
    stems = {}
    for k, f in {"vocals": 440, "bass": 55, "drums": None}.items():
        a = tone([f], 6.0, step=6.0) if f else np.stack([kick[: SR * 4]] * 2)
        stems[k] = save_audio(a, SR, tmp / "stems" / f"{k}.wav", "float")
    sess = Session(stems, {"vocals": TrackSettings(gain_db=-6, pan=-0.5, mute=True),
                           "bass": TrackSettings(gain_db=3, solo=True)})
    dp = export_dawproject(sess, tmp / "song.dawproject", EditOptions(start_sec=1, end_sec=4), bpm=118.5,
                           notes={"vocals": notes}, title="시험 곡")
    probs = check_dawproject(dp)
    assert not probs, probs
    with zipfile.ZipFile(dp) as z:
        names = z.namelist()
        root = ET.fromstring(z.read("project.xml"))
    print("DAWproject 파일:", names)
    tr = {t.get("name"): t for t in root.iter("Track")}
    assert set(tr) == {"vocals", "bass", "drums", "vocals (MIDI)", "Master"}
    v = tr["vocals"].find("Channel")
    assert v.find("Mute").get("value") == "true" and abs(float(v.find("Pan").get("value")) - 0.25) < 1e-6
    assert abs(float(v.find("Volume").get("value")) - 10 ** (-6 / 20)) < 1e-5
    assert tr["bass"].find("Channel").get("solo") == "true"
    assert root.find("Transport/Tempo").get("value") == "118.500"
    clip_d = [float(c.get("duration")) for c in root.iter("Clip") if c.find("Audio") is not None]
    assert all(abs(d - 3.0) < 1e-3 for d in clip_d), clip_d  # 1~4초 구간
    print("DAWproject 구조 점검 통과 (트랙", len(tr), "개, 음표", len(list(root.iter("Note"))), "개)")
    check_play()
    print("\n모든 테스트 통과. 결과 폴더:", tmp)


def test_odd_audio():
    """96kHz·5.1채널·깨진 값·예약된 파일 이름도 소리를 잃거나 멈추지 않는다."""
    import soundfile as sf
    from tracktool.audio_io import load_audio, save_audio, to_stereo
    from tracktool.fetch import _safe
    from tracktool.player import write_mp3
    d = Path(tempfile.mkdtemp())
    t = np.arange(96000) / 96000
    x = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2).astype("f4")
    for p in (write_mp3(x, 96000, d / "a.mp3"), save_audio(x, 96000, d / "b.mp3", "mp3")):
        assert sf.info(p).samplerate == 48000 and abs(sf.info(p).duration - 1) < 0.1
    six = np.zeros((96000, 6), "f4")
    six[:, 2] = x[0]
    sf.write(d / "six.wav", six, 96000)
    assert np.abs(to_stereo(load_audio(d / "six.wav")[0])).max() > 0.2  # 가운데 채널의 보컬
    assert to_stereo(np.ones((4, 10), "f4") * .1).shape == (2, 10) and to_stereo(np.ones((3, 10), "f4")).max() <= 1
    x[0, 5] = np.nan
    sf.write(d / "nan.wav", x.T, 96000, subtype="FLOAT")
    assert np.isfinite(load_audio(d / "nan.wav")[0]).all()
    assert _safe("con") == "con_" and _safe("NUL.x") == "NUL.x_" and _safe("concert") == "concert"


def check_play():
    """음표를 악기로 연주하기(docs/LOGIC_PLAN.md 1단계 기준): 시작 시각 5ms, 음높이 5센트, 넘침·깨진 값 없음, 뽑은 소리가 내장 신스보다 원래에 가까움."""
    from tracktool.play import Sampled, Synth, SYNTHS, hz, perform, remake
    sr, notes = 44100, [(0.5 * i + 0.1, 0.5 * i + 0.52, p, .7) for i, p in enumerate((57, 60, 64, 69, 57, 62, 65, 69))]
    x = np.arange(int(4.5 * sr)) / sr
    src = np.zeros((2, len(x)), np.float32)
    for s, e, p, v in notes:  # 정답: 내장 신스와 다르게 만든 FM 소리
        on = (x >= s) & (x < e)
        u = x[on] - s
        src[:, on] += v * .4 * np.exp(-1.5 * u) * np.sin(2 * np.pi * hz(p) * u + 3 * np.exp(-4 * u) * np.sin(4 * np.pi * hz(p) * u)) * np.minimum(1, np.minimum(u, u[::-1]) / .003)
    own = Sampled(src, notes, sr)
    for name, voice in {**{k: Synth(k, sr) for k in SYNTHS}, "sample": own}.items():
        y = perform([(.25, 1.75, 57, .8)], 2.0, sr, voice).mean(0)
        assert np.isfinite(y).all() and abs(y[-1]) < 1e-6
        env = np.sqrt(np.convolve(y ** 2, np.ones(22) / 22, "same"))
        assert abs(np.argmax(env > env[:sr // 2].max() * .1) / sr - .25) < .005, name
        n = 1 << 18
        s = np.abs(np.fft.rfft(y * np.hanning(len(y)), n)) ** 2
        c = hz(57) * n / sr
        w = np.arange(int(c * .985), int(c * 1.015))
        assert abs(1200 * np.log2((w * s[w]).sum() / s[w].sum() / c)) < 5, name
    spec = lambda a: np.log10(np.abs(np.stack([np.fft.rfft(a.mean(0)[i:i + 2048] * np.hanning(2048)) for i in range(0, a.shape[1] - 2048, 1024)])) + 1e-3)  # noqa: E731
    far = {k: float(np.abs(spec(remake(src, notes, sr, k)) - spec(src)).mean()) for k in [*SYNTHS, "sample"]}
    assert min(far, key=far.get) == "sample", far
    assert all(np.abs(remake(src * 3, notes, sr, k)).max() <= 1.3 for k in ("saw", "sample"))
    for odd in ([], [(1, 1.01, 60, .5)], [(9, 10, 60, .5)], [(0, 4.4, 20, 1), (0, 4.4, 108, 1)]):
        assert np.isfinite(remake(src, odd, sr, "sample")).all() and np.isfinite(remake(src * 0, odd, sr, "pad")).all()
    assert not remake(src, [], sr, "sample").any() and np.abs(remake(src, notes[:1], sr, "pad")[:, int(1.5 * sr):]).max() < 1e-6  # 음표가 없으면 원래 소리도 없다
    print("악기로 연주하기 통과:", {k: round(v, 3) for k, v in far.items()})


def test_measure_split_drums():
    """재는 도구: 드럼이 여러 트랙으로 나뉘어 나와도 앱처럼 모두 보정하고, 잴 때는 더해서 정답 드럼과 견준다."""
    import measure_postsep as M
    d, sr = Path(tempfile.mkdtemp()), M.SR
    try:
        t, r = np.arange(sr * 8) / sr, np.random.default_rng(0)
        hit = lambda at: np.exp(-((t - at) % 1) * 30)  # noqa: E731
        est = {"drums": .2 * np.sin(2 * np.pi * 60 * t) * hit(0), "snare": .15 * r.standard_normal(len(t)) * hit(.5),
               "hh": .1 * r.standard_normal(len(t)) * hit(.25), "bowed_strings": .1 * np.sin(2 * np.pi * 440 * t)}
        est = {k: np.stack([y, y]).astype("f4") for k, y in est.items()}
        truth = {"drums": est["drums"] + est["snare"] + est["hh"], "strings": est["bowed_strings"]}
        (d / "truth").mkdir()
        for k, y in truth.items():
            save_audio(y, sr, d / "truth" / f"{k}.wav", "float")
        M.write_raw(est, sum(truth.values()), d / "stems")
        true, raw, keep, groups, missing = M.song_case(d)
        assert set(keep) == {"drums", "bowed_strings"} and not missing, (keep, missing)  # 세부 드럼은 드럼에 합쳐 둔다
        got = M.measure_song(true, raw, keep, groups, "raw")
        assert set(got) == set(truth) and all(m["SDR"] > 60 for m in got.values()), got
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("재는 도구 통과")


if __name__ == "__main__":
    run()
    test_odd_audio()
    test_measure_split_drums()
