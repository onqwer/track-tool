"""N2: 화음 모델(SheetSage2)이 화음과 함께 듣고 내는 조를 버리지 않고 score.json과 악보에 쓰는지(클라우드, 2027-01-01).
python tests/test_model_key.py   (5초 안. 모델은 받지 않고 가짜 모델로 본다)

PC의 판정(CLOUD_TASKS.md, PR 27 줄): 사람이 확인한 MIDI 29곡에서 지금 방법 65.5%, SheetSage2의 조 86.2%. 그런데 악보는
score["key"]를 읽는데 아무도 넣지 않아, 음 분포로 어림한 조표가 쓰였다."""
import sys
import traceback
from pathlib import Path

import numpy as np

import os  # noqa: E402
os.environ.setdefault("TRACKTOOL_BASIC_HITS", "1")  # 드럼 타점 모델(ADTOF)은 test_adtof가 본다. 여기서는 예전 방법의 값을 잰다
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import chord_ai as C, notation, score as S  # noqa: E402

# 곡의 조: 0~50초 F major, 50~60초 D minor, 60~75초 F major → 전체는 F major(65초)
TRUE_KEYS = [(0, 50, "F:major"), (50, 60, "D:minor"), (60, 75, "F:major")]


class Fake:
    """창의 시작 시각은 소리 첫 값에 적어 둔다(test_chord_ai와 같은 방법). 화음은 2초마다 F·Dm, 조는 TRUE_KEYS."""
    keys = TRUE_KEYS

    def transcribe(self, y, sampling_rate, output_dir, dtype, prompts, overlap_seconds, lookahead_seconds):
        at, sec = float(y[0]) * 1000, len(y) / sampling_rate
        d = Path(output_dir)
        rows = [(max(2 * i - at, 0), min(2 * i + 2 - at, sec), ("F:maj", "D:min")[i % 2]) for i in range(int(at // 2), int((at + sec) / 2) + 1)]
        (d / "chord.lab").write_text("".join(f"{a:.3f}\t{b:.3f}\t{n}\n" for a, b, n in rows if b > a))
        ks = [(max(a - at, 0), min(b - at, sec), n) for a, b, n in self.keys if b > at and a < at + sec]
        (d / "key.lab").write_text("".join(f"{a:.3f}\t{b:.3f}\t{n}\n" for a, b, n in ks if b > a))
        for k in ("beat", "downbeat"):
            (d / f"{k}.lab").write_text("")


class NoKey(Fake):
    keys = [(0, 75, "N")]


def song(sec):
    return (np.arange(int(sec * C.SR)) / C.SR / 1000).astype("f8")


def hear(model, sec=75.0):
    real, C.resample = C.resample, lambda y, sr: y
    try:
        return C.hear(song(sec), C.SR, model=model)
    finally:
        C.resample = real


def test_names():
    assert C.key_name("F:major") == "F major" and C.key_name("D:minor") == "D minor" and C.key_name("Bb:maj") == "Bb major"
    assert C.key_name("C#:min") == "C# minor" and C.key_name("Eb") == "Eb major"
    assert C.key_name("N") is None and C.key_name("X:dorian") is None and C.key_name("F:dorian") is None
    for n in ("F major", "D minor", "Bb major", "C# minor", "Eb major"):
        assert notation.parse_key(n) is not None, n
    assert notation.parse_key("F major") == (-1, "major") and notation.parse_key("D minor") == (-1, "minor")
    print("통과 test_names: 모델 이름 → parse_key가 읽는 이름, 조 없음·모르는 조는 뺌")


def test_saved():
    """창을 이어 붙여도 조 구간이 한 줄씩이고, 곡 전체의 조는 시간의 합이 가장 긴 조다."""
    got = hear(Fake())
    ks = got["keys"]
    assert [k["n"] for k in ks] == ["F major", "D minor", "F major"], ks
    assert abs(ks[0]["s"]) < .01 and abs(ks[1]["s"] - 50) < .01 and abs(ks[2]["s"] - 60) < .01 and abs(ks[-1]["e"] - 75) < .01, ks
    f = S.key_fields(ks)
    assert f == {"key": "F major", "keys": ks}, f
    assert C.main_key([{"s": 0, "e": 10, "n": "D minor"}, {"s": 10, "e": 20, "n": "F major"}]) == "D minor", "같으면 먼저 나온 조"
    print(f"통과 test_saved: 조 구간 {len(ks)}개, 곡 전체 {f['key']}")


def test_chords_same():
    """조가 늘어도 화음 결과는 그대로다."""
    real, C.resample = C.resample, lambda y, sr: y
    try:
        assert C.hear(song(75.0), C.SR, model=Fake())["chords"] == C.find(song(75.0), C.SR, model=Fake()) == C.tidy(C.listen(Fake(), song(75.0))["chord"])
    finally:
        C.resample = real
    print("통과 test_chords_same: find와 hear의 화음이 같고, 예전 방법(tidy(listen))과도 같음")


def test_no_key():
    """조가 없거나 모델이 없으면 key를 넣지 않는다(지금처럼 음 분포로 어림)."""
    assert hear(NoKey())["keys"] == [] and S.key_fields([]) == {}
    assert C.hear(np.zeros(48000), 24000) == {"chords": [], "keys": []}
    import os
    os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"
    try:
        C.hear(np.ones(48000) * .1, 24000)
        raise AssertionError("모델이 꺼져 있으면 ChordsUnavailable이어야 build_score가 기본 방법을 쓴다")
    except C.ChordsUnavailable:
        pass
    finally:
        del os.environ["TRACKTOOL_BASIC_CHORDS"]
    print("통과 test_no_key: 조 없음·모델 없음이면 key를 넣지 않음")


def test_to_staff():
    """저장한 조가 악보의 조표까지 간다. 음은 C 장조처럼 보이게(F 장조의 B♭ 없이) 넣어, 어림하면 다른 조가 나오게 한다."""
    beats = [i * 0.5 for i in range(33)]
    notes = [{"t": "piano", "s": i * 0.5, "e": i * 0.5 + 0.45, "p": p, "v": 0.8} for i, p in enumerate([60, 62, 64, 65, 67, 69, 71, 72] * 4)]
    guess = notation.build(notes, beats, 0, 4, ["piano"])["key"]
    model = notation.build(notes, beats, 0, 4, ["piano"], key=S.key_fields(hear(Fake())["keys"]).get("key"))["key"]
    assert tuple(model) == (-1, "major") and tuple(guess) != (-1, "major"), (guess, model)
    old = notation.build(notes, beats, 0, 4, ["piano"], key={}.get("key"))["key"]  # 예전 score.json(조 없음)
    assert old == guess
    print(f"통과 test_to_staff: 조표 {tuple(model)} (어림했으면 {tuple(guess)}), 예전 노트는 예전과 같음")


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
            except Exception:
                bad += 1
                print("실패", name)
                traceback.print_exc()
    print("모든 테스트 통과" if not bad else f"{bad}개 실패")
    sys.exit(1 if bad else 0)
