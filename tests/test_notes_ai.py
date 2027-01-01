"""두 번째 귀(MuScriptor)의 답을 합치는 규칙과, 모델이 없거나 실패할 때. 모델은 부르지 않는다."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["TRACKTOOL_BASIC_CHORDS"] = "1"

from tracktool import notes_ai as A, score as S  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402

F = lambda s, e, p: .5  # noqa: E731


def test_rules():
    app, raw = [(1.08, 1.5, 40, .9), (3., 3.4, 43, .8)], [(1.08, 1.5, 40, .7), (2.02, 2.4, 45, .6), (5., 5.2, 50, .4)]
    ear = [(1.04, 1.3, 40), (2., 2.3, 45), (4., 4.5, 47)]
    # 베이스: 시작은 MuScriptor, 끝과 세기는 앱이 들었으면 앱. 앱만 들은 음은 뺀다
    assert A.combine("bass-copy1", app, raw, ear, F) == [(1.04, 1.5, 40, .9), (2., 2.3, 45, .5), (4., 4.5, 47, .5)]
    assert [n[:3] for n in A.combine("bowed_strings", app, raw, ear, F)] == ear
    # 다른 악기: 앱의 음 + 앱이 버렸지만 둘이 들은 음. 혼자 들은 음(47, 50)은 넣지 않는다
    assert [n[2] for n in A.combine("guitar", app, raw, ear, F)] == [40, 45, 43]
    assert A.combine("piano", app, raw, [], F) == app and A.combine("piano", [], raw, [], F) == []
    # 더한 음이 같은 높이의 다음 음을 덮지 않는다
    got = A.combine("guitar", [(2., 3., 60, .5)], [(1., 2.6, 60, .5)], [(1., 1.5, 60)], F)
    assert got == [(1., 2., 60, .5), (2., 3., 60, .5)]


def test_names():
    assert [A.base(x) for x in ("synth-2", "other-ai-piano", "brass-pick", "double-bass", "other-ai-french-horn", "strings-copy12")] == \
        ["synth", "piano", "brass", "double-bass", "french-horn", "strings"]
    assert A.pair([(1., 1, 60), (1.02, 1, 60)], [(1.01, 1, 60)]) == [0, None]


def test_build():
    """노트 만들기가 두 번째 귀를 쓰고, 실패하면 앱의 답으로 끝까지 가며, 쓸 수 없는 PC에서는 예전 노트를 다시 만들지 않는다."""
    d, sr = Path(tempfile.mkdtemp()), 44100
    t = np.arange(sr * 6) / sr
    tone = lambda f: sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 6)) * np.exp(-3 * (t % 1)) * .2  # noqa: E731
    st = {k: str(save_audio(np.stack([tone(f)] * 2).astype("f4"), sr, d / "stems" / f"{k}.wav", "float")) for k, f in (("bass", 82.4), ("vocals", 330))}
    first = S.build_score(st, d)
    assert first["ear"] == S.EAR and first["notes_by"] == "기본" and S.old_ear(st, d) == ""
    keep, asked = (A.ready, A.listen), []
    A.ready = lambda: True
    try:
        assert S.old_ear(st, d) == "fresh"
        A.listen = lambda paths, progress=None: asked.append(list(paths)) or {k: [(i + .01, i + .5, 40) for i in range(6)] for k in paths}
        s = S.build_score(st, d)
        assert asked == [["bass"]] and s["ear"] == 3 and s["notes_by"] == "MuScriptor" and S.old_ear(st, d) == ""
        assert [n["s"] for n in s["notes"] if n["t"] == "bass"] == [i + .01 for i in range(6)]
        voice = lambda x: [n for n in x["notes"] if n["t"] == "vocals"]  # noqa: E731
        assert voice(s) == voice(first)

        def broken(paths, progress=None):
            raise A.EarUnavailable("그래픽카드 메모리가 부족해요.")
        A.listen = broken
        s = S.build_score(st, d)
        assert s["notes"] == first["notes"] and s["notes_by"].startswith("기본: ")
    finally:
        A.ready, A.listen = keep
    assert not A.ready() and S.old_ear(st, d) == ""


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("통과:", name)
