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
        assert S.old_ear(st, d) == "edited"  # 오래 걸리므로 열 때 저절로 만들지 않고 알려만 준다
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


def test_side_by_side():
    """여러 줄로 나란히 들어도 만든 쪽의 transcribe와 답이 같다(작은 가짜 모델). muscriptor가 없으면 건너뛴다."""
    try:
        import torch
        from muscriptor import transcription_model as T
        from muscriptor.events import NoteEndEvent
    except ImportError:
        print("  muscriptor 없음: 건너뜀")
        return
    torch.manual_seed(5)
    net = T._build_model(torch.device("cpu"), T._ModelConfig(dim=64, num_heads=4, num_layers=2, card=1395)).eval()
    tok = T.MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
    for p in net.parameters():
        torch.nn.init.normal_(p, 0, .25)
    may = torch.full((1395,), -1e9)   # 아무렇게나 정한 값으로도 음표가 나오게 낼 수 있는 답을 줄인다
    for i, e in enumerate(tok._vocab):
        if e.type in ("tie", "velocity") or e.type == "program" and e.value in (0, 32, 56) or e.type == "pitch" and 40 <= e.value < 52 or e.type == "shift" and e.value % 70 == 1:
            may[i] = 0
    may[tok.eos_id] = 0
    last = net.linear

    class Few(torch.nn.Module):
        def forward(self, x):
            y = last(x)
            return (y - y.mean(-1, keepdim=True)) / y.std(-1, keepdim=True) + may
    net.linear = Few()
    model, real, long = T.TranscriptionModel(net, tok, torch.device("cpu")), net.generate, A.TOKENS
    net.generate = lambda *a, **k: real(*a, **{**k, "max_gen_len": 120})
    d, rng, paths, want = Path(tempfile.mkdtemp()), np.random.default_rng(0), {}, {}
    for i, (k, n) in enumerate({"bass": 33, "synth": 21, "brass": 12, "piano": 28}.items()):
        paths[k] = str(save_audio(np.stack([rng.normal(0, .1, 16000 * n) * np.sin(np.arange(16000 * n) / 16000 * (i + 1))] * 2).astype("f4"), 16000, d / f"{k}.wav", "float"))
        want[k] = sorted((float(e.start_event.start_time), float(e.end_time), e.start_event.pitch) for e in model.transcribe(paths[k], instruments=A.TOLD.get(k))
                         if isinstance(e, NoteEndEvent) and e.start_event.instrument != "drums" and 21 <= e.start_event.pitch <= 108)
    A.TOKENS = 120
    try:
        assert sum(map(len, want.values())) > 50
        for rows in (1, 3):
            seen = []
            assert A.hear(model, paths, rows, seen.append) == want and seen[-1] == 1
        # 한 트랙을 여러 줄로 나눠도 끝까지 듣는다
        y = rng.normal(0, .1, 16000 * 90) * np.sin(np.arange(16000 * 90) / 16000)
        k = {"bass": str(save_audio(np.stack([y] * 2).astype("f4"), 16000, d / "long.wav", "float"))}
        # 줄이 새로 시작하는 자리부터는 거기서 자른 소리를 따로 들은 것과 같다(네 줄: 0·4·9·13번째 5초에서 시작)
        four = A.hear(model, k, 4)["bass"]
        for a, b in ((0, 4), (4, 9), (9, 13), (13, 18)):
            part = {"bass": str(save_audio(np.stack([y[a * 80000:b * 80000]] * 2).astype("f4"), 16000, d / f"{a}.wav", "float"))}
            alone = {(round(s + a * 5, 2), p) for s, _, p in A.hear(model, part, 1)["bass"]}
            assert alone == {(round(s, 2), p) for s, _, p in four if a * 5 <= s < b * 5}, (a, b, len(alone))
    finally:
        A.TOKENS = long


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("통과:", name)
