"""'최고 품질' 분리 테스트 (실제 모델 없이, 인터넷 없이).
   python tests/test_fission.py
"""
import atexit
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tracktool import fission as fs, mega, plan as PL, separate as sep  # noqa: E402
from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from fake_model import FakeModel  # noqa: E402

SR = 44100


def band(x, lo, hi):
    hz = np.fft.rfftfreq(x.shape[-1], 1 / SR)
    return np.fft.irfft(np.fft.rfft(x) * ((hz >= lo) & (hz < hi)), n=x.shape[-1]).astype("f4")


class FakeFission:
    """주파수 대역으로만 나눈다. Mega 흉내(FakeModel)와 경계가 달라서 누가 찾은 트랙인지 알 수 있다."""
    names = list(fs.STEMS)
    CUTS = {"vocals": (380, 560), "drums": (600, 23000), "bass": (0, 120)}

    def separate_chunk(self, wav):
        return torch.from_numpy(np.stack([band(wav.numpy(), *self.CUTS[k]) for k in self.names]))


class Parts(FakeModel):
    """들은 소리에서 세부 악기까지 찾는 Mega 흉내. percussion은 드럼 안의 소리, piano는 나머지의 소리."""
    names = ["bass", "drums", "kick", "percussion", "lead-vocal", "vocal", "keys", "guitar"]
    CUTS = {"bass": (0, 100), "drums": (600, 23000), "kick": (600, 1200), "percussion": (4000, 23000), "lead-vocal": (380, 460),
            "vocal": (380, 600), "keys": (120, 250), "guitar": (250, 380)}

    def __init__(self):
        self.heard = []

    def separate_chunk(self, wav):
        self.heard.append(wav.numpy().copy())
        return torch.from_numpy(np.stack([band(wav.numpy(), *self.CUTS[k]) for k in self.names]))


def song(sec=22.0, voice=0.2):
    t = np.arange(int(SR * sec)) / SR
    hit = np.exp(-(t % 0.5) * 20)
    x = 0.3 * np.sin(2 * np.pi * 55 * t) + voice * np.sin(2 * np.pi * 420 * t) + voice * np.sin(2 * np.pi * 520 * t)
    x = x + 0.15 * np.sin(2 * np.pi * 180 * t) + 0.15 * np.sin(2 * np.pi * 300 * t)
    x = x + 0.3 * np.sin(2 * np.pi * 900 * t) * hit + 0.1 * np.sin(2 * np.pi * 6000 * t) * hit
    return np.stack([x, 0.8 * x]).astype("f4") * 0.6


def total(paths):
    return sum(load_audio(p)[0] for p in paths.values())


def far(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2) / np.mean(b ** 2)))


def check_listen():
    """곡을 잘라 듣고 이은 소리가 제자리에 있고 이음매가 없다."""
    class Same:
        names = ["x"]

        def separate_chunk(self, wav):
            assert wav.shape[-1] <= fs.CHUNK
            return wav[None]
    for n in (100, fs.CHUNK - 7, fs.CHUNK, 12 * SR, 12 * SR + 1, 2 * fs.CHUNK, 30 * SR + 77):
        x, seen = np.random.default_rng(n).standard_normal((2, n)).astype("f4"), []
        got = fs.listen(Same(), x, lambda f, left: seen.append((f, left)))["x"]
        assert got.shape == x.shape and np.abs(got - x).max() < 1e-5, n
        assert seen[-1][0] == 1 and all("남음" in s[1] or "끝남" in s[1] for s in seen)

    class Broken(Same):
        def separate_chunk(self, wav):
            return wav[None] * float("nan")
    try:
        fs.listen(Broken(), np.ones((2, 1000), "f4"))
        raise AssertionError("깨진 소리를 저장하면 안 된다")
    except mega.ModelError as e:
        assert "꼼꼼히" in str(e)


def check_model(tmp: Path):
    """실제와 같은 구조의 아주 작은 모델(학습 안 됨)로 계산 경로와 파일 읽기를 본다."""
    torch.manual_seed(0)
    enc = lambda: fs.Encoder(dim=128, depth=2, heads=4)  # noqa: E731
    one = lambda: fs.Separator(dim=64, heads=1, bands=16, small=16, small_heads=2, layers=3, depth=2)  # noqa: E731
    m = fs.Fission(enc().eval(), {k: one().eval() for k in fs.STEMS})
    y = m.separate_chunk(torch.randn(2, 30000))
    assert y.shape == (3, 2, 30000) and torch.isfinite(y).all()
    # 큰 계산을 나눠 해도 값이 같다
    b, rot, x = m.separators["bass"].layers[0].time, fs._polar(torch.randn(20, 32)), torch.randn(150, 20, 64)
    s, z = m.separators["bass"].encoder.attention, torch.randn(1, 300, fs.FREQS, 16)
    with torch.no_grad():
        assert torch.allclose(b(x, rot), b._part(x, rot), atol=1e-5) and torch.allclose(s(z), s._part(z), atol=1e-5)

    p = tmp / "m.pt"
    torch.save(m.separators["bass"].state_dict(), p)
    back = fs._build(one, p, "cpu", torch.float32)
    assert all(torch.equal(a, b) for a, b in zip(back.state_dict().values(), m.separators["bass"].state_dict().values()))
    p2 = tmp / "bad.pt"
    p2.write_bytes(b"not a model")
    for path in (p2, tmp / "m.pt"):
        try:
            fs._build(enc, path, "cpu", torch.float32)
            raise AssertionError("읽지 못해야 함")
        except mega.ModelError as e:
            assert "지우고" in str(e)


def check_weights(tmp: Path):
    """네 파일을 차례로 확인하고, 받은 비율은 전체 기준으로 올라간다."""
    data = {k: k.encode() * 50 for k in fs.FILES}
    old, real = dict(fs.FILES), fs.cached_model
    size = fs.SIZE
    got = []

    def fake(folder, progress, url, sha, n):
        k = next(k for k, f in fs.FILES.items() if url.endswith(f[0]))
        assert sha == hashlib.sha256(data[k]).hexdigest() and n == len(data[k]) and url.startswith("https://huggingface.co/facebook/stem-fission/")
        progress(1.0)
        p = Path(folder) / url.rsplit("/", 1)[-1]
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(data[k])
        return p
    try:
        fs.FILES.update({k: (f"{k}.pt", len(v), hashlib.sha256(v).hexdigest()) for k, v in data.items()})
        fs.SIZE, fs.cached_model = sum(map(len, data.values())), fake
        assert not fs.has_weights(tmp / "w")
        paths = fs.cached_weights(tmp / "w", got.append)
        assert {k: p.read_bytes() for k, p in paths.items()} == data and got == sorted(got) and abs(got[-1] - 1) < 1e-9
        assert fs.has_weights(tmp / "w")
    finally:
        fs.FILES.update(old)
        fs.SIZE, fs.cached_model = size, real


def check_separate(tmp: Path):
    x = song()
    f = save_audio(x, SR, tmp / "song.wav", "float")
    m, seen = Parts(), []
    final, raw, stats = sep.separate(f, tmp / "a" / "stems", model=m, best=True, fission=FakeFission(), careful=False,
                                     progress=lambda p, msg: seen.append((p, msg)))
    assert [p for p, _ in seen] == sorted(p for p, _ in seen) and any("(1/2)" in s[1] for s in seen) and any("(2/2)" in s[1] for s in seen)
    mix = load_audio(f)[0]
    want = fs.listen(FakeFission(), mix)
    got = {k: load_audio(p)[0] for k, p in final.items()}
    assert {"vocals", "drums", "bass", "keys", "guitar", "other"} == set(got), set(got)
    assert np.abs(total(final) - mix).max() < 1e-5   # 모두 더하면 원곡
    for k in fs.STEMS:  # 찾은 세 트랙은 보정을 거치지 않고 그대로 나온다
        assert np.abs(got[k] - want[k]).max() < 1e-5, k
    # 세부 악기는 저마다의 소리 안에서만 찾는다: 나머지 → 드럼 → 보컬
    third = len(m.heard) // 3
    left = mix - sum(want.values())
    hz = np.fft.rfftfreq(m.heard[0].shape[1], 1 / SR)
    top = lambda h: hz[np.argmax(np.abs(np.fft.rfft(h[0])))]  # noqa: E731
    assert [150 < top(m.heard[0]) < 320, 800 < top(m.heard[third]) < 1000, 400 < top(m.heard[2 * third]) < 540] == [True] * 3
    assert far(got["keys"] + got["guitar"] + got["other"], left) < 1e-4
    by = {s.name: s for s in stats}
    assert all(by[k].keep for k in fs.STEMS) and not by["kick"].keep and "lead-vocal" in raw and "kick" in raw
    assert set(json.loads((tmp / "a" / "stems" / "raw" / PL.EXACT_FILE).read_text())) == set(fs.STEMS)

    # 구성을 바꿔도 합은 원곡이고, 세부 트랙은 그 트랙에서만 빠진다
    out = tmp / "a" / "stems"
    full = {k: v for k, v in got.items()}
    new = {k: load_audio(p)[0] for k, p in PL.apply_plan(raw, ["vocals", "lead-vocal", "drums", "kick", "percussion", "bass", "keys", "guitar"], out).items()}
    assert np.abs(sum(new.values()) - mix).max() < 1e-5
    assert np.abs(new["vocals"] + new["lead-vocal"] - full["vocals"]).max() < 1e-5
    assert np.abs(new["drums"] + new["kick"] + new["percussion"] - full["drums"]).max() < 1e-5
    assert np.abs(new["bass"] - full["bass"]).max() < 1e-5 and far(new["kick"], band(full["drums"], 600, 1200)) < 0.05
    new = {k: load_audio(p)[0] for k, p in PL.apply_plan(raw, ["kick", "bass"], out).items()}   # 드럼·보컬을 빼면 나머지로 간다
    assert set(new) == {"kick", "bass", "other"} and np.abs(sum(new.values()) - mix).max() < 1e-5
    assert np.abs(new["other"] - (mix - new["kick"] - full["bass"])).max() < 1e-5
    assert set(PL.apply_plan(raw, [], out)) == {"other"}

    # 판단 표가 없어도 소리에서 같은 구성을 다시 만든다
    (out / "raw" / PL.STATS_FILE).unlink()
    assert {s.name for s in PL.load_stats(raw) if s.keep} == {s.name for s in stats if s.keep}

    # 같은 폴더에 전처럼 나누면 최고 품질 표시가 남지 않는다
    sep.separate(f, tmp / "a" / "stems", model=Parts(), careful=False)
    assert not (out / "raw" / PL.EXACT_FILE).exists()


def check_edges(tmp: Path):
    f = save_audio(song(9.0, voice=0), SR, tmp / "novoice.wav", "float")   # 보컬이 없는 곡에는 보컬 트랙을 만들지 않는다
    final, _, _ = sep.separate(f, tmp / "b", model=Parts(), best=True, fission=FakeFission(), careful=False)
    assert "vocals" not in final and "drums" in final and np.abs(total(final) - load_audio(f)[0]).max() < 1e-5
    f = save_audio(np.zeros((2, 3 * SR), "f4"), SR, tmp / "silent.wav", "float")
    final, _, _ = sep.separate(f, tmp / "c", model=Parts(), best=True, fission=FakeFission(), careful=False)
    assert set(final) == {"other"}

    try:   # 그래픽카드가 없으면 아무것도 받거나 만들기 전에 알린다
        sep.separate(f, tmp / "d", device="cpu", best=True)
        raise AssertionError("막아야 함")
    except mega.ModelError as e:
        assert "그래픽카드" in str(e) and not (tmp / "d").exists()

    class Full(FakeFission):
        def separate_chunk(self, wav):
            raise torch.cuda.OutOfMemoryError("full")
    try:
        sep.separate(f, tmp / "e", model=Parts(), best=True, fission=Full())
        raise AssertionError("막아야 함")
    except mega.ModelError as e:
        assert "메모리" in str(e)


def check_again(tmp: Path):
    """고른 트랙만 다시 분리한다."""
    assert [sep.kind(k) for k in ("piano", "other-ai-piano", "drums-ai-rest", "other-ai-acoustic-guitar-2", "other-ai-keys-ai-piano", "synth-1")] == \
        ["piano", "piano", "drums", "acoustic-guitar-2", "piano", "synth-1"]
    x = song(8.0) * 0.02   # 작게 뽑힌 트랙도 듣는다
    f = save_audio(x, 48000, tmp / "again" / "other.wav", "float")   # 다른 샘플레이트에서도 합이 그 트랙이다
    got = sep.reseparate(f, f.parent, 16, model=Parts())
    y = {k: load_audio(p) for k, p in got.items()}
    assert "other-ai-rest" in y and {"other-ai-vocals", "other-ai-drums", "other-ai-bass"} <= set(y) and all(sr == 48000 for _, sr in y.values())
    assert np.abs(sum(a for a, _ in y.values()) - x).max() < 1e-6 and f.is_file()
    few = sep.reseparate(f, tmp / "few", 3, model=Parts())
    assert len(few) == 3 and np.abs(total(few) - x).max() < 1e-6

    drums = save_audio(band(song(8.0), 600, 23000), SR, tmp / "again" / "drums.wav", "float")   # 자기 자신은 찾지 않는다
    got = sep.reseparate(drums, tmp / "again", 16, model=Parts())
    assert {"drums-ai-kick", "drums-ai-rest"} <= set(got) and not {"drums-ai-drums"} & set(got), list(got)

    bass = save_audio(band(song(8.0), 0, 90), SR, tmp / "again" / "bass.wav", "float")
    silent = save_audio(np.zeros((2, SR), "f4"), SR, tmp / "again" / "guitar.wav", "float")
    for p, most, why in ((bass, 16, "찾지 못했"), (silent, 16, "거의 없는"), (drums, 1, "가득")):
        try:
            sep.reseparate(p, tmp / "no", most, model=Parts())
            raise AssertionError("막아야 함")
        except ValueError as e:
            assert why in str(e) and not (tmp / "no").exists(), e


def run():
    tmp = Path(tempfile.mkdtemp(prefix="tracktool_fission_"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    check_listen()
    check_model(tmp)
    check_weights(tmp)
    check_separate(tmp)
    check_edges(tmp)
    check_again(tmp)
    print("모든 테스트 통과")


if __name__ == "__main__":
    run()
