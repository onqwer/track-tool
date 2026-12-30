"""샘플 검색 회귀 검사. 모델 다운로드 없이 임시 파일만 사용한다."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import samples as s
from tracktool.audio_io import save_audio


class Encoder:
    sr = 22050

    def text(self, texts):
        return np.array([[1., 0.]] + [[0., 1.]] * (len(texts)-1))

    def audio(self, clips):
        return np.array([[1., float(np.mean(np.abs(c)))] for c in clips])


def rejected(fn):
    try:
        fn()
    except s.SamplesUnavailable:
        return
    raise AssertionError("잘못된 입력을 허용함")


def run():
    for name, role in [("Desktop_Piano", "keys"), ("Guitar_Trim", "guitar"), ("Sharp_Strings", "pad"),
                       ("Bassoon", None), ("Kick02", "drums"), ("Guitar_Piano", None)]:
        assert s.role_from_name(name) == role, name
    for name in ("Piano_96kHz", "foo_128kbps", "delay_100ms"):
        assert s.bpm_from_name(name) is None
    assert s.bpm_from_name("808_bass_140") == 140
    assert s.bpm_from_name("Keys_96kHz_120bpm") == 120
    emb = Encoder()
    y = np.ones(emb.sr * 10)
    assert np.allclose(s._embedding(emb, np.concatenate([y, y*2, y*3])), [1/np.sqrt(5), 2/np.sqrt(5)])
    rejected(lambda: s._clip(y, emb.sr, 4, 2))
    rejected(lambda: s._embedding(emb, y*0))
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        folder = root / "sounds"
        f = folder / "Piano_loop_120.wav"
        x = np.sin(np.arange(emb.sr)*2*np.pi*440/emb.sr)*.25
        save_audio(np.stack([x, x]), emb.sr, f, "wav")
        t = np.arange(5 * emb.sr) / emb.sr
        decay = .25 * np.sin(440 * t * 2 * np.pi) * np.exp(-t)
        save_audio(np.stack([decay, decay]), emb.sr, folder / "Z_pad.wav", "float")

        def build():
            return s.build_index(folder, root, embedder=emb)
        def read():
            return s.load_index(folder, root)
        idx = s.index_dir(folder, root)
        idx.mkdir(parents=True)
        (idx / "samples.json").write_text("{}")
        rejected(read)
        infos, v = build()
        assert infos[1].kind == "one-shot" and infos[1].bpm is None
        assert infos[0].kind == "loop" and infos[0].bpm == 120
        assert infos[0].role == "keys" and infos[0].audio_role == "drums"
        path = idx / "index-v2.npz"
        before = path.read_bytes()
        with patch.object(np, "savez", side_effect=OSError("disk full")):
            try:
                build()
            except OSError:
                pass
            else:
                raise AssertionError("쓰기 실패 누락")
        assert path.read_bytes() == before
        with np.load(path) as data:
            meta = data["metadata"]
        np.savez(path, metadata=meta, vectors=np.vstack([v,v]))
        rejected(read)
        build()
        path.write_bytes(b"broken")
        rejected(read)
        build()
        match, score = s.search(f, *read(), embedder=emb)[0]
        assert match.name == f.name and score > .999
    print("sample checks passed")


if __name__ == "__main__":
    run()
