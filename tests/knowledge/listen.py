"""앱의 화음 모델(tracktool/chord_ai.py)로 박·화음·조를 찾아 곡마다 폴더에 쓴다. measure.py가 이 폴더를 읽는다.
쓰는 법: python tests/knowledge/listen.py <wav 폴더> <나갈 폴더> <곡 이름...>
설정마다 한 곡(RWC_P098)의 박 점수: 곡 전체 37%, 60초씩 86%, 40초씩 97%, 40초씩이되 뒤를 채우지 않으면 78%."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tracktool import chord_ai as C  # noqa: E402
from tracktool.audio_io import load_audio, to_stereo  # noqa: E402

if __name__ == "__main__":
    model = C.load()
    for s in sys.argv[3:]:
        t = time.time()
        y, sr = load_audio(Path(sys.argv[1]) / f"{s}.wav")
        out = Path(sys.argv[2]) / s
        out.mkdir(parents=True, exist_ok=True)
        for k, v in C.listen(model, C.resample(to_stereo(y).mean(0), sr)).items():
            (out / f"{k}.lab").write_text("".join("\t".join(f"{x:.3f}" if isinstance(x, float) else x for x in r) + "\n" for r in v), encoding="utf-8")
        print(s, round(time.time() - t), "초", flush=True)
