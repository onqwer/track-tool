"""measure_rwc.py가 읽을 앱의 진짜 결과를 만든다(곡을 나누고, 음표·박·화음을 뽑고, 화음 모델의 조와 박을 적음).
python tests/make_rwc.py <RWC wav 폴더> <나갈 폴더> notes 10   앱 그대로: 빠르게 나누기 → 노트 만들기 → score.json
python tests/make_rwc.py <RWC wav 폴더> <나갈 폴더> listen 50  SheetSage2의 key·beat·downbeat.lab
이미 있는 곡은 건너뛴다. 나눈 소리는 음표를 뽑은 뒤 지운다."""
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_rwc import songs  # noqa: E402


def main():
    wavs, root, what, n = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    model = None
    for s in songs(n):
        out, t = root / s, time.time()
        if (out / ("score.json" if what == "notes" else "key.lab")).exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        if what == "notes":
            from tracktool.score import build_score
            from tracktool.separate import separate
            work = root / "_work" / s
            stems, _, _ = separate(wavs / f"{s}.wav", work / "stems", careful=False)
            cut = time.time() - t
            score = build_score({k: str(v) for k, v in stems.items()}, work)
            keep = {k: score[k] for k in ("seconds", "beats", "bar", "meter", "tracks", "chords", "chords_by", "notes")}
            (out / "score.json").write_text(json.dumps(keep, ensure_ascii=False), encoding="utf-8")
            shutil.rmtree(work, ignore_errors=True)
            print(s, f"나누기 {cut:.0f}초, 모두 {time.time() - t:.0f}초, 음 {len(score['notes'])}개, 화음 {score['chords_by']}", flush=True)
        else:
            from tracktool import chord_ai as C
            from tracktool.audio_io import load_audio, to_stereo
            model = model or C.load()
            y, sr = load_audio(wavs / f"{s}.wav")
            for k, v in C.listen(model, C.resample(to_stereo(y).mean(0), sr)).items():
                if k != "key":
                    (out / f"{k}.lab").write_text("".join("\t".join(map(str, r)) + "\n" for r in v), encoding="utf-8")
                else:
                    rows = v
            (out / "key.lab").write_text("".join("\t".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")
            print(s, f"{time.time() - t:.0f}초", flush=True)


if __name__ == "__main__":
    main()
