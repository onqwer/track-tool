"""AI 프롬프트 편집(가짜 AI 응답으로), 악기 추정(학습 안 된 작은 시험 모델로), 효과 추정, 파일 정보 테스트.
   python tests/test_ai_insight.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracktool.ai_edit import interpret, ollama_status  # noqa: E402
from tracktool.audio_io import save_audio  # noqa: E402
from tracktool.fetch import ffmpeg_exe  # noqa: E402
from tracktool.insight import classify, estimate_effects, insight_markdown, metadata  # noqa: E402
from tracktool.plan import StemStat, refine_with_classifier  # noqa: E402

SR = 44100


def plucks(sec=10, rev=0.0, drive=0.0, decay=25.0):
    t = np.arange(int(SR * sec)) / SR
    y = np.zeros_like(t)
    for k in np.arange(0, sec - 1, 1.0):
        i = int(k * SR)
        tt = t[: int(0.5 * SR)]
        y[i:i + len(tt)] += sum(0.2 * np.sin(2 * np.pi * f * tt) for f in (220, 277.2, 329.6, 440.5)) * np.exp(-tt * decay)
    if rev:
        ir_t = np.arange(int(SR * 2.0)) / SR
        ir = np.random.default_rng(1).standard_normal(len(ir_t)) * np.exp(-ir_t * 6.9 / rev) * 0.02
        ir[0] = 1.0
        y = np.convolve(y, ir)[: len(t)]
    if drive:
        y = np.tanh(y * drive) / np.tanh(drive)
    y = y / np.max(np.abs(y)) * 0.8
    return np.stack([y, y * 0.9])


def run():
    tmp = Path(tempfile.mkdtemp(prefix="tracktool_ai_"))
    tracks = ["drums", "bass", "other", "vocals"]
    cur = {"tracks": {k: {"gain_db": 0, "pan": 0, "mute": False, "solo": False} for k in tracks}}

    # 1) 가짜 AI 응답: 한글 트랙 이름, 범위 밖 값, 없는 트랙 섞임
    fake = {"tracks": {"보컬": {"mute": True}, "bass": {"gain_db": 3}, "드럼": {"gain_db": 99, "pan": -3},
                       "트라이앵글": {"mute": True}},
            "end_sec": 60, "fade_out_sec": 3, "tempo": 3, "semitones": -2.4, "format": "mp3",
            "summary": "보컬을 빼고 베이스를 3dB 올려 1분까지 자릅니다."}
    seen = {}

    def chat(msgs, model):
        seen["user"] = msgs[-1]["content"]
        return "생각 중...\n" + json.dumps(fake, ensure_ascii=False)  # JSON 앞뒤에 다른 말이 붙어도 읽는지
    plan = interpret("보컬 빼고 베이스 3dB 올려서 1분까지 잘라 줘", tracks, cur, chat_fn=chat)
    print("AI 해석 결과:", json.dumps(plan, ensure_ascii=False))
    assert plan["tracks"]["vocals"] == {"mute": True}
    assert plan["tracks"]["bass"] == {"gain_db": 3.0}
    assert plan["tracks"]["drums"] == {"gain_db": 12.0, "pan": -1.0}
    assert plan["ignored_tracks"] == ["트라이앵글"]
    assert plan["tempo"] == 1.5 and plan["semitones"] == -2 and plan["format"] == "mp3" and plan["end_sec"] == 60
    assert "vocals" in seen["user"] and "현재 값" in seen["user"]
    ok, _ = ollama_status(timeout=0.5)
    print("Ollama 실행 중:", ok, "(이 환경에는 없음 → 기능만 꺼지는지 확인)")

    # 2) 효과 추정: 건조한 소리 vs 리버브, 깨끗한 소리 vs 디스토션
    files = {}
    for name, kw in {"dry": {}, "reverb": {"rev": 1.5}, "clean_sus": {"decay": 2}, "drive": {"drive": 12, "decay": 2}}.items():
        files[name] = save_audio(plucks(**kw), SR, tmp / f"{name}.wav", "wav")
    fx = {k: estimate_effects(v) for k, v in files.items()}
    for k, v in fx.items():
        print(f"효과 추정 [{k}]:", {a: b[0] for a, b in v.items()}, "|", v["리버브"][1], "|", v["컴프레션"][1])
    rt = lambda d: float(d["리버브"][1].split("약 ")[1].split("초")[0])  # noqa: E731
    crest = lambda d: float(d["컴프레션"][1].split("크레스트 ")[1].split(" dB")[0])  # noqa: E731
    assert rt(fx["reverb"]) > rt(fx["dry"]) * 2, "리버브가 더 길게 나와야 함"
    assert crest(fx["drive"]) < crest(fx["clean_sus"]), "디스토션 쪽 크레스트가 작아야 함"
    assert fx["clean_sus"]["디스토션"][0] == "깨끗함" and fx["drive"]["디스토션"][0].startswith(("강함", "약간")), fx

    # 3) 악기 추정 코드 경로: 학습 안 된 작은 AST 모델(라벨 4개)
    from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification
    labels = {0: "Music", 1: "Guitar", 2: "Piano", 3: "Singing"}
    cfg = ASTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                    num_labels=4, id2label=labels, label2id={v: k for k, v in labels.items()})
    long = save_audio(np.concatenate([plucks(), plucks(rev=1)], axis=1), SR, tmp / "long.wav", "wav")
    res = classify(long, model=ASTForAudioClassification(cfg).eval(), extractor=ASTFeatureExtractor())
    assert len(res) == 3 and all(n != "Music" for n, _ in res)
    print("악기 추정 경로:", res)

    # 4) 악기 인식으로 자동 판단 보정
    stats = [StemStat("guitar", 0.06, 0.5, -30, True, "소리가 충분히 있어 따로 둠"),
             StemStat("piano", 0.02, 0.3, -35, False, "음량 비중이 4% 미만이라 기타 반주에 합침")]
    fake_cls = {"g.wav": [("Singing", 0.6), ("Guitar", 0.01)], "p.wav": [("Piano", 0.7)]}
    out = refine_with_classifier(stats, {"guitar": "g.wav", "piano": "p.wav"}, lambda p: fake_cls[p])
    assert not out[0].keep and out[1].keep
    print("보정:", [(s.name, s.keep, s.reason) for s in out])

    # 5) 파일 정보
    mp3 = tmp / "meta.mp3"
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(files["dry"]), "-metadata", "title=테스트 곡",
                    "-metadata", "software=MyDAW 1.0", str(mp3)], check=True)
    meta = metadata(mp3)
    print("파일 정보:", meta)
    assert meta.get("title") == "테스트 곡" and "encoder" in meta
    print(insight_markdown(res, fx["reverb"], meta)[:300], "…")
    print("\n모든 테스트 통과.")


if __name__ == "__main__":
    run()
