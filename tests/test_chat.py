"""AI 대화창 해석 테스트 (가짜 Ollama 응답).   python tests/test_chat.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_ollama import CANNED  # noqa: E402
from tracktool.ai_chat import describe, interpret  # noqa: E402
from tracktool.ai_edit import AIUnavailable, _match_track  # noqa: E402


def run():
    ctx = {"tracks": ["drums", "bass", "other", "vocals"], "current": {}}
    def fake(msgs, model):
        last = msgs[-1]["content"]
        assert "현재 상태" in last and "drums" in last
        return next(json.dumps(a, ensure_ascii=False) for k, a in CANNED if k in last.split("지시:")[-1])
    a = interpret("BPM이랑 키 알려 줘", ctx, chat_fn=fake)
    assert a["action"] == "analyze" and a["analyze"] == {"track": "원본", "items": ["bpm", "key", "duration"]}
    a = interpret("베이스 효과 어때?", ctx, chat_fn=fake)
    assert a["analyze"]["track"] == "bass"
    a = interpret("베이스 3dB 올려 줘", ctx, chat_fn=fake)
    assert a["action"] == "edit" and a["edit"]["tracks"] == {"bass": {"gain_db": 3.0}} and a["edit"]["end_sec"] == 60
    print(describe(a))
    a = interpret("보컬만 분리해 줘", ctx, chat_fn=fake)
    assert a["separate"] == {"keep": ["vocals"]}
    assert "보컬" in describe(a)
    a = interpret("x", ctx, chat_fn=lambda m, mdl: '{"action":"separate","reply":"","separate":{"keep":["킥","스트링","일렉 기타","첼로","외계음"]}}')
    assert a["separate"]["keep"] == ["kick", "electric-guitar", "bowed_strings", "cello"], a
    a = interpret("x", ctx, chat_fn=lambda m, mdl: '{"action":"separate","reply":""}')
    assert a["separate"] == {"keep": []} and "자동" in describe(a)
    for said, have, want in (("피아노", ["keys", "bass"], "keys"), ("건반", ["piano", "bass"], "piano"), ("기타", ["guitar", "other"], "guitar"),
                             ("일렉기타", ["guitar"], "guitar"), ("기타", ["acoustic-guitar", "electric-guitar"], None),
                             ("반주", ["vocals", "other"], "other"), ("드럼", ["bass"], None)):
        assert _match_track(said, have) == want, (said, have, _match_track(said, have))
    print(describe(a))
    a = interpret("이 곡 스타일로 30초 만들어 줘", ctx, chat_fn=fake)
    assert a["action"] == "generate" and a["generate"]["duration"] == 30 and a["generate"]["bpm"] == 100
    print(describe(a))
    a = interpret("어떻게 써?", ctx, chat_fn=lambda m, mdl: '{"action":"answer","reply":"분리 탭에서 음원을 올리면 돼요."}')
    assert a == {"action": "answer", "reply": "분리 탭에서 음원을 올리면 돼요."}
    a = interpret("x", ctx, chat_fn=lambda m, mdl: '{"action":"edit","reply":"?","edit":{"tracks":{"트라이앵글":{"mute":true}}}}')
    assert a["action"] == "answer" and "찾지 못했어요" in a["reply"]  # 바꿀 게 없으면 적용 버튼을 띄우지 않음
    # 하겠다고 말만 하고 answer로 분류하면 한 번 다시 묻고, 끊긴 답은 안내로 바꾼다
    answers = ['{"action":"answer","reply":"페이드아웃을 넣을게요. 적용을 누르면 반영돼요."}',
               '{"action":"edit","reply":"넣을게요.","edit":{"fade_out_sec":3,"summary":"x"}}']
    asked = []
    a = interpret("끝에 3초 페이드아웃", ctx, chat_fn=lambda m, mdl: (asked.append(len(m)), answers[len(asked) - 1])[1])
    assert a["action"] == "edit" and a["edit"]["fade_out_sec"] == 3 and asked[1] == asked[0] + 2, (a, asked)
    try:
        interpret("x", ctx, chat_fn=lambda m, mdl: '{"action":"separate","separate":{"keep":["bass","bass"')
        raise AssertionError("안내가 나와야 함")
    except AIUnavailable:
        pass
    print("\n모든 테스트 통과.")


if __name__ == "__main__":
    run()
