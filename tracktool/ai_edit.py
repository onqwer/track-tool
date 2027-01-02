"""한글 지시문으로 편집하기 — 내 PC의 로컬 AI(Ollama)만 사용한다. 인터넷이나 외부 API로 보내지 않는다.

지시문 예: "보컬 빼고 베이스 3dB 올려서 1분까지 잘라 줘, 끝에 3초 페이드아웃"
→ AI가 편집 값(JSON)으로 바꾸고, 화면에서 확인한 뒤 '적용'을 누르면 반영된다.
"""
from __future__ import annotations

import json
import os
import urllib.request

from .plan import CHILDREN, PARENT
from .separate import STEM_KO

OLLAMA_URL = os.environ.get("TRACKTOOL_OLLAMA_URL", "http://127.0.0.1:11434")
MODELS = ["gemma4:e4b", "qwen3.5:9b", "qwen3:8b", "qwen3:4b"]  # 알아듣는 순서(tests/live_ai.py로 잼). 이 가운데 이 PC에 있는 첫째를 쓴다
MAX_TOKENS = 2048  # 같은 말을 끝없이 되풀이할 때 멈추는 한도 (긴 가사도 들어가는 크기)
FORMATS = ["wav", "wav16", "flac", "mp3"]

SYSTEM = """너는 음악 편집 도구의 지시문 해석기다. 사용자의 한국어 지시를 편집 값 JSON으로만 바꾼다.
규칙:
- tracks: 바꿀 트랙만 넣는다. 키는 반드시 주어진 트랙 이름(영문) 중 하나. 값은 gain_db(-30~12, 현재값 기준 절대값),
  pan(-1 왼쪽 ~ 1 오른쪽), mute(true/false), solo(true/false) 중 바꿀 것만.
- "빼 줘/없애/끄기" = mute true, "~만 듣기/~만 남겨" = 그 트랙 solo true, "올려/키워 N dB" = 현재 gain_db + N, "내려/줄여" = 현재 - N.
  숫자 없이 "조금" = 3dB, "많이" = 6dB.
- start_sec, end_sec: 구간(초). "1분 30초" = 90. end_sec 0은 끝까지. 바꾸지 않으면 넣지 않는다.
- fade_in_sec, fade_out_sec, semitones(-12~12, "키 2 낮춰" = -2), tempo(0.5~1.5, "10% 느리게" = 0.9),
  normalize(true/false), format(wav|wav16|flac|mp3): 언급된 것만.
- summary: 무엇을 바꿨는지 한국어 한 문장.
- 지시에 없는 값은 절대 넣지 않는다."""

SCHEMA = {
    "type": "object",
    "properties": {
        "tracks": {"type": "object", "additionalProperties": {
            "type": "object",
            "properties": {"gain_change_db": {"type": "number"}, "gain_db": {"type": "number"}, "pan": {"type": "number"},
                           "mute": {"type": "boolean"}, "solo": {"type": "boolean"}}}},
        "start_sec": {"type": "number"}, "end_sec": {"type": "number"},
        "fade_in_sec": {"type": "number"}, "fade_out_sec": {"type": "number"},
        "semitones_change": {"type": "number"}, "semitones": {"type": "number"}, "tempo": {"type": "number"},
        "normalize": {"type": "boolean"}, "format": {"type": "string", "enum": FORMATS},
        "summary": {"type": "string"},
    },
    "required": ["summary"],
}

# 사람이 부르는 트랙 이름 → 실제 트랙 이름 (AI가 한글로 답해도 맞춰 줌)
ALIASES = {
    "vocals": ["보컬", "목소리", "노래", "vocal", "voice"], "drums": ["드럼", "drum", "비트"],
    "bass": ["베이스", "베이스기타"], "other": ["기타반주", "반주", "나머지", "기타 반주", "accompaniment"],
    "guitar": ["기타"], "acoustic-guitar": ["어쿠스틱기타"], "electric-guitar": ["일렉", "일렉트릭기타"],
    "keys": ["건반", "키보드", "keyboard"], "synth": ["신디", "신디사이저", "synthesizer"],
    "percussion": ["퍼커션"], "kick": ["킥드럼", "베이스드럼"], "hh": ["하이햇", "hihat", "hi-hat"],
    "bowed_strings": ["스트링", "현악", "strings"], "wind": ["관악"], "brass": ["브라스"], "back-vocal": ["백보컬", "화음"],
    "lead-vocal": ["메인보컬"], "saxophone": ["sax", "섹소폰"],
}
for _k, _ko in STEM_KO.items():
    ALIASES.setdefault(_k, []).append(_ko)


class AIUnavailable(Exception):
    pass


def ollama_status(timeout: float = 2.0) -> tuple[bool, list[str]]:
    """(Ollama 실행 여부, 받아 둔 모델 목록)"""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout) as r:
            data = json.load(r)
        return True, [m["name"] for m in data.get("models", [])]
    except Exception:
        return False, []


def pick_model(installed: list[str] | None = None) -> tuple[str, bool]:
    """(쓸 모델, 이 PC에 있는지). TRACKTOOL_OLLAMA_MODEL로 정했으면 그것, 아니면 MODELS 가운데 설치된 첫째.

    이름 하나만 찾으면 더 좋은 모델이 있어도 '모델이 없다'고 하게 된다."""
    have = ollama_status()[1] if installed is None else installed
    want = [os.environ["TRACKTOOL_OLLAMA_MODEL"]] if os.environ.get("TRACKTOOL_OLLAMA_MODEL") else MODELS
    found = next((h for m in want for h in (m, m + ":latest") if h in have), None)
    return (found, True) if found else (want[0], False)


def unload_model(model: str | None = None) -> None:
    """Ollama가 그래픽카드에 올려 둔 모델을 내린다(다음 대화 때 저절로 다시 올라감). 꺼져 있으면 아무 일도 안 한다."""
    body = json.dumps({"model": model or pick_model()[0], "keep_alive": 0}).encode()
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).close()
    except OSError:
        pass


def _chat(messages: list[dict], model: str, timeout: float = 300, schema: dict | None = None) -> str:
    body = json.dumps({"model": model, "messages": messages, "stream": False, "format": schema or SCHEMA,
                       "think": False, "options": {"temperature": 0, "num_predict": MAX_TOKENS, "num_ctx": 12288}}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)["message"]["content"]
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        if e.code == 404:
            raise AIUnavailable(f"'{model}' 모델이 없습니다. 명령창에서 'ollama pull {model}' 을 실행해 주세요.") from e
        raise AIUnavailable(f"로컬 AI 오류: {detail}") from e
    except TimeoutError as e:
        raise AIUnavailable(f"로컬 AI가 {timeout:.0f}초 안에 답하지 못했어요. 다른 프로그램이 그래픽카드를 쓰고 있지 않은지 "
                            "확인하고, 조금 다르게 다시 말해 주세요.") from e
    except Exception as e:
        raise AIUnavailable("로컬 AI(Ollama)가 실행 중이 아닙니다. Ollama를 설치·실행한 뒤 다시 눌러 주세요.") from e


def _match_track(name: str, tracks: list[str]) -> str | None:
    if name in tracks:
        return name
    key = name.replace(" ", "").lower()
    for real in tracks:
        if key == real.lower() or key in [a.replace(" ", "").lower() for a in ALIASES.get(real, [])]:
            return real
    # 그 악기 트랙이 없으면 그 악기가 든 묶음(피아노 → 건반), 묶음이 없으면 하나뿐인 세부 트랙(건반 → 피아노)
    want = next((k for k in STEM_KO if key == k or key in [a.replace(" ", "").lower() for a in ALIASES[k]]), None)
    if PARENT.get(want) in tracks:
        return PARENT[want]
    inside = [c for c in CHILDREN.get(want, []) if c in tracks]
    return inside[0] if len(inside) == 1 else None


def _num(v, lo, hi):
    try:
        return float(min(hi, max(lo, float(v))))
    except (TypeError, ValueError):
        return None


def normalize_plan(raw: dict, tracks: list[str], now: dict | None = None) -> dict:
    """AI 답을 안전한 범위로 정리하고, 모르는 트랙 이름은 버린다.

    '올려·내려'는 AI가 바꿀 양(gain_change_db, semitones_change)만 읽고, 지금 값(now)에 더하는 계산은 여기서 한다.
    작은 AI에게 계산까지 맡기면 -2dB에서 3dB 올리라는 말에 +1이 아니라 +3을 답한다(2027-01-02, qwen3:8b로 확인)."""
    now = now or {}
    out: dict = {"tracks": {}, "summary": str(raw.get("summary", "")).strip()[:200]}
    unknown = []
    for name, vals in (raw.get("tracks") or {}).items():
        real = _match_track(str(name), tracks)
        if real is None or not isinstance(vals, dict):
            unknown.append(str(name))
            continue
        t = {}
        if "gain_db" in vals and (g := _num(vals["gain_db"], -30, 12)) is not None:
            t["gain_db"] = round(g * 2) / 2
        if (d := _num(vals.get("gain_change_db"), -42, 42)) is not None:
            was = ((now.get("tracks") or {}).get(real) or {}).get("gain_db") or 0
            t["gain_db"] = round(min(12., max(-30., was + d)) * 2) / 2
        if "pan" in vals and (p := _num(vals["pan"], -1, 1)) is not None:
            t["pan"] = round(p, 2)
        for b in ("mute", "solo"):
            if isinstance(vals.get(b), bool):
                t[b] = vals[b]
        if t:
            out["tracks"].setdefault(real, {}).update(t)
    if any(t.get("solo") for t in out["tracks"].values()):
        # '이것만'을 켜면 다른 트랙은 어차피 안 들린다. AI가 덧붙인 끄기를 남기면 '이것만'을 풀었을 때 그 트랙이 사라져 있다
        for name in [n for n, t in out["tracks"].items() if t.get("mute") and not t.get("solo")]:
            del out["tracks"][name]["mute"]
            if not out["tracks"][name] or out["tracks"][name] == {"solo": False}:
                del out["tracks"][name]
    ranges = {"start_sec": (0, 36000), "end_sec": (0, 36000), "fade_in_sec": (0, 60), "fade_out_sec": (0, 60),
              "semitones": (-12, 12), "tempo": (0.5, 1.5)}
    for k, (lo, hi) in ranges.items():
        if k in raw and (v := _num(raw[k], lo, hi)) is not None:
            out[k] = round(v, 2) if k != "semitones" else round(v)
    if (d := _num(raw.get("semitones_change"), -24, 24)) is not None:
        out["semitones"] = round(min(12., max(-12., (now.get("semitones") or 0) + d)))
    if isinstance(raw.get("normalize"), bool):
        out["normalize"] = raw["normalize"]
    if raw.get("format") in FORMATS:
        out["format"] = raw["format"]
    if unknown:
        out["ignored_tracks"] = unknown
    return out


def interpret(prompt: str, tracks: list[str], current: dict, model: str | None = None, chat_fn=None) -> dict:
    """지시문 → 정리된 편집 값. current: {"tracks": {이름: {...}}, "start_sec": ...} 현재 값."""
    if not prompt or not prompt.strip():
        raise ValueError("지시문을 입력해 주세요.")
    model = model or pick_model()[0]
    user = (f"트랙 이름: {', '.join(tracks)}\n현재 값: {json.dumps(current, ensure_ascii=False)}\n"
            f"지시: {prompt.strip()}")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = (chat_fn or _chat)(msgs, model)
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s < 0 or e <= s:
            raise AIUnavailable("AI 답을 편집 값으로 읽지 못했습니다. 지시를 조금 바꿔 다시 해 보세요.")
        raw = json.loads(text[s:e + 1])
    return normalize_plan(raw, tracks)
