"""화면 맨 위 AI 대화창의 두뇌. 내 PC의 로컬 AI(Ollama)만 쓴다.

한 번의 지시를 다음 중 하나로 바꾼다.
- answer   : 바로 답하는 질문 (사용법 등)
- analyze  : 곡·트랙 분석 질문 → 실제로 분석을 돌려 숫자로 답함 (AI가 숫자를 지어내지 않게)
- edit     : 볼륨·팬·뮤트·솔로·구간·페이드·피치·템포·형식 변경 → '적용'을 눌러야 반영
- separate : 분리 지시 (따로 둘 트랙) → '적용'을 눌러야 실행
- generate : 곡 생성 지시 (스타일·가사·길이·BPM·키) → '적용'을 눌러야 실행
- open     : 저장된 작업 다시 열기 → '적용'을 눌러야 실행
- help     : 사용법 → ai_app.GUIDE에 적힌 글로 답함
- do       : 화면의 기능 실행(효과·악기·음표·박자·구간·트랙·재생·되돌리기 등) → 듣기·보기·되돌리기는 바로, 나머지는 '적용'을 눌러야 실행
"""
from __future__ import annotations

import html
import json
import re

from .ai_app import TASKS, AT_ONCE, EXAMPLES as APP_EXAMPLES, GUIDE, RULES, help_text, normalize_steps, said_so, said_time, screen_for, step_line, step_schemas
from .ai_edit import ALIASES, SCHEMA as EDIT_SCHEMA, AIUnavailable, _chat, _match_track, normalize_plan, pick_model
from .plan import MAX_AUTO
from .separate import STEM_KO

ACTIONS = ["answer", "analyze", "edit", "separate", "generate", "open", "help", "do"]
SEP_NAMES = [k for k in STEM_KO if k != "other"]
ANALYZE_ITEMS = ["bpm", "key", "duration", "loudness", "instruments", "effects", "notes", "plan"]

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ACTIONS},
        "reply": {"type": "string"},
        "edit": EDIT_SCHEMA,
        "separate": {"type": "object", "properties": {
            "keep": {"type": "array", "maxItems": MAX_AUTO, "items": {"type": "string", "enum": SEP_NAMES}}}},
        "analyze": {"type": "object", "properties": {
            "track": {"type": "string"},
            "items": {"type": "array", "items": {"type": "string", "enum": ANALYZE_ITEMS}}}},
        "generate": {"type": "object", "properties": {
            "caption": {"type": "string"}, "lyrics": {"type": "string"}, "duration": {"type": "number"},
            "bpm": {"type": "number"}, "key": {"type": "string"}, "language": {"type": "string"}}},
        "open": {"type": "object", "properties": {"job": {"type": "string"}}},
        "help": {"type": "object", "properties": {"topics": {"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "string", "enum": list(GUIDE)}}}},
    },
    "required": ["action", "reply"],
}


def schema_for(tracks: list[str], actions: list[str] = ACTIONS) -> dict:
    """행동마다 그 행동의 값을 반드시 적게 하는 답 형식. 트랙 이름은 지금 있는 것만 쓸 수 있다.

    값을 '없어도 됨'으로 두면 "3dB 올릴게요"라고 말만 하고 값 칸을 비우는 모델이 있다(2027-01-02, qwen3.5:9b로 확인)."""
    one, props = EDIT_SCHEMA["properties"]["tracks"]["additionalProperties"], EDIT_SCHEMA["properties"]
    song = {k: v for k, v in props.items() if k not in ("tracks", "summary")}
    some = {"type": "object", "properties": {t: {**one, "minProperties": 1} for t in tracks}, "additionalProperties": False, "minProperties": 1}
    # 트랙을 고치는 답(곡 전체 값도 함께 적을 수 있다)과, 곡 전체 값만 고치는 답(키·빠르기·페이드·구간. 하나는 꼭)
    edits = [{"type": "object", "properties": {"scope": {"type": "string", "enum": ["트랙"]}, "summary": props["summary"], "tracks": some, **song}, "required": ["scope", "tracks", "summary"]},
             *({"type": "object", "properties": {"scope": {"type": "string", "enum": ["곡"]}, "summary": props["summary"], **song}, "required": ["scope", k, "summary"]} for k in song)]
    need = {"separate": ["keep"], "analyze": ["track", "items"], "generate": ["caption"], "open": ["job"], "help": ["topics"]}

    def shape(a: str) -> dict:
        props, req = {"action": {"type": "string", "enum": [a]}, "reply": {"type": "string"}}, ["action", "reply"]
        if a != "answer":
            props[a] = {"anyOf": edits} if a == "edit" else {"type": "array", "minItems": 1, "maxItems": 4, "items": {"anyOf": step_schemas(tracks)}} if a == "do" else {**SCHEMA["properties"][a], "required": need[a]}
            req.append(a)
        return {"type": "object", "properties": props, "required": req}
    return {"anyOf": [shape(a) for a in actions if a not in ("edit", "do") or tracks]}

SYSTEM = """너는 음악 트랙 분리·분석·편집·생성 도구 TrackTool의 도우미다. 사용자의 한국어 지시를 JSON으로 바꾼다.
현재 상태 읽기: open_job이 있으면 그 곡이 지금 열려 있고 이미 트랙으로 나뉘어 있다. 음원을 올리라고 하지 말고 그 곡으로 답한다. 무슨 곡이냐고 물으면 open_job에 적힌 이름을 줄이지 말고 그대로 말한다.
  tracks는 지금 있는 트랙(영문: 한글)이다. open_job이 없으면 열린 곡이 없다. new_upload는 올렸지만 아직 나누지 않은 곡이다. recent_jobs는 저장돼 있어 다시 열 수 있는 작업(최신순)이다.
action 고르기:
- 곡/트랙의 BPM·키·길이·음량·악기·효과·음표·트랙 구성을 묻는다 → "analyze". analyze.track은 트랙 이름(영문) 또는 "원본",
  analyze.items는 물은 것만. 숫자는 네가 지어내지 말고 reply에는 "분석해 볼게요" 정도만.
- 이미 있는 트랙의 볼륨·팬·뮤트·솔로, 자르기·페이드·피치·템포 변경, 내보낼 형식만 바꾸기 → "edit". 트랙을 "빼/없애/꺼/~만 들려" 달라는
  말은 분리가 아니라 edit이다. edit 규칙: 먼저 scope를 고른다. 트랙의 볼륨·팬·뮤트·솔로가 들어 있으면 "트랙"(곡 전체 값도 같이 적을 수 있다), 키·빠르기·페이드·자르기·형식만 바꾸면 "곡". summary에 말한 값을 모두 적고, summary에 적은 것을 그 아래 값으로 하나도 빠짐없이 옮긴다. tracks의 키는 주어진 트랙 이름(영문),
  볼륨을 올려·키워·내려·줄여 = gain_change_db에 바꿀 양만(올려 3 = 3, 내려 3 = -3, 숫자 없으면 3, "조금"도 3). 지금 값에 더하는 계산은 하지 않는다.
  "볼륨을 N으로 맞춰"처럼 값을 정해 말할 때만 gain_db = N. 키·반음을 올려·내려 = semitones_change에 바꿀 반음 수(올려 2 = 2, 내려 2 = -2). pan은 왼쪽 -1 ~ 가운데 0 ~ 오른쪽 1. "다시 켜" = mute false. "빼/없애/꺼" = mute true, "~만 들려줘" = solo.
  시간은 초(1분 30초 = 90, "~까지" = end_sec, "~부터" = start_sec). "형식을 ~로" = format(wav, flac, mp3). 말한 값은 하나도 빠뜨리지 말고, 말하지 않은 값은 넣지 않는다.
- 음원을 트랙으로 분리하라는 지시(분리·나누기·따로 뽑기) → "separate". keep은 따로 둘 트랙의 영문 이름이고, 넣지 않은 소리는 '나머지' 트랙 하나로 모인다. "보컬만 분리" = keep ["vocals"],
  "드럼이랑 베이스 따로" = keep ["drums","bass"], "킥이랑 스네어 따로" = keep ["kick","snare"]. 사용자가 말한 악기만 한 번씩 넣는다.
  악기 이름을 말하지 않았으면("분리해 줘", "빨리 나눠 줘", "좋은 품질로 분리") 반드시 keep [] (곡에 있는 악기를 자동으로 나눔).
  악기 이름은 이 목록에서 한글이 같은 것을 고른다: STEM_NAMES
- 곡을 만들어 달라 → "generate". caption은 영어 또는 한국어 스타일 설명(장르·분위기·악기·보컬), "이 곡 스타일로"면 현재 곡 정보를
  참고해 caption을 쓴다. lyrics는 사용자가 준 가사만(없으면 빈 문자열), duration 초, bpm·key("A minor" 형식)는 말했거나 "이 곡처럼"일 때만.
- 저장된 작업·아까 하던 작업을 열어/불러와 달라 → "open". open.job은 recent_jobs에서 고른 이름 그대로, 작업 이름을 말하지 않았으면("최근 작업", "하던 거") 빈 문자열.
APP_RULES
- 그 밖의 질문(지금 열린 곡이나 트랙이 무엇인지, 인사 등) → "answer", reply에 현재 상태를 보고 짧게 답한다.
reply: 무엇을 할지 한국어 한두 문장. 값을 바꾸는 지시는 "적용을 누르면 반영돼요"로 끝낸다.""".replace(
    "STEM_NAMES", ", ".join(f"{k}={STEM_KO[k]}" for k in SEP_NAMES)).replace("APP_RULES", RULES)


# 실제 지시와 답의 예. 작은 AI는 규칙 설명만으로는 '하겠다'고 말하면서 answer로 분류하는 일이 잦아서 보여 준다.
EXAMPLES = [
    ("첼로만 빼내 줘", {"action": "separate", "reply": "첼로를 따로 분리할게요. 적용을 누르면 반영돼요.", "separate": {"keep": ["cello"]}}),
    ("목소리하고 MR로 나눠", {"action": "separate", "reply": "보컬과 나머지로 분리할게요. 적용을 누르면 반영돼요.", "separate": {"keep": ["vocals"]}}),
    ("트랙별로 쪼개 줘", {"action": "separate", "reply": "곡에 있는 악기를 찾아 분리할게요. 적용을 누르면 반영돼요.", "separate": {"keep": []}}),
    ("드럼 4dB 내리고 2분까지만 남겨", {"action": "edit", "reply": "드럼을 4dB 낮추고 2분까지 남길게요. 적용을 누르면 반영돼요.",
                             "edit": {"scope": "트랙", "summary": "드럼 -4dB, 2분까지", "tracks": {"drums": {"gain_change_db": -4}}, "end_sec": 120}}),
    ("앞에 2초 페이드인", {"action": "edit", "reply": "앞에 2초 페이드 인을 넣을게요. 적용을 누르면 반영돼요.",
                     "edit": {"scope": "곡", "summary": "페이드 인 2초", "fade_in_sec": 2}}),
    ("저장 형식을 flac으로 바꿔", {"action": "edit", "reply": "형식을 flac으로 바꿀게요. 적용을 누르면 반영돼요.", "edit": {"scope": "곡", "summary": "flac", "format": "flac"}}),
    ("베이스랑 건반 나눠 줘", {"action": "separate", "reply": "베이스와 건반을 분리할게요. 적용을 누르면 반영돼요.",
                       "separate": {"keep": ["bass", "keys"]}}),
    ("보컬에 리버브 걸렸어?", {"action": "analyze", "reply": "분석해 볼게요.", "analyze": {"track": "vocals", "items": ["effects"]}}),
    ("신나는 록으로 45초 곡 만들어", {"action": "generate", "reply": "45초 록 곡을 만들게요. 적용을 누르면 반영돼요.",
                            "generate": {"caption": "energetic rock", "lyrics": "", "duration": 45, "language": "ko"}}),
    ("아까 하던 작업 열어 줘", {"action": "open", "reply": "가장 최근 작업을 열게요. 적용을 누르면 반영돼요.", "open": {"job": ""}}),
    *APP_EXAMPLES,
]
SYSTEM += "\n예시:\n" + "\n".join(f"지시: {q}\n{json.dumps(a, ensure_ascii=False)}" for q, a in EXAMPLES)
RETRY = ("방금 답은 무엇을 하겠다고 말하면서 action을 answer로 골라서 아무 일도 일어나지 않는다. "
         "같은 지시를 edit, do, separate, analyze, generate, open 중 맞는 action과 그 값을 채워 다시 답해라.")


def _context(ctx: dict) -> str:
    keep = {k: ctx.get(k) for k in ("open_job", "new_upload", "tracks", "recent_jobs", "current", "song", "plan", "app", "generate_ready") if ctx.get(k) is not None}
    if "tracks" in keep:  # 한글로 말해도 어느 트랙인지 알 수 있게
        keep["tracks"] = {t: (ctx.get("labels") or {}).get(t, STEM_KO.get(t, t)) for t in keep["tracks"]}
    return json.dumps(keep, ensure_ascii=False)


def _text(content) -> str:
    """대화창 말풍선 내용(문자열 또는 [{"type":"text","text":...}] 목록)에서 글만 꺼낸다."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    if isinstance(content, dict):
        return str(content.get("text", ""))
    return ""


def _parse(text: str) -> dict:
    try:
        raw, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])  # 뒤에 군더더기가 붙어도 첫 답만 읽는다
    except ValueError as e:  # 글이 중간에 끊겼거나 JSON이 아닐 때
        raise AIUnavailable("AI 답을 읽지 못했어요. 조금 다르게 말해 주세요.") from e
    return raw


def named(text: str, tracks: list[str], labels: dict | None = None) -> list[str]:
    """글에 이름이 나온 트랙. 긴 이름부터 찾아 '기타 반주'를 '기타'로 세지 않는다."""
    words = sorted(((w.replace(" ", ""), t) for t in tracks for w in {t, (labels or {}).get(t) or t, *ALIASES.get(t, [])}), key=lambda x: -len(x[0]))
    text, found = text.replace(" ", ""), set()
    for w, t in words:
        if w and w in text:
            found.add(t)
            text = text.replace(w, "|")
    return [t for t in tracks if t in found]


EFFECTS = {"reverb": "리버브|울림|잔향", "echo": "메아리|에코|딜레이", "comp": "컴프"}


def heed(message: str, raw: dict, ctx: dict) -> dict:
    """AI가 자주 헛듣는 것들을 지시의 글로 바로잡는다(2027-01-02, gemma4:e4b로 확인).

    - 열린 곡의 트랙을 "빼 줘"라고만 했는데 분리로 들은 것 → 끄기
    - "보컬이랑 기타만 들려줘"에서 일부 트랙만 적은 것 → 말한 트랙 모두
    - "음표 칸 열어 줘"를 사용법 질문으로 들은 것 → 그 화면 열기"""
    tracks, labels = ctx.get("tracks") or [], ctx.get("labels")
    if raw.get("action") == "separate" and re.search(r"(빼|꺼|없애) ?(줘|버려|라|$)", message) and not re.search(r"분리|나눠|나누|따로|뽑|쪼개|떼|추출|만 ", message):
        if off := named(message, tracks, labels):
            return {"action": "edit", "reply": "그 트랙을 끌게요. 적용을 누르면 반영돼요.", "edit": {"tracks": {t: {"mute": True} for t in off}}}
    if raw.get("action") == "help" and ctx.get("tracks") and (where := screen_for(message)):   # 열라고 시켰는데 어디 있는지 알려 주려 한 것
        return {"action": "do", "reply": "화면을 열게요.", "do": [{"cmd": "open", "where": where}]}
    sound = [k for k, words in EFFECTS.items() if re.search(words, message)]
    if raw.get("action") == "edit" and len(sound) == 1 and not re.search(r"\d|고 |,|볼륨|소리 ?크기", message) and (on := named(message, tracks, labels)):   # 효과를 말했는데 볼륨으로 들은 것
        amount = "끄기" if re.search(r"빼|꺼|끄|없애", message) else "덜" if re.search(r"줄|덜|낮|약하", message) else "더"
        return {"action": "do", "reply": "효과를 바꿀게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "fx", "tracks": on, "kind": sound[0], "amount": amount}]}
    if raw.get("action") == "separate" and re.search(r"선율", message) and len(on := named(message, tracks, labels)) == 1:   # 이미 있는 트랙 하나를 나누는 것
        return {"action": "do", "reply": "그 트랙을 선율별로 나눌게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "split", "track": on[0], "way": "lines"}]}
    if tracks and (name := re.search(r"(\S+?)(?:이)?라고 ", message)) and re.search(r"(이름표|표시)", message):   # "여기에 2절이라고 표시해 줘"
        return {"action": "do", "reply": "이름표를 달게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "make", "how": "mark", "name": name[1]}]}
    edit = raw.get("edit")
    if raw.get("action") == "edit" and isinstance(edit, dict) and tracks:   # 곡의 편집으로 들은 것 가운데 명령인 것
        on = named(message, tracks, labels)
        if re.search(r"(분|초|반) ?(짜리|길이)(로|에)|길이\S* .*(분|초|반) ?(에|으로|로) ", message + " ") and (sec := said_time(message)):
            return {"action": "do", "reply": "그 길이로 줄일게요.", "do": [{"cmd": "shorten", "seconds": sec}]}
        if on and (way := re.search(r"트랙\S* ?(?:을|를)? ?(?:한 ?칸|맨)? ?(아래|위)로", message)) and not re.search(r"볼륨|소리|dB", message):
            return {"action": "do", "reply": "트랙의 순서를 바꿀게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "track", "how": "up" if way[1] == "위" else "down", "tracks": on}]}
        a, b = edit.get("start_sec"), edit.get("end_sec")
        if on and b and re.search(r"무음|음소거|비워|비우|소리\S* ?없애", message):   # 편집의 구간은 내보낼 범위라, 그대로 두면 트랙이 통째로 꺼진다
            return {"action": "do", "reply": "그 구간의 소리만 비울게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "part", "how": "silence", "tracks": on, "range": {"from_sec": a or 0, "to_sec": b}}]}
    only = re.search(r"^(.*?)만 *(들려|들을|듣|틀어|남)", message)
    if raw.get("action") == "edit" and only and isinstance(edit, dict) and isinstance(edit.get("tracks"), dict) and any(isinstance(v, dict) and v.get("solo") for v in edit["tracks"].values()):
        for t in named(re.split(r"고 |,", only[1])[-1] if re.search(r"(올리|내리|끄|하)고 ", only[1]) else only[1], tracks, labels):
            if not any(_match_track(str(k), tracks) == t for k in edit["tracks"]):
                edit["tracks"][t] = {"solo": True}
    return raw


def interpret(message: str, ctx: dict, history: list[dict] | None = None, chat_fn=None, model: str | None = None) -> dict:
    """한 번의 지시 → 정리된 행동 dict: {"action", "reply", 그리고 action별 값}"""
    if not message or not message.strip():
        raise ValueError("메시지를 입력해 주세요.")
    msgs = [{"role": "system", "content": SYSTEM}]
    for h in (history or [])[-6:]:
        text = _text(h.get("content"))
        if h.get("role") in ("user", "assistant") and text:
            msgs.append({"role": h["role"], "content": text[:500]})
    msgs.append({"role": "user", "content": f"현재 상태: {_context(ctx)}\n지시: {message.strip()}"})
    ask = chat_fn or (lambda m, mdl, schema=schema_for(ctx.get("tracks") or []): _chat(m, mdl, schema=schema))
    model = model or pick_model()[0]
    text = ask(msgs, model)
    raw = _parse(text)
    if raw.get("action") == "answer" and "적용을 누르면" in str(raw.get("reply")):
        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": RETRY}]
        raw = _parse(ask(msgs, model, *([] if chat_fn else [schema_for(ctx.get("tracks") or [], [a for a in ACTIONS if a not in ("answer", "help")])])))
    raw = heed(message, raw, ctx)
    if raw.get("action") == "do":
        raw["do"] = said_so(message, raw.get("do"))
    return normalize_action(raw, ctx.get("tracks") or [], ctx.get("recent_jobs") or [], ctx.get("current"), ctx.get("voices"), ctx.get("fx"))


NO_VALUE = "바꿀 값을 찾지 못했어요. 트랙 이름과 값을 같이 말해 주세요. 예: 베이스 3dB 올려 줘"


def _match_job(said: str, jobs: list[str]) -> str | None:
    """말한 작업 이름과 가장 닮은 저장된 작업. 이름을 말하지 않았으면 맨 앞(가장 최근)."""
    flat = lambda s: re.sub(r"[\W_]+", "", s).lower()  # noqa: E731
    want = flat(said)
    if not want:
        return jobs[0] if jobs else None
    return next((j for j in jobs if flat(j) == want), None) or next((j for j in jobs if want in flat(j) or flat(j) in want), None)


def normalize_action(raw: dict, tracks: list[str], jobs: list[str] = (), now: dict | None = None, voices: dict[str, str] | None = None, fx: dict[str, dict] | None = None) -> dict:
    act = raw.get("action") if raw.get("action") in ACTIONS else "answer"
    out = {"action": act, "reply": str(raw.get("reply") or "").strip()[:500]}
    if act == "answer" and "적용을 누르면" in out["reply"]:  # 누를 버튼이 없는데 누르라고 하지 않게
        out["reply"] = NO_VALUE
    if act == "edit":
        e = normalize_plan(raw.get("edit") or {}, tracks, now)
        if not e["tracks"] and not (set(e) - {"tracks", "summary", "ignored_tracks"}):
            return {"action": "answer", "reply": NO_VALUE}
        out["edit"] = e
    elif act == "help":
        return {"action": "answer", "reply": help_text((raw.get("help") or {}).get("topics"))}
    elif act == "do":
        steps, lost = normalize_steps(raw.get("do"), tracks, voices, fx)
        plans = [normalize_plan({"tracks": {t: s for t in s["tracks"]}}, tracks, now) for s in steps if s["cmd"] == "mix"]
        mix: dict = {}
        for p in plans:
            for t, v in p["tracks"].items():
                mix.setdefault(t, {}).update(v)
        steps = ([{"cmd": "mix", "set": mix}] if mix else []) + [s for s in steps if s["cmd"] != "mix"]
        if lost or not steps:  # 일부만 하면 시킨 것을 다 한 줄 안다
            return {"action": "answer", "reply": " ".join(lost) or NO_VALUE}
        if [s["cmd"] for s in steps] == ["mix"]:
            return {**out, "action": "edit", "edit": {"tracks": mix, "summary": ""}}
        out |= {"do": steps, "now": all(s["cmd"] in AT_ONCE for s in steps),
                "auto": any(s["cmd"] in TASKS for s in steps) and all(s["cmd"] in (*AT_ONCE, *TASKS) for s in steps)}
    elif act == "separate":
        s = raw.get("separate") or {}
        keep = {k for k in (_match_track(str(x), SEP_NAMES) for x in s.get("keep") or []) if k}
        out["separate"] = {"keep": sorted(keep, key=SEP_NAMES.index)}
    elif act == "analyze":
        a = raw.get("analyze") or {}
        tr = str(a.get("track") or "원본")
        tr = "원본" if tr in ("원본", "곡", "전체", "mix", "original") else (_match_track(tr, tracks) or "원본")
        items = [i for i in a.get("items") or [] if i in ANALYZE_ITEMS] or ["bpm", "key", "duration"]
        out["analyze"] = {"track": tr, "items": items}
    elif act == "open":
        job = _match_job(str((raw.get("open") or {}).get("job") or ""), list(jobs))
        if not job:
            return {"action": "answer", "reply": "그런 이름의 저장된 작업을 찾지 못했어요. " + (f"열 수 있는 작업: {', '.join(jobs[:5])}" if jobs else "저장된 작업이 아직 없어요.")}
        out["open"] = {"job": job}
    elif act == "generate":
        g = raw.get("generate") or {}
        cap = str(g.get("caption") or "").strip()
        if not cap:
            return {"action": "answer", "reply": "어떤 스타일로 만들지 알려 주세요. 예: 잔잔한 시티팝, 여성 보컬"}
        try:
            dur = float(g.get("duration") or 60)
        except (TypeError, ValueError):
            dur = 60.0
        try:
            bpm = float(g.get("bpm") or 0)
        except (TypeError, ValueError):
            bpm = 0.0
        out["generate"] = {"caption": cap[:400], "lyrics": str(g.get("lyrics") or "")[:4000],
                           "duration": min(600.0, max(10.0, dur)), "bpm": bpm if 30 <= bpm <= 300 else 0,
                           "key": str(g.get("key") or "자동")[:20], "language": str(g.get("language") or "ko")[:5]}
    return out


_FORMATS = {"wav": "WAV 24비트", "wav16": "WAV 16비트", "flac": "FLAC", "mp3": "MP3"}


def _clock(sec) -> str:
    sec = float(sec or 0)
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def changes(edit: dict, now: dict, labels: dict | None = None) -> list[tuple[str, str, str]]:
    """편집안에서 지금과 달라지는 것만 [(무엇, 지금, 바뀐 뒤)]. 편집안의 값은 더할 양이 아니라 바뀐 뒤의 값이다.

    now: 지금 값(편집안과 같은 꼴). normalize는 화면에 보이는 음량 이름으로 받는다(맞춤이 여러 가지라 참·거짓으로는 못 가린다)."""
    onoff = lambda on, off: lambda v: on if v else off  # noqa: E731
    per_track = (("gain_db", "볼륨", lambda v: f"{float(v or 0):+.1f}dB"),
                 ("pan", "좌우", lambda v: "가운데" if abs(float(v or 0)) < .005 else f"{'왼쪽' if v < 0 else '오른쪽'} {abs(float(v)) * 100:.0f}%"),
                 ("mute", "끄기", onoff("꺼짐", "켜짐")), ("solo", "이것만", onoff("이것만", "아님")))
    whole = (("start_sec", "시작", _clock), ("end_sec", "끝", lambda v: _clock(v) if v else "곡 끝까지"),
             ("fade_in_sec", "페이드 인", lambda v: f"{float(v or 0):g}초"), ("fade_out_sec", "페이드 아웃", lambda v: f"{float(v or 0):g}초"),
             ("semitones", "높이", lambda v: f"{float(v or 0):+g}반음"), ("tempo", "빠르기", lambda v: f"{float(v or 1):g}배"),
             ("normalize", "완성본 음량", str), ("format", "형식", lambda v: _FORMATS.get(v, str(v))))
    rows = []
    for t, v in edit.get("tracks", {}).items():
        was = now.get("tracks", {}).get(t, {})
        rows += [(f"{(labels or {}).get(t) or STEM_KO.get(t, t)} {n}", f(was.get(k)), f(v[k])) for k, n, f in per_track if k in v]
    rows += [(n, f(now.get(k)), f(edit[k])) for k, n, f in whole if k in edit]
    return [r for r in rows if r[1] != r[2]]


def plain(s: str) -> str:
    """사용자가 지은 이름을 마크다운에 글자 그대로 보이게."""
    return re.sub(r"([\\`*_|\[\]~$#])", r"\\\1", html.escape(" ".join(s.split()), quote=False))


def do_lines(steps: list[dict], labels: dict | None = None, now: dict | None = None) -> list[str]:
    """명령마다 한 줄."""
    name = lambda t: (labels or {}).get(t) or STEM_KO.get(t, t)  # noqa: E731
    return [", ".join(f"{w} {x} → {y}" for w, x, y in changes({"tracks": s["set"]}, now or {}, labels)) or "볼륨 그대로" if s["cmd"] == "mix" else step_line(s, name) for s in steps]


def describe(action: dict, labels: dict | None = None, now: dict | None = None) -> str:
    """적용 전 대화창에 보여 줄 '바뀔 내용'. 지금 값(now)을 알면 지금과 바뀐 뒤를 나란히 보인다."""
    a = action["action"]
    if a == "do":
        return "할 일\n" + "\n".join(f"{i}. {plain(x)}" for i, x in enumerate(do_lines(action["do"], labels, now), 1))
    if a == "edit" and now:
        rows = changes(action["edit"], now, labels)
        lost = action["edit"].get("ignored_tracks")
        return ("| 바뀔 것 | 지금 | 바뀐 뒤 |\n|---|---|---|\n" + "\n".join(f"| {plain(w)} | {x} | **{y}** |" for w, x, y in rows) if rows else "") \
            + (f"\n\n없는 트랙이라 뺐어요: {', '.join(map(plain, lost))}" if lost else "")
    if a == "edit":
        e = action["edit"]
        parts = []
        for t, v in e["tracks"].items():
            bits = []
            if "gain_db" in v: bits.append(f"볼륨 {v['gain_db']:+.1f}dB")
            if "pan" in v: bits.append(f"팬 {v['pan']:+.2f}")
            if v.get("mute") is True: bits.append("뮤트")
            if v.get("mute") is False: bits.append("뮤트 해제")
            if v.get("solo") is True: bits.append("솔로")
            if v.get("solo") is False: bits.append("솔로 해제")
            parts.append(f"{(labels or {}).get(t) or STEM_KO.get(t, t)}: {', '.join(bits)}")
        names = {"start_sec": "시작", "end_sec": "끝", "fade_in_sec": "페이드 인", "fade_out_sec": "페이드 아웃",
                 "semitones": "피치(반음)", "tempo": "템포", "normalize": "노멀라이즈", "format": "형식"}
        parts += [f"{names[k]}: {e[k]}" for k in names if k in e]
        if e.get("ignored_tracks"):
            parts.append(f"(없는 트랙이라 뺌: {', '.join(e['ignored_tracks'])})")
        return "바뀔 내용 — " + " · ".join(parts)
    if a == "separate":
        s = action["separate"]
        if not s["keep"]:
            return "실행할 내용 — 곡에 있는 악기를 자동으로 찾아 분리"
        return f"실행할 내용 — 따로 둘 트랙: {', '.join(STEM_KO[k] for k in s['keep'])} (다른 소리는 '나머지' 트랙으로 모음)"
    if a == "open":
        return f"실행할 내용 — 저장된 작업 열기: {action['open']['job']}"
    if a == "generate":
        g = action["generate"]
        return (f"실행할 내용 — 곡 생성: {g['caption']} · {g['duration']:.0f}초"
                + (f" · {g['bpm']:.0f}BPM" if g["bpm"] else "") + (f" · {g['key']}" if g["key"] != "자동" else "")
                + (" · 가사 있음" if g["lyrics"] else " · 연주곡"))
    return ""


def format_analysis(name: str, items: list[str], r, effects: dict | None = None,
                    instruments: list | None = None, plan_md: str | None = None, notes_summary: str | None = None) -> str:
    """분석 결과(실제 계산값)를 대화체 답으로."""
    lines = [f"**{name}** 분석 결과예요."]
    if "bpm" in items:
        lines.append(f"- BPM: {r.bpm:.1f}" if r.bpm else "- BPM: 판별하기 어려워요")
    if "key" in items:
        lines.append(f"- 키: {r.key} (신뢰도 {r.key_confidence:.2f})" if r.key else "- 키: 판별하기 어려워요")
    if "duration" in items:
        m, s = divmod(r.duration_sec, 60)
        lines.append(f"- 길이: {int(m)}분 {s:.0f}초")
    if "loudness" in items:
        lines.append(f"- 음량: 피크 {r.peak_dbfs:.1f} dBFS, 평균 {r.rms_dbfs:.1f} dBFS")
    if "effects" in items and effects:
        lines += [f"- {k}: {v[0]} ({v[1]})" for k, v in effects.items() if isinstance(v, tuple)]
    if "instruments" in items:
        if instruments:
            from .insight import label_ko
            lines.append("- 악기 추정: " + ", ".join(f"{label_ko(n)} {p * 100:.0f}%" for n, p in instruments[:5]))
        else:
            lines.append("- 악기 추정: 모델을 불러오지 못했어요 (처음 한 번 인터넷 연결 필요)")
    if "notes" in items and notes_summary:
        lines.append(notes_summary)
    if "plan" in items and plan_md:
        lines.append(plan_md)
    if "effects" in items or "instruments" in items:
        lines.append("_악기·효과는 소리로 추정한 값이에요._")
    return "\n".join(lines)
