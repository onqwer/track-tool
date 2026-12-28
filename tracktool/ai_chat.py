"""화면 맨 위 AI 대화창의 두뇌. 내 PC의 로컬 AI(Ollama)만 쓴다.

한 번의 지시를 다음 중 하나로 바꾼다.
- answer   : 바로 답하는 질문 (사용법 등)
- analyze  : 곡·트랙 분석 질문 → 실제로 분석을 돌려 숫자로 답함 (AI가 숫자를 지어내지 않게)
- edit     : 볼륨·팬·뮤트·솔로·구간·페이드·피치·템포·형식 변경 → '적용'을 눌러야 반영
- separate : 분리 지시 (방식, 따로 둘 트랙) → '적용'을 눌러야 실행
- generate : 곡 생성 지시 (스타일·가사·길이·BPM·키) → '적용'을 눌러야 실행
"""
from __future__ import annotations

import json

from .ai_edit import OLLAMA_MODEL, SCHEMA as EDIT_SCHEMA, AIUnavailable, _chat, _match_track, normalize_plan

ACTIONS = ["answer", "analyze", "edit", "separate", "generate"]
SEP_METHODS = ["auto", "htdemucs", "htdemucs_6s", "htdemucs_ft", "hpss"]
ANALYZE_ITEMS = ["bpm", "key", "duration", "loudness", "instruments", "effects", "notes", "plan"]

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ACTIONS},
        "reply": {"type": "string"},
        "edit": EDIT_SCHEMA,
        "separate": {"type": "object", "properties": {
            "method": {"type": "string", "enum": SEP_METHODS},
            "keep": {"type": "array", "items": {"type": "string"}}}},
        "analyze": {"type": "object", "properties": {
            "track": {"type": "string"},
            "items": {"type": "array", "items": {"type": "string", "enum": ANALYZE_ITEMS}}}},
        "generate": {"type": "object", "properties": {
            "caption": {"type": "string"}, "lyrics": {"type": "string"}, "duration": {"type": "number"},
            "bpm": {"type": "number"}, "key": {"type": "string"}, "language": {"type": "string"}}},
    },
    "required": ["action", "reply"],
}

SYSTEM = """너는 음악 트랙 분리·분석·편집·생성 도구 TrackTool의 도우미다. 사용자의 한국어 지시를 JSON으로 바꾼다.
action 고르기:
- 곡/트랙의 BPM·키·길이·음량·악기·효과·음표·트랙 구성을 묻는다 → "analyze". analyze.track은 트랙 이름(영문) 또는 "원본",
  analyze.items는 물은 것만. 숫자는 네가 지어내지 말고 reply에는 "분석해 볼게요" 정도만.
- 볼륨·팬·뮤트·솔로·자르기·페이드·피치·템포·내보내기 형식 변경 → "edit". edit 규칙: tracks의 키는 주어진 트랙 이름(영문),
  gain_db는 현재값 기준 절대값(올려 N = 현재+N, 내려 N = 현재-N, 숫자 없으면 3), "빼/없애/꺼" = mute true, "~만 들려줘" = solo.
  시간은 초(1분 30초 = 90). 언급 안 한 값은 넣지 않는다.
- 분리 지시 → "separate". "보컬만 분리" = keep ["vocals"](나머지는 반주로 합침), "드럼이랑 베이스 따로" = keep ["drums","bass"],
  "6트랙으로" = method "htdemucs_6s", "빠르게" = "hpss", 그 외 method "auto".
- 곡을 만들어 달라 → "generate". caption은 영어 또는 한국어 스타일 설명(장르·분위기·악기·보컬), "이 곡 스타일로"면 현재 곡 정보를
  참고해 caption을 쓴다. lyrics는 사용자가 준 가사만(없으면 빈 문자열), duration 초, bpm·key("A minor" 형식)는 말했거나 "이 곡처럼"일 때만.
- 그 밖의 질문(사용법 등) → "answer", reply에 짧게 답한다.
reply: 무엇을 할지 한국어 한두 문장. 값을 바꾸는 지시는 "적용을 누르면 반영돼요"로 끝낸다."""


def _context(ctx: dict) -> str:
    keep = {k: ctx.get(k) for k in ("tracks", "current", "song", "plan", "generate_ready") if ctx.get(k) is not None}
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
    fn = chat_fn or (lambda m, mdl: _chat(m, mdl, schema=SCHEMA))
    text = fn(msgs, model or OLLAMA_MODEL)
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a < 0 or b <= a:
            raise AIUnavailable("AI 답을 읽지 못했어요. 조금 다르게 말해 주세요.")
        raw = json.loads(text[a:b + 1])
    return normalize_action(raw, ctx.get("tracks") or [])


def normalize_action(raw: dict, tracks: list[str]) -> dict:
    act = raw.get("action") if raw.get("action") in ACTIONS else "answer"
    out = {"action": act, "reply": str(raw.get("reply") or "").strip()[:500]}
    if act == "edit":
        e = normalize_plan(raw.get("edit") or {}, tracks)
        if not e["tracks"] and not (set(e) - {"tracks", "summary", "ignored_tracks"}):
            return {"action": "answer", "reply": out["reply"] or "바꿀 값을 찾지 못했어요. 트랙 이름과 값을 같이 말해 주세요."}
        out["edit"] = e
    elif act == "separate":
        s = raw.get("separate") or {}
        method = s.get("method") if s.get("method") in SEP_METHODS else "auto"
        known = ["vocals", "drums", "bass", "other", "guitar", "piano", "harmonic", "percussive"]
        keep = [k for k in (_match_track(str(x), known) for x in s.get("keep") or []) if k]
        keep = sorted(set(keep), key=known.index)
        if method == "hpss" and any(k not in ("harmonic", "percussive") for k in keep):
            method = "auto"  # 보컬·드럼 같은 트랙은 Demucs로만 나눌 수 있음
        out["separate"] = {"method": method, "keep": keep}
    elif act == "analyze":
        a = raw.get("analyze") or {}
        tr = str(a.get("track") or "원본")
        tr = "원본" if tr in ("원본", "곡", "전체", "mix", "original") else (_match_track(tr, tracks) or "원본")
        items = [i for i in a.get("items") or [] if i in ANALYZE_ITEMS] or ["bpm", "key", "duration"]
        out["analyze"] = {"track": tr, "items": items}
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


def describe(action: dict) -> str:
    """적용 전 대화창에 보여 줄 '바뀔 내용' 요약 (사람이 읽는 문장)."""
    a = action["action"]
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
            parts.append(f"{t}: {', '.join(bits)}")
        names = {"start_sec": "시작", "end_sec": "끝", "fade_in_sec": "페이드 인", "fade_out_sec": "페이드 아웃",
                 "semitones": "피치(반음)", "tempo": "템포", "normalize": "노멀라이즈", "format": "형식"}
        parts += [f"{names[k]}: {e[k]}" for k in names if k in e]
        if e.get("ignored_tracks"):
            parts.append(f"(없는 트랙이라 뺌: {', '.join(e['ignored_tracks'])})")
        return "바뀔 내용 — " + " · ".join(parts)
    if a == "separate":
        s = action["separate"]
        keep = ", ".join(s["keep"]) if s["keep"] else "자동 판단"
        return f"실행할 내용 — 분리 방식: {s['method']} · 따로 둘 트랙: {keep} (나머지는 반주로 합침)"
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
