"""곡 생성: ACE-Step 1.5(오픈소스, MIT)를 내 PC에서 돌려 가사·스타일 설명으로 보컬이 들어간 곡을 만든다.

ACE-Step은 의존성이 커서 따로 설치하고(install_gen.bat), 자체 API 서버(start_gen.bat,
http://127.0.0.1:8001)를 켜 두면 TrackTool이 그 서버에 요청을 보낸다. 내 PC 안에서만 오간다.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

ACE_URL = os.environ.get("TRACKTOOL_ACESTEP_URL", "http://127.0.0.1:8001")
ACE_KEY = os.environ.get("TRACKTOOL_ACESTEP_KEY")  # ACE-Step 서버에 API 키를 걸었을 때만
LANGS = {"한국어": "ko", "영어": "en", "일본어": "ja", "중국어": "zh", "스페인어": "es", "프랑스어": "fr"}
KEYS = ["자동"] + [f"{n} {m}" for m in ("major", "minor")
                 for n in ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]]
NOTICE = ("생성한 곡은 오리지널인지 확인하고, 판매·배포할 때는 AI로 만들었다고 밝히는 것을 권합니다. "
          "실존 가수 목소리나 특정 곡을 흉내 내도록 지시하지 마세요.")


class GenUnavailable(Exception):
    pass


def _req(path: str, body: dict | None = None, timeout: float = 30):
    headers = {"Content-Type": "application/json"}
    if ACE_KEY:
        headers["Authorization"] = f"Bearer {ACE_KEY}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(ACE_URL + path, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise GenUnavailable("ACE-Step 서버가 API 키를 요구합니다. TRACKTOOL_ACESTEP_KEY 환경변수를 지정해 주세요.") from e
        raise GenUnavailable(f"ACE-Step 서버 오류({e.code}): {e.read().decode('utf-8', 'replace')[:200]}") from e
    except Exception as e:
        raise GenUnavailable("생성 서버(ACE-Step)가 꺼져 있습니다. start_gen.bat을 먼저 실행해 주세요.") from e
    return raw


def health() -> bool:
    try:
        d = json.loads(_req("/health", timeout=3))
        return (d.get("data") or {}).get("status") == "ok" or d.get("status") == "ok"
    except Exception:
        return False


def build_request(caption: str, lyrics: str, duration: float, bpm: float | None, key: str | None,
                  language: str = "ko", steps: int = 8, thinking: bool = False, fmt: str = "wav") -> dict:
    if not caption or not caption.strip():
        raise ValueError("스타일 설명을 입력해 주세요. 예: 잔잔한 시티팝, 여성 보컬, 신스 베이스")
    body = {"prompt": caption.strip(), "lyrics": (lyrics or "").strip() or "[instrumental]",
            "audio_duration": float(min(600, max(10, duration))), "vocal_language": language,
            "inference_steps": int(steps), "batch_size": 1, "audio_format": fmt, "thinking": bool(thinking)}
    if bpm and 30 <= float(bpm) <= 300:
        body["bpm"] = int(round(float(bpm)))
    if key and key != "자동":
        body["key_scale"] = key
    if ACE_KEY:
        body["ai_token"] = ACE_KEY
    return body


def generate(out_dir: str | Path, progress=None, poll_sec: float = 2.0, timeout_sec: float = 3600, **kw) -> Path:
    """곡을 만들어 out_dir에 저장하고 경로를 돌려준다. kw는 build_request 인자."""
    report = progress or (lambda f, m: None)
    body = build_request(**kw)
    report(0.02, "생성 요청 중")
    res = json.loads(_req("/release_task", body))
    task_id = (res.get("data") or {}).get("task_id")
    if not task_id:
        raise GenUnavailable(f"생성 요청이 거절되었습니다: {str(res)[:200]}")
    t0 = time.time()
    while True:
        time.sleep(poll_sec)
        q = json.loads(_req("/query_result", {"task_id_list": [task_id]}))
        items = q.get("data") or []
        item = items[0] if items else {}
        st = item.get("status", 0)
        if st == 1:
            break
        if st == 2:
            raise GenUnavailable(f"생성에 실패했습니다: {str(item.get('result') or item)[:300]}")
        el = time.time() - t0
        if el > timeout_sec:
            raise GenUnavailable("생성이 너무 오래 걸려 중단했습니다.")
        report(min(0.9, 0.05 + el / 300), f"생성 중 ({el:.0f}초 경과)")
    result = item.get("result")
    entries = json.loads(result) if isinstance(result, str) else (result or [])
    if isinstance(entries, dict):
        entries = [entries]
    file_url = next((e.get("file") for e in entries if e.get("file")), None)
    if not file_url:
        raise GenUnavailable("생성 결과에 오디오 파일이 없습니다.")
    if file_url.startswith("http"):  # 같은 서버의 주소만 받음
        u = urllib.parse.urlparse(file_url)
        file_url = u.path + ("?" + u.query if u.query else "")
    report(0.93, "결과 받는 중")
    data = _req(file_url if file_url.startswith("/") else "/" + file_url, timeout=120)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = body["audio_format"].replace("wav32", "wav")
    path = out_dir / f"generated_{time.strftime('%Y%m%d_%H%M%S')}.{ext}"
    path.write_bytes(data)
    (path.with_suffix(".json")).write_text(json.dumps({k: v for k, v in body.items() if k != "ai_token"},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")
    report(1.0, "완료")
    return path
