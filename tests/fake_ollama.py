"""테스트용 가짜 Ollama 서버: 지시문의 낱말을 보고 정해진 JSON 답을 돌려준다(실제 AI 아님)."""
import http.server
import json
import threading

CANNED = [
    ("BPM", {"action": "analyze", "reply": "분석해 볼게요.", "analyze": {"track": "원본", "items": ["bpm", "key", "duration"]}}),
    ("효과", {"action": "analyze", "reply": "분석해 볼게요.", "analyze": {"track": "베이스", "items": ["effects", "loudness"]}}),
    ("베이스", {"action": "edit", "reply": "베이스를 3dB 올리고 1분까지 자를게요. 적용을 누르면 반영돼요.",
               "edit": {"tracks": {"베이스": {"gain_db": 3}}, "end_sec": 60, "summary": "베이스 +3dB, 60초까지"}}),
    ("보컬만", {"action": "separate", "reply": "보컬만 따로 두고 나머지는 반주로 합칠게요.", "separate": {"method": "hpss", "keep": ["보컬"]}}),
    ("만들어", {"action": "generate", "reply": "이 곡 분위기로 30초짜리를 만들게요.",
              "generate": {"caption": "chill city pop, female vocal, 100 bpm", "lyrics": "", "duration": 30, "bpm": 100, "key": "A minor", "language": "ko"}}),
]


def start():
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, o):
            b = json.dumps(o, ensure_ascii=False).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            self._json({"models": [{"name": "qwen3:4b"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            last = body["messages"][-1]["content"].split("지시:")[-1]
            ans = next((a for k, a in CANNED if k in last), {"action": "answer", "reply": "분리 탭에서 음원을 올리면 돼요."})
            self._json({"message": {"role": "assistant", "content": json.dumps(ans, ensure_ascii=False)}})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    import time
    s = start()
    print(s.server_address[1], flush=True)
    time.sleep(600)
