"""생성 탭 연결 테스트: ACE-Step API를 흉내 내는 가짜 서버로 요청→진행 확인→결과 받기를 검사한다.
(실제 ACE-Step 모델 품질은 검사하지 않음)   python tests/test_generate.py"""
import http.server
import json
import os
import sys
import atexit
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

from tracktool.audio_io import load_audio, save_audio  # noqa: E402


def fake_server(wav: Path, calls: list):
    state = {"polls": 0}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._json({"data": {"status": "ok"}})
            if self.path.startswith("/v1/audio?path="):
                b = wav.read_bytes()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers()
                return self.wfile.write(b)
            self._json({"detail": "not found"}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            if self.path == "/release_task":
                return self._json({"data": {"task_id": "t1", "status": 0, "queue_position": 0}})
            if self.path == "/query_result":
                state["polls"] += 1
                if state["polls"] < 2:
                    return self._json({"data": [{"task_id": "t1", "status": 0}]})
                res = json.dumps([{"file": "/v1/audio?path=%2Ftmp%2Fapi_audio%2Ft1.wav"}])
                return self._json({"data": [{"task_id": "t1", "status": 1, "result": res}]})
            self._json({"detail": "no"}, 404)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def run():
    tmp = Path(tempfile.mkdtemp(prefix="tracktool_gen_"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # 시험 결과가 디스크에 쌓이지 않게
    t = np.arange(44100 * 12) / 44100
    save_audio(np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2), 44100, tmp / "fake.wav", "wav")
    calls = []
    srv = fake_server(tmp / "fake.wav", calls)
    import tracktool.generate as g
    g.ACE_URL = f"http://127.0.0.1:{srv.server_address[1]}"
    assert g.health()
    p = g.generate(tmp / "out", poll_sec=0.05, caption="잔잔한 시티팝, 여성 보컬", lyrics="[verse]\n노을 진 강변",
                   duration=12, bpm=100, key="A minor", language="ko", steps=8)
    a, sr = load_audio(p)
    assert abs(a.shape[1] / sr - 12) < 0.01
    req = calls[0][1]
    print("보낸 요청:", req)
    assert calls[0][0] == "/release_task" and req["prompt"].startswith("잔잔한") and req["bpm"] == 100
    assert req["key_scale"] == "A minor" and req["vocal_language"] == "ko" and req["audio_duration"] == 12.0
    req2 = g.build_request("piano", "", 5, 0, "자동")
    assert req2["lyrics"] == "[instrumental]" and req2["audio_duration"] == 10 and "bpm" not in req2 and "key_scale" not in req2
    try:
        g.build_request("", "x", 30, 0, None); raise AssertionError
    except ValueError:
        pass
    srv.shutdown()
    g.ACE_URL = "http://127.0.0.1:9"
    assert not g.health()
    try:
        g.generate(tmp, caption="x", lyrics="", duration=10, bpm=0, key=None); raise AssertionError
    except g.GenUnavailable as e:
        print("서버 꺼짐 안내:", e)
    print("저장:", p.name, "+", p.with_suffix(".json").name)
    print("\n모든 테스트 통과.")


if __name__ == "__main__":
    run()
