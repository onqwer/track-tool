"""진행 상태. 작업을 시작한 화면과 상관없이 PC 쪽에 기록해서, 어느 탭에 있든 새로고침한 뒤에도 보이게 한다."""
from __future__ import annotations

import functools
import html
import inspect
import threading
import time

DONE_SEC = 20  # 끝난 뒤 결과를 보여 주는 시간
_lock = threading.Lock()
_running: list[dict] = []
_last: dict | None = None
_finished = 0


class _Tracked:
    """Gradio 진행률 객체를 감싸 같은 값을 여기에도 적는다."""

    def __init__(self, inner, job):
        self.inner, self.job = inner, job

    def __call__(self, frac, desc=None, **kw):
        self.job.update(frac=min(max(float(frac), 0.0), 1.0), msg=desc or self.job["msg"])
        return self.inner(frac, desc=desc, **kw)


class Step(_Tracked):
    """한 작업의 한 단계. 무엇을 하는 중인지 앞에 붙여 알린다."""

    def __init__(self, outer, head):
        self.outer, self.head = outer, head

    def __call__(self, frac, desc=None, **kw):
        return self.outer(frac, desc=" · ".join(filter(None, (self.head, desc))), **kw)


def job(title: str):
    """화면 동작 함수에 붙인다. 다른 작업 안에서 불리면(진행률을 넘겨받으면) 따로 세지 않는다."""
    def deco(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def run(*args, **kw):
            global _last, _finished
            b = sig.bind(*args, **kw)
            b.apply_defaults()
            inner = b.arguments.get("progress")
            if isinstance(inner, _Tracked):
                return fn(*b.args, **b.kwargs)
            j = {"title": title, "frac": None, "msg": "", "start": time.monotonic(), "error": None}
            if inner is not None:
                b.arguments["progress"] = _Tracked(inner, j)
            with _lock:
                _running.append(j)
            try:
                return fn(*b.args, **b.kwargs)
            except Exception as e:
                j["error"] = str(getattr(e, "message", None) or e)
                raise
            finally:
                j["end"] = time.monotonic()
                with _lock:
                    _running.remove(j)
                    _last = j
                    _finished += 1
        return run
    return deco


def finished() -> int:
    return _finished


def _sec(s: float) -> str:
    s = int(s)
    return f"{s // 60}분 {s % 60}초" if s >= 60 else f"{s}초"


def status_html() -> str:
    now = time.monotonic()
    with _lock:
        jobs, last = [dict(j) for j in _running], _last
    if jobs:
        rows = []
        for j in jobs:
            f = j["frac"]
            pct = "" if f is None else f" {f * 100:.0f}%"
            msg = f" · {html.escape(j['msg'])}" if j["msg"] else ""
            bar = '<i class="wait"></i>' if f is None else f'<i style="width:{f * 100:.1f}%"></i>'
            rows.append(f'<div class="tt-job"><b>⏳ {j["title"]}{pct}</b>{msg} · {_sec(now - j["start"])} 지남<div class="bar">{bar}</div></div>')
        return "".join(rows)
    if last and now - last["end"] < DONE_SEC:
        if last["error"]:
            return f'<div class="tt-job"><b>⚠️ {last["title"]} 실패</b> · {html.escape(last["error"][:200])}</div>'
        return f'<div class="tt-job"><b>✅ {last["title"]} 완료</b> · {_sec(last["end"] - last["start"])} 걸림</div>'
    return ""
