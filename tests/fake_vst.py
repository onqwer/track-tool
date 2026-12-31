"""tests/test_pb.py가 쓰는 가짜 VST3 악기. pb.render_vst(loader="fake_vst:load")로 따로 띄운 프로세스에서 불린다.

진짜 VST3처럼 주 스레드가 아닌 곳에서 처음 부르면 실패하고, 매개변수(gain)를 가진다. 경로 이름에 crash가 있으면 연주하다
프로세스가 죽고, slow가 있으면 연주가 오래 걸린다.
통째 상태(raw_state)는 Surge XT처럼 넣은 즉시가 아니라 다음 연주를 시작할 때 적용된다(새 PC에서 잰 동작). 그래서 상태를
넣은 바로 뒤에 바꾼 매개변수는 그 연주에서 덮어써진다."""
import os
import threading
import time

import numpy as np


class FakeInstrument:
    is_instrument = True

    def __init__(self, path):
        self.path = path
        self.gain = 1.0
        self.parameters = {"gain": None}
        self._pending = None

    @property
    def raw_state(self):
        return f"gain={self.gain!r}".encode()

    @raw_state.setter
    def raw_state(self, data):
        self._pending = bytes(data)  # 다음 연주를 시작할 때 적용

    def reset(self):
        pass

    def __call__(self, msgs, duration, sample_rate, num_channels):
        if self._pending is not None:
            self.gain, self._pending = float(self._pending.decode().split("=", 1)[1]), None
        if "crash" in self.path:
            os._exit(3)
        if "slow" in self.path:
            time.sleep(30)
        n = int(duration * sample_rate)
        y, on = np.zeros(n, np.float32), {}
        for m, t in msgs:
            if m[0] & 0xF0 == 0x90:
                on[m[1]] = (t, m[2])
            elif m[1] in on:
                a, v = on.pop(m[1])
                i, j = int(a * sample_rate), min(int(t * sample_rate), n)
                y[i:j] += self.gain * v / 127 * np.sin(2 * np.pi * 440 * 2 ** ((m[1] - 69) / 12) * np.arange(j - i) / sample_rate)
        return np.stack([y] * num_channels)


def load(path):
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(f"Plugin {path} must be reloaded on the main thread")
    return FakeInstrument(path)
