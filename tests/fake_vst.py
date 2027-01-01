"""tests/test_pb.py가 쓰는 가짜 VST3 악기. pb.render_vst(loader="fake_vst:load")로 따로 띄운 프로세스에서 불린다.

진짜 VST3처럼 주 스레드가 아닌 곳에서 처음 부르면 실패하고, 매개변수(gain)를 가진다. 경로 이름에 crash가 있으면 연주하다
프로세스가 죽고, slow가 있으면 연주가 오래 걸린다.
통째 상태(raw_state)는 Surge XT처럼 넣은 즉시가 아니라 다음 연주를 시작할 때 적용된다(새 PC에서 잰 동작). 그래서 상태를
넣은 바로 뒤에 바꾼 매개변수는 그 연주에서 덮어써진다.
또 pedalboard처럼 읽는 값(gain)은 악기 안의 값과 따로 기억된다. 통째 상태로 소리가 처음 값으로 돌아가도 읽는 값은 앞 연주의
값으로 남고, 읽는 값과 같은 값을 넣으면 악기에 전하지 않는다(새 PC에서 같은 params로 연달아 연주하면 한 번 걸러 먹지 않음).
parameters["gain"].raw_value(0~1, gain 0~2를 옮긴 값)로 넣으면 늘 전한다."""
import os
import threading
import time

import numpy as np


class _Param:
    def __init__(self, owner):
        self.owner = owner

    @property
    def raw_value(self):
        return self.owner._seen / 2

    @raw_value.setter
    def raw_value(self, v):
        self.owner._seen = self.owner._sound = float(v) * 2


class FakeInstrument:
    is_instrument = True

    def __init__(self, path):
        self.path = path
        self._sound = self._seen = 1.0   # 소리에 쓰는 값, pedalboard가 기억하는 읽는 값
        self.parameters = {"gain": _Param(self)}
        self._pending = None

    @property
    def gain(self):
        return self._seen

    @gain.setter
    def gain(self, v):
        if float(v) != self._seen:  # 같은 값이면 악기에 전하지 않는다
            self._seen = self._sound = float(v)

    @property
    def octave(self):
        return 0.0

    @octave.setter
    def octave(self, v):  # pedalboard처럼 범위를 벗어난 값은 오류를 낸다
        if not -3 <= v <= 3:
            raise ValueError(f"Value {v} is out of range")

    @property
    def raw_state(self):
        return f"gain={self._sound!r}".encode()

    @raw_state.setter
    def raw_state(self, data):
        self._pending = bytes(data)  # 다음 연주를 시작할 때 적용

    def reset(self):
        pass

    def __call__(self, msgs, duration, sample_rate, num_channels):
        if self._pending is not None:
            self._sound, self._pending = float(self._pending.decode().split("=", 1)[1]), None  # 읽는 값은 그대로 남는다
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
                y[i:j] += self._sound * v / 127 * np.sin(2 * np.pi * 440 * 2 ** ((m[1] - 69) / 12) * np.arange(j - i) / sample_rate)
        return np.stack([y] * num_channels)


def load(path):
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(f"Plugin {path} must be reloaded on the main thread")
    return FakeInstrument(path)
