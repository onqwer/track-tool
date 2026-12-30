"""음표를 악기로 연주한다(재구현).

악기 소스는 둘이다: 원래 트랙에서 음마다 잘라 낸 소리(Sampled)와 내장 신스(Synth).
가장 가까운 음을 속도 비율로 옮기는 방식은 Tone.js의 Sampler, 되풀이 구간과 세기 처리는 TinySoundFont를 참고했다(둘 다 MIT)."""
from __future__ import annotations

import threading

import numpy as np

PLAY_VERSION = 3    # 연주 방식이 바뀌면 올린다(만들어 둔 파일을 다시 만든다)
LEAD = 0.003        # 소리가 커지는 순간보다 이만큼 앞에서 자른다
RELEASE = 0.06
LAYERS, CLEAN, VEL = 3, 0.3, 4.0  # 높이마다 모을 세기 층 수, 깨끗하다고 볼 겹침 비율, 세기 차이의 무게(tests/measure_tone.py로 정함)
TONE_OCT, TONE_DB = 0.5, 12.0     # 톤 맞춤: 고르게 펴는 너비(옥타브), 최대 보정(dB)
hz = lambda p: 440.0 * 2 ** ((p - 69) / 12)  # noqa: E731

# 이름: (화면 이름, 배음 크기, 배음별 줄어드는 빠르기, 커지는 시간, 여운, 살짝 어긋난 겹 수)
# 크기와 빠르기는 귀에 익은 악기 갈래를 흉내 낸 근사값이다
SYNTHS = {
    "bass": ("신스 베이스", lambda k: 1 / k ** 1.4, lambda k: 0.6 + 0.9 * (k - 1), 0.004, 0.06, 1),
    "saw": ("신스 리드", lambda k: 1 / k, lambda k: 0.1 * k, 0.006, 0.08, 3),
    "square": ("신스 스퀘어", lambda k: (k % 2) / k, lambda k: 0.05 * k, 0.005, 0.06, 1),
    "pad": ("신스 패드", lambda k: 1 / k ** 1.7, lambda k: 0.02 * k, 0.12, 0.35, 3),
    "pluck": ("플럭", lambda k: 1 / k ** 1.1, lambda k: 3 + 2.2 * k, 0.003, 0.12, 1),
    "piano": ("피아노 비슷하게", lambda k: 1 / k ** 1.6, lambda k: 0.9 + 0.7 * k, 0.003, 0.15, 1),
    "epiano": ("일렉 피아노", lambda k: {1: 1, 2: .18, 3: .05, 4: .22, 14: .05}.get(k, 0), lambda k: 0.9 + 0.6 * k, 0.003, 0.15, 1),
    "organ": ("오르간", lambda k: {1: 1, 2: .8, 3: .6, 4: .4, 6: .3, 8: .25}.get(k, 0), lambda k: 0, 0.006, 0.05, 1),
}


class Synth:
    """배음을 하나씩 더해 만드는 신스. 들을 수 있는 높이까지만 더하므로 접힘 잡음이 없다."""

    def __init__(self, kind: str, sr: int):
        self.label, self.amp, self.fall, self.attack, self.release, self.layers = SYNTHS[kind]
        self.sr = sr

    def tone(self, pitch: int, n: int) -> np.ndarray:
        t = np.arange(n) / self.sr
        out = np.zeros((2, n), np.float32)
        spread = [0.0] if self.layers == 1 else [-5.0, 0.0, 5.0]  # 센트. 가운데를 가장 크게 두어 음높이가 흔들리지 않게 한다
        for j, c in enumerate(spread):
            f = hz(pitch + c / 100)
            w = np.zeros(n)
            for k in range(1, min(int(min(self.sr / 2 * 0.95, 16000) / f), 60) + 1):
                a = self.amp(k)
                if a:
                    w += a * np.exp(-self.fall(k) * t) * np.sin(2 * np.pi * f * k * t + j * k)
            side = 0.35 * np.sign(c)
            w *= 0.35 if c else 1.0
            out[0] += (w * (1 - side)).astype(np.float32)
            out[1] += (w * (1 + side)).astype(np.float32)
        r = max(int(self.attack * self.sr), 1)
        x = np.linspace(0, 1, min(r, n), endpoint=False)
        out[:, :r] *= np.sin(x * np.pi / 2) ** (2 if self.attack < 0.01 else 0.8)  # 천천히 커지는 소리도 시작은 바로 들리게
        return out * 0.25


def _pitch_of(y: np.ndarray, sr: int, pitch: int) -> float:
    """실제 소리의 음높이(반음 단위). 배음 자리의 봉우리로 재고, 믿을 만한 봉우리가 없으면 적힌 음높이를 돌려준다."""
    n = 1 << 17
    y = y[:n]
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), n))
    got = []
    for k in range(1, 7):
        c = hz(pitch) * k * n / sr
        a, b = int(c * 2 ** (-0.6 / 12)), int(c * 2 ** (0.6 / 12)) + 2
        if b >= len(s) - 1 or a < 1:
            break
        i = a + int(np.argmax(s[a:b]))
        if i <= a + 1 or i >= b - 2:  # 범위 끝이면 봉우리가 아니라 이웃 소리의 비탈이다
            continue
        w = np.arange(max(int(i * 2 ** (-0.25 / 12)), 1), int(i * 2 ** (0.25 / 12)) + 2)  # 살짝 어긋난 여러 겹이면 그 가운데를 잰다
        got.append((float(s[i]), pitch + 12 * np.log2(float((w * s[w] ** 2).sum() / (s[w] ** 2).sum()) / c)))
    if not got:
        return float(pitch)
    got = [g for g in got if g[0] > 0.1 * max(got)[0]]
    mid = max(got)[1]
    near = [(w, q) for w, q in got if abs(q - mid) < 0.15]
    return float(sum(w * q for w, q in near) / sum(w for w, _ in near))


class Sampled:
    """원래 트랙에서 음마다 가장 깨끗하게 들리는 소리를 잘라 만든 악기."""
    label = "원래 소리로 다시 연주"
    release = RELEASE

    def __init__(self, audio: np.ndarray, notes: list[tuple[float, float, int, float]], sr: int):
        self.sr, self.zones, self.layers = sr, {}, {}
        notes = sorted(notes)
        by: dict[int, list] = {}
        for i, (s, e, p, v) in enumerate(notes):
            near = [m for m in notes[max(i - 40, 0):i + 40] if m is not notes[i] and m[0] < e and m[1] > s]
            over = sum(min(e, m[1]) - max(s, m[0]) for m in near) / max(e - s, 1e-3)
            by.setdefault(p, []).append((over - 0.6 * min(e - s, 1.0) - 0.5 * v, i, near, over))
        for p, c in by.items():
            c = sorted(c, key=lambda x: x[:2])
            for _, i, near, _ in c[:3]:
                z = self._cut(audio, notes, i, near)
                if z:
                    self.zones[p] = z
                    break
            if p in self.zones:
                self.layers[p] = self._layers(audio, notes, c, self.zones[p])
        self.made: dict[tuple[int, int], np.ndarray] = {}

    def _layers(self, audio, notes, cands, main):
        """같은 높이에서 세기가 다른 깨끗한 소리를 LAYERS개까지 더 모은다. 세게 친 소리는 더 밝아서, 세기에 맞는 소리를 쓰면 원래 톤에 가깝다."""
        clean = [x for x in cands if x[3] <= CLEAN]
        if len(clean) < 2:
            return [main]
        vs = np.array([max(notes[x[1]][3], 0.05) for x in clean])
        want = np.quantile(vs, np.linspace(0, 1, LAYERS))
        picked: list[int] = []
        for w in want:  # 세기 범위를 고르게 덮도록, 각 목표 세기에 가장 가까운 소리
            j = min((j for j in range(len(clean)) if j not in picked), key=lambda j: abs(np.log(vs[j] / w)), default=None)
            if j is not None:
                picked.append(j)
        out = [main]
        for j in picked:
            if abs(np.log(vs[j] / main["v"])) < 0.15:
                continue
            z = self._cut(audio, notes, clean[j][1], clean[j][2])
            if z and all(abs(np.log(z["v"] / o["v"])) >= 0.15 for o in out):
                out.append(z)
        return sorted(out, key=lambda z: z["v"])

    def pick(self, pitch: int, v: float):
        """연주할 음(높이, 세기)에 쓸 소리 (높이, 층 번호): 높이 차이(반음)와 세기 차이(VEL×로그 비율)의 합이 가장 작은 것.
        어느 높이에도 층이 하나뿐이면 None(예전처럼 가장 가까운 높이의 소리를 쓴다. 내 소리·음 하나 옮기기가 이 경우다)."""
        if not any(len(zs) > 1 for zs in self.layers.values()):
            return None
        best = None
        for q, zs in self.layers.items():
            for j, z in enumerate(zs):
                c = abs(q - pitch) + VEL * abs(np.log(max(v, 0.05) / z["v"]))
                if best is None or c < best[0] - 1e-9 or (abs(c - best[0]) < 1e-9 and q < best[1]):
                    best = (c, q, j)
        return best[1], best[2]

    def _cut(self, audio, notes, i, near):
        sr = self.sr
        s, e, p, v = notes[i]
        a, b = max(int((s - 0.05) * sr), 0), min(int((e + 0.05) * sr), audio.shape[1])
        y = audio[:, a:b].astype(np.float64)
        if y.shape[1] < sr * 0.08:
            return None
        if near:
            y = _only(y, p, [m[2] for m in near], sr)
        h = max(int(sr * 0.002), 1)
        env = np.sqrt(np.convolve((y ** 2).mean(0), np.ones(h) / h, "same"))
        top = env.max()
        if top < 1e-4:
            return None
        want = int(s * sr) - a
        zone = env[:min(want + int(0.08 * sr), len(env))]
        on = int(np.argmax(zone > zone.max() * 0.3))
        start = max(on - int(LEAD * sr), 0)
        y = y[:, start:]
        end = min(int((e - s) * sr) + int(LEAD * sr), y.shape[1])
        y = y[:, :max(end, int(sr * 0.06))]
        r = max(int(0.002 * sr), 1)
        y[:, :r] *= np.sin(np.linspace(0, np.pi / 2, r, endpoint=False)) ** 2
        tune = _pitch_of(y.mean(0)[int(0.02 * sr):], sr, p)
        loop = _loop(y, sr, hz(tune))
        if loop[1] <= loop[0]:  # 되풀이할 수 없는 소리는 끝에서 뚝 끊기지 않게 줄인다
            x = min(int(0.03 * sr), y.shape[1] // 2)
            y[:, -x:] *= np.cos(np.linspace(0, np.pi / 2, x)) ** 2
        return {"y": y, "tune": tune, "v": max(v, 0.05), "loop": loop}

    def tone(self, pitch: int, n: int, which=None) -> np.ndarray:
        if not self.zones:
            return np.zeros((2, n), np.float32)
        z = self.layers[which[0]][which[1]] if which else self.zones[min(self.zones, key=lambda q: (abs(q - pitch), q))]
        ratio = 2 ** ((pitch - z["tune"]) / 12)
        lead = LEAD * self.sr
        at = (np.arange(n) - lead) * ratio + lead  # 커지는 순간은 음높이를 바꿔도 제자리에 둔다
        at = np.maximum(at, 0)
        y, (a, b, slope) = z["y"], z["loop"]
        gain = np.ones(n)
        if b > a:
            past = at >= b
            turns = np.floor((at[past] - a) / (b - a))
            at[past] = a + (at[past] - a) % (b - a)
            gain[past] = slope ** turns
        last = y.shape[1] - 1
        alive = at < last
        at = np.minimum(at, last)
        i = np.minimum(at.astype(int), last - 1)
        f = at - i
        x = min(int(0.002 * self.sr), n)
        gain[:x] *= np.sin(np.linspace(0, np.pi / 2, x, endpoint=False)) ** 2
        return (((y[:, i] * (1 - f) + y[:, i + 1] * f) * gain * alive) / z["v"]).astype(np.float32)


def _only(y: np.ndarray, pitch: int, others: list[int], sr: int) -> np.ndarray:
    """겹쳐 난 다른 음의 배음 자리를 줄인다. 두 음의 배음이 만나는 자리는 배음 번호에 따라 나눈다(근사값)."""
    n = 4096
    hop = n // 4
    m = int(np.ceil(y.shape[1] / hop)) + 4
    pad = np.pad(y, ((0, 0), (n, m * hop + n - y.shape[1])))
    f = np.fft.rfftfreq(n, 1 / sr)

    def comb(p):
        k = np.maximum(np.round(f / hz(p)), 1)
        return np.exp(-0.5 * ((f - k * hz(p)) / (1.6 * sr / n)) ** 2) / k
    mine = comb(pitch)
    other = sum(comb(p) for p in others)
    mask = (mine + 1e-3) / (mine + other + 1e-3)
    w = np.hanning(n + 1)[:-1]
    out = np.zeros_like(pad)
    for i in range(0, pad.shape[1] - n, hop):
        out[:, i:i + n] += np.fft.irfft(np.fft.rfft(pad[:, i:i + n] * w) * mask, n) * w
    return out[:, n:n + y.shape[1]] / 1.5


def _loop(y: np.ndarray, sr: int, f: float) -> tuple[int, int, float]:
    """길게 늘일 때 되풀이할 구간 (처음, 끝, 한 바퀴마다 줄어드는 비율). 못 찾으면 되풀이하지 않는다."""
    n = y.shape[1]
    if n < sr * 0.12:
        return 0, 0, 1.0
    m = y.mean(0)
    b = n - int(0.012 * sr)
    w = max(int(sr / f * 2), int(0.008 * sr))
    if b - w < n * 0.3:
        return 0, 0, 1.0
    ref = m[b - w:b]
    best, a = -1.0, 0
    lo, hi = max(int(n * 0.25), int(0.04 * sr), w), b - max(int(0.05 * sr), int(sr / f * 4))
    for c in range(lo, hi, 2):
        q = m[c - w:c]
        d = float(q @ ref) / (np.sqrt(float(q @ q) * float(ref @ ref)) + 1e-12)
        if d > best:
            best, a = d, c
    if best < 0.8:
        return 0, 0, 1.0
    slope = float(np.clip(np.sqrt((ref @ ref) / (m[a - w:a] @ m[a - w:a] + 1e-12)), 0.2, 1.0))
    x = min(int(0.012 * sr), a, b - a)  # 이음매를 겹쳐 바꾼다
    k = np.linspace(0, 1, x)
    y[:, b - x:b] = y[:, b - x:b] * (1 - k) + y[:, a - x:a] * slope * k
    return a, b, slope


def perform(notes: list[tuple[float, float, int, float]], seconds: float, sr: int, voice) -> np.ndarray:
    """(시작, 끝, 음높이, 세기) 목록을 연주해 (2, 샘플) 소리를 만든다."""
    size = int(round(seconds * sr))
    out = np.zeros((2, size), np.float32)
    notes = [n for n in notes if n[0] < seconds and n[1] > n[0]]
    rel, lead = int(voice.release * sr), int(LEAD * sr) if isinstance(voice, Sampled) else 0
    pick = getattr(voice, "pick", None)  # 세기 층이 있으면 음마다 높이·세기에 맞는 소리를 고른다
    which = [(p, pick(p, v) if pick else None) for _, _, p, v in notes]
    longest: dict = {}
    for (s, e, _, _), k in zip(notes, which):
        longest[k] = max(longest.get(k, 0), int((min(e, seconds) - s) * sr) + rel + lead)
    fade = np.cos(np.linspace(0, np.pi / 2, rel)) ** 2  # 여운
    for k, n in longest.items():
        base = voice.tone(k[0], n, k[1]) if k[1] is not None else voice.tone(k[0], n)
        for (s, e, q, v), kk in zip(notes, which):
            if kk != k:
                continue
            hold = int((min(e, seconds) - s) * sr) + lead
            w = base[:, :hold + rel] * v
            w[:, hold:] *= fade[:w.shape[1] - hold]
            a = int(round(s * sr)) - lead
            cut = max(-a, 0)
            a = max(a, 0)
            w = w[:, cut:cut + size - a]
            out[:, a:a + w.shape[1]] += w
    x = min(int(0.01 * sr), size)
    if x:
        out[:, -x:] *= np.linspace(1, 0, x)  # 여운이 곡 끝에 걸려도 뚝 끊기지 않게
    return out


def _avg_spec(y: np.ndarray, notes, sr: int, n: int = 4096) -> np.ndarray | None:
    """음표가 울리는 칸만 모은 평균 파워 스펙트럼."""
    m = y.mean(0).astype(np.float64)
    if len(m) < n:
        return None
    starts = np.arange(0, len(m) - n + 1, n // 2)
    mid = (starts + n / 2) / sr
    on = np.zeros(len(starts), bool)
    for s, e, _, _ in notes:
        on |= (mid >= s) & (mid <= e + 0.05)
    if not on.any():
        return None
    w = np.hanning(n)
    return np.mean([np.abs(np.fft.rfft(m[a:a + n] * w)) ** 2 for a in starts[on]], axis=0)


def match_tone(new: np.ndarray, old: np.ndarray, notes, ref_notes=None, sr: int = 44100) -> np.ndarray:
    """다시 연주한 소리의 톤(주파수별 평균 크기)을 원래 트랙에 맞춘다. 맞춤 EQ(매치 EQ)와 같은 생각이다.
    주파수마다 원래/새 소리의 평균 크기 비를 TONE_OCT 옥타브 너비로 고르게 펴고 ±TONE_DB로 묶어 위상이 바뀌지 않는 필터로 건다.
    전체 크기는 바꾸지 않는다(match_level이 맞춘다). ref_notes는 원래 트랙의 음표(없으면 notes)."""
    n = 4096
    a, b = _avg_spec(new, notes, sr, n), _avg_spec(old, notes if ref_notes is None else ref_notes, sr, n)
    if a is None or b is None or a.sum() <= 0 or b.sum() <= 0:
        return new
    f = np.fft.rfftfreq(n, 1 / sr)
    lf = np.log2(np.maximum(f, 20.0))
    ca, cb = np.cumsum(a), np.cumsum(b)
    lo = np.searchsorted(lf, lf - TONE_OCT / 2)
    hi = np.minimum(np.searchsorted(lf, lf + TONE_OCT / 2, "right"), len(f) - 1)
    sa = (ca[hi] - ca[lo] + a[lo]) / (hi - lo + 1)
    sb = (cb[hi] - cb[lo] + b[lo]) / (hi - lo + 1)
    floor_a, floor_b = sa.max() * 1e-6, sb.max() * 1e-6
    g = 10 * np.log10((sb + floor_b) / (sa + floor_a))
    g = np.clip(g - np.sum(g * sa) / np.sum(sa), -TONE_DB, TONE_DB)  # 새 소리가 실제로 있는 곳 기준으로 0dB
    g[(sa < floor_a * 10) | (sb < floor_b * 10)] = 0.0  # 한쪽에 소리가 없는 곳은 건드리지 않는다
    h = np.roll(np.fft.irfft(10 ** (g / 20), n), n // 2) * np.hanning(n + 1)[:-1]
    size = new.shape[1]
    m = 1 << int(np.ceil(np.log2(size + n)))
    out = np.fft.irfft(np.fft.rfft(new.astype(np.float64), m, axis=1) * np.fft.rfft(h, m), m, axis=1)[:, n // 2:n // 2 + size]
    return out.astype(np.float32)


def match_level(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """다시 연주한 소리의 크기를 원래 트랙에 맞춘다. 1을 넘으면 그만큼 줄인다."""
    a, b = float(np.sqrt(np.mean(new ** 2))), float(np.sqrt(np.mean(old ** 2)))
    if a < 1e-7:
        return new
    g = min(b / a, 0.99 / float(np.abs(new).max()))
    return (new * g).astype(np.float32)


FONT = "MuseScore_General.sf3"  # MIT, https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/ (모델 폴더에 두면 쓴다)
# General MIDI의 악기 128개. 여덟 개씩 한 갈래: 갈래 이름, 여운(초), 악기들
GM = [("건반", .25, "피아노,밝은 피아노,일렉 그랜드,홍키통크 피아노,일렉 피아노,FM 일렉 피아노,하프시코드,클라비넷"),
      ("맑은 타악기", .3, "첼레스타,글로켄슈필,오르골,비브라폰,마림바,실로폰,튜블러 벨,덜시머"),
      ("오르간", .08, "오르간,퍼커시브 오르간,록 오르간,교회 오르간,리드 오르간,아코디언,하모니카,반도네온"),
      ("기타", .15, "나일론 기타,통기타,재즈 기타,일렉 기타,뮤트 기타,오버드라이브 기타,디스토션 기타,기타 하모닉스"),
      ("베이스", .1, "콘트라베이스,베이스 기타,피크 베이스,프렛리스 베이스,슬랩 베이스,팝 베이스,신스 베이스,신스 베이스 2"),
      ("현악기", .15, "바이올린,비올라,첼로,콘트라베이스 활,트레몰로 현악,피치카토,하프,팀파니"),
      ("합주와 합창", .3, "현악 합주,느린 현악 합주,신스 현악,신스 현악 2,합창 아,합창 우,신스 보이스,오케스트라 히트"),
      ("금관악기", .1, "트럼펫,트롬본,튜바,뮤트 트럼펫,호른,브라스 합주,신스 브라스,신스 브라스 2"),
      ("색소폰과 목관", .1, "소프라노 색소폰,색소폰,테너 색소폰,바리톤 색소폰,오보에,잉글리시 호른,바순,클라리넷"),
      ("피리", .12, "피콜로,플루트,리코더,팬플루트,병 불기,샤쿠하치,휘파람,오카리나"),
      ("신스 리드", .08, "신스 스퀘어 리드,신스 리드,칼리오페 리드,치프 리드,차랑 리드,보이스 리드,5도 리드,베이스 리드"),
      ("신스 패드", .4, "판타지아 패드,신스 패드,폴리신스 패드,스페이스 보이스,유리 패드,메탈 패드,헤일로 패드,스윕 패드"),
      ("신스 효과", .4, "아이스 레인,사운드트랙,크리스털,앳모스피어,브라이트니스,고블린,에코 드롭,스타 테마"),
      ("세계 악기", .2, "시타르,밴조,샤미센,고토,칼림바,백파이프,피들,셰나이"),
      ("음 있는 타악기", .3, "팅커 벨,아고고,스틸 드럼,우드블록,타이코,멜로딕 탐,신스 드럼,거꾸로 심벌"),
      ("효과음", .2, "기타 줄 소리,숨소리,파도,새소리,전화벨,헬리콥터,박수,총소리")]
# 이름: (화면 이름, General MIDI 번호, 여운)
FONTS = {f"gm{i * 8 + j}": (n, i * 8 + j, rest) for i, (_, rest, names) in enumerate(GM) for j, n in enumerate(names.split(","))}
KITS = {f"kit{n}": (name, n, .05) for name, n in (("드럼 키트", 0), ("룸 드럼", 8), ("파워 드럼", 16), ("일렉트로닉 드럼", 24), ("TR-808 드럼", 25),
                                                  ("재즈 드럼", 32), ("브러시 드럼", 40), ("오케스트라 타악기", 48))}
USUAL = ["gm0", "gm4", "gm16", "gm24", "gm25", "gm27", "gm30", "gm32", "gm33", "gm38", "gm40", "gm48", "gm56", "gm65", "gm73", "gm81", "gm89"]
LOUDER = {0, 1, 3}  # 이 피아노들은 음색 파일에서 세기 80~109의 소리만 20dB쯤 작게 나와(실제로 잼) 그 위 세기로 친다
QUIET = 4096        # 앞에 울리던 소리를 끈 뒤 버리는 샘플 수


_fonts: dict = {}
_font_lock = threading.Lock()


class Font:
    """실제 악기를 녹음한 음색 파일로 연주한다."""

    def __init__(self, kind: str, sr: int):
        import tinysoundfont
        self.label, self.preset, self.release = (FONTS | KITS)[kind]
        self.kit = kind in KITS
        with _font_lock:
            if sr not in _fonts:  # 파일을 여는 데 4초쯤 걸려서 한 번만 연다
                s = tinysoundfont.Synth(samplerate=sr)
                _fonts[sr] = s, s.sfload(str(font_file()))
        self.synth, self.font = _fonts[sr]

    def tone(self, pitch: int, n: int) -> np.ndarray:
        with _font_lock:
            ch = 9 if self.kit else 0
            self.synth.program_select(ch, self.font, 128 if self.kit else 0, self.preset, self.kit)
            self.synth.sounds_off(ch)
            self.synth.generate(QUIET)  # 끈 소리의 꼬리가 이 음 앞에 섞이지 않게
            self.synth.noteon(ch, int(pitch), 120 if not self.kit and self.preset in LOUDER else 100)
            y = np.frombuffer(bytes(self.synth.generate(n)), np.float32).reshape(-1, 2).T.copy()
            self.synth.sounds_off(ch)
        return y


def font_file():
    from .mega import default_folder
    return default_folder() / FONT


def has_font() -> bool:
    import importlib.util
    return font_file().is_file() and importlib.util.find_spec("tinysoundfont") is not None


KEEP = "sample"  # 원래 트랙에서 뽑은 소리(음표를 새로 넣을 때 쓴다)
# 고를 수 있는 악기. 음색 파일이 있으면 녹음한 악기만 보여 준다(흉내 낸 신스는 예전에 고른 작업에서만 쓴다)
KINDS = {k: v[0] for k, v in SYNTHS.items()} | ({k: v[0] for k, v in (FONTS | KITS).items()} if has_font() else {})


def shown(used=(), own: dict[str, str] | None = None) -> list[tuple[str, dict[str, str]]]:
    """고를 수 있는 악기를 갈래로 묶은 목록 [(갈래, {악기: 화면 이름})]."""
    mine = [("내 소리", own)] if own else []
    if not has_font():
        return mine + [("내장 신스", {k: v for k, v in KINDS.items() if k in SYNTHS})]
    out = mine + [("자주 쓰는 악기", {k: KINDS[k] for k in USUAL}), *((g, {k: KINDS[k] for k in (f"gm{i * 8 + j}" for j in range(8)) if k not in USUAL}) for i, (g, _, _) in enumerate(GM)),
           ("드럼", {k: KINDS[k] for k in KITS})]
    old = {k: KINDS[k] for k in used if k in SYNTHS}
    return out + ([("내장 신스", old)] if old else [])


def new_voice(program: int | None = None, drums: bool = False) -> str:
    """새 악기 트랙의 처음 악기. program은 MIDI 파일에 적힌 악기 번호."""
    if not has_font():
        return "piano"
    return (f"kit{program}" if f"kit{program}" in KITS else "kit0") if drums else f"gm{min(max(int(program or 0), 0), 127)}"


def _rung(notes: list) -> list:
    """드럼은 음 길이와 상관없이 끝까지 울린다. 열린 하이햇만 다음 하이햇이 끊는다."""
    hats = sorted(n[0] for n in notes if n[2] in (42, 44, 46))
    return [(s, min([s + 3.0, *(h for h in hats if h > s + 0.01)]) if p == 46 else s + 3.0, p, v) for s, _, p, v in notes]


_level: dict = {}


def play_new(notes: list[tuple[float, float, int, float]], seconds: float, sr: int, kind: str, voice=None) -> np.ndarray:
    """원래 소리가 없는 새 악기 트랙을 연주한다. 악기마다 다른 녹음 크기는 고르게 맞춘다(음을 고쳐도 크기가 변하지 않게 늘 같은 값).
    voice를 주면 그 악기로(내 소리)."""
    voice = voice or (Font(kind, sr) if kind in FONTS or kind in KITS else Synth(kind, sr))
    kit = kind in KITS
    if (kind, sr) not in _level:
        y = [voice.tone(p, sr // 2) for p in ((36, 38) if kit else (48, 60, 72))]
        _level[kind, sr] = 0.3 / max(float(np.abs(x).max()) for x in y) if any(np.abs(x).max() > 1e-4 for x in y) else 1.0
    return perform(_rung(notes) if kit else notes, seconds, sr, voice) * np.float32(_level[kind, sr])


def covered(notes: list[tuple[float, float, int, float]], audio: np.ndarray, sr: int) -> float:
    """소리 나는 시간 가운데 음표가 있는 비율(0~1)."""
    h = int(0.05 * sr)
    m = audio.shape[1] // h
    if not m:
        return 0.0
    level = np.sqrt((audio[:, :m * h].reshape(2, m, h) ** 2).mean((0, 2)))
    loud = level > max(level.max() * 10 ** (-45 / 20), 1e-5)
    t = (np.arange(m) + 0.5) * 0.05
    on = np.zeros(m, bool)
    for s, e, _, _ in notes:
        on |= (t >= s) & (t <= e)
    return float((on & loud).sum() / max(loud.sum(), 1))


def remake(audio: np.ndarray, notes: list[tuple[float, float, int, float]], sr: int, kind: str, voice=None) -> np.ndarray:
    """트랙 하나를 고른 악기로 다시 연주한다. 음표가 없는 시간은 원래 소리 그대로다."""
    voice = voice or (Sampled(audio, notes, sr) if kind == KEEP else Font(kind, sr) if kind in FONTS or kind in KITS else Synth(kind, sr))
    new = perform(notes, audio.shape[1] / sr, sr, voice)[:, :audio.shape[1]]
    spot = keep_rest(np.zeros_like(audio), audio, notes, sr)  # 크기는 음표가 있는 시간끼리 견준다
    if isinstance(voice, (Font, Synth)):  # 다른 악기는 톤을 원래 트랙에 맞춘다. 뽑은 소리·내 소리는 맞추지 않는다(뽑은 소리는 맞추면 오히려 멀어졌다, tests/measure_tone.py)
        new = match_tone(new, audio - spot, notes, sr=sr)
    return keep_rest(match_level(new, audio - spot), audio, notes, sr)


def keep_rest(new: np.ndarray, old: np.ndarray, notes: list[tuple[float, float, int, float]], sr: int) -> np.ndarray:
    """음표가 없는 시간에는 원래 소리를 그대로 남긴다. 음표 찾기는 빠뜨리는 음이 많아서, 그대로 두면 그 자리가 텅 빈다."""
    size, x = old.shape[1], int(0.03 * sr)
    on = np.zeros(size + 1, np.float32)
    for s, e, _, _ in notes:
        on[min(max(int(s * sr) - x, 0), size)] += 1
        on[min(int(e * sr) + x, size)] -= 1
    play = (np.cumsum(on)[:size] > 0.5).astype(np.float32)
    c = np.cumsum(np.concatenate([np.repeat(play[:1], x // 2 + 1), play, np.repeat(play[-1:], x - x // 2)]))
    w = np.clip((c[x:x + size] - c[:size]) / x, 0, 1).astype(np.float32)
    return new * np.sqrt(w) + old * np.sqrt(1 - w)


def reshape(part: np.ndarray, note: dict, new: dict, sr: int) -> np.ndarray:
    """원본에서 떼어 낸 음 하나(part, 곡과 같은 길이)를 새 위치·높이·길이로 옮긴다. 위치만 바뀌면 소리는 그대로다."""
    size, shift = part.shape[1], int(round((new["s"] - note["s"]) * sr))
    out = np.zeros_like(part)
    if new["p"] == note["p"] and abs((new["e"] - new["s"]) - (note["e"] - note["s"])) < 1e-3:
        a, b = max(shift, 0), min(size + shift, size)
        if b > a:
            out[:, a:b] = part[:, a - shift:b - shift]
        return out
    old, end = note["e"] - note["s"], note["e"]
    if (new["e"] - new["s"]) * 2 ** ((new["p"] - note["p"]) / 12) > old + 0.01 and old > 0.2:
        end -= 0.06  # 소리가 모자라 늘여야 할 때는 이미 잦아드는 끝부분을 되풀이하지 않는다
    v = Sampled(part, [(note["s"], end, note["p"], 1.0)], sr)
    if not v.zones:
        raise ValueError("이 음은 너무 짧거나 작아서 높이나 길이를 바꿀 수 없어요. 위치와 세기는 바꿀 수 있어요.")
    z = v.zones[note["p"]]
    z["tune"], z["v"] = float(note["p"]), 1.0  # 원래의 미세한 음높이를 지킨다
    return perform([(new["s"], new["e"], new["p"], 1.0)], size / sr, sr, v)[:, :size]
