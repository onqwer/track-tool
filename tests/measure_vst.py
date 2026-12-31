"""진짜 VST3 악기로 pb.render_vst를 잰다(PR #22 판정용). python tests/measure_vst.py 악기.vst3 [--code PR22폴더] [--wav 저장.wav]
소리가 나는지, 시작이 얼마나 늦는지, 높이가 맞는지, 두 번 연주해도 같은지, 앞 연주가 새는지, 다른 스레드에서 되는지, 빠르기."""
import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

SR = 44100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plugin")
    ap.add_argument("--code", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--wav")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from tracktool import pb
    print("실제로 부를 파일:", pb.resolve(a.plugin))
    t = time.time()
    pb.render_vst([(0, .1, 60, .5)], .2, SR, a.plugin)
    print(f"처음 불러 연주 {time.time() - t:.1f}초")
    db = lambda y: 20 * np.log10(np.sqrt((np.asarray(y, float) ** 2).mean()) + 1e-12)  # noqa: E731
    ps = [48, 55, 60, 64, 67, 72, 76, 84]
    notes = [(.5 + i, .5 + i + .6, p, .8) for i, p in enumerate(ps)]
    y = pb.render_vst(notes, 9, SR, a.plugin)
    if a.wav:
        import soundfile as sf
        sf.write(a.wav, y.T, SR)
    print(f"크기 최고 {np.abs(y).max():.3f}, 첫 음 앞 0.4초 {db(y[:, :int(.4 * SR)]):.0f}dB, 전체 {db(y):.0f}dB, 모양 {y.shape} {y.dtype}, 이상값 {(~np.isfinite(y)).sum()}")
    late, off = [], []
    m = y.mean(0)
    for s, _, p, _ in notes:
        w = np.abs(m[int((s - .05) * SR):int((s + .4) * SR)])
        k = np.flatnonzero(w > .1 * w.max())
        late.append(1000 * (k[0] / SR - .05) if len(k) else np.nan)
        g = m[int((s + .15) * SR):int((s + .55) * SR)]
        S = np.abs(np.fft.rfft(g * np.hanning(len(g)), 1 << 19))
        fr = np.fft.rfftfreq(1 << 19, 1 / SR)
        f0 = 440 * 2 ** ((p - 69) / 12)
        z = (fr > f0 * 2 ** (-1 / 12)) & (fr < f0 * 2 ** (1 / 12))
        off.append(1200 * np.log2(fr[z][S[z].argmax()] / f0))
    print("시작 늦음 ms:", " ".join(f"{v:+.0f}" for v in late), "| 높이 오차 센트:", " ".join(f"{v:+.0f}" for v in off))
    y2 = pb.render_vst(notes, 9, SR, a.plugin)
    print(f"두 번째 연주와의 차이 {db(y - y2) - db(y):.0f}dB (낮을수록 같음)")
    pb.render_vst([(0, 3, 60, 1.0), (0, 3, 67, 1.0)], 3, SR, a.plugin)
    q = pb.render_vst([(1.0, 1.2, 60, .5)], 2, SR, a.plugin)
    print(f"큰 연주 바로 뒤의 조용한 앞 0.9초 {db(q[:, :int(.9 * SR)]):.0f}dB")
    late48 = pb.render_vst([(1.0, 1.5, 69, .8)], 2, 48000, a.plugin)
    print(f"48kHz: 모양 {late48.shape}, {db(late48):.0f}dB")
    loud = [db(pb.render_vst([(.1, .6, 60, v)], 1, SR, a.plugin)) for v in (.2, .5, .9)]
    print("세기 0.2/0.5/0.9의 크기 dB:", " ".join(f"{v:.0f}" for v in loud))
    rng = np.random.default_rng(0)
    many = [(float(s), float(s + .4), int(p), .7) for s, p in zip(np.sort(rng.uniform(0, 178, 2000)), rng.integers(48, 84, 2000))]
    t = time.time()
    y = pb.render_vst(many, 180, SR, a.plugin)
    print(f"3분 2000음: {time.time() - t:.1f}초, 최고 {np.abs(y).max():.2f}, 마지막 10ms 최고 {np.abs(y[:, -20:]).max():.3f}")
    import pedalboard
    plug = pedalboard.load_plugin(str(pb.resolve(a.plugin)))
    vol = [k for k in plug.parameters if "volume" in k.lower()]
    print("소리 크기 손잡이:", vol[:6])
    for k in [k for k in vol if "global" in k.lower() or "master" in k.lower() or "output" in k.lower()][:1] or vol[:1]:
        low = plug.parameters[k].valid_values[0] if plug.parameters[k].valid_values else 0
        base = db(pb.render_vst(notes[:2], 3, SR, a.plugin))
        less = db(pb.render_vst(notes[:2], 3, SR, a.plugin, params={k: low}))
        back = db(pb.render_vst(notes[:2], 3, SR, a.plugin))
        print(f"설정이 남는가({k}={low}): 처음 {base:.1f}dB, 바꿈 {less:.1f}dB, 다음 연주 {back:.1f}dB")
    got = {}

    def run(fresh):
        try:
            if fresh:
                pb.close()
            got[fresh] = f"됨 {db(pb.render_vst(notes[:2], 3, SR, a.plugin)):.0f}dB"
        except Exception as e:  # noqa: BLE001
            got[fresh] = f"{type(e).__name__}: {e}"
    for fresh in (False, True):
        th = threading.Thread(target=run, args=(fresh,), daemon=True)
        th.start()
        th.join(60)
        print(f"다른 스레드에서 {'새로 불러 ' if fresh else ''}연주: {got.get(fresh, '60초 안에 끝나지 않음')}", flush=True)


if __name__ == "__main__":
    main()
