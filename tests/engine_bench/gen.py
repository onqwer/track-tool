"""64 stereo 24-bit WAVs with known contents and their exact sum. gen.py <dir> <tracks> <seconds>"""
import sys, os, wave, numpy as np
d, n, s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); os.makedirs(d, exist_ok=True); sr = 48000; tot = np.zeros((s*sr, 2))
for k in range(n):
    r = np.random.default_rng(1000+k); t = np.arange(s*sr)/sr
    x = 0.35*np.sin(2*np.pi*(55*2**(k/12))*t)[:, None]*np.array([1, .7]) + 0.25*r.uniform(-1, 1, (s*sr, 2))*(np.sin(2*np.pi*(1+k%5)*t)[:, None] > 0)
    q = np.round(x/n*4*(2**23)).astype(np.int32)     # 24-bit integers: what is on disk is exactly what we sum
    tot += q/2**23
    b = q.reshape(-1).astype('<i4').view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(f'{d}/t{k:02d}.wav', 'wb') as w: w.setnchannels(2); w.setsampwidth(3); w.setframerate(sr); w.writeframes(b)
np.save(f'{d}/ref.npy', tot.astype(np.float64)); print('peak', abs(tot).max())
