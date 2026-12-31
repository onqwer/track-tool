"""128 stereo float32 tracks whose sum is not exactly representable. gensum.py <dir>"""
import sys, os, numpy as np, soundfile as sf
d = sys.argv[1]; os.makedirs(d, exist_ok=True); n = 12*48000; tot = np.zeros((n, 2))
for k in range(128):
    x = (np.random.default_rng(k).uniform(-1, 1, (n, 2))*0.06*np.exp(np.random.default_rng(k+500).uniform(-1, 1))).astype('<f4'); tot += x.astype(np.float64)
    sf.write(f'{d}/t{k:02d}.wav', x, 48000, subtype='FLOAT')
np.save(d+'/ref.npy', tot); print(abs(tot).max())
