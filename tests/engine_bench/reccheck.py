"""Recorded ramps vs what was sent: every sample checked, channel mapping, alignment between tracks."""
import numpy as np, soundfile as sf
def run(clips, period):
    bad = lost = 0; starts = []; ns = []; chan = []; err = 0; sub = set()
    for i, (p, st, off) in enumerate(clips):
        x, sr = sf.read(p, dtype='float64', always_2d=True); sub.add(sf.info(p).subtype); v = x[:, 0]*65536+32768; q = np.round(v); err = max(err, float(np.abs(v-q).max()))
        q = q.astype(np.int64); nz = np.flatnonzero(x[:, 0]); q = q[nz[0]:nz[-1]+1] if len(nz) else q[:0]
        if len(q) < 1000: bad += 1; chan.append(-1); continue
        d = np.diff(q) % 65536; step = int(np.bincount(d).argmax()); k = (step-3)//2; chan.append(k); br = int((d != step).sum()); bad += br
        t = ((q - k*7919) * pow(step, -1, 65536)) % 65536; starts.append(int((t[0]-nz[0]-round(off*48000)+0) % 65536)); ns.append(len(q))
    a = np.array(starts); return {'files': len(clips), 'subtype': sorted(sub), 'breaks': bad, 'channels_right': chan == list(range(len(clips))), 'spread_samples': int(np.ptp(a)) if len(a) else None, 'len_min': min(ns, default=0), 'len_max': max(ns, default=0), 'level_err_lsb16': err}
