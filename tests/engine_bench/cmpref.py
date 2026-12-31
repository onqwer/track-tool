"""Capture vs exact sum: finds the offset, gain, null depth, and every block that differs. cmpref.py cap.f32 ref.npy"""
import sys, json, numpy as np
def run(cap, ref):
    c = np.fromfile(cap, '<f4').reshape(-1, 2).astype(np.float64); r = np.load(ref); nz = np.flatnonzero(np.abs(c).max(1) > 1e-4)
    if not len(nz): return {'silent': True}
    i0 = nz[0]; W = 1 << 17; a = c[i0:i0+W, 0]
    if len(a) < W: return {'short': True}
    N = 1 << 19; seg = r[:W+120000, 0]; X = np.fft.irfft(np.fft.rfft(seg, N)*np.conj(np.fft.rfft(a, N)), N); L = int(X.argmax()); L = L-N if L > N//2 else L
    off = i0-L                       # capture index where the song's sample 0 sits
    s = max(0, -off); n = min(len(r)-s, len(c)-off-s); A = c[off+s:off+s+n]; R = r[s:s+n]
    m = slice(9600, max(9601, n-9600)); A = A[m]; R = R[m]; g = [float((A[:, k]*R[:, k]).sum()/(R[:, k]**2).sum()) for k in (0, 1)]
    e = A-R*np.array(g); db = lambda v: float(20*np.log10(max(v, 1e-12)))
    b = np.abs(e[:len(e)//256*256]).max(1).reshape(-1, 256).max(1); bad = b > 1e-3; runs = int((np.diff(np.r_[0, bad.astype(int)]) == 1).sum())
    ok = ~np.repeat(bad, 256); ec = e[:len(ok)][ok]
    return {'start': int(off), 'missing_head': int(s), 'secs': round(len(A)/48000, 1), 'gain_db': [round(db(abs(x)), 4) for x in g], 'null_db': round(db(np.sqrt((ec**2).mean())), 1) if len(ec) else None, 'bad_blocks': int(bad.sum()), 'dropouts': runs, 'last_ok': bool(not bad[-1])}
def loop(cap, ref, L=96000):
    """0-2 s looped: each pass is matched against the reference on its own; exact seams mean every pass has the same offset."""
    c = np.fromfile(cap, '<f4').reshape(-1, 2).astype(np.float64); r = np.load(ref)[:L]; i0 = int(np.flatnonzero(np.abs(c).max(1) > 1e-4)[0]); off = None
    for o in range(i0-64, i0+4096):
        if o >= 0 and np.abs(c[o+9600:o+9900]-r[9600:9900]).max() < 1e-4: off = o; break
    if off is None: return {'aligned': False}
    n = (len(c)-off)//L; bad = []; mid = 0
    for k in range(n):
        e = np.abs(c[off+k*L:off+(k+1)*L]-r).max(1) > 1e-4; w = np.flatnonzero(e); m = int(e[4800:-4800].sum()); mid += m; bad.append([int((w < 4800).sum()), int((w >= L-4800).sum())])
    return {'passes': n, 'mid_errors': mid, 'seam_changed_samples_after_before': bad}
if __name__ == '__main__': print(json.dumps(run(*sys.argv[1:3])))
