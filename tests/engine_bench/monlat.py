"""Samples from an impulse leaving the probe to it coming back through the engine. The JACK loop itself adds one period."""
import numpy as np
def run(cap, cap0):
    c = np.fromfile(cap, '<f4').reshape(-1, 2); i = np.flatnonzero(np.abs(c[:, 0]) > .2)
    if not len(i): return {'silent': True}
    d = (i+cap0) % 48000; return {'hits': len(i), 'samples_min': int(d.min()), 'samples_max': int(d.max()), 'peak': float(np.abs(c).max())}
