import numpy as np

def paired_signflip(diffs, two_sided=True):
    d = np.asarray(diffs, dtype=float)
    if d.ndim != 1 or len(d) != 12:
        raise ValueError('Exactly 12 paired seeds required')
    if not np.isfinite(d).all():
        return np.nan, np.nan
    mean = float(d.mean())
    signs = 2 * ((np.arange(1 << len(d))[:, None] >> np.arange(len(d))) & 1) - 1
    null = (signs * d).mean(axis=1)
    if two_sided:
        p = np.mean(np.abs(null) >= abs(mean) - 1e-14)
    else:
        p = np.mean(null >= mean - 1e-14)
    return mean, float(p)
