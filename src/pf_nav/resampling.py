
import numpy as np

def effective_sample_size(w):
    w = np.asarray(w, dtype=float)
    N_eff = 1.0 / np.sum(w ** 2)
    return N_eff

def systematic_resample(w, rng):
    w = np.asarray(w, dtype=float)
    N = len(w)
    c = np.cumsum(w)

    c[-1] = 1.0 

    pos = (rng.random() + np.arange(N)) / N
    idx = np.searchsorted(c, pos, side='right')

    return idx