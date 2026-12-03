"""
make_data.py
------------
Synthetic scaling data resampled with replacement from Sepsis (n = 1257) with
1 % jitter.

  - rows: indices drawn with replacement (np.random.default_rng(seed)), the
    same indices for X and X_raw;
  - columns: X_raw and X blocks repeated `pmult` times (gower_ftypes repeated
    accordingly), so p_raw = 15 * pmult;
  - jitter: Gaussian noise with sigma = 1 % of the column std, on continuous
    columns only, drawn independently for X and X_raw. Continuous columns are
    gower_ftypes == 'continuous' in X_raw and columns with > 10 distinct values
    in X (the scaled continuous features; one-hot columns are left untouched).
"""

import os
import json
import numpy as np

_HERE    = os.path.dirname(os.path.abspath(__file__))
BUNDLES  = os.path.join(_HERE, "..", "preprocessing", "bundles")
DATASET  = "sepsis"
JITTER   = 0.01


def load_base():
    b = np.load(os.path.join(BUNDLES, f"{DATASET}_bundle.npz"))
    with open(os.path.join(BUNDLES, f"{DATASET}_meta.json")) as f:
        meta = json.load(f)
    return b["X"].astype(float), b["X_raw"].astype(float), list(meta["gower_ftypes"])


def _jitter(A, cont, rng):
    A = A.copy()
    sd = np.nanstd(A[:, cont], axis=0)
    A[:, cont] += rng.normal(0.0, 1.0, size=(len(A), cont.sum())) * (JITTER * sd)
    return A


def make_data(n, pmult=1, seed=0):
    """Return (X, X_raw, ftypes) with n rows and pmult column blocks."""
    X0, R0, ft0 = load_base()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X0), size=n)

    X     = np.tile(X0[idx], (1, pmult))
    X_raw = np.tile(R0[idx], (1, pmult))
    ftypes = ft0 * pmult

    cont_raw = np.array([t == "continuous" for t in ftypes])
    cont_X   = np.tile(np.array([len(np.unique(X0[:, k])) > 10 for k in range(X0.shape[1])]), pmult)
    X_raw = _jitter(X_raw, cont_raw, rng)
    X     = _jitter(X, cont_X, rng)
    return X, X_raw, ftypes
