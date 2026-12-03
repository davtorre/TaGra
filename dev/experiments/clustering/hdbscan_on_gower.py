#!/usr/bin/env python
"""
hdbscan_on_gower.py
-------------------
HDBSCAN on the precomputed Gower matrix (round-2 review 2.2.2): a second
control next to DBSCAN/Gower (dbscan_on_gower.py).

For each dataset and Gower kernel, on the *same* Gower matrix D used by
TaGra/Gower and DBSCAN/Gower:
  - HDBSCAN/Gower(mcs): hdbscan.HDBSCAN(min_cluster_size=mcs,
    metric="precomputed").fit_predict(D), with the library defaults otherwise
    (min_samples = mcs), exactly as HDBSCAN on X in run.py;
  - mcs over the dataset's config "hdbscan_mcs" list (same grid as HDBSCAN on X).
HDBSCAN on X (run.py) is re-fitted for its Gower-space scores (range-kernel
Gower matrix, as for DBSCAN/Euclidean in dbscan_on_gower.py).

Scores per admitted labelling (2 <= n_clusters <= max_clusters), via the
Scorer of dbscan_on_gower.py: dbcv / sil on X, dbcv_gower / sil_gower on D,
chi2_pval.

Output: results/hdbscan_gower_results.csv (columns as dbscan_gower_results.csv;
method in {hdbscan_gower, hdbscan_euclid}, df_or_ms = min_cluster_size).
"""

import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
import hdbscan

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from dbscan_on_gower import (gower_matrix, Scorer, BUNDLES, CONFIGS, RESULTS_DIR,
                             DATASETS, COLUMNS, log)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def run_dataset(ds):
    t0 = time.time()
    b = np.load(os.path.join(BUNDLES, f"{ds}_bundle.npz"))
    meta = json.load(open(os.path.join(BUNDLES, f"{ds}_meta.json")))
    cfg = json.load(open(os.path.join(CONFIGS, f"config_{ds}.json")))
    X, X_raw, y = b["X"], b["X_raw"], b["true_labels"]
    ftypes = meta["gower_ftypes"]
    max_clusters = cfg.get("max_clusters", 20)
    mcs_grid = cfg.get("hdbscan_mcs", [])
    metrics = cfg["gower_grid"]["metrics"]
    score = Scorer(X, y, X_raw.shape[1])
    admit = lambda lbl: 2 <= len(set(lbl) - {-1}) <= max_clusters

    rows = []
    D_by = {}
    for metric in metrics:
        D = gower_matrix(X_raw, ftypes, metric)
        D_by[metric] = D
        for mcs in mcs_grid:
            lbl = hdbscan.HDBSCAN(min_cluster_size=mcs, metric="precomputed").fit_predict(D)
            if admit(lbl):
                rows.append({"dataset": ds, "method": "hdbscan_gower", "metric": metric,
                             "t_or_eps": np.nan, "df_or_ms": mcs,
                             **score(lbl, D, metric), "n_border": np.nan})
    D_range = D_by.get("range", None)
    if D_range is None:
        D_range = gower_matrix(X_raw, ftypes, "range")
    for mcs in mcs_grid:
        lbl = hdbscan.HDBSCAN(min_cluster_size=mcs).fit_predict(X)
        if admit(lbl):
            rows.append({"dataset": ds, "method": "hdbscan_euclid", "metric": "euclidean",
                         "t_or_eps": np.nan, "df_or_ms": mcs,
                         **score(lbl, D_range, "range"), "n_border": np.nan})
    log(f"{ds}: {len(rows)} admitted labellings, {time.time() - t0:.1f}s")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()
    rows = []
    for ds in args.datasets:
        rows += run_dataset(ds)
    out = os.path.join(RESULTS_DIR, "hdbscan_gower_results.csv")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out, index=False)
    log(f"wrote {out} ({len(rows)} rows)")
