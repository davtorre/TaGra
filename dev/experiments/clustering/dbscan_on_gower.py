#!/usr/bin/env python
"""
dbscan_on_gower.py
------------------
DBSCAN on the precomputed Gower matrix (reviewer points R3.2 / R4.5 / R3.3).

For each dataset, on the *same* Gower matrix D used by TaGra/Gower:
  - TaGra/Gower(t, df)          : graph D <= t, drop degree < df, components
  - DBSCAN/Gower(eps=t, ms=df+1): sklearn DBSCAN(metric="precomputed") on D
  - DBSCAN*/Gower               : DBSCAN/Gower with non-core points -> noise
TaGra/Gower is checked to coincide with DBSCAN*/Gower as a partition on every
(metric, t, df); n_border counts points clustered by DBSCAN but noise in
DBSCAN*.  The existing DBSCAN/Euclidean sweep (on X) is re-run as reference.

Metrics per admitted config (2 <= n_clusters <= max_clusters):
  primary   : dbcv, sil          on the Euclidean preprocessed X (as run.py)
  secondary : dbcv_gower, sil_gower on the Gower matrix (non-noise submatrix;
              DBCV via hdbscan validity_index(metric="precomputed",
              d=X_raw.shape[1])).  For DBSCAN/Euclidean the 'range' Gower
              matrix is used.

Outputs
-------
results/dbscan_gower/<dataset>.csv          per-dataset rows
results/dbscan_gower/<dataset>_equiv.csv    per-config equivalence check
results/dbscan_gower_results.csv            concatenation of all datasets

Usage
-----
    python dbscan_on_gower.py                        # all 8 datasets
    python dbscan_on_gower.py --datasets hcv diabetes_t1
"""

import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
import networkx as nx
from itertools import product
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from run import (dbcv, sil, graph_cluster, make_graph, min_cluster_pct,
                 chi2_outcome_pval, DBCV_AVAILABLE)
from tagra.construction.gower import GowerDistanceConstructor

if DBCV_AVAILABLE:
    from hdbscan.validity import validity_index

warnings.filterwarnings("ignore", category=RuntimeWarning)

BUNDLES     = os.path.join(_HERE, "preprocessing", "bundles")
CONFIGS     = os.path.join(_HERE, "config")
RESULTS_DIR = os.path.join(_HERE, "results")
PARTS_DIR   = os.path.join(RESULTS_DIR, "dbscan_gower")

DATASETS = ["cardiac_arrest", "ckd", "cleveland", "depression_hf",
            "diabetes_t1", "hcv", "neuroblastoma", "sepsis"]

COLUMNS = ["dataset", "method", "metric", "t_or_eps", "df_or_ms", "n_clusters",
           "noise_pct", "min_cls_pct", "dbcv", "sil", "dbcv_gower", "sil_gower",
           "chi2_pval", "n_border"]


# ── Gower matrix helper (reused by Brief 13) ──────────────────────────────────

def gower_matrix(X_raw, feature_types, metric="range"):
    """Full n×n Gower matrix exactly as GowerDistanceConstructor builds it,
    with a zero diagonal."""
    gdc = GowerDistanceConstructor(distance_threshold=0.5, feature_types=feature_types,
                                   continuous_metric=metric, verbose=False)
    D = gdc._gower_matrix(X_raw.astype(float), feature_types)
    np.fill_diagonal(D, 0.0)
    return D


def dbscan_gower(D, eps, min_samples):
    """DBSCAN on a precomputed distance matrix. Returns (labels, core_mask)."""
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit(D)
    core = np.zeros(len(D), dtype=bool)
    core[db.core_sample_indices_] = True
    return db.labels_.copy(), core


# ── Helpers ───────────────────────────────────────────────────────────────────

def graph_from_matrix(D, t):
    G = make_graph(len(D))
    rows, cols = np.where(np.tril(D <= t, k=-1))
    G.add_edges_from(zip(rows.tolist(), cols.tolist()))
    return G


def same_partition(a, b):
    """Same noise set and ARI == 1 on the non-noise points."""
    na, nb = a == -1, b == -1
    if not np.array_equal(na, nb):
        return False
    if (~na).sum() == 0:
        return True
    return adjusted_rand_score(a[~na], b[~na]) == 1.0


def sil_gower(D, lbl):
    if len(set(lbl) - {-1}) < 2: return None
    m = lbl != -1
    try: return float(silhouette_score(D[m][:, m], lbl[m], metric="precomputed"))
    except Exception: return None


def dbcv_gower(D, lbl, d):
    if not DBCV_AVAILABLE or len(set(lbl) - {-1}) < 2: return None
    m = lbl != -1
    try: return float(validity_index(D[m][:, m], lbl[m], metric="precomputed", d=d))
    except Exception: return None


class Scorer:
    """Scores a labelling; caches by (labels, gower-space key) since many grid
    configs produce identical partitions."""

    def __init__(self, X, y, d):
        self.X, self.y, self.d = X, y, d
        self._cache = {}

    def __call__(self, lbl, D, dkey):
        key = (lbl.tobytes(), dkey)
        if key not in self._cache:
            self._cache[key] = {
                "n_clusters":  len(set(lbl) - {-1}),
                "noise_pct":   100 * np.sum(lbl == -1) / len(lbl),
                "min_cls_pct": min_cluster_pct(lbl),
                "dbcv":        dbcv(self.X, lbl),
                "sil":         sil(self.X, lbl),
                "dbcv_gower":  dbcv_gower(D, lbl, self.d),
                "sil_gower":   sil_gower(D, lbl),
                "chi2_pval":   chi2_outcome_pval(lbl, self.y),
            }
        return self._cache[key]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Per-dataset run ───────────────────────────────────────────────────────────

def run_dataset(ds):
    t0 = time.time()
    bundle = np.load(os.path.join(BUNDLES, f"{ds}_bundle.npz"))
    with open(os.path.join(BUNDLES, f"{ds}_meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(CONFIGS, f"config_{ds}.json")) as f:
        cfg = json.load(f)

    X, X_raw, y = bundle["X"], bundle["X_raw"], bundle["true_labels"]
    ftypes = meta["gower_ftypes"]
    n = len(X)
    max_clusters = cfg.get("max_clusters", 20)
    gcfg      = cfg["gower_grid"]
    g_metrics = gcfg["metrics"]
    g_thresh  = gcfg["thresholds"]
    g_df      = range(gcfg["df_range"][0], gcfg["df_range"][1] + 1)
    score     = Scorer(X, y, X_raw.shape[1])
    admit     = lambda lbl: 2 <= len(set(lbl) - {-1}) <= max_clusters

    log(f"{ds}: n={n}, p_raw={X_raw.shape[1]}, NaN cells={int(np.isnan(X_raw).sum())}, "
        f"grid={len(g_metrics)}x{len(g_thresh)}x{len(g_df)}")

    rows, equiv = [], []
    D_by_metric = {}
    for metric in g_metrics:
        D = gower_matrix(X_raw, ftypes, metric)
        D_by_metric[metric] = D

        # Sanity check: edges from D match the real constructor
        t_mid = g_thresh[len(g_thresh) // 2]
        G_ref = make_graph(n)
        GowerDistanceConstructor(distance_threshold=t_mid, feature_types=ftypes,
                                 continuous_metric=metric, verbose=False).construct(G_ref, X_raw)
        G_mat = graph_from_matrix(D, t_mid)
        e_ref = {frozenset(e) for e in G_ref.edges()}
        e_mat = {frozenset(e) for e in G_mat.edges()}
        assert e_ref == e_mat, f"{ds}/{metric}: edge sets differ at t={t_mid}"

        for t in g_thresh:
            G = graph_from_matrix(D, t)
            for df in g_df:
                lbl_tagra = graph_cluster(G, n, df)
                lbl_db, core = dbscan_gower(D, t, df + 1)
                lbl_star = lbl_db.copy()
                lbl_star[~core] = -1
                identical = same_partition(lbl_star, lbl_tagra)
                n_border = int(np.sum((lbl_db != -1) & (lbl_star == -1)))
                equiv.append({"dataset": ds, "metric": metric, "t": t, "df": df,
                              "identical": identical, "n_border": n_border})
                if not identical:
                    log(f"  MISMATCH {ds}/{metric} t={t} df={df}")

                for method, lbl in (("tagra_gower", lbl_tagra), ("dbscan_gower", lbl_db)):
                    if admit(lbl):
                        rows.append({"dataset": ds, "method": method, "metric": metric,
                                     "t_or_eps": t, "df_or_ms": df if method == "tagra_gower" else df + 1,
                                     **score(lbl, D, metric), "n_border": n_border})
        log(f"  {metric}: done ({time.time() - t0:.0f}s elapsed)")

    # DBSCAN/Euclidean reference sweep on X; Gower-space metrics on 'range'
    D_range = D_by_metric["range"] if "range" in D_by_metric else gower_matrix(X_raw, ftypes, "range")
    sweep = cfg.get("dbscan_sweep", {})
    for eps, ms in product(sweep["eps_grid"], sweep["ms_grid"]):
        lbl = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
        if admit(lbl):
            rows.append({"dataset": ds, "method": "dbscan_euclid", "metric": "euclidean",
                         "t_or_eps": eps, "df_or_ms": ms, **score(lbl, D_range, "range"),
                         "n_border": np.nan})
    log(f"  dbscan_euclid: done")

    os.makedirs(PARTS_DIR, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(os.path.join(PARTS_DIR, f"{ds}.csv"), index=False)
    pd.DataFrame(equiv).to_csv(os.path.join(PARTS_DIR, f"{ds}_equiv.csv"), index=False)
    n_id = sum(e["identical"] for e in equiv)
    log(f"{ds}: {len(rows)} rows, equivalence {n_id}/{len(equiv)}, "
        f"{len(score._cache)} distinct scorings, {time.time() - t0:.1f}s")


def concat_parts():
    parts = [os.path.join(PARTS_DIR, f"{ds}.csv") for ds in DATASETS]
    parts = [p for p in parts if os.path.exists(p)]
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    out = os.path.join(RESULTS_DIR, "dbscan_gower_results.csv")
    df.to_csv(out, index=False)
    log(f"wrote {out} ({len(df)} rows, {len(parts)} datasets)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()
    for ds in args.datasets:
        run_dataset(ds)
    concat_parts()
