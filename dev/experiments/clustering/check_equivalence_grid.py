"""
check_equivalence_grid.py
-------------------------
Checks Theorem 3.2 (DBSCAN*--graph equivalence) on every (eps, m) of the
DBSCAN grid (`dbscan_sweep.eps_grid x dbscan_sweep.ms_grid` in
config/config_<dataset>.json), for all eight datasets.

For each (eps, m):
  DBSCAN*    : run.dbscan_star_labels(X, eps, m)
  TaGra/Dist : undirected eps-ball graph (DistanceThresholdConstructor)
               + degree filter delta = m-1 + connected components
               (run.graph_cluster), every component kept as a cluster.

Partitions are compared exactly: same noise set, and ARI = 1.0 on the
non-noise points (cluster ids may be permuted). Configurations containing
at least one one-point cluster are counted separately: they exercise the
isolated-core-point case of the proof.

Output: results/equivalence_grid_check.csv
"""

import os, sys, json
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import adjusted_rand_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from run import dbscan_star_labels, graph_cluster, make_graph  # noqa: E402
from tagra.construction.distance import DistanceThresholdConstructor  # noqa: E402

BUNDLES_DIR = os.path.join(_HERE, "preprocessing", "bundles")
CONFIG_DIR = os.path.join(_HERE, "config")
OUT_PATH = os.path.join(_HERE, "results", "equivalence_grid_check.csv")

DATASETS = ["cleveland", "hcv", "ckd", "diabetes_t1", "sepsis",
            "cardiac_arrest", "depression_hf", "neuroblastoma"]


def partitions_equal(a, b):
    if not np.array_equal(a == -1, b == -1):
        return False
    mask = a != -1
    if not mask.any():
        return True
    return adjusted_rand_score(a[mask], b[mask]) == 1.0


def has_singleton_cluster(lbl):
    _, counts = np.unique(lbl[lbl != -1], return_counts=True)
    return bool((counts == 1).any())


rows = []
for ds in DATASETS:
    X = np.load(os.path.join(BUNDLES_DIR, f"{ds}_bundle.npz"))["X"]
    n = len(X)
    sweep = json.load(open(os.path.join(CONFIG_DIR, f"config_{ds}.json")))["dbscan_sweep"]
    for eps in sweep["eps_grid"]:
        G = make_graph(n)
        DistanceThresholdConstructor(distance_threshold=eps, verbose=False).construct(G, X)
        for m in sweep["ms_grid"]:
            lbl_star = dbscan_star_labels(X, eps, m)
            lbl_dist = graph_cluster(G, n, m - 1)
            rows.append({
                "dataset": ds, "eps": eps, "m": m,
                "n_clusters": len(set(lbl_star) - {-1}),
                "noise_pct": float((lbl_star == -1).mean() * 100),
                "identical": partitions_equal(lbl_star, lbl_dist),
                "singleton_cluster": has_singleton_cluster(lbl_star),
            })

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
df.to_csv(OUT_PATH, index=False)

print(f"{'dataset':<15} {'n_configs':>9} {'n_identical':>11} {'n_with_singleton_clusters':>25}")
for ds, g in df.groupby("dataset", sort=False):
    print(f"{ds:<15} {len(g):>9} {int(g.identical.sum()):>11} {int(g.singleton_cluster.sum()):>25}")
print(f"{'TOTAL':<15} {len(df):>9} {int(df.identical.sum()):>11} {int(df.singleton_cluster.sum()):>25}")

bad = df[~df.identical]
if len(bad):
    print("\nMISMATCHES:")
    print(bad.to_string(index=False))
print("\nSaved", OUT_PATH)
