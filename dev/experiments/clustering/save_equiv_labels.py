"""
save_equiv_labels.py
--------------------
Generates and saves DBSCAN* and TaGra/Dist (delta=m-1) label arrays for the
four datasets that have no quality-filtered configuration, using the pinned
(eps, min_samples) configs from the equivalence table.

Output: dev/experiments/clustering/results/labels/{dataset}_dbscan_star.npy
                                                   {dataset}_dist.npy
"""

import os, sys
import numpy as np
import networkx as nx
from sklearn.cluster import DBSCAN

REPO_ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
BUNDLES_DIR = os.path.join(os.path.dirname(__file__), "preprocessing", "bundles")
LABELS_DIR  = os.path.join(os.path.dirname(__file__), "results", "labels")
sys.path.insert(0, REPO_ROOT)

from tagra.construction.distance import DistanceThresholdConstructor

CONFIGS = [
    {"dataset": "cleveland",    "label": "Cleveland",    "eps": 0.8, "ms": 5},
    {"dataset": "ckd",          "label": "CKD",          "eps": 1.0, "ms": 20},
    {"dataset": "cardiac_arrest","label": "CardiacArrest","eps": 0.3, "ms": 20},
    {"dataset": "depression_hf","label": "DepressionHF", "eps": 1.0, "ms": 20},
]


def dbscan_star_labels(X, eps, min_samples):
    """DBSCAN* labels (Campello et al. 2013): standard DBSCAN with every
    non-core point (border or noise) forced to noise."""
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    lbl = db.labels_.copy()
    core_mask = np.zeros(len(X), dtype=bool)
    core_mask[db.core_sample_indices_] = True
    lbl[~core_mask] = -1
    return lbl


def dist_labels(X, eps, df_val):
    """TaGra/Dist labels: undirected distance-threshold graph, degree-filtered
    at df_val, weakly (here: fully) connected components."""
    n = len(X)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    DistanceThresholdConstructor(distance_threshold=eps, verbose=False).construct(G, X)
    low = [v for v, d in G.degree() if d < df_val]
    Gf = G.copy()
    Gf.remove_nodes_from(low)
    lbl = np.full(n, -1)
    cid = 0
    for comp in nx.connected_components(Gf):
        for v in comp:
            lbl[v] = cid
        cid += 1
    return lbl


os.makedirs(LABELS_DIR, exist_ok=True)

for cfg in CONFIGS:
    bundle_path = os.path.join(BUNDLES_DIR, f"{cfg['dataset']}_bundle.npz")
    bundle = np.load(bundle_path)
    X = bundle["X"]

    lbl_star = dbscan_star_labels(X, cfg["eps"], cfg["ms"])
    lbl_dist = dist_labels(X, cfg["eps"], cfg["ms"] - 1)

    vm = float(np.mean(lbl_star == lbl_dist))
    n_clusters = len(set(lbl_star) - {-1})
    noise_pct  = float((lbl_star == -1).mean() * 100)
    print(f"{cfg['label']:<15}  n_clusters={n_clusters}  noise={noise_pct:.1f}%  "
          f"agreement={vm:.3f}  identical={np.array_equal(lbl_star, lbl_dist)}")

    np.save(os.path.join(LABELS_DIR, f"{cfg['dataset']}_dbscan_star.npy"), lbl_star)
    np.save(os.path.join(LABELS_DIR, f"{cfg['dataset']}_dist.npy"),        lbl_dist)

print("\nDone — label arrays saved to", LABELS_DIR)
