#!/usr/bin/env python
"""
worker.py
---------
Runs ONE method on one (n, pmult, seed) and prints one line
"RESULT <json>" on stdout.  Meant to be launched in a fresh subprocess by
benchmark.py so that peak RSS is not polluted by earlier runs.

Backends (--backend, TaGra methods only; round-2 review 2.6.1):
  sparse    constructor.adjacency + tagra.clustering.degree_filter_components
            (scipy.sparse.csgraph; no NetworkX graph) -- default
  nx        make_graph + constructor.construct + graph_cluster (NetworkX).
            Run with PYTHONPATH pointing at the pre-change package copy
            (_snapshots/2026-12-03_pre-round2-onehot/tagra_legacy_pkg) to time
            the round-1 code path (edge-by-edge insertion); benchmark.py does
            this for --backend legacy.

Timings:
  t_build   graph construction (make_graph + constructor.construct, or
            constructor.adjacency) for TaGra,
            Gower matrix for DBSCAN/Gower; None for DBSCAN / HDBSCAN
  t_cluster degree filter + components (graph_cluster or
            degree_filter_components) for TaGra,
            DBSCAN(precomputed).fit for DBSCAN/Gower; None for DBSCAN / HDBSCAN
  t_total   whole algorithm
  t_kernel  (timing pass only, after peak RSS is recorded) the numeric part of
            construct() without networkx edge insertion, re-run on its own:
            query_pairs / per-node KNN queries / cosine matrix + np.where /
            Gower matrix + np.where(tril(D <= t)).
            t_build - t_kernel ~ networkx edge-insertion bookkeeping.

Memory: ru_maxrss (bytes on macOS, KiB on Linux) after imports + data loading
(baseline) and after the algorithm (peak).
"""

import os, sys, json, time, argparse, resource, platform, warnings

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, ".."))

warnings.filterwarnings("ignore")
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import hdbscan

import tagra
from run import graph_cluster, make_graph
from dbscan_on_gower import gower_matrix
from tagra.construction.distance import DistanceThresholdConstructor
from tagra.construction.knn import KNNConstructor
from tagra.construction.similarity import SimilarityThresholdConstructor
from tagra.construction.gower import GowerDistanceConstructor
from tagra.utils import track_energy
from make_data import make_data

# Sepsis configs (round 2: refreshed after the full one-hot re-run, from
# results/all_results.csv under the config_sepsis.json quality criteria):
# best valid configuration (max DBCV) for dbscan, hdbscan, dist, sim and
# gower_range; dbscan_gower is matched to gower_range (eps = t, ms = df + 1),
# so both time the same density problem on the same Gower matrix.  KNN has no valid configuration: highest-DBCV
# configuration with noise < 30 % (fails only the min-cluster-size criterion).
# Gower/gaussian has no valid configuration either: curated config (as round 1).
PARAMS = {
    "dbscan":         {"eps": 0.5, "ms": 50},
    "hdbscan":        {"mcs": 50},
    "dist":           {"t": 1.0, "df": 29},
    "knn":            {"k": 9, "df": 11},
    "sim":            {"t": 0.84, "df": 19},
    "gower_range":    {"metric": "range", "t": 0.08, "df": 14},
    "gower_gaussian": {"metric": "gaussian", "t": 0.10, "df": 3},
    "dbscan_gower":   {"metric": "range", "eps": 0.08, "ms": 15},
}
METHODS = list(PARAMS)


def maxrss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if platform.system() == "Darwin" else r / 2**10


def tagra_constructor(method, p, ftypes):
    if method == "dist":
        return DistanceThresholdConstructor(distance_threshold=p["t"], verbose=False)
    if method == "knn":
        return KNNConstructor(k=p["k"], verbose=False)
    if method == "sim":
        return SimilarityThresholdConstructor(similarity_threshold=p["t"], verbose=False)
    return GowerDistanceConstructor(distance_threshold=p["t"], feature_types=ftypes,
                                    continuous_metric=p["metric"], verbose=False)


def run_algorithm(method, X, X_raw, ftypes, backend="sparse"):
    """Returns (labels, info dict with timings / edges)."""
    p = PARAMS[method]
    n = len(X)
    info = {"t_build": None, "t_cluster": None, "n_edges": None}
    t0 = time.perf_counter()
    if method == "dbscan":
        lbl = DBSCAN(eps=p["eps"], min_samples=p["ms"]).fit_predict(X)
    elif method == "hdbscan":
        lbl = hdbscan.HDBSCAN(min_cluster_size=p["mcs"]).fit_predict(X)
    elif method == "dbscan_gower":
        D = gower_matrix(X_raw, ftypes, p["metric"])
        t1 = time.perf_counter()
        lbl = DBSCAN(eps=p["eps"], min_samples=p["ms"], metric="precomputed").fit_predict(D)
        info["t_build"], info["t_cluster"] = t1 - t0, time.perf_counter() - t1
        del D
    else:
        values = X_raw if method.startswith("gower") else X
        if backend == "sparse":
            from tagra.clustering import degree_filter_components
            A = tagra_constructor(method, p, ftypes).adjacency(values)
            t1 = time.perf_counter()
            lbl = degree_filter_components(A, p["df"])
            info["t_build"], info["t_cluster"] = t1 - t0, time.perf_counter() - t1
            info["n_edges"] = int((A.nnz + A.diagonal().astype(bool).sum()) // 2)
            del A
        else:
            G = make_graph(n)
            tagra_constructor(method, p, ftypes).construct(G, values)
            t1 = time.perf_counter()
            lbl = graph_cluster(G, n, p["df"])
            info["t_build"], info["t_cluster"] = t1 - t0, time.perf_counter() - t1
            info["n_edges"] = G.number_of_edges()
            del G
    info["t_total"] = time.perf_counter() - t0
    return lbl, info


def kernel_time(method, X, X_raw, ftypes):
    """Numeric part of construct() without networkx, for TaGra methods."""
    p = PARAMS[method]
    t0 = time.perf_counter()
    if method == "dist":
        cKDTree(X).query_pairs(p["t"], p=2.0)
    elif method == "knn":
        tree = cKDTree(X)
        for i in range(len(X)):
            tree.query(X[i], k=p["k"] + 1)
    elif method == "sim":
        S = cosine_similarity(X)
        np.where(S >= p["t"])
        del S
    elif method.startswith("gower"):
        gdc = tagra_constructor(method, p, ftypes)
        D = gdc._gower_matrix(X_raw.astype(float), ftypes)
        np.where(np.tril(D <= p["t"], k=-1))
        del D
    else:
        return None
    return time.perf_counter() - t0


def energy_mode():
    """CodeCarbon's CPU tracking mode on this machine (same config as track_energy)."""
    from codecarbon import EmissionsTracker
    tr = EmissionsTracker(log_level="error", save_to_file=False)
    modes = {type(h).__name__: getattr(h, "_mode", None) for h in tr._hardware}
    cpu = modes.get("CPU")
    return ("estimated" if cpu in (None, "constant") else "measured"), str(cpu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--pmult", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--energy", action="store_true")
    ap.add_argument("--backend", choices=["sparse", "nx"], default="sparse")
    args = ap.parse_args()

    X, X_raw, ftypes = make_data(args.n, args.pmult, args.seed)
    base = maxrss_mb()

    out = {"method": args.method, "n": args.n, "p": X_raw.shape[1], "p_X": X.shape[1],
           "seed": args.seed, "params": json.dumps(PARAMS[args.method]),
           "backend": args.backend, "tagra_path": os.path.dirname(tagra.__file__)}

    if args.energy:
        (lbl, info), ew, eg = track_energy(run_algorithm, args.method, X, X_raw, ftypes,
                                           args.backend, skip=False)
        out["energy_wh"], out["emissions_grams"] = ew, eg
        out["energy_mode"], out["codecarbon_cpu_mode"] = energy_mode()
    else:
        lbl, info = run_algorithm(args.method, X, X_raw, ftypes, args.backend)
    peak = maxrss_mb()

    out.update(info)
    out["baseline_rss_mb"] = base
    out["peak_rss_mb"] = peak
    out["peak_minus_baseline_mb"] = peak - base
    out["n_clusters"] = int(len(set(lbl.tolist()) - {-1}))
    out["noise_pct"] = float(100 * np.mean(lbl == -1))
    if not args.energy and args.backend == "nx":
        out["t_kernel"] = kernel_time(args.method, X, X_raw, ftypes)
    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
