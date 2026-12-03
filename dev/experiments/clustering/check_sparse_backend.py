"""
check_sparse_backend.py — the scipy.sparse backend gives the same partitions as
the NetworkX backend on every grid configuration (round-2 review 2.6.1).

Two modes, run as two separate processes so that each imports its own copy of
the ``tagra`` package:

  dump     labels of every configuration of the four TaGra grids
           (Gower, Sim, KNN, Dist; ``config/config_<dataset>.json``) on all eight
           datasets, with the backend given by --backend:
             nx      make_graph + constructor.construct + graph_cluster
                     (the code path of run.py, i.e. of all reported results)
             sparse  constructor.adjacency + tagra.clustering.degree_filter_components
  compare  two dumps: configurations, label vectors (exact, not up to
           permutation) and time per backend.

Usage (from dev/experiments/clustering/, venv active):
  PYTHONPATH=<copy of the pre-change package> python3 check_sparse_backend.py dump --backend nx --out nx.npz
  python3 check_sparse_backend.py dump --backend sparse --out sparse.npz
  python3 check_sparse_backend.py compare nx.npz sparse.npz
"""

import argparse
import json
import os
import sys
import time
from itertools import product

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["cleveland", "hcv", "ckd", "diabetes_t1", "sepsis",
            "cardiac_arrest", "depression_hf", "neuroblastoma"]


def grids(cfg):
    """(method, graph-param dict, list of degree filters) as run.py expands them."""
    g = cfg.get("gower_grid", {})
    g_df = g.get("df_range", [1, 15])
    for metric, t in product(g.get("metrics", ["range", "quadratic", "gaussian", "laplacian"]),
                             g.get("thresholds", [])):
        yield "gower", {"metric": metric, "t": t}, range(g_df[0], g_df[1] + 1)
    s = cfg.get("sim_grid", {})
    for t in s.get("thresholds", [round(0.50 + i * 0.01, 2) for i in range(46)]):
        yield "sim", {"t": t}, range(s.get("df_range", [1, 20])[0], s.get("df_range", [1, 20])[1] + 1)
    k = cfg.get("knn_grid", {})
    kr, kd = k.get("k_range", [3, 30]), k.get("df_range", [1, 20])
    for kk in range(kr[0], kr[1] + 1):
        yield "knn", {"k": kk}, range(kd[0], kd[1] + 1)
    d = cfg.get("dist_grid", {})
    dd = d.get("df_range", [1, 25])
    for t in d.get("thresholds", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]):
        yield "dist", {"t": t}, range(dd[0], dd[1] + 1)


def dump(backend, out):
    import tagra
    from tagra.construction import (DistanceThresholdConstructor, KNNConstructor,
                                    SimilarityThresholdConstructor, GowerDistanceConstructor)
    print(f"tagra package: {os.path.dirname(tagra.__file__)}  backend={backend}", flush=True)
    if backend == "nx":
        sys.path.insert(0, HERE)
        from run import make_graph, graph_cluster
    else:
        from tagra.clustering import degree_filter_components

    res, timing = {}, {}
    for ds in DATASETS:
        b = np.load(os.path.join(HERE, "preprocessing/bundles", f"{ds}_bundle.npz"))
        meta = json.load(open(os.path.join(HERE, "preprocessing/bundles", f"{ds}_meta.json")))
        cfg = json.load(open(os.path.join(HERE, "config", f"config_{ds}.json")))
        X, X_raw, ftypes = b["X"], b["X_raw"], meta["gower_ftypes"]
        n = len(X)
        for method, gp, dfs in grids(cfg):
            if method == "gower":
                con, vals = GowerDistanceConstructor(distance_threshold=gp["t"], feature_types=ftypes,
                                                     continuous_metric=gp["metric"], verbose=False), X_raw
            elif method == "sim":
                con, vals = SimilarityThresholdConstructor(similarity_threshold=gp["t"], verbose=False), X
            elif method == "knn":
                con, vals = KNNConstructor(k=gp["k"], verbose=False), X
            else:
                con, vals = DistanceThresholdConstructor(distance_threshold=gp["t"], verbose=False), X
            t0 = time.perf_counter()
            if backend == "nx":
                G = make_graph(n)
                con.construct(G, vals)
                labs = [graph_cluster(G, n, df) for df in dfs]
            else:
                A = con.adjacency(vals)
                labs = [degree_filter_components(A, df) for df in dfs]
            timing[(ds, method)] = timing.get((ds, method), 0.0) + time.perf_counter() - t0
            gkey = ",".join(f"{k}={v}" for k, v in gp.items())
            for df, lbl in zip(dfs, labs):
                res[f"{ds}|{method}|{gkey},df={df}"] = np.asarray(lbl, dtype=np.int64)
        print(f"  {ds}: done", flush=True)
    np.savez_compressed(out, **res)
    with open(out + ".timing.json", "w") as f:
        json.dump({f"{d}|{m}": t for (d, m), t in timing.items()}, f, indent=1)
    print(f"{len(res)} configurations -> {out}")


def compare(a, b):
    A, B = np.load(a), np.load(b)
    ka, kb = set(A.files), set(B.files)
    assert ka == kb, f"configuration sets differ: {len(ka ^ kb)} keys"
    mism = [k for k in sorted(ka) if not np.array_equal(A[k], B[k])]
    by = {}
    for k in ka:
        ds, m, _ = k.split("|")
        by.setdefault((ds, m), [0, 0])[0] += 1
    for k in mism:
        ds, m, _ = k.split("|")
        by[(ds, m)][1] += 1
    ta, tb = json.load(open(a + ".timing.json")), json.load(open(b + ".timing.json"))
    print(f"{'dataset':15s} {'method':6s} {'configs':>7s} {'mismatch':>8s} {'t_' + os.path.basename(a):>12s} {'t_' + os.path.basename(b):>12s}")
    for (ds, m), (c, x) in sorted(by.items()):
        print(f"{ds:15s} {m:6s} {c:7d} {x:8d} {ta[f'{ds}|{m}']:12.2f} {tb[f'{ds}|{m}']:12.2f}")
    print(f"TOTAL configurations {len(ka)}, exact label mismatches {len(mism)}; "
          f"time {sum(ta.values()):.1f}s vs {sum(tb.values()):.1f}s")
    for k in mism[:20]:
        print("  mismatch:", k)
    return len(mism)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--backend", choices=["nx", "sparse"], required=True)
    d.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "dump":
        dump(args.backend, args.out)
    else:
        sys.exit(1 if compare(args.a, args.b) else 0)
