#!/usr/bin/env python
"""
benchmark.py
------------
Scalability benchmark driver (R1.3 / R2.2 / R4.9).  Each (method, n, p, rep)
runs in a fresh subprocess (worker.py).  Data: resampled with replacement from
Sepsis with 1 % jitter (make_data.py).

Passes
  timing : n in NS at native p (15), 3 reps; p in PS at n = 2000, 3 reps
  energy : 1 rep per (method, n) at native p with CodeCarbon (track_energy)
  smoke  : all methods at n = 500 (1 rep) + gower_range at n = 4000

Safety: Gower / Sim / DBSCAN-Gower are skipped when MEM_FACTOR * 8 * n^2 bytes
exceeds MEM_LIMIT_GB (skipped_memory); every worker is killed if its RSS goes
above KILL_RSS_GB (killed_memory) or it runs longer than TIMEOUT_S (timeout).
Once a method hits a limit, larger n (or p) for that method are not run
(skipped_after_limit).

Backends (round-2 review 2.6.1):
  --backend sparse  (default) current package, scipy.sparse adjacency + csgraph
                    connected components; all methods.
  --backend legacy  TaGra methods only, run by worker.py --backend nx with
                    PYTHONPATH = LEGACY_PKG (the package before the change:
                    NetworkX graph, edge-by-edge insertion = round-1 code path).
                    Rows go to scalability_legacy.csv.

Outputs (results/scalability/): scalability.csv (one row per run; smoke runs in
smoke.csv), scalability_legacy.csv, benchmark.log.
"""

import os, sys, json, time, argparse, subprocess, platform
import pandas as pd
import psutil

_HERE   = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
OUT_DIR = os.path.abspath(os.path.join(_HERE, "..", "results", "scalability"))
WORKER  = os.path.join(_HERE, "worker.py")
LEGACY_PKG = os.path.abspath(os.path.join(
    _HERE, "..", "_snapshots", "2026-12-03_pre-round2-onehot", "tagra_legacy_pkg"))
TAGRA_METHODS = ["dist", "knn", "sim", "gower_range", "gower_gaussian"]
BACKEND = "sparse"     # set by main()
from make_data import load_base
P0 = load_base()[1].shape[1]      # native p of X_raw (Sepsis after the audit: 14)

METHODS = ["dbscan", "hdbscan", "dist", "knn", "sim",
           "gower_range", "gower_gaussian", "dbscan_gower"]
DENSE   = {"sim", "gower_range", "gower_gaussian", "dbscan_gower"}   # n x n matrices
NS      = [500, 1000, 2000, 4000, 8000, 16000]
P_N     = 2000
PMULTS  = [1, 2, 4, 8]          # p_raw = P0 x pmult
REPS    = 3

MEM_FACTOR   = 6
MEM_LIMIT_GB = 12.0
KILL_RSS_GB  = 16.0
TIMEOUT_S    = 30 * 60

CSV_COLS = ["pass", "method", "n", "pmult", "p", "p_X", "rep", "seed", "status",
            "t_build", "t_cluster", "t_total", "t_kernel", "baseline_rss_mb",
            "peak_rss_mb", "peak_minus_baseline_mb", "mem_estimate_gb", "n_edges",
            "n_clusters", "noise_pct", "energy_wh", "emissions_grams", "energy_mode",
            "codecarbon_cpu_mode", "wall_s", "params", "backend", "tagra_path"]


def log(msg, fh):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n"); fh.flush()


def mem_estimate_gb(method, n):
    return MEM_FACTOR * 8 * n * n / 1e9 if method in DENSE else None


def run_one(method, n, pmult, seed, energy):
    cmd = [sys.executable, WORKER, "--method", method, "--n", str(n),
           "--pmult", str(pmult), "--seed", str(seed),
           "--backend", "nx" if BACKEND == "legacy" else "sparse"] + (["--energy"] if energy else [])
    env = dict(os.environ)
    if BACKEND == "legacy":
        env["PYTHONPATH"] = LEGACY_PKG + os.pathsep + env.get("PYTHONPATH", "")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=env)
    ps = psutil.Process(proc.pid)
    status = None
    while proc.poll() is None:
        try:
            if ps.memory_info().rss > KILL_RSS_GB * 2**30:
                status = "killed_memory"
        except psutil.NoSuchProcess:
            break
        if time.time() - t0 > TIMEOUT_S:
            status = "timeout"
        if status:
            proc.kill(); proc.wait()
            return {"status": status, "wall_s": time.time() - t0}
        time.sleep(0.2)
    out, err = proc.communicate()
    wall = time.time() - t0
    for line in out.splitlines():
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            r.update(status="ok", wall_s=wall)
            return r
    return {"status": "error", "wall_s": wall, "error": err.strip().splitlines()[-1:] }


def append(csv_path, row):
    df = pd.DataFrame([row]).reindex(columns=CSV_COLS)
    df.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)


def cell(pass_, method, n, pmult, rep, seed, energy, csv_path, fh):
    """Run (or skip) one cell; returns its status."""
    est = mem_estimate_gb(method, n)
    base = {"pass": pass_, "method": method, "n": n, "pmult": pmult, "p": P0 * pmult,
            "rep": rep, "seed": seed, "mem_estimate_gb": est}
    if est is not None and est > MEM_LIMIT_GB:
        append(csv_path, {**base, "status": "skipped_memory"})
        log(f"{pass_:6s} {method:15s} n={n:<6d} p={P0*pmult:<4d} rep={rep} skipped_memory "
            f"(estimate {est:.1f} GB)", fh)
        return "skipped_memory"
    r = run_one(method, n, pmult, seed, energy)
    append(csv_path, {**base, **r})
    msg = (f"{pass_:6s} {method:15s} n={n:<6d} p={P0*pmult:<4d} rep={rep} {r['status']}"
           f" wall={r['wall_s']:.1f}s")
    if r["status"] == "ok":
        msg += (f" t_total={r['t_total']:.3f}s peak-base={r['peak_minus_baseline_mb']:.0f}MB"
                f" edges={r.get('n_edges')} cl={r['n_clusters']} noise={r['noise_pct']:.1f}%")
        if energy:
            msg += f" E={r['energy_wh']:.4f}Wh CO2={r['emissions_grams']:.4f}g ({r['energy_mode']})"
    else:
        msg += f" {r.get('error', '')}"
    log(msg, fh)
    return r["status"]


def series(pass_, method, points, reps, energy, csv_path, fh):
    """points: list of (n, pmult) in increasing size; stops after a limit."""
    blocked = False
    for n, pm in points:
        for rep in range(reps):
            if blocked:
                append(csv_path, {"pass": pass_, "method": method, "n": n, "pmult": pm,
                                  "p": P0 * pm, "rep": rep, "status": "skipped_after_limit"})
                continue
            st = cell(pass_, method, n, pm, rep, rep, energy, csv_path, fh)
            if st != "ok":
                blocked = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", nargs="+", default=["timing", "energy"],
                    choices=["smoke", "timing", "energy"])
    ap.add_argument("--backend", choices=["sparse", "legacy"], default="sparse")
    args = ap.parse_args()
    global BACKEND
    BACKEND = args.backend
    methods = TAGRA_METHODS if BACKEND == "legacy" else METHODS
    if BACKEND == "legacy":
        assert os.path.isdir(os.path.join(LEGACY_PKG, "tagra")), LEGACY_PKG
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(os.path.join(OUT_DIR, "benchmark.log"), "a") as fh:
        import numpy, scipy, sklearn, networkx, importlib.metadata as md
        log(f"machine: {platform.machine()} {platform.processor()} | "
            f"{os.cpu_count()} cores | {psutil.virtual_memory().total / 2**30:.0f} GB | "
            f"{platform.platform()} | python {platform.python_version()} | numpy {numpy.__version__} "
            f"scipy {scipy.__version__} sklearn {sklearn.__version__} networkx {networkx.__version__} "
            f"hdbscan {md.version('hdbscan')} codecarbon {md.version('codecarbon')}", fh)
        t_start = time.time()

        if "smoke" in args.passes:
            csv = os.path.join(OUT_DIR, f"smoke_{BACKEND}.csv")
            for m in methods:
                cell("smoke", m, 500, 1, 0, 0, False, csv, fh)
            cell("smoke", "gower_range", 4000, 1, 0, 0, False, csv, fh)

        csv = os.path.join(OUT_DIR, "scalability_legacy.csv" if BACKEND == "legacy" else "scalability.csv")
        if "timing" in args.passes:
            for m in methods:
                series("timing", m, [(n, 1) for n in NS], REPS, False, csv, fh)
            for m in methods:
                series("timing", m, [(P_N, pm) for pm in PMULTS if pm > 1], REPS, False, csv, fh)
        if "energy" in args.passes:
            for m in methods:
                series("energy", m, [(n, 1) for n in NS], 1, True, csv, fh)

        log(f"done ({BACKEND}): {' '.join(args.passes)} in {(time.time() - t_start) / 60:.1f} min", fh)


if __name__ == "__main__":
    main()
