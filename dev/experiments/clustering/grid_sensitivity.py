#!/usr/bin/env python
"""
grid_sensitivity.py — sensitivity of the best valid DBCV to the grid
(round-2 review 2.4.2).  No new clustering: uses results/all_results.csv and
the grids of config/config_<dataset>.json (a grid point absent from the
results produced < 2 clusters and is invalid).

1. Coarser grids: every numeric parameter axis keeps every second value
   (kernel axis of TaGra/Gower kept whole).  Both phases of each axis are
   tried (2 coarse grids for HDBSCAN, 4 for two-parameter methods); we report
   the lowest and highest best DBCV over them.
2. Equal budgets: R random subsets of b grid points (b = 9, the HDBSCAN grid,
   and b = 102, the largest DBSCAN grid), best valid DBCV per subset; median
   over subsets, and share of subsets with no valid configuration.
3. Ranking: the method with the highest best DBCV per dataset under the full
   grid, each coarse grid, and the median of the equal-budget draws.

Validity as everywhere: >= 2 clusters, noise < 30 %, smallest cluster >= 5 %
of non-noise points, DBCV >= 0.2.

Outputs: results/grid_sensitivity.csv, docs/paper/review_2/tables/app_grid_sensitivity.tex
"""

import os, json
from itertools import product
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(_HERE, "results")
CONFIGS = os.path.join(_HERE, "config")
TABLES_DIR = os.path.join(_HERE, "../../../docs/paper/review_2/tables")
DATASETS = [("cleveland", "Cleveland"), ("hcv", "HCV"), ("diabetes_t1", "DiabetesT1"),
            ("sepsis", "Sepsis"), ("depression_hf", "DepressionHF"),
            ("neuroblastoma", "Neuroblastoma")]
METHODS = [("dbscan", "DBSCAN"), ("hdbscan", "HDBSCAN"), ("dist", "TaGra/Dist"),
           ("knn", "TaGra/KNN"), ("sim", "TaGra/Sim"), ("gower", "TaGra/Gower")]
BUDGETS = (9, 102)
R = 1000
SEED = 20261203


def axes(cfg, m):
    """Ordered list of (name, values, thinnable) for the grid of method m."""
    rng = lambda r: list(range(r[0], r[1] + 1))
    if m == "dbscan":
        s = cfg["dbscan_sweep"]; return [("eps", s["eps_grid"], True), ("ms", s["ms_grid"], True)]
    if m == "hdbscan":
        return [("mcs", cfg["hdbscan_mcs"], True)]
    if m == "dist":
        g = cfg["dist_grid"]; return [("t", g["thresholds"], True), ("df", rng(g["df_range"]), True)]
    if m == "sim":
        g = cfg["sim_grid"]; return [("t", g["thresholds"], True), ("df", rng(g["df_range"]), True)]
    if m == "knn":
        g = cfg["knn_grid"]; return [("k", rng(g["k_range"]), True), ("df", rng(g["df_range"]), True)]
    g = cfg["gower_grid"]
    return [("metric", g["metrics"], False), ("t", g["thresholds"], True),
            ("df", rng(g["df_range"]), True)]


def key(d, names):
    return tuple(d[n] if isinstance(d[n], str) else round(float(d[n]), 6) for n in names)


def best(values):
    """Best valid DBCV; -inf when there is no valid configuration, so that
    'none' counts as the worst outcome in minima and medians."""
    v = values[~np.isnan(values)]
    return v.max() if len(v) else -np.inf


def nan_if_none(x):
    return np.nan if x == -np.inf else x


def main():
    a = pd.read_csv(os.path.join(RES, "all_results.csv"))
    ok = ((a.n_clusters >= 2) & (a.noise_pct < 30) & (a.min_cls_pct >= 5) & (a.dbcv >= 0.2))
    a = a.assign(valid_dbcv=np.where(ok, a.dbcv, np.nan))
    rng = np.random.default_rng(SEED)
    rows = []
    for ds, _ in DATASETS:
        cfg = json.load(open(os.path.join(CONFIGS, f"config_{ds}.json")))
        for m, _ in METHODS:
            ax = axes(cfg, m)
            names = [n for n, _, _ in ax]
            sub = a[(a.dataset == ds) & (a.method == m)]
            score = {key(json.loads(p), names): v for p, v in zip(sub.params, sub.valid_dbcv)}
            grid = list(product(*[vals for _, vals, _ in ax]))
            sc = np.array([score.get(key(dict(zip(names, g)), names), np.nan) for g in grid])
            assert len(score) <= len(grid)
            full = nan_if_none(best(sc))
            # coarse grids: every second value, both phases per thinnable axis
            coarse = []
            for phases in product(*[(0, 1) if th else (None,) for _, _, th in ax]):
                keep = [vals if ph is None else vals[ph::2] for (_, vals, _), ph in zip(ax, phases)]
                kset = set(product(*keep))
                coarse.append(best(np.array([s for g, s in zip(grid, sc) if g in kset])))
            n_coarse = int(np.prod([len(vals[0::2]) if th else len(vals) for _, vals, th in ax]))
            row = dict(dataset=ds, method=m, grid_size=len(grid), n_valid=int(np.sum(~np.isnan(sc))),
                       best_full=full, coarse_size=n_coarse,
                       best_coarse_min=nan_if_none(min(coarse)),
                       best_coarse_max=nan_if_none(max(coarse)),
                       coarse_none=int(np.sum(np.isinf(coarse))), n_coarse_grids=len(coarse))
            for b in BUDGETS:
                if b >= len(grid):
                    draws = np.array([best(sc)])
                else:
                    draws = np.array([best(sc[rng.choice(len(grid), b, replace=False)]) for _ in range(R)])
                # lower median, so that a median is reported only if at least half of
                # the draws find a valid configuration
                row[f"budget{b}_median"] = nan_if_none(np.sort(draws)[(len(draws) - 1) // 2])
                row[f"budget{b}_none_share"] = np.mean(np.isinf(draws))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "grid_sensitivity.csv"), index=False)

    # ranking per dataset
    lab = dict(METHODS)
    print("Winner (highest best valid DBCV) per dataset:")
    rank_rows = []
    for ds, dl in DATASETS:
        s = df[df.dataset == ds].set_index("method")
        w = lambda col: (s[col].idxmax() if s[col].notna().any() else None)
        rr = dict(dataset=dl, full=w("best_full"), coarse_min=w("best_coarse_min"),
                  coarse_max=w("best_coarse_max"), b9=w("budget9_median"), b102=w("budget102_median"))
        rank_rows.append(rr)
        print("  " + "  ".join(f"{k}={lab.get(v, v)}" for k, v in rr.items()))
    pd.DataFrame(rank_rows).to_csv(os.path.join(RES, "grid_sensitivity_winners.csv"), index=False)

    f3 = lambda v: "---" if pd.isna(v) else f"{v:.3f}"
    lines = ["% generated by dev/experiments/clustering/grid_sensitivity.py",
             r"\begin{longtable}{llrrlll}",
             r"""\caption{Sensitivity of the best valid DBCV to the grid. Full: complete
 grid (size in the third column). Half resolution: every second value of each
 numeric parameter (both phases per axis; lowest--highest best DBCV over the
 coarse grids, with the number of coarse grids without a valid configuration).
 Budget $b$: median best valid DBCV over $1{,}000$ random subsets of $b$ grid
 points, counting a subset without a valid configuration as the worst outcome
 (---: more than half of the subsets have none); the share of such subsets
 in parentheses when positive. Budgets at least as large as the grid use the
 full grid.}
 \label{tab:si-grid-sensitivity}\\""",
             r"\toprule",
             r"Dataset & Method & Grid & Full & Half resolution & Budget 102 & Budget 9 \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Dataset & Method & Grid & Full & Half resolution & Budget 102 & Budget 9 \\",
             r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    for i, (ds, dl) in enumerate(DATASETS):
        s = df[df.dataset == ds]
        if s.best_full.isna().all():
            continue
        for j, (m, ml) in enumerate(METHODS):
            r = s[s.method == m].iloc[0]
            half = (f3(r.best_coarse_max) if r.best_coarse_min == r.best_coarse_max or pd.isna(r.best_coarse_min)
                    else f"{f3(r.best_coarse_min)}--{f3(r.best_coarse_max)}")
            if r.coarse_none and not pd.isna(r.best_full):
                half += f" ({r.coarse_none}/{r.n_coarse_grids} none)"
            bud = []
            for b in (102, 9):
                cell = f3(r[f"budget{b}_median"])
                sh = r[f"budget{b}_none_share"]
                if sh > 0 and not pd.isna(r.best_full):
                    cell += f" ({100 * sh:.0f}\\% none)"
                bud.append(cell)
            dcell = rf"\dset{{{dl}}}" if j == 0 else ""
            lines.append(rf"{dcell} & \method{{{ml}}} & {r.grid_size} & {f3(r.best_full)} & {half} & "
                         rf"{bud[0]} & {bud[1]} \\")
        if i < len(DATASETS) - 1:
            lines.append(r"\midrule")
    lines += [r"\end{longtable}", ""]
    with open(os.path.join(TABLES_DIR, "app_grid_sensitivity.tex"), "w") as f:
        f.write("\n".join(lines))

    pd.set_option("display.width", 250)
    print(df.drop(columns=["n_coarse_grids"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
