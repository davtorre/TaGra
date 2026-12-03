"""
make_appendix_tables.py
-----------------------
Generates LaTeX table fragments for Appendix A (full grid-search results)
and Appendix B (per-cluster outcome breakdown with Wilson CIs, per-test
outcome statistics; inputs from outcome_statistics.py).

Outputs
-------
docs/paper/review_2/tables/app_grid_results.tex
docs/paper/review_2/tables/app_outcome_breakdown.tex
docs/paper/review_2/tables/app_outcome_tests.tex
docs/paper/review_2/tables/app_param_grids.tex (Table S-grids)
"""

import os, json
import pandas as pd
import numpy as np

REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
                  os.path.abspath(__file__)))))
RESULTS_DIR = os.path.join(REPO_ROOT, "dev/experiments/clustering/results")
# Revised manuscript (review_1) inputs tables/ relative to its own folder;
# docs/paper/tables/ belongs to the original submission and is left untouched.
OUT_DIR     = os.path.join(REPO_ROOT, "docs/paper/review_2/tables")
os.makedirs(OUT_DIR, exist_ok=True)

QUALITY = dict(min_dbcv=0.2, max_noise_pct=30.0, min_cls_pct=5.0, min_n_clusters=2)

# ── Dataset display names ─────────────────────────────────────────────────────
DS_LABEL = {
    "cardiac_arrest": "CardiacArrest",
    "ckd":            "CKD",
    "cleveland":      "Cleveland",
    "depression_hf":  "DepressionHF",
    "diabetes_t1":    "DiabetesT1",
    "hcv":            "HCV",
    "neuroblastoma":  "Neuroblastoma",
    "sepsis":         "Sepsis",
}

# Method display names (paper notation)
METHOD_LABEL = {
    "dbscan":        r"\method{DBSCAN}",
    "hdbscan":       r"\method{HDBSCAN}",
    "dist":          r"\method{TaGra/Dist}",
    "knn":           r"\method{TaGra/KNN}",
    "sim":           r"\method{TaGra/Sim}",
    "gower":         r"\method{TaGra/Gower}",
}

METHOD_ORDER = ["dbscan", "hdbscan", "dist", "knn", "sim", "gower"]
DATASET_ORDER = ["hcv", "sepsis", "diabetes_t1", "neuroblastoma",
                 "cleveland", "ckd", "cardiac_arrest", "depression_hf"]

# ── Helper: format params dict ────────────────────────────────────────────────
def fmt_params(params_str):
    try:
        d = json.loads(params_str)
        parts = []
        for k, v in d.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.2g}")
            else:
                parts.append(f"{k}={v}")
        return ", ".join(parts)
    except Exception:
        return str(params_str)

# ══════════════════════════════════════════════════════════════════════════════
# APPENDIX A — Full grid-search results
# ══════════════════════════════════════════════════════════════════════════════

df_all = pd.read_csv(os.path.join(RESULTS_DIR, "all_results.csv"))
# Pinned DBSCAN references and the DBSCAN*/Dist equivalence rows repeat grid
# configurations (same metrics, differing only in vm_ref): keep one (R2.m1).
df_all = df_all.drop_duplicates(subset=["dataset", "method", "params"])
valid = df_all[
    (df_all["dbcv"]        >= QUALITY["min_dbcv"])      &
    (df_all["noise_pct"]   <  QUALITY["max_noise_pct"]) &
    (df_all["min_cls_pct"] >= QUALITY["min_cls_pct"])   &
    (df_all["n_clusters"]  >= QUALITY["min_n_clusters"])
].copy()

lines_a = [
    r"% ── Appendix A: Full grid-search results ──────────────────────────────",
    r"% One longtable per dataset.  Valid configurations only.",
    r"% Quality filter: DBCV≥0.2, noise<30\%, min cluster≥5\%, ≥2 clusters.",
    r"",
]

for ds in DATASET_ORDER:
    ds_valid = valid[valid["dataset"] == ds]
    label = DS_LABEL.get(ds, ds)

    lines_a.append(r"\subsubsection*{\dset{" + label + r"}}")

    if ds_valid.empty:
        lines_a.append(
            r"No valid configuration found under the quality criteria of "
            r"\maintable{tab:quality}. See \mainsection{sec:discussion} "
            r"for discussion."
        )
        lines_a.append("")
        continue

    lines_a += [
        r"\begin{longtable}{llccccc}",
        r"\caption{Valid configurations for \dset{" + label + r"}.  "
        r"Bold: highest DBCV per method.}\\",
        r"\toprule",
        r"Method & Parameters & \#Cl & Noise\% & DBCV & Sil & $p_{\chi^2}$ \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Method & Parameters & \#Cl & Noise\% & DBCV & Sil & $p_{\chi^2}$ \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]

    for method in METHOD_ORDER:
        sub = ds_valid[ds_valid["method"] == method].sort_values(
            "dbcv", ascending=False)
        if sub.empty:
            continue
        best_dbcv = sub["dbcv"].max()
        for _, row in sub.iterrows():
            bold = row["dbcv"] == best_dbcv
            mname = METHOD_LABEL.get(method, method)
            params = fmt_params(row["params"])
            dbcv_s = f"{row['dbcv']:.3f}"
            sil_s  = f"{row['sil']:.3f}"  if pd.notna(row["sil"])   else "---"
            if pd.notna(row["chi2_pval"]):
                pval_s = "$< 0.005$" if row["chi2_pval"] < 0.005 else f"{row['chi2_pval']:.3f}"
            else:
                pval_s = "---"
            if bold:
                dbcv_s = r"\textbf{" + dbcv_s + r"}"
            lines_a.append(
                f"{mname} & \\texttt{{{params}}} & "
                f"{int(row['n_clusters'])} & {row['noise_pct']:.1f} & "
                f"{dbcv_s} & {sil_s} & {pval_s} \\\\"
            )

    lines_a += [r"\end{longtable}", r""]

grid_path = os.path.join(OUT_DIR, "app_grid_results.tex")
with open(grid_path, "w") as f:
    f.write("\n".join(lines_a))
print(f"Appendix A written to {grid_path}  ({len(lines_a)} lines)")


# ══════════════════════════════════════════════════════════════════════════════
# APPENDIX B — Per-cluster outcome breakdown and per-test statistics
# ══════════════════════════════════════════════════════════════════════════════
# Inputs written by outcome_statistics.py (R3.6 / R4.8): best valid
# configuration of each compared method (results/outcome_tables.csv) plus the
# DBSCAN/Gower control; dbscan_star rows are excluded there.

oc = pd.read_csv(os.path.join(RESULTS_DIR, "outcome_statistics_clusters.csv"))
ts = pd.read_csv(os.path.join(RESULTS_DIR, "outcome_statistics_tests.csv"))
B_PERM = int(ts["B"].iloc[0])

METHOD_LABEL_B = {**METHOD_LABEL, "dbscan_gower": r"\method{DBSCAN/Gower}"}
METHOD_ORDER_B = METHOD_ORDER + ["dbscan_gower"]
# Datasets with at least one tested configuration, in Table 1 order (derived from
# the results, not hard-coded: after the round-2 rerun Cleveland has a valid DBSCAN).
TABLE1_ORDER = ["cleveland", "hcv", "ckd", "diabetes_t1", "sepsis",
                "cardiac_arrest", "depression_hf", "neuroblastoma"]
OUTCOME_DS = [d for d in TABLE1_ORDER if d in set(ts["dataset"])]
NO_VALID_DS = [d for d in TABLE1_ORDER if d not in set(ts["dataset"])]


def fmt_p(p, mc=False):
    if pd.isna(p):
        return "---"
    if mc and p <= 1.0 / (B_PERM + 1):
        return r"$<10^{-5}$"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    return f"{p:.3f}"


lines_b = [
    r"% Generated by dev/experiments/clustering/make_appendix_tables.py from",
    r"% results/outcome_statistics_clusters.csv — do not edit by hand.",
    r"% Best valid configuration per method; noise set (-1) shown, not tested.",
    r"",
]
for ds in OUTCOME_DS:
    sub = oc[oc["dataset"] == ds]
    if sub.empty:
        continue
    label = DS_LABEL.get(ds, ds)
    lines_b += [
        r"\begin{longtable}{llrrrc}",
        r"\caption{Per-cluster outcome breakdown for \dset{" + label + r"} "
        r"(best valid configuration per method). Rate: outcome-positive "
        r"rate; CI: Wilson 95\,\% interval.}\\",
        r"\toprule",
        r"Method & Cluster & $n$ & Positive & Rate (\%) & 95\,\% CI (\%) \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Method & Cluster & $n$ & Positive & Rate (\%) & 95\,\% CI (\%) \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    first = True
    for m in METHOD_ORDER_B:
        g = sub[sub["method"] == m].sort_values("cluster")
        if g.empty:
            continue
        if not first:
            lines_b.append(r"\midrule")
        first = False
        for i, (_, r) in enumerate(g.iterrows()):
            mname = METHOD_LABEL_B[m] if i == 0 else ""
            clid = "Noise" if r["noise"] else str(int(r["cluster"]))
            lines_b.append(
                f"{mname} & {clid} & {int(r['n'])} & {int(r['positives'])} & "
                f"{100 * r['rate']:.1f} & [{100 * r['wilson_lo']:.1f}, "
                f"{100 * r['wilson_hi']:.1f}] \\\\")
    lines_b += [r"\end{longtable}", r""]

lines_b += [
    r"\subsubsection*{Datasets without valid configuration}",
    r"",
    (", ".join(r"\dset{" + DS_LABEL[d] + "}" for d in NO_VALID_DS[:-1])
     + (" and " if len(NO_VALID_DS) > 1 else "")
     + r"\dset{" + DS_LABEL[NO_VALID_DS[-1]] + "}"
     + " yield no valid configuration under the quality"),
    r"criteria of \maintable{tab:quality} and are therefore omitted from",
    r"this section. See \mainsection{sec:discussion} for discussion.",
    r"",
]

outcome_path = os.path.join(OUT_DIR, "app_outcome_breakdown.tex")
with open(outcome_path, "w") as f:
    f.write("\n".join(lines_b))
print(f"Appendix B written to {outcome_path}  ({len(lines_b)} lines)")

# Per-test table (tabular only; the float and caption live in the .tex files)
lines_t = [
    r"% Generated by dev/experiments/clustering/make_appendix_tables.py from",
    r"% results/outcome_statistics_tests.csv — do not edit by hand.",
    r"\begin{tabular}{llrrlllrlr}",
    r"\toprule",
    r"Dataset & Method & $k$ & $n$ & $p_{\chi^2}$ & $p_{\mathrm{MC}}$ & "
    r"$p_{\mathrm{F}}$ & $V$ & $p_{\mathrm{BH}}$ & $E_{\min}$ \\",
    r"\midrule",
]
first = True
for ds in OUTCOME_DS:
    sub = ts[ts["dataset"] == ds]
    if sub.empty:
        continue
    if not first:
        lines_t.append(r"\midrule")
    first = False
    i = 0
    for m in METHOD_ORDER_B:
        r = sub[sub["method"] == m]
        if r.empty:
            continue
        r = r.iloc[0]
        dcell = r"\dset{" + DS_LABEL[ds] + "}" if i == 0 else ""
        i += 1
        lines_t.append(
            f"{dcell} & {METHOD_LABEL_B[m]} & {int(r['k_clusters'])} & "
            f"{int(r['n_nonnoise'])} & {fmt_p(r['chi2_p'])} & "
            f"{fmt_p(r['mc_p'], mc=True)} & {fmt_p(r['fisher_p'])} & "
            f"{r['cramers_v']:.2f} & {fmt_p(r['bh_p'])} & {r['min_expected']:.1f} \\\\")
lines_t += [r"\bottomrule", r"\end{tabular}", ""]

tests_path = os.path.join(OUT_DIR, "app_outcome_tests.tex")
with open(tests_path, "w") as f:
    f.write("\n".join(lines_t))
print(f"Outcome tests table written to {tests_path}  ({len(lines_t)} lines)")


# ══════════════════════════════════════════════════════════════════════════════
# TABLE S-grids — parameter grids, generated from config/config_<dataset>.json
# ══════════════════════════════════════════════════════════════════════════════

CONFIG_DIR = os.path.join(REPO_ROOT, "dev/experiments/clustering/config")
GRID_DATASETS = ["cardiac_arrest", "ckd", "cleveland", "depression_hf",
                 "diabetes_t1", "hcv", "neuroblastoma", "sepsis"]
MU_LABEL = {"range": "range", "quadratic": "quadratic",
            "gaussian": "Gaussian", "laplacian": "Laplacian"}


def _irange(r):
    return list(range(r[0], r[1] + 1))


# (method label, parameter symbol, extractor(cfg) -> list of values); one
# \rowcolor{LightBlue} block every other method, as in the original table.
GRID_ROWS = [
    ("DBSCAN",      r"$\eps$",   lambda c: c["dbscan_sweep"]["eps_grid"]),
    ("",            r"$m$",      lambda c: c["dbscan_sweep"]["ms_grid"]),
    ("HDBSCAN",     r"\code{min\_cluster\_size}", lambda c: c["hdbscan_mcs"]),
    ("TaGra/Dist",  r"$\eps$",   lambda c: c["dist_grid"]["thresholds"]),
    ("",            r"$\delta$", lambda c: _irange(c["dist_grid"]["df_range"])),
    ("TaGra/KNN",   r"$k$",      lambda c: _irange(c["knn_grid"]["k_range"])),
    ("",            r"$\delta$", lambda c: _irange(c["knn_grid"]["df_range"])),
    ("TaGra/Sim",   r"$\tau$",   lambda c: c["sim_grid"]["thresholds"]),
    ("",            r"$\delta$", lambda c: _irange(c["sim_grid"]["df_range"])),
    ("TaGra/Gower", r"$\tau$",   lambda c: c["gower_grid"]["thresholds"]),
    ("",            r"$\mu$",    lambda c: c["gower_grid"]["metrics"]),
    ("",            r"$\delta$", lambda c: _irange(c["gower_grid"]["df_range"])),
]
GRID_SHADED = {"DBSCAN", "TaGra/Dist", "TaGra/Sim"}


def _fmt_num(v, nd):
    return f"{v:.{nd}f}" if nd else str(int(v))


def fmt_grid(vals):
    """Compact set notation: arithmetic runs of >= 5 values become
    'a, b, \\ldots, z'; everything else is listed."""
    if isinstance(vals[0], str):
        return r"$\{$" + ", ".join(MU_LABEL.get(v, v) for v in vals) + r"$\}$"
    vals = sorted(vals)
    nd = max((len(f"{v:g}".split(".")[1]) if "." in f"{v:g}" else 0) for v in vals)
    out, i = [], 0
    while i < len(vals):
        j = i + 1
        if j < len(vals):
            step = round(vals[j] - vals[i], 6)
            while j + 1 < len(vals) and round(vals[j + 1] - vals[j], 6) == step:
                j += 1
        if j - i + 1 >= 5:
            out.append(f"{_fmt_num(vals[i], nd)}, {_fmt_num(vals[i+1], nd)}, \\ldots, "
                       f"{_fmt_num(vals[j], nd)}")
            i = j + 1
        else:
            out.append(_fmt_num(vals[i], nd))
            i += 1
    # text mode (not one math group) so long lists can break across lines
    return r"$\{$" + ", ".join(out) + r"$\}$"


with open(os.path.join(CONFIG_DIR, "config_universal.json")) as f:
    cfg_universal = json.load(f)
cfgs = {}
for ds in GRID_DATASETS:
    with open(os.path.join(CONFIG_DIR, f"config_{ds}.json")) as f:
        cfgs[ds] = json.load(f)

lines_g = [
    r"% Generated by dev/experiments/clustering/make_appendix_tables.py from",
    r"% config/config_<dataset>.json — do not edit by hand.",
    r"\setlength{\tabcolsep}{4pt}",
    r"\begin{tabular}{ll>{\raggedright\arraybackslash}p{3.5cm}"
    r">{\raggedright\arraybackslash}p{4.8cm}}",
    r"\toprule",
    r"\textbf{Method} & \textbf{Parameter} & \textbf{Grid (most datasets)} & "
    r"\textbf{Datasets with a different grid} \\",
    r"\midrule",
]
shade = False
for label, sym, get in GRID_ROWS:
    if label:
        shade = label in GRID_SHADED
    per_ds = {ds: tuple(get(c)) for ds, c in cfgs.items()}
    groups = {}
    for ds, g in per_ds.items():
        groups.setdefault(g, []).append(ds)
    # common grid = the one used by most datasets; ties go to the reference
    # grid of config_universal.json
    ref = tuple(get(cfg_universal))
    common = max(groups, key=lambda g: (len(groups[g]), g == ref))
    dev = [r"\dset{" + ", ".join(DS_LABEL[d] for d in dss) + r"}: " + fmt_grid(list(g))
           for g, dss in groups.items() if g != common]
    lines_g.append((r"\rowcolor{LightBlue} " if shade else "") +
                   f"{label} & {sym} & {fmt_grid(list(common))} & "
                   + ("; ".join(dev) if dev else "---") + r" \\")
lines_g += [r"\bottomrule", r"\end{tabular}", ""]

grids_path = os.path.join(OUT_DIR, "app_param_grids.tex")
with open(grids_path, "w") as f:
    f.write("\n".join(lines_g))
print(f"Table S-grids written to {grids_path}  ({len(lines_g)} lines)")
