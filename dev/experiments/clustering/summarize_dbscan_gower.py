"""
summarize_dbscan_gower.py
-------------------------
Summaries of results/dbscan_gower_results.csv (produced by dbscan_on_gower.py).

Outputs
-------
results/dbscan_gower_best.csv         best valid config (by DBCV) per dataset × method
results/dbscan_gower_table.tex        same, as a LaTeX table (all 8 datasets)
results/dbscan_gower_matched.csv      Δ(TaGra − DBSCAN) on matched (metric, t, df)
results/dbscan_gower_equiv_tally.csv  TaGra/Gower vs DBSCAN*/Gower equivalence
results/fig_dbscan_gower_pareto.png   noise % vs DBCV, valid configs only
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "preprocessing"))
from utils import FONTSCALE, get_palette
from preprocess_typed import QUALITY_CRITERIA

RESULTS_DIR = os.path.join(_HERE, "results")
PARTS_DIR   = os.path.join(RESULTS_DIR, "dbscan_gower")
CONFIGS     = os.path.join(_HERE, "config")

DATASETS = ["cardiac_arrest", "ckd", "cleveland", "depression_hf",
            "diabetes_t1", "hcv", "neuroblastoma", "sepsis"]
DS_LABELS = {
    "cardiac_arrest": "CardiacArrest", "ckd": "CKD", "cleveland": "Cleveland",
    "depression_hf": "DepressionHF", "diabetes_t1": "DiabetesT1", "hcv": "HCV",
    "neuroblastoma": "Neuroblastoma", "sepsis": "Sepsis",
}
METHODS = ["dbscan_euclid", "dbscan_gower", "tagra_gower"]
M_LABELS = {"dbscan_euclid": "DBSCAN/Euclidean", "dbscan_gower": "DBSCAN/Gower",
            "tagra_gower": "TaGra/Gower"}


def quality(ds):
    with open(os.path.join(CONFIGS, f"config_{ds}.json")) as f:
        return {**QUALITY_CRITERIA, **json.load(f).get("quality_criteria", {})}


def valid_mask(df, qc):
    """Same rules as preprocess_typed.filter_results."""
    return ((df["n_clusters"] >= qc["min_n_clusters"]) &
            (df["noise_pct"] < qc["max_noise_pct"]) &
            (df["dbcv"] >= qc["min_dbcv"]) &
            (df["min_cls_pct"] >= qc["min_cluster_size_pct"]))


def params_str(r):
    if r["method"] == "dbscan_euclid":
        return f"eps={r['t_or_eps']:g}, ms={int(r['df_or_ms'])}"
    if r["method"] == "dbscan_gower":
        return f"{r['metric']}, eps={r['t_or_eps']:g}, ms={int(r['df_or_ms'])}"
    return f"{r['metric']}, t={r['t_or_eps']:g}, df={int(r['df_or_ms'])}"


df = pd.read_csv(os.path.join(RESULTS_DIR, "dbscan_gower_results.csv"))
df["valid"] = False
for ds in DATASETS:
    sel = df["dataset"] == ds
    df.loc[sel, "valid"] = valid_mask(df[sel], quality(ds))

# ── 1. Best valid config per dataset × method ────────────────────────────────
best_rows = []
for ds in DATASETS:
    for m in METHODS:
        v = df[(df["dataset"] == ds) & (df["method"] == m) & df["valid"]]
        n_valid = len(v)
        if n_valid == 0:
            best_rows.append({"dataset": ds, "method": m, "n_valid": 0})
            continue
        r = v.sort_values(["dbcv", "noise_pct"], ascending=[False, True]).iloc[0]
        best_rows.append({"dataset": ds, "method": m, "n_valid": n_valid,
                          "params": params_str(r), **{c: r[c] for c in
                          ["n_clusters", "noise_pct", "dbcv", "sil",
                           "dbcv_gower", "sil_gower", "chi2_pval"]}})
best = pd.DataFrame(best_rows)
best.to_csv(os.path.join(RESULTS_DIR, "dbscan_gower_best.csv"), index=False)


def f3(v):
    return "—" if pd.isna(v) else f"{v:.3f}"


def fp(v):
    if pd.isna(v): return "—"
    return "$<$0.001" if v < 1e-3 else f"{v:.3f}"


tex = [r"\begin{tabular}{lllrrrrrrr}", r"\toprule",
       r"Dataset & Method & Params & \#Cl & Noise\,\% & DBCV & Sil & "
       r"DBCV$_G$ & Sil$_G$ & $p_{\chi^2}$ \\", r"\midrule"]
for i, ds in enumerate(DATASETS):
    for j, m in enumerate(METHODS):
        r = best[(best["dataset"] == ds) & (best["method"] == m)].iloc[0]
        ds_cell = DS_LABELS[ds] if j == 0 else ""
        if r["n_valid"] == 0:
            tex.append(f"{ds_cell} & {M_LABELS[m]} & — & — & — & — & — & — & — & — \\\\")
        else:
            params = r["params"].replace("_", r"\_")
            tex.append(f"{ds_cell} & {M_LABELS[m]} & {params} & "
                       f"{int(r['n_clusters'])} & {r['noise_pct']:.1f} & {f3(r['dbcv'])} & "
                       f"{f3(r['sil'])} & {f3(r['dbcv_gower'])} & {f3(r['sil_gower'])} & "
                       f"{fp(r['chi2_pval'])} \\\\")
    if i < len(DATASETS) - 1:
        tex.append(r"\midrule")
tex += [r"\bottomrule", r"\end{tabular}"]
with open(os.path.join(RESULTS_DIR, "dbscan_gower_table.tex"), "w") as f:
    f.write("\n".join(tex) + "\n")

# ── 2. Matched-parameter comparison ──────────────────────────────────────────
tg = df[df["method"] == "tagra_gower"].copy()
dg = df[df["method"] == "dbscan_gower"].copy()
dg["df_or_ms"] = dg["df_or_ms"] - 1          # ms = df + 1
mt = tg.merge(dg, on=["dataset", "metric", "t_or_eps", "df_or_ms"], suffixes=("_tg", "_db"))
mt["d_noise"] = mt["noise_pct_tg"] - mt["noise_pct_db"]
mt["d_dbcv"]  = mt["dbcv_tg"] - mt["dbcv_db"]
mt["d_dbcv_gower"] = mt["dbcv_gower_tg"] - mt["dbcv_gower_db"]
match_rows = []
for ds in DATASETS:
    s = mt[mt["dataset"] == ds]
    row = {"dataset": ds, "n_matched": len(s),
           "n_border_zero": int((s["n_border_tg"] == 0).sum())}
    for c in ["d_noise", "d_dbcv", "d_dbcv_gower"]:
        x = s[c].dropna()
        row[f"{c}_median"] = x.median() if len(x) else np.nan
        row[f"{c}_min"]    = x.min()    if len(x) else np.nan
        row[f"{c}_max"]    = x.max()    if len(x) else np.nan
    match_rows.append(row)
matched = pd.DataFrame(match_rows)
matched.to_csv(os.path.join(RESULTS_DIR, "dbscan_gower_matched.csv"), index=False)

# ── 3. Equivalence tally ─────────────────────────────────────────────────────
eq = pd.concat([pd.read_csv(os.path.join(PARTS_DIR, f"{ds}_equiv.csv")) for ds in DATASETS])
tally = (eq.groupby("dataset")
           .agg(n_configs=("identical", "size"), n_identical=("identical", "sum"),
                n_with_border=("n_border", lambda s: int((s > 0).sum())))
           .reindex(DATASETS).reset_index())
tally.to_csv(os.path.join(RESULTS_DIR, "dbscan_gower_equiv_tally.csv"), index=False)
mismatches = eq[~eq["identical"]]

# ── 4. Pareto figure ─────────────────────────────────────────────────────────
_pal    = get_palette()
colors  = {"dbscan_euclid": _pal[1], "dbscan_gower": _pal[5], "tagra_gower": _pal[3]}
markers = {"dbscan_euclid": "o", "dbscan_gower": "s", "tagra_gower": "^"}
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, ds in zip(axes.flat, DATASETS):
    ax.grid(True, color="#cccccc", linestyle="-", linewidth=0.5, alpha=0.5, zorder=0)
    qc = quality(ds)
    for m in METHODS:
        v = df[(df["dataset"] == ds) & (df["method"] == m) & df["valid"]]
        ax.scatter(v["noise_pct"], v["dbcv"], c=colors[m], marker=markers[m],
                   s=30, alpha=0.6, edgecolors="none", zorder=4)
    ax.axhline(qc["min_dbcv"], color="gray", linestyle="--", linewidth=0.8, alpha=0.7, zorder=3)
    ax.axvline(qc["max_noise_pct"], color="gray", linestyle="--", linewidth=0.8, alpha=0.7, zorder=3)
    ax.set_xlim(0, 32); ax.set_ylim(0, 1)
    ax.set_title(DS_LABELS[ds], fontsize=11 * FONTSCALE)
    ax.set_xlabel("Noise fraction (%)", fontsize=9 * FONTSCALE)
    ax.set_ylabel("DBCV", fontsize=9 * FONTSCALE)
handles = [mpatches.Patch(color=colors[m], label=M_LABELS[m]) for m in METHODS]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10 * FONTSCALE,
           bbox_to_anchor=(0.5, -0.04))
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig_dbscan_gower_pareto.png"), dpi=150, bbox_inches="tight")

# ── Console report ───────────────────────────────────────────────────────────
pd.set_option("display.width", 220)
print("Best valid config per dataset × method (by DBCV)")
print(best.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nMatched (metric, t, df): Δ = TaGra − DBSCAN (both admitted)")
print(matched.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nEquivalence TaGra/Gower vs DBSCAN*/Gower")
print(tally.to_string(index=False))
print(f"\nMismatches: {len(mismatches)}")
if len(mismatches):
    print(mismatches.to_string(index=False))
print(f"\ndbcv_gower non-null: {df['dbcv_gower'].notna().sum()}/{df['dbcv'].notna().sum()} "
      f"(rows with Euclidean DBCV)")
