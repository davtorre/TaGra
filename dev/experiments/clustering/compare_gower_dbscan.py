"""
compare_gower_dbscan.py
-----------------------
Three-way comparison DBSCAN (preprocessed) → DBSCAN/Gower (same algorithm,
precomputed Gower matrix) → TaGra/Gower (raw) across every dataset where at
least one of the three methods has a valid configuration (derived from the
results, not hard-coded; Brief 17). A method without valid configurations on
a dataset is shown as "---" in the tables and is absent from that panel. DBSCAN/Gower is the control that
separates the effect of the representation from that of the algorithm.

Outputs
-------
results/compare_gower_dbscan_table.tex              two-way LaTeX table (legacy)
docs/paper/review_2/figs/fig_compare_gower_dbscan_pareto.png
                                                    Pareto scatter (DBCV vs noise%)
docs/paper/review_2/tables/gower_control_best.tex   best-per-method table (main text)
docs/paper/review_2/tables/gower_control_best_si.tex
                                                    same + Gower-space scores (SI)
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from utils import FONTSCALE, get_palette

RESULTS_DIR = os.path.join(_HERE, "results")
# The revision manuscript loads figs/tables from review_1/; docs/paper/figs is
# read by the original supplementary.tex / templateArxiv.tex and must not be
# overwritten.
FIGS_DIR    = os.path.join(_HERE, "../../../docs/paper/review_2/figs")
TABLES_DIR  = os.path.join(_HERE, "../../../docs/paper/review_2/tables")
QUALITY = dict(min_dbcv=0.2, max_noise_pct=30.0, min_cls_pct=5.0, min_n_clusters=2)

y_lim_range = (0.0, 1.0)
x_lim_range = (0.0, 32.0)

DS_LABELS = {
    "cardiac_arrest": "CardiacArrest",
    "ckd":            "CKD",
    "cleveland":      "Cleveland",
    "depression_hf":  "DepressionHF",
    "diabetes_t1":    "DiabetesT1",
    "hcv":            "HCV",
    "neuroblastoma":  "Neuroblastoma",
    "sepsis":         "Sepsis",
}

# ── Load and filter ───────────────────────────────────────────────────────────
df_all = pd.read_csv(os.path.join(RESULTS_DIR, "all_results.csv"))

valid = df_all[
    (df_all["dbcv"]        >= QUALITY["min_dbcv"])      &
    (df_all["noise_pct"]   <  QUALITY["max_noise_pct"]) &
    (df_all["min_cls_pct"] >= QUALITY["min_cls_pct"])   &
    (df_all["n_clusters"]  >= QUALITY["min_n_clusters"])
].copy()

# Keep only the two methods of interest
comp = valid[valid["method"].isin(["dbscan", "gower"])].copy()

# DBSCAN/Gower control (dbscan_on_gower.py), same quality filter
df_dg = pd.read_csv(os.path.join(RESULTS_DIR, "dbscan_gower_results.csv"))
dg = df_dg[
    (df_dg["method"]      == "dbscan_gower")            &
    (df_dg["dbcv"]        >= QUALITY["min_dbcv"])      &
    (df_dg["noise_pct"]   <  QUALITY["max_noise_pct"]) &
    (df_dg["min_cls_pct"] >= QUALITY["min_cls_pct"])   &
    (df_dg["n_clusters"]  >= QUALITY["min_n_clusters"])
].copy()

# Datasets with >= 1 valid configuration for ANY of DBSCAN, DBSCAN/Gower or
# TaGra/Gower, derived from the data (was hard-coded to four datasets).
VALID_DATASETS = sorted(set(comp["dataset"]) | set(dg["dataset"]),
                        key=lambda d: DS_LABELS[d])
print("Datasets with a valid configuration for DBSCAN, DBSCAN/Gower or "
      "TaGra/Gower:", [DS_LABELS[d] for d in VALID_DATASETS])
comp = comp[comp["dataset"].isin(VALID_DATASETS)].copy()
dg = dg[dg["dataset"].isin(VALID_DATASETS)].copy()

# ── Best-DBCV config per dataset × method ────────────────────────────────────
best = (comp.sort_values("dbcv", ascending=False)
            .groupby(["dataset", "method"])
            .first()
            .reset_index())

# ── Pareto dominance check ────────────────────────────────────────────────────
# Does ANY Gower config strictly beat the BEST DBSCAN config on BOTH axes?
pareto_rows = []
for ds in VALID_DATASETS:
    db_row = best[(best["dataset"] == ds) & (best["method"] == "dbscan")]
    gw_all  = comp[(comp["dataset"] == ds) & (comp["method"] == "gower")]
    if db_row.empty or gw_all.empty:
        pareto_rows.append({"dataset": ds, "pareto_dominated": None,
                            "best_pareto_dbcv": None, "best_pareto_noise": None})
        continue
    db_dbcv  = db_row["dbcv"].values[0]
    db_noise = db_row["noise_pct"].values[0]
    dominated = gw_all[
        (gw_all["dbcv"]      > db_dbcv) &
        (gw_all["noise_pct"] < db_noise)
    ]
    if dominated.empty:
        pareto_rows.append({"dataset": ds, "pareto_dominated": False,
                            "best_pareto_dbcv": None, "best_pareto_noise": None})
    else:
        top = dominated.sort_values("dbcv", ascending=False).iloc[0]
        pareto_rows.append({"dataset": ds, "pareto_dominated": True,
                            "best_pareto_dbcv": round(top["dbcv"], 3),
                            "best_pareto_noise": round(top["noise_pct"], 1)})

pareto_df = pd.DataFrame(pareto_rows)
print("\nPareto dominance (Gower beats DBSCAN on BOTH axes):")
print(pareto_df.to_string(index=False))

# ── Print summary table ───────────────────────────────────────────────────────
print("\nBest DBCV per dataset × method:")
pivot_dbcv  = best.pivot(index="dataset", columns="method", values="dbcv").round(3)
pivot_noise = best.pivot(index="dataset", columns="method", values="noise_pct").round(1)
def _pv(pv, ds, m):
    return pv.loc[ds, m] if (ds in pv.index and m in pv.columns) else float("nan")


for ds in VALID_DATASETS:
    db_d = _pv(pivot_dbcv, ds, "dbscan")
    gw_d = _pv(pivot_dbcv, ds, "gower")
    db_n = _pv(pivot_noise, ds, "dbscan")
    gw_n = _pv(pivot_noise, ds, "gower")
    delta = gw_d - db_d if not np.isnan(gw_d) and not np.isnan(db_d) else float("nan")
    print(f"  {DS_LABELS[ds]:<15} DBSCAN {db_d:.3f}@{db_n:.1f}%  Gower {gw_d:.3f}@{gw_n:.1f}%"
          f"  Δ={delta:+.3f}")

# ── LaTeX table ───────────────────────────────────────────────────────────────
lines = [
    r"\begin{table}[ht]",
    r"\centering",
    r"\caption{Head-to-head comparison of DBSCAN (preprocessed) and "
    r"\method{TaGra/Gower} (raw mixed-type data) on the datasets with "
    r"valid density cluster structure.  Each cell reports the best DBCV "
    r"(highest among valid configurations) and the corresponding noise "
    r"fraction.  $\uparrow$ = higher is better; $\downarrow$ = lower is "
    r"better.  Pareto dominance ($\checkmark$): a Gower configuration "
    r"achieves strictly higher DBCV \emph{and} strictly lower noise than "
    r"DBSCAN's best.}",
    r"\label{tab:gower_vs_dbscan}",
    r"\begin{tabular}{lcccccc}",
    r"\toprule",
    r" & \multicolumn{2}{c}{DBSCAN} & \multicolumn{2}{c}{\method{TaGra/Gower}} & & \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
    r"Dataset & DBCV$\uparrow$ & Noise\%$\downarrow$ & DBCV$\uparrow$ & Noise\%$\downarrow$"
    r" & $\Delta$DBCV & Pareto \\",
    r"\midrule",
]
for ds in VALID_DATASETS:
    db_d = _pv(pivot_dbcv, ds, "dbscan")
    gw_d = _pv(pivot_dbcv, ds, "gower")
    db_n = _pv(pivot_noise, ds, "dbscan")
    gw_n = _pv(pivot_noise, ds, "gower")
    delta = gw_d - db_d if not (np.isnan(gw_d) or np.isnan(db_d)) else float("nan")
    pr = pareto_df[pareto_df["dataset"] == ds]["pareto_dominated"].values[0]
    pareto_str = r"$\checkmark$" if pr else ("---" if pr is None else r"$\times$")
    db_cell = f"{db_d:.3f} & {db_n:.1f}" if not np.isnan(db_d) else r"\textsc{n/a} & ---"
    gw_cell = f"{gw_d:.3f} & {gw_n:.1f}" if not np.isnan(gw_d) else r"\textsc{n/a} & ---"
    delta_str = f"{delta:+.3f}" if not np.isnan(delta) else "---"
    lines.append(f"\\dset{{{DS_LABELS[ds]}}} & {db_cell} & {gw_cell}"
                 f" & {delta_str} & {pareto_str} \\\\")
lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}",
]
tex = "\n".join(lines)
tex_path = os.path.join(RESULTS_DIR, "compare_gower_dbscan_table.tex")
with open(tex_path, "w") as f:
    f.write(tex)
print(f"\nLaTeX table written to {tex_path}")

# ── Pareto scatter figure ─────────────────────────────────────────────────────
_pal = get_palette()
colors  = {"dbscan": _pal[1], "dbscan_gower": _pal[5], "gower": _pal[3]}  # Steel Blue, Golden Pollen, Classic Crimson
markers = {"dbscan": "o",     "dbscan_gower": "s",     "gower": "^"}
labels  = {"dbscan":       "DBSCAN (preprocessed)",
           "dbscan_gower": "DBSCAN/Gower (control)",
           "gower":        "TaGra/Gower (raw)"}
METHOD_ORDER = ["dbscan", "dbscan_gower", "gower"]

n_panels = len(VALID_DATASETS)
n_cols = 2 if n_panels <= 4 else 3
n_rows = int(np.ceil(n_panels / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows),
                         sharey=y_lim_range is not None,
                         sharex=x_lim_range is not None)
axes = np.atleast_1d(axes).flatten()
for ax in axes[n_panels:]:
    ax.set_visible(False)

for ax, ds in zip(axes, VALID_DATASETS):
    # Background grid — low alpha so it doesn't compete with quality-criterion lines
    ax.grid(True, color="#cccccc", linestyle="-", linewidth=0.5, alpha=0.5, zorder=0)

    sub = comp[comp["dataset"] == ds]
    for method in METHOD_ORDER:
        pts = (dg[dg["dataset"] == ds] if method == "dbscan_gower"
               else sub[sub["method"] == method])
        if pts.empty:          # no valid configuration: absent from this panel
            continue
        ax.scatter(
            pts["noise_pct"], pts["dbcv"],
            c=colors[method], marker=markers[method],
            alpha=0.55, s=30, label=labels[method], zorder=2,
            # golden markers need an outline to stay visible on white
            edgecolors="#555555" if method == "dbscan_gower" else "none",
            linewidths=0.4,
        )
        # Mark best config with a larger filled marker
        best_pt = pts.sort_values("dbcv", ascending=False).head(1)
        if not best_pt.empty:
            ax.scatter(
                best_pt["noise_pct"], best_pt["dbcv"],
                c=colors[method], marker=markers[method],
                s=120, edgecolors="black", linewidths=1.2, zorder=5
            )
    ax.axhline(QUALITY["min_dbcv"],      color="gray", linestyle="--", linewidth=0.8, alpha=0.7, zorder=3)
    ax.axvline(QUALITY["max_noise_pct"], color="gray", linestyle="--", linewidth=0.8, alpha=0.7, zorder=3)
    ax.set_title(DS_LABELS[ds], fontsize=11*FONTSCALE)
    ax.set_xlabel("Noise fraction (%)", fontsize=9*FONTSCALE)
    ax.set_ylabel("DBCV", fontsize=9*FONTSCALE)
    # sharex/sharey hide inner tick labels; keep them visible on every panel
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.tick_params(labelsize=9*FONTSCALE)
    if x_lim_range is not None:
        ax.set_xlim(x_lim_range)
    else:
        ax.set_xlim(-1, 31)
    if y_lim_range is not None:
        ax.set_ylim(y_lim_range)

# Single legend outside the subplots
handles = [mpatches.Patch(color=colors[m], label=labels[m]) for m in METHOD_ORDER]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9*FONTSCALE,
           bbox_to_anchor=(0.5, -0.1))
fig.suptitle("DBSCAN, DBSCAN/Gower and TaGra/Gower: valid configurations "
             "(DBCV ≥ 0.2, noise < 30%)",
             fontsize=12*FONTSCALE, y=1.01)
plt.tight_layout()

os.makedirs(FIGS_DIR, exist_ok=True)
fig_path = os.path.join(FIGS_DIR, "fig_compare_gower_dbscan_pareto.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Figure written to {fig_path}")

# ── Best-per-method tables (from dbscan_gower_best.csv) ─────────────────────
# Selection: highest DBCV (Euclidean, preprocessed X) among valid configs, as in
# summarize_dbscan_gower.py. DBCV_G / Sil_G are the same configs scored on the
# Gower matrix (robustness check only, SI).
T_LABELS = {"dbscan_euclid": r"\method{DBSCAN}",
            "dbscan_gower":  r"\method{DBSCAN/Gower}",
            "tagra_gower":   r"\method{TaGra/Gower}"}
bt = pd.read_csv(os.path.join(RESULTS_DIR, "dbscan_gower_best.csv"))
bt = bt[bt["dataset"].isin(VALID_DATASETS)]


def _pval(p):
    return "$< 0.005$" if p < 0.005 else f"{p:.3f}"


def _best_rows(si):
    out = []
    for ds in sorted(VALID_DATASETS, key=lambda d: DS_LABELS[d]):
        for k, m in enumerate(["dbscan_euclid", "dbscan_gower", "tagra_gower"]):
            sel = bt[(bt["dataset"] == ds) & (bt["method"] == m)]
            lead = [f"\\dset{{{DS_LABELS[ds]}}}" if k == 0 else "", T_LABELS[m]]
            if sel.empty or not (sel.iloc[0]["n_valid"] > 0):
                # no valid configuration for this method on this dataset
                cells = lead + ["---"] * (8 if si else 5)
                out.append(" & ".join(cells) + r" \\")
                continue
            r = sel.iloc[0]
            cells = lead + [f"\\texttt{{{r['params']}}}", f"{int(r['n_clusters'])}",
                            f"{r['noise_pct']:.1f}", f"{r['dbcv']:.3f}", f"{r['sil']:.3f}"]
            if si:
                cells += [f"{r['dbcv_gower']:.3f}", f"{r['sil_gower']:.3f}",
                          _pval(r["chi2_pval"])]
            out.append(" & ".join(cells) + r" \\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    return out


for si, fname in [(False, "gower_control_best.tex"), (True, "gower_control_best_si.tex")]:
    head = ["Dataset", "Method", "Parameters", r"\#Cl", r"Noise\%", "DBCV", "Sil"]
    if si:
        head += [r"DBCV$_G$", r"Sil$_G$", r"$p_{\chi^2}$"]
    lines = ["% generated by dev/experiments/clustering/compare_gower_dbscan.py",
             r"\begin{tabular}{lll" + "r" * (len(head) - 3) + "}",
             r"\toprule", " & ".join(head) + r" \\", r"\midrule"] + _best_rows(si) + \
            [r"\end{tabular}"]
    os.makedirs(TABLES_DIR, exist_ok=True)
    with open(os.path.join(TABLES_DIR, fname), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Table written to {os.path.join(TABLES_DIR, fname)}")

# FINDING (dbscan_gower_best.csv, Brief 16 re-run, 2026-09-28)
# -------
# With the algorithm fixed, changing only the representation (DBSCAN on
# preprocessed X -> DBSCAN on the Gower matrix) moves the best valid DBCV
# 0.430 -> 0.441 (DiabetesT1), 0.740 -> 0.785 (HCV), 0.303 -> 0.316
# (Neuroblastoma), 0.579 -> 0.255 (Sepsis); DepressionHF: DBSCAN 0.584,
# DBSCAN/Gower 0.556, TaGra/Gower no valid configuration. TaGra/Gower vs
# DBSCAN/Gower is the border rule: at matched (metric, t, df = ms-1)
# TaGra/Gower never has less noise (median +3.4 to +13.4 pp per dataset) and
# has equal or higher median DBCV (+0.000 to +0.091), because DBCV ignores
# noise points.
