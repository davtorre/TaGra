"""
summarize.py
------------
Summaries of results/scalability/scalability.csv (benchmark.py).
Data: resampled with replacement from Sepsis with 1 % jitter.

Outputs (results/scalability/)
  scalability_summary.csv   median/min/max per method × n × p (timing pass)
  scalability_exponents.csv log–log slopes of time and memory vs n (and time vs p)
  scalability_energy.csv    energy pass: Wh and g CO2eq per method × n
  scalability_table.tex     method × n: time (s) / memory (MB), for the SI
  fig_scalability.png       time vs n, memory vs n, time vs p (n = 2000)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
from utils import FONTSCALE, get_palette

OUT_DIR = os.path.join(_HERE, "..", "results", "scalability")
METHODS = ["dbscan", "hdbscan", "dist", "knn", "sim",
           "gower_range", "gower_gaussian", "dbscan_gower"]
LABELS = {"dbscan": "DBSCAN", "hdbscan": "HDBSCAN", "dist": "TaGra/Dist",
          "knn": "TaGra/KNN", "sim": "TaGra/Sim", "gower_range": "TaGra/Gower (range)",
          "gower_gaussian": "TaGra/Gower (gaussian)", "dbscan_gower": "DBSCAN/Gower"}
_pal = get_palette()   # order: DBSCAN, HDBSCAN, Dist, KNN, Sim, Gower
STYLE = {"dbscan": (_pal[0], "-", "o"), "hdbscan": (_pal[1], "-", "s"),
         "dist": (_pal[2], "-", "D"), "knn": (_pal[3], "-", "v"),
         "sim": (_pal[4], "-", "P"), "gower_range": (_pal[5], "-", "^"),
         "gower_gaussian": (_pal[5], "--", "^"), "dbscan_gower": (_pal[0], "--", "o")}
N_FIT = 4       # largest feasible n used for the exponent fit

df = pd.read_csv(os.path.join(OUT_DIR, "scalability.csv"))
tim = df[df["pass"] == "timing"]
ok  = tim[tim["status"] == "ok"]

# ── 1. Summary ───────────────────────────────────────────────────────────────
agg = (ok.groupby(["method", "n", "p"])
         .agg(reps=("t_total", "size"),
              t_total_med=("t_total", "median"), t_total_min=("t_total", "min"),
              t_total_max=("t_total", "max"),
              t_build_med=("t_build", "median"), t_cluster_med=("t_cluster", "median"),
              t_kernel_med=("t_kernel", "median"),
              mem_mb_med=("peak_minus_baseline_mb", "median"),
              mem_mb_min=("peak_minus_baseline_mb", "min"),
              mem_mb_max=("peak_minus_baseline_mb", "max"),
              peak_rss_mb_med=("peak_rss_mb", "median"),
              mem_estimate_gb=("mem_estimate_gb", "first"),
              n_edges_med=("n_edges", "median"), n_clusters_med=("n_clusters", "median"),
              noise_pct_med=("noise_pct", "median"))
         .reset_index())
# networkx share of TaGra build time: build − numeric kernel
agg["t_nx_insert_med"] = agg["t_build_med"] - agg["t_kernel_med"]
failed = (tim[tim["status"] != "ok"].groupby(["method", "n", "p"])["status"]
             .first().reset_index())
summary = agg.merge(failed, on=["method", "n", "p"], how="outer")
summary["status"] = summary["status"].fillna("ok")
summary["method"] = pd.Categorical(summary["method"], METHODS, ordered=True)
summary = summary.sort_values(["method", "p", "n"])
summary.to_csv(os.path.join(OUT_DIR, "scalability_summary.csv"), index=False)

# ── 2. Empirical exponents ───────────────────────────────────────────────────
def slope(x, y):
    m = (np.asarray(y) > 0)
    if m.sum() < 2: return np.nan
    return float(np.polyfit(np.log(np.asarray(x)[m]), np.log(np.asarray(y)[m]), 1)[0])

exp_rows = []
for m in METHODS:
    s = agg[(agg["method"] == m) & (agg["p"] == 15)].sort_values("n").tail(N_FIT)
    sp = agg[(agg["method"] == m) & (agg["n"] == 2000)].sort_values("p")
    largest = agg[(agg["method"] == m) & (agg["p"] == 15)]["n"].max()
    lim = summary[(summary["method"] == m) & (summary["p"] == 15) & (summary["status"] != "ok")]
    exp_rows.append({"method": m, "fit_n": ",".join(map(str, s["n"])),
                     "exp_time_n": slope(s["n"], s["t_total_med"]),
                     "exp_build_n": slope(s["n"], s["t_build_med"]) if s["t_build_med"].notna().all() else np.nan,
                     "exp_mem_n": slope(s["n"], s["mem_mb_med"]),
                     "exp_edges_n": slope(s["n"], s["n_edges_med"]) if s["n_edges_med"].notna().all() else np.nan,
                     "exp_time_p": slope(sp["p"], sp["t_total_med"]),
                     "largest_n": largest,
                     "limit": (f"{lim.iloc[0]['status']} at n={int(lim.iloc[0]['n'])}"
                               if len(lim) else "none up to 16000")})
exps = pd.DataFrame(exp_rows)
exps.to_csv(os.path.join(OUT_DIR, "scalability_exponents.csv"), index=False)

# ── Energy ───────────────────────────────────────────────────────────────────
en = df[(df["pass"] == "energy") & (df["status"] == "ok")]
energy = en[["method", "n", "t_total", "energy_wh", "emissions_grams", "energy_mode",
             "codecarbon_cpu_mode"]].copy()
energy.to_csv(os.path.join(OUT_DIR, "scalability_energy.csv"), index=False)

# ── 3. Figure ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
panels = [(axes[0], "n", "t_total_med", 15, "Time (s)"),
          (axes[1], "n", "mem_mb_med", 15, "Peak RSS − baseline (MB)"),
          (axes[2], "p", "t_total_med", None, "Time (s)")]
for ax, xcol, ycol, pfix, ylab in panels:
    for m in METHODS:
        c, ls, mk = STYLE[m]
        s = agg[agg["method"] == m]
        s = s[s["p"] == pfix] if pfix else s[s["n"] == 2000]
        s = s.sort_values(xcol)
        ax.plot(s[xcol], s[ycol].clip(lower=1e-3), color=c, linestyle=ls, marker=mk,
                label=LABELS[m], linewidth=1.5, markersize=6)
        # first failed cell of the series: red cross at the top of the axis
        f = summary[(summary["method"] == m) & (summary["status"] != "ok")]
        f = f[f["p"] == pfix] if pfix else f[f["n"] == 2000]
        if len(f) and len(s):
            ax.scatter([f[xcol].min()], [s[ycol].max()], marker="x", color=c, s=90,
                       linewidths=2, zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.grid(True, which="both", color="#cccccc", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("n (rows)" if xcol == "n" else "p (raw features), n = 2000",
                  fontsize=9 * FONTSCALE)
    ax.set_ylabel(ylab, fontsize=9 * FONTSCALE)
axes[0].set_title("Runtime vs n (p = 15)", fontsize=11 * FONTSCALE)
axes[1].set_title("Memory vs n (p = 15)", fontsize=11 * FONTSCALE)
axes[2].set_title("Runtime vs p (n = 2000)", fontsize=11 * FONTSCALE)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=9 * FONTSCALE,
           bbox_to_anchor=(0.5, -0.12))
fig.text(0.99, -0.13, "× = first skipped / failed n (plotted at the series max)",
         ha="right", fontsize=7 * FONTSCALE, color="gray")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_scalability.png"), dpi=150, bbox_inches="tight")

# ── 4. LaTeX table ───────────────────────────────────────────────────────────
ns = sorted(tim["n"].unique())
tex = [r"\begin{tabular}{l" + "r" * len(ns) + "}", r"\toprule",
       "Method & " + " & ".join(f"$n={n}$" for n in ns) + r" \\", r"\midrule"]
for m in METHODS:
    cells = []
    for n in ns:
        r = summary[(summary["method"] == m) & (summary["n"] == n) & (summary["p"] == 15)]
        if r.empty:
            cells.append("—")
        elif r.iloc[0]["status"] != "ok":
            cells.append({"skipped_memory": "mem.", "killed_memory": "mem.", "timeout": "t/o",
                          "skipped_after_limit": "—"}.get(r.iloc[0]["status"], "err."))
        else:
            r = r.iloc[0]
            cells.append(f"{r['t_total_med']:.2f} / {max(r['mem_mb_med'], 0):.0f}")
    tex.append(LABELS[m].replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}"]
with open(os.path.join(OUT_DIR, "scalability_table.tex"), "w") as f:
    f.write("\n".join(tex) + "\n")

# ── Console ──────────────────────────────────────────────────────────────────
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
cols = ["method", "n", "p", "status", "reps", "t_total_med", "t_total_min", "t_total_max",
        "t_build_med", "t_kernel_med", "t_nx_insert_med", "t_cluster_med", "mem_mb_med",
        "n_edges_med", "noise_pct_med"]
print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print("\nExponents"); print(exps.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print("\nEnergy pass"); print(energy.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(f"\nEnergy pass total: {energy['energy_wh'].sum():.4f} Wh, "
      f"{energy['emissions_grams'].sum():.4f} g CO2eq; modes: {energy['energy_mode'].unique()}")
print(f"All worker wall time (timing + energy): {df['wall_s'].sum() / 60:.1f} min")
