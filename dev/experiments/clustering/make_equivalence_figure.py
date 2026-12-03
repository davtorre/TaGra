"""
make_equivalence_figure.py
--------------------------
Produces a 4×2 contingency-heatmap figure comparing DBSCAN* labels with
TaGra/Dist (δ=m-1) labels on all eight datasets.

Axes are sorted by cluster size (descending), noise last.  Because the two
methods produce the same partition (Theorem 1), sorting both axes by size
aligns all non-zero cells on the diagonal.

Datasets marked † have no valid configuration under the quality criteria;
(eps, m) was chosen to give ≥ 2 clusters for the equivalence check.

Output
------
docs/paper/figs/fig_equivalence_heatmap.png
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from utils import FONTSCALE  # noqa: E402

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT  = os.path.abspath(os.path.join(_HERE, "../../.."))
LABELS_DIR = os.path.join(REPO_ROOT,
                 "dev/experiments/clustering/results/labels")
OUT_PATH   = os.path.join(REPO_ROOT,
                 "docs/paper/figs/fig_equivalence_heatmap.png")

# ── Dataset order matches make_figures.py / DATASETS_ORDER ───────────────────
DATASETS = [
    {"dataset": "cleveland",      "label": "Cleveland",    "eps": 0.8, "m":  5, "quality": False},
    {"dataset": "hcv",            "label": "HCV",          "eps": 0.3, "m": 20, "quality": True},
    {"dataset": "ckd",            "label": "CKD",          "eps": 1.0, "m": 20, "quality": False},
    {"dataset": "diabetes_t1",    "label": "DiabetesT1",   "eps": 0.8, "m":  5, "quality": True},
    {"dataset": "sepsis",         "label": "Sepsis",       "eps": 1.0, "m": 20, "quality": True},
    {"dataset": "cardiac_arrest", "label": "CardiacArrest","eps": 0.3, "m": 20, "quality": False},
    {"dataset": "depression_hf",  "label": "DepressionHF", "eps": 1.0, "m": 20, "quality": False},
    {"dataset": "neuroblastoma",  "label": "Neuroblastoma","eps": 1.2, "m": 10, "quality": True},
]


def size_sorted_order(lbl):
    """Return label list with noise first (bottom-left with origin='lower'),
    then non-noise clusters sorted by size descending."""
    counts = {}
    for l in lbl:
        counts[l] = counts.get(l, 0) + 1
    non_noise = sorted([l for l in counts if l != -1],
                       key=lambda l: counts[l], reverse=True)
    return ([-1] + non_noise) if -1 in counts else non_noise


# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(4, 2, figsize=(16, 26))
axes = axes.flatten()

for ax, ref in zip(axes, DATASETS):
    ds    = ref["dataset"]
    lbl_a = np.load(os.path.join(LABELS_DIR, f"{ds}_dbscan_star.npy"))
    lbl_b = np.load(os.path.join(LABELS_DIR, f"{ds}_dist.npy"))

    # Sort each axis independently by cluster size (descending), noise last
    order_a = size_sorted_order(lbl_a)
    order_b = size_sorted_order(lbl_b)

    idx_a = {l: i for i, l in enumerate(order_a)}
    idx_b = {l: i for i, l in enumerate(order_b)}

    n = len(order_a)
    mat = np.zeros((n, n), dtype=int)
    for a, b in zip(lbl_a, lbl_b):
        mat[idx_a[a], idx_b[b]] += 1

    counts_a = {l: int((lbl_a == l).sum()) for l in order_a}
    counts_b = {l: int((lbl_b == l).sum()) for l in order_b}

    def tick_label(l, counts):
        return f"noise\n(n={counts[l]})" if l == -1 else f"n={counts[l]}"

    tick_a = [tick_label(l, counts_a) for l in order_a]
    tick_b = [tick_label(l, counts_b) for l in order_b]

    # Zero cells white, non-zero cells coloured; mask zeros so cmap.set_bad applies
    cmap = plt.cm.Blues.copy()
    cmap.set_bad("white")
    masked_mat = np.ma.masked_where(mat == 0, mat.astype(float))
    vmax = mat.max() if mat.max() > 0 else 1
    im = ax.imshow(masked_mat, cmap=cmap, aspect="auto", vmin=1, vmax=vmax, origin="lower")

    # Black border on every non-zero cell; annotate counts for small matrices
    for i in range(n):
        for j in range(n):
            if mat[i, j] > 0:
                ax.add_patch(plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    fill=False, edgecolor="black", linewidth=0.8, zorder=3,
                ))
                if n <= 12:
                    color = "white" if mat[i, j] > vmax * 0.55 else "black"
                    ax.text(j, i, str(mat[i, j]),
                            ha="center", va="center",
                            fontsize=(16 if n <= 5 else 14) * FONTSCALE,
                            color=color, fontweight="bold", zorder=4)

    ax.set_xticks([])
    ax.set_yticks([])

    dagger = "" if ref["quality"] else "$^\\dagger$"
    ax.set_title(
        f"{ref['label']}{dagger}  "
        r"($\varepsilon$" + f"={ref['eps']}, $m$={ref['m']})",
        fontsize=17 * FONTSCALE
    )

fig.suptitle(
    "DBSCAN* vs TaGra/Dist (δ=m-1): cluster label co-occurrence",
    fontsize=20 * FONTSCALE, y=1.02
)
plt.tight_layout()
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
plt.close()
print(f"Figure saved to {OUT_PATH}")
