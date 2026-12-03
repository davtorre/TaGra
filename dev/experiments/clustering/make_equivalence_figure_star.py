"""
make_equivalence_figure_star.py
--------------------------------
Empirical validation of the CORRECTED equivalence theorem: DBSCAN* vs.
TaGra/Dist (delta = m-1), replacing the old DBSCAN vs. TaGra/DBSCANConstr
check.

Why this script exists: the original theorem ("TaGra/DBSCANConstr is
exactly equivalent to standard DBSCAN") is false in general -- a border
point directly density-reachable from core points in two different DBSCAN
clusters gets merged into one cluster by weakly-connected-component
extraction, whereas standard DBSCAN assigns it to only one. See
docs/paper/review_1/CHANGE_LOG.md (2026-09-15 16:44:29 CEST) and
REVIEW_TODO.md for the full writeup and an explicit 9-point counterexample.
The corrected theorem claims exact, unconditional equivalence with
DBSCAN* (Campello et al. 2013) instead, realised by TaGra/Dist at
delta = m-1 (an undirected degree-filter-then-connected-components
construction that never lets a border point into the graph in the first
place, so the ambiguity cannot arise).

For each of the same eight datasets and (eps, m) configurations used in the
original fig_equivalence_heatmap.png (DATASETS below, kept identical so the
comparison stays apples-to-apples with the superseded figure/caption):

  DBSCAN*     : sklearn DBSCAN, then every point NOT in core_sample_indices_
                is forced to noise (-1). This is what the corrected theorem
                targets -- sklearn's DBSCAN alone still retains border
                points, so it is not a valid DBSCAN* reference by itself.
  TaGra/Dist  : tagra.construction.distance.DistanceThresholdConstructor
                (undirected eps-ball graph, matches Definition 2.1 of
                epsilon-neighbourhood exactly: dist <= eps, self excluded)
                + degree filter delta = m-1 + connected components. This is
                exactly Definition 2.8 (core graph) / Algorithm 1 with
                C = Dist(eps).

Unlike the old check, EXACT label-set equality is expected unconditionally
here -- not "didn't happen to hit the edge case on these datasets" -- since
the corrected theorem has no border-point ambiguity left to dodge. Any
mismatch found below is a bug, not a coincidence, and should be investigated
before drafting the rebuttal (see REVIEW_TODO.md, step 3 of the "empirical
validation" plan).

Outputs
-------
dev/experiments/clustering/results/labels/{dataset}_dbscan_star.npy
dev/experiments/clustering/results/labels/{dataset}_dist_star.npy
docs/paper/review_2/figs/fig_equivalence_heatmap_star.png
"""

import os
import sys
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from utils import FONTSCALE  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(_HERE, "../../.."))
sys.path.insert(0, REPO_ROOT)
from tagra.construction.distance import DistanceThresholdConstructor  # noqa: E402

BUNDLES_DIR = os.path.join(_HERE, "preprocessing", "bundles")
LABELS_DIR = os.path.join(_HERE, "results", "labels")
# Brief 16: written straight into review_1/figs (the revision manuscript's
# folder); docs/paper/figs belongs to the original submission.
OUT_PATH = os.path.join(REPO_ROOT, "docs/paper/review_2/figs/fig_equivalence_heatmap_star.png")

# Same eight datasets and (eps, m) pairs as make_equivalence_figure.py /
# save_equiv_labels.py, so this is a direct swap-in replacement of the old
# DBSCAN-vs-DBSCANConstr comparison, not a re-tuned one.
DATASETS = [
    {"dataset": "cleveland", "label": "Cleveland", "eps": 0.8, "m": 5, "quality": False},
    {"dataset": "hcv", "label": "HCV", "eps": 0.3, "m": 20, "quality": True},
    # Brief 17: CKD (1.0, 20) gives a single cluster after the Brief 16 CKD
    # loader fix; (1.0, 15) is the nearest grid point at the same eps with
    # >= 2 clusters (2 clusters, 52.1 % noise; equivalence_grid_check.csv).
    {"dataset": "ckd", "label": "CKD", "eps": 1.0, "m": 15, "quality": False},
    {"dataset": "diabetes_t1", "label": "DiabetesT1", "eps": 0.8, "m": 5, "quality": True},
    {"dataset": "sepsis", "label": "Sepsis", "eps": 1.0, "m": 20, "quality": True},
    {"dataset": "cardiac_arrest", "label": "CardiacArrest", "eps": 0.3, "m": 20, "quality": False},
    # Brief 17: DepressionHF has valid configurations since Brief 16, so no dagger.
    {"dataset": "depression_hf", "label": "DepressionHF", "eps": 1.0, "m": 20, "quality": True},
    {"dataset": "neuroblastoma", "label": "Neuroblastoma", "eps": 1.2, "m": 10, "quality": True},
]


def dbscan_star_labels(X, eps, min_samples):
    """Standard sklearn DBSCAN, with every non-core point (border AND
    noise alike) forced to -1, matching DBSCAN* (Campello et al. 2013)."""
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    lbl = db.labels_.copy()
    core_mask = np.zeros(len(X), dtype=bool)
    core_mask[db.core_sample_indices_] = True
    lbl[~core_mask] = -1
    return lbl


def graph_cluster(G, n, df_val):
    """Degree filter (keep nodes with degree >= df_val) + connected
    components. Mirrors graph_cluster() in run.py; duplicated here rather
    than imported to keep this script decoupled from run.py, which is being
    edited concurrently to remove the DBSCANConstr codepath (see
    REVIEW_TODO.md)."""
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


def tagra_dist_star_labels(X, eps, delta):
    """TaGra/Dist at delta = m-1: undirected eps-ball graph (the actual
    library constructor, not a reimplementation) + degree filter + connected
    components. Per Definition 2.8 / Theorem 3.2 (corrected), this is
    exactly DBSCAN* for m = delta + 1."""
    n = len(X)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    DistanceThresholdConstructor(distance_threshold=eps, verbose=False).construct(G, X)
    return graph_cluster(G, n, delta)


def partitions_equal(a, b):
    """Exact partition equality, permutation-invariant on cluster ids and
    exact on the noise set -- stronger than V-measure=1, which would also
    accept e.g. a different noise assignment split evenly across clusters."""
    a = np.asarray(a)
    b = np.asarray(b)
    if not np.array_equal(a == -1, b == -1):
        return False

    def groups(lbl):
        d = {}
        for i, l in enumerate(lbl):
            if l == -1:
                continue
            d.setdefault(int(l), set()).add(i)
        return set(frozenset(s) for s in d.values())

    return groups(a) == groups(b)


def size_sorted_order(lbl):
    counts = {}
    for l in lbl:
        counts[l] = counts.get(l, 0) + 1
    non_noise = sorted([l for l in counts if l != -1], key=lambda l: counts[l], reverse=True)
    return ([-1] + non_noise) if -1 in counts else non_noise


# ── Compute labels for all eight datasets ────────────────────────────────────
os.makedirs(LABELS_DIR, exist_ok=True)

print(f"{'Dataset':<15} {'n_clust(DBSCAN*)':>17} {'noise%':>7} {'exact_match':>12} {'v_measure':>10}")
print("-" * 66)

results = {}
all_exact = True
for ref in DATASETS:
    ds = ref["dataset"]
    bundle = np.load(os.path.join(BUNDLES_DIR, f"{ds}_bundle.npz"))
    X = bundle["X"]

    lbl_star = dbscan_star_labels(X, ref["eps"], ref["m"])
    lbl_dist = tagra_dist_star_labels(X, ref["eps"], ref["m"] - 1)

    exact = partitions_equal(lbl_star, lbl_dist)
    all_exact &= exact
    from sklearn.metrics import v_measure_score
    vm = v_measure_score(lbl_star, lbl_dist)

    n_clusters = len(set(lbl_star) - {-1})
    noise_pct = float((lbl_star == -1).mean() * 100)
    print(f"{ref['label']:<15} {n_clusters:>17} {noise_pct:>6.1f}% {str(exact):>12} {vm:>10.4f}")

    np.save(os.path.join(LABELS_DIR, f"{ds}_dbscan_star.npy"), lbl_star)
    np.save(os.path.join(LABELS_DIR, f"{ds}_dist_star.npy"), lbl_dist)
    results[ds] = (lbl_star, lbl_dist)

print("-" * 66)
if all_exact:
    print("All eight datasets: EXACT partition match (DBSCAN* == TaGra/Dist, delta=m-1).")
else:
    print("MISMATCH on at least one dataset -- this indicates a bug, not a "
          "dataset-specific coincidence. Investigate before using this figure.")

# ── Plot (mirrors make_equivalence_figure.py) ───────────────────────────────
fig, axes = plt.subplots(4, 2, figsize=(16, 26))
axes = axes.flatten()

for ax, ref in zip(axes, DATASETS):
    ds = ref["dataset"]
    lbl_a, lbl_b = results[ds]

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

    cmap = plt.cm.Blues.copy()
    cmap.set_bad("white")
    masked_mat = np.ma.masked_where(mat == 0, mat.astype(float))
    vmax = mat.max() if mat.max() > 0 else 1
    ax.imshow(masked_mat, cmap=cmap, aspect="auto", vmin=1, vmax=vmax, origin="lower")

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
    "DBSCAN* vs TaGra/Dist ($\\delta{=}m{-}1$): cluster label co-occurrence",
    fontsize=20 * FONTSCALE, y=1.02
)
plt.tight_layout()
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nFigure saved to {OUT_PATH}")
