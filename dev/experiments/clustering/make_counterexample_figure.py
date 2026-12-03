"""
make_counterexample_figure.py
------------------------------
Exploratory visual for the border-point-ambiguity counterexample discussed
in Remark~\\ref{rem:border-ambiguity} / \\autoref{app:counterexample} of
docs/paper/review_1/main_anonym_rev_1.tex (see also REVIEW_TODO.md).

NOT yet wired into the paper -- this is a working sketch requested to build
intuition first. If it looks right, the numbers here can replace the 1D
example currently in the LaTeX appendix (this one is 2D, which plots much
more clearly, in the style of
https://upload.wikimedia.org/wikipedia/commons/a/af/DBSCAN-Illustration.svg).

Same qualitative structure as the LaTeX counterexample: two 4-point core
cliques ("left" and "right"), bridged by a single point C that is within
eps of one core point in each clique but not core itself (degree 2 < m-1).
epsilon = 1.5, m = 4 (core needs >= 3 neighbours, excluding itself).

Three constructions are computed and plotted side by side on the identical
point layout:
  (a) Standard DBSCAN (sklearn) -- the literal reference. Two clusters; C
      joins whichever core point's region-growing visits it first.
  (b) Naive directed graph (core -> all eps-neighbours, incl. border) +
      weakly connected components -- what the ORIGINAL (incorrect)
      Theorem 3.2 claimed was exactly equivalent to (a). Merges into one
      cluster through C.
  (c) TaGra/Dist at delta = m-1 (undirected eps-ball graph, degree-filtered
      to core points only, then connected components) = DBSCAN*, what the
      CORRECTED Theorem 3.2 proves equivalence with. Two clusters; C is
      noise (never core, never enters the graph).

Core points are identical across all three panels (core-ness only depends
on Definition 2.2 / the eps-neighbourhood size, not on which construction
clusters them), so the same eps-circles are drawn in every panel; only the
point *colours* (cluster assignment) differ -- that isolates exactly what
changes between the three constructions.

Output: dev/experiments/clustering/results/figs_exploratory/fig_counterexample.png
(exploratory location -- not docs/paper/figs/ until this is approved for
inclusion in the paper).
"""

import os
import sys
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from sklearn.cluster import DBSCAN

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from utils import FONTSCALE, PALETTE  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(_HERE, "../../.."))
sys.path.insert(0, REPO_ROOT)
from tagra.construction.distance import DistanceThresholdConstructor  # noqa: E402

OUT_DIR = os.path.join(_HERE, "results", "figs_exploratory")
OUT_PATH = os.path.join(OUT_DIR, "fig_counterexample.png")

EPS = 1.5
M = 4          # core threshold: >= M-1 = 3 neighbours, excluding self
DELTA = M - 1  # TaGra degree filter

# ── The 9-point layout ───────────────────────────────────────────────────────
# Left clique (unit square, diagonal 1.414 < eps): all four points pairwise
# within eps -> all core (3 neighbours each, within-clique).
# Right clique: identical shape, translated far enough that no left-right
# pair is within eps directly.
# C: placed at the midpoint of segment B1-B2 (distance 2.6, so 2*eps=3.0
# still leaves the two eps-circles overlapping); dist(C,B1)=dist(C,B2)=1.3,
# and C is checked below to be > eps from every other point.
POINTS = {
    "A1": (0.0, 0.0),
    "A2": (1.0, 0.0),
    "A3": (0.0, 1.0),
    "B1": (1.0, 1.0),
    "C":  (2.3, 1.0),
    "B2": (3.6, 1.0),
    "A4": (4.6, 1.0),
    "A5": (3.6, 2.0),
    "A6": (4.6, 2.0),
}
NAMES = list(POINTS.keys())
X = np.array([POINTS[k] for k in NAMES])
n = len(NAMES)
idx = {name: i for i, name in enumerate(NAMES)}


def pairwise_report():
    print("Pairwise distances (only pairs <= eps shown):")
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(X[i] - X[j])
            if d <= EPS:
                print(f"  {NAMES[i]:>3} -- {NAMES[j]:<3} : {d:.3f}")
    print()


def core_mask():
    """Core iff >= M-1 neighbours within eps, excluding self (Definition 2.2)."""
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    np.fill_diagonal(D, np.inf)
    deg = (D <= EPS).sum(axis=1)
    return deg >= (M - 1), deg


def naive_directed_weak_components():
    """Old (incorrect) Theorem 3.2 construction: core points emit edges to
    ALL eps-neighbours (including non-core), weakly connected components."""
    core, _ = core_mask()
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    np.fill_diagonal(D, np.inf)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i in range(n):
        if core[i]:
            for j in range(n):
                if D[i, j] <= EPS:
                    G.add_edge(i, j)
    lbl = np.full(n, -1)
    cid = 0
    for comp in nx.weakly_connected_components(G):
        if len(comp) == 1:
            v = next(iter(comp))
            if G.in_degree(v) == 0 and G.out_degree(v) == 0:
                continue
        for v in comp:
            lbl[v] = cid
        cid += 1
    return lbl


def tagra_dist_star():
    """Corrected construction: TaGra/Dist (undirected eps-ball graph, the
    real library constructor) + degree filter delta = M-1 + connected
    components. Exactly DBSCAN* for m = delta + 1."""
    G = nx.Graph()
    G.add_nodes_from(range(n))
    DistanceThresholdConstructor(distance_threshold=EPS, verbose=False).construct(G, X)
    low = [v for v, d in G.degree() if d < DELTA]
    Gf = G.copy()
    Gf.remove_nodes_from(low)
    lbl = np.full(n, -1)
    cid = 0
    for comp in nx.connected_components(Gf):
        for v in comp:
            lbl[v] = cid
        cid += 1
    return lbl


def standard_dbscan():
    return DBSCAN(eps=EPS, min_samples=M).fit_predict(X)


# ── Run and sanity-check ─────────────────────────────────────────────────────
pairwise_report()
core, deg = core_mask()
print("Core status (Definition 2.2, same in all three constructions):")
for i, name in enumerate(NAMES):
    print(f"  {name:>3}: degree={deg[i]}  core={bool(core[i])}")
print()

lbl_dbscan = standard_dbscan()
lbl_naive = naive_directed_weak_components()
lbl_star = tagra_dist_star()

print(f"{'Point':>5} {'DBSCAN':>8} {'naive-directed':>15} {'TaGra/Dist=DBSCAN*':>20}")
for i, name in enumerate(NAMES):
    print(f"{name:>5} {lbl_dbscan[i]:>8} {lbl_naive[i]:>15} {lbl_star[i]:>20}")
print()

n_clusters_dbscan = len(set(lbl_dbscan) - {-1})
n_clusters_naive = len(set(lbl_naive) - {-1})
n_clusters_star = len(set(lbl_star) - {-1})
print(f"n_clusters: DBSCAN={n_clusters_dbscan}  naive-directed={n_clusters_naive}  "
      f"TaGra/Dist=DBSCAN*={n_clusters_star}")

assert n_clusters_dbscan == 2, "expected DBSCAN to find 2 clusters"
assert n_clusters_naive == 1, "expected the naive directed construction to MERGE into 1 cluster"
assert n_clusters_star == 2, "expected TaGra/Dist (DBSCAN*) to find 2 clusters"
assert lbl_star[idx["C"]] == -1, "expected C to be noise under TaGra/Dist (DBSCAN*)"
assert lbl_dbscan[idx["C"]] != -1, "expected C to join a cluster under standard DBSCAN"
print("\nCounterexample reproduced exactly as claimed in the LaTeX appendix:")
print("  DBSCAN keeps two clusters; the naive directed/weak-component")
print("  construction merges them through C; TaGra/Dist (=DBSCAN*) keeps")
print("  two clusters and correctly drops C as noise.")


# ── Plot ──────────────────────────────────────────────────────────────────────
COLORS = [PALETTE["deep_space_blue"], PALETTE["fiery_terracotta"]]
NOISE_COLOR = "#B0B0B0"


def color_for(lbl, i):
    l = lbl[i]
    return NOISE_COLOR if l == -1 else COLORS[l % len(COLORS)]


PANELS = [
    ("Standard DBSCAN", lbl_dbscan,
     "Two clusters -- border point $C$ joins\nwhichever core point reaches it first"),
    ("Naive directed graph + weak components\n(the ORIGINAL, incorrect Theorem 3.2)", lbl_naive,
     "Merged into ONE cluster -- $C$ bridges\nboth cliques via its in-edges"),
    ("TaGra/Dist, $\\delta{=}m{-}1$ = DBSCAN*\n(the CORRECTED Theorem 3.2)", lbl_star,
     "Two clusters -- $C$ is never core,\nso it is correctly dropped as noise"),
]

fig, axes = plt.subplots(1, 3, figsize=(19, 7))

for ax, (title, lbl, subtitle) in zip(axes, PANELS):
    # eps-circles around core points only (core status is construction-
    # independent, so this is identical across all three panels)
    for i in range(n):
        if core[i]:
            ax.add_patch(Circle(X[i], EPS, fill=False, linestyle="--",
                                 linewidth=1.0, edgecolor="#999999", alpha=0.7, zorder=1))

    for i, name in enumerate(NAMES):
        c = color_for(lbl, i)
        is_noise = lbl[i] == -1
        marker = "x" if is_noise else "o"
        ax.scatter(*X[i], s=260, c=c, marker=marker, edgecolors="black",
                   linewidths=1.3 if not is_noise else 2.2, zorder=3)
        dy = 0.28 if name not in ("A5", "A6") else -0.32
        ax.annotate(name, X[i], xytext=(0, dy * 40), textcoords="offset points",
                    ha="center", fontsize=13 * FONTSCALE, zorder=4)

    ax.set_title(title, fontsize=14.5 * FONTSCALE, pad=10)
    ax.text(0.5, -0.12, subtitle, transform=ax.transAxes, ha="center", va="top",
            fontsize=11.5 * FONTSCALE, style="italic", color="#333333")
    ax.set_aspect("equal")
    ax.set_xlim(-2.0, 6.6)
    ax.set_ylim(-2.0, 4.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.suptitle(
    "Why the equivalence theorem needed correcting: a shared border point $C$",
    fontsize=18 * FONTSCALE, y=1.04
)
plt.tight_layout()
os.makedirs(OUT_DIR, exist_ok=True)
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nFigure saved to {OUT_PATH}")
