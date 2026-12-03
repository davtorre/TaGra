#!/usr/bin/env python
"""
outcome_statistics.py
---------------------
Exploratory outcome-association statistics for the best valid configuration
of each method (reviewer points R3.6 / R4.8).  No reclustering of the grid:
the contingency tables of the compared methods are rebuilt from
results/outcome_tables.csv; for the DBSCAN/Gower control only the single best
configuration per dataset (results/dbscan_gower_best.csv) is refitted (one
DBSCAN fit on the precomputed Gower matrix), because that CSV stores only its
chi-squared p.

Convention (as run.py, chi2_outcome_pval): clusters vs. binary outcome on
non-noise points only (cluster != -1).  The noise set is reported per cluster
but is not part of any test.  dbscan_star rows (pinned equivalence
configuration, identical to dist at delta = m-1) are excluded.

Per (dataset, method) test:
  chi2_p     scipy.stats.chi2_contingency default (Yates correction for 2x2,
             as in run.py); checked against the stored p (1e-8 relative)
  chi2_stat  uncorrected Pearson statistic (used by the permutation test and
             by Cramer's V)
  mc_p       permutation (Monte Carlo) p: outcome vector shuffled B times,
             p = (1 + #{stat >= observed}) / (B + 1)
  fisher_p   two-sided Fisher exact test, 2x2 tables only
  cramers_v  scipy.stats.contingency.association(method="cramer")
  min_expected, share_expected_lt5   expected-count diagnostic
  bh_p       Benjamini-Hochberg over the family of all tests reported here
             (six compared methods + DBSCAN/Gower control) on the test p
             (mc_p, or fisher_p for 2x2)
  bh_p_six   BH over the six compared methods only (sensitivity)

Per cluster: n, positives, rate, Wilson 95 % CI.

Outputs
-------
results/outcome_statistics_tests.csv
results/outcome_statistics_clusters.csv

Usage
-----
    python outcome_statistics.py
"""

import os, sys, json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.contingency import association

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

RESULTS_DIR = os.path.join(_HERE, "results")
BUNDLES     = os.path.join(_HERE, "preprocessing", "bundles")

B     = 100_000
SEED  = 20261015
BATCH = 2_000
ALPHA = 0.005

COMPARED = ["dbscan", "hdbscan", "dist", "knn", "sim", "gower"]
CONTROL  = "dbscan_gower"


# ── Statistics ────────────────────────────────────────────────────────────────

def pearson_stat(pos, n, p_hat):
    """Uncorrected Pearson chi-squared of a k x 2 table with fixed margins,
    vectorised over the leading axis of `pos` (positives per cluster)."""
    exp = n * p_hat
    return (((pos - exp) ** 2) / (n * p_hat * (1.0 - p_hat))).sum(axis=-1)


def permutation_p(n, pos, rng):
    """Monte Carlo p: rebuild per-patient (cluster, outcome) arrays, shuffle
    the outcome vector B times and recompute the chi-squared statistic."""
    n, pos = np.asarray(n), np.asarray(pos)
    N, K = int(n.sum()), int(pos.sum())
    p_hat = K / N
    cl = np.repeat(np.arange(len(n)), n)                  # cluster id per patient
    onehot = np.zeros((N, len(n)))
    onehot[np.arange(N), cl] = 1.0
    y = np.concatenate([np.r_[np.ones(k), np.zeros(m - k)] for m, k in zip(n, pos)])
    obs = pearson_stat(pos.astype(float), n, p_hat)
    tol = 1e-9 * max(obs, 1.0)
    hits, done = 0, 0
    while done < B:
        b = min(BATCH, B - done)
        Y = rng.permuted(np.tile(y, (b, 1)), axis=1)
        st = pearson_stat(Y @ onehot, n, p_hat)
        hits += int((st >= obs - tol).sum())
        done += b
    return (1 + hits) / (B + 1), obs


def test_row(ds, method, n, pos, rng):
    n, pos = np.asarray(n, int), np.asarray(pos, int)
    table = np.column_stack([pos, n - pos])
    chi2_c, chi2_p, dof, expected = stats.chi2_contingency(table)   # run.py default
    mc_p, stat = permutation_p(n, pos, rng)
    fisher_p = stats.fisher_exact(table)[1] if table.shape == (2, 2) else np.nan
    return {
        "dataset": ds, "method": method, "k_clusters": len(n),
        "n_nonnoise": int(n.sum()), "positives_nonnoise": int(pos.sum()),
        "chi2_stat": stat, "yates": table.shape == (2, 2), "df": int(dof),
        "chi2_p": chi2_p, "mc_p": mc_p, "fisher_p": fisher_p,
        "cramers_v": association(table, method="cramer"),
        "min_expected": float(expected.min()),
        "share_expected_lt5": float((expected < 5).mean()),
    }


def wilson(k, n):
    ci = stats.binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return ci.low, ci.high


# ── DBSCAN/Gower control: one fit per dataset ─────────────────────────────────

def control_counts():
    from sklearn.cluster import DBSCAN
    from dbscan_on_gower import gower_matrix
    best = pd.read_csv(os.path.join(RESULTS_DIR, "dbscan_gower_best.csv"))
    best = best[(best["method"] == CONTROL) & (best["n_valid"] > 0)]
    out = []
    for _, r in best.iterrows():
        ds = r["dataset"]
        metric, eps, ms = [s.strip() for s in r["params"].split(",")]
        eps, ms = float(eps.split("=")[1]), int(ms.split("=")[1])
        bundle = np.load(os.path.join(BUNDLES, f"{ds}_bundle.npz"))
        with open(os.path.join(BUNDLES, f"{ds}_meta.json")) as f:
            meta = json.load(f)
        D = gower_matrix(bundle["X_raw"], meta["gower_ftypes"], metric)
        lbl = DBSCAN(eps=eps, min_samples=ms, metric="precomputed").fit(D).labels_
        y = bundle["true_labels"]
        assert len(set(lbl) - {-1}) == int(r["n_clusters"]), ds
        for c in sorted(set(lbl)):
            m = lbl == c
            out.append({"dataset": ds, "method": CONTROL, "cluster": int(c),
                        "n": int(m.sum()), "n_outcome_positive": int((y[m] != 0).sum()),
                        "chi2_pval": float(r["chi2_pval"]),
                        "params": f"{metric}, eps={eps:g}, ms={ms}"})
    return pd.DataFrame(out)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    rng = np.random.default_rng(SEED)
    ot = pd.read_csv(os.path.join(RESULTS_DIR, "outcome_tables.csv"))
    ot = ot[ot["method"].isin(COMPARED)].copy()
    ctrl = control_counts()
    allc = pd.concat([ot, ctrl], ignore_index=True)

    tests, clusters, mism = [], [], []
    for (ds, method), g in allc.groupby(["dataset", "method"], sort=False):
        g = g.sort_values("cluster")
        nn = g[g["cluster"] != -1]
        row = test_row(ds, method, nn["n"].values, nn["n_outcome_positive"].values, rng)
        ref = float(g["chi2_pval"].iloc[0])
        row["chi2_p_stored"] = ref
        if not np.isclose(row["chi2_p"], ref, rtol=1e-8, atol=0):
            mism.append((ds, method, row["chi2_p"], ref))
        tests.append(row)
        for _, c in g.iterrows():
            lo, hi = wilson(c["n_outcome_positive"], c["n"])
            clusters.append({"dataset": ds, "method": method, "cluster": int(c["cluster"]),
                             "noise": c["cluster"] == -1, "n": int(c["n"]),
                             "positives": int(c["n_outcome_positive"]),
                             "rate": c["n_outcome_positive"] / c["n"],
                             "wilson_lo": lo, "wilson_hi": hi})

    if mism:
        for m in mism:
            print("CHI2 MISMATCH", m)
        sys.exit("Recomputed chi-squared p differs from the stored value: stop.")
    print(f"chi-squared p check: all {len(tests)} tests match the stored p (rtol 1e-8)")

    T = pd.DataFrame(tests)
    # p of the small-sample test: Fisher exact for 2x2, Monte Carlo otherwise
    T["test_p"] = np.where(T["fisher_p"].notna(), T["fisher_p"], T["mc_p"])
    T["bh_p"] = stats.false_discovery_control(T["test_p"].values, method="bh")
    six = T["method"].isin(COMPARED)
    T["bh_p_six"] = np.nan
    T.loc[six, "bh_p_six"] = stats.false_discovery_control(T.loc[six, "test_p"].values, method="bh")
    T["sig_0005_chi2"]   = T["chi2_p"] < ALPHA
    T["sig_0005_mc"]     = T["mc_p"] < ALPHA
    T["sig_0005_fisher"] = np.where(T["fisher_p"].notna(), T["fisher_p"] < ALPHA, np.nan)
    T["sig_bh_005"]      = T["bh_p"] < 0.05
    T["sig_bh_six_005"]  = np.where(six, T["bh_p_six"] < 0.05, np.nan)
    T["bonferroni_alpha_005"] = 0.05 / len(T)
    T["bonferroni_alpha_005_six"] = 0.05 / int(six.sum())
    T["mc_p_below_resolution"] = T["mc_p"] <= 1 / (B + 1)
    T["B"], T["seed"] = B, SEED

    cols = ["dataset", "method", "k_clusters", "n_nonnoise", "positives_nonnoise",
            "chi2_stat", "yates", "df", "chi2_p", "chi2_p_stored", "mc_p",
            "mc_p_below_resolution", "fisher_p", "test_p", "cramers_v",
            "min_expected", "share_expected_lt5", "bh_p", "bh_p_six",
            "sig_0005_chi2", "sig_0005_mc", "sig_0005_fisher", "sig_bh_005",
            "sig_bh_six_005", "bonferroni_alpha_005", "bonferroni_alpha_005_six",
            "B", "seed"]
    T = T[cols]
    T.to_csv(os.path.join(RESULTS_DIR, "outcome_statistics_tests.csv"), index=False)
    pd.DataFrame(clusters).to_csv(
        os.path.join(RESULTS_DIR, "outcome_statistics_clusters.csv"), index=False)
    ctrl[["dataset", "params"]].drop_duplicates().to_csv(
        os.path.join(RESULTS_DIR, "outcome_statistics_control_params.csv"), index=False)

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"B = {B}, seed = {SEED}; family size (all) = {len(T)}, "
          f"six compared methods = {int(six.sum())}")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(T[["dataset", "method", "k_clusters", "n_nonnoise", "chi2_p", "mc_p", "fisher_p",
             "cramers_v", "min_expected", "share_expected_lt5", "bh_p", "bh_p_six"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("\nConclusion changes at p < 0.005 (chi2 vs MC / Fisher):")
    chg = T[(T["sig_0005_chi2"] != T["sig_0005_mc"]) |
            (T["fisher_p"].notna() & (T["sig_0005_chi2"] != (T["fisher_p"] < ALPHA)))]
    print(chg[["dataset", "method", "chi2_p", "mc_p", "fisher_p"]].to_string(index=False)
          if len(chg) else "  none")
    print("\nExpected-count flags (min_expected < 1 or share < 5 above 0.2):")
    fl = T[(T["min_expected"] < 1) | (T["share_expected_lt5"] > 0.2)]
    print(fl[["dataset", "method", "min_expected", "share_expected_lt5"]].to_string(index=False)
          if len(fl) else "  none")
    print("\nSignificant after BH (q < 0.05), all-family:")
    print(T[T["sig_bh_005"]][["dataset", "method", "test_p", "bh_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
