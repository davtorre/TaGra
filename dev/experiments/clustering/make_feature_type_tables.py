#!/usr/bin/env python
"""
Per-variable feature types and missing-value handling for the 8 datasets
(reviewer comment R3.5; partly R4.4).

For every dataset this script
  1. rebuilds X_raw from the dataset's loader + prepare_raw_for_gower()
     (main() is NOT called: it would overwrite the bundles);
  2. asserts that X_raw equals bundle["X_raw"] (NaN in the same positions)
     and that the spec-derived Gower types equal meta["gower_ftypes"];
  3. collects, per raw variable: declared Gower type, Euclidean-pipeline
     encoding (before the final MinMax), missing count in X_raw, Euclidean
     imputation, Gower handling;
  4. computes, per dataset, the number of pairs with no commonly observed
     feature (distance 1.0 in the Gower matrix) and the number of zero-range
     continuous/ordinal features.

NOTE: meta["feat_names"] is the column order of the PREPROCESSED X
(continuous first, one-hot expanded).  It is never paired with gower_ftypes
here; raw column names come from prepare_raw_for_gower().

Outputs
    results/feature_types.csv
    docs/paper/review_2/tables/app_feature_types.tex

Usage
    cd dev/experiments/clustering
    python make_feature_type_tables.py
"""

import os
import sys
import json
import importlib

import numpy as np
import pandas as pd

HERE      = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
PREP_DIR  = os.path.join(HERE, "preprocessing")
BUNDLES   = os.path.join(PREP_DIR, "bundles")
OUT_CSV   = os.path.join(HERE, "results", "feature_types.csv")
OUT_TEX   = os.path.join(REPO_ROOT, "docs/paper/review_2/tables/app_feature_types.tex")

sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, PREP_DIR)

import preprocess_typed as pt                        # noqa: E402
from tagra.construction.gower import GowerDistanceConstructor  # noqa: E402


# (display name, bundle key, module, loader, SPEC, IMPUTE)
DATASETS = [
    ("Cleveland",     "cleveland",      "preprocess_cleveland",      "load_cleveland",      "CLEVELAND_SPEC",      "CLEVELAND_IMPUTE"),
    ("HCV",           "hcv",            "preprocess_hcv",            "load_hcv",            "HCV_SPEC",            "HCV_IMPUTE"),
    ("CKD",           "ckd",            "preprocess_ckd",            "load_ckd",            "CKD_SPEC",            "CKD_IMPUTE"),
    ("DiabetesT1",    "diabetes_t1",    "preprocess_diabetes_t1",    "load_diabetes_t1",    "DIABETES_T1_SPEC",    "DIABETES_T1_IMPUTE"),
    ("Sepsis",        "sepsis",         "preprocess_sepsis",         "load_sepsis",         "SEPSIS_SPEC",         "SEPSIS_IMPUTE"),
    ("CardiacArrest", "cardiac_arrest", "preprocess_cardiac_arrest", "load_cardiac_arrest", "CARDIAC_ARREST_SPEC", "CARDIAC_ARREST_IMPUTE"),
    ("DepressionHF",  "depression_hf",  "preprocess_depression_hf",  "load_depression_hf",  "DEPRESSION_HF_SPEC",  "DEPRESSION_HF_IMPUTE"),
    ("Neuroblastoma", "neuroblastoma",  "preprocess_neuroblastoma",  "load_neuroblastoma",  "NEUROBLASTOMA_SPEC",  "NEUROBLASTOMA_IMPUTE"),
]

# Short glosses: from the comments in preprocess_typed.py (HCV, cp, thal,
# PHQ-9, Sepsis diagnosis/Group) and from the dataset documentation
# (heart-disease.names, chronic_kidney_disease.info.txt).
GLOSS = {
    "cleveland": {
        "trestbps": "resting blood pressure", "chol": "serum cholesterol",
        "thalach": "max.\\ heart rate", "oldpeak": "ST depression",
        "fbs": "fasting blood sugar $>120$", "exang": "exercise angina",
        "restecg": "resting ECG", "slope": "ST slope",
        "ca": "no.\\ major vessels", "cp": "chest pain type",
        "thal": "thalassemia code",
    },
    "hcv": {
        "Sex": "m$\\to$1, f$\\to$0", "ALB": "albumin", "ALP": "alkaline phosphatase",
        "ALT": "alanine aminotransferase", "AST": "aspartate aminotransferase",
        "BIL": "bilirubin", "CHE": "cholinesterase", "CHOL": "cholesterol",
        "CREA": "creatinine", "GGT": "gamma-glutamyl transferase",
        "PROT": "total protein",
    },
    "ckd": {
        "bp": "blood pressure", "bgr": "random blood glucose", "bu": "blood urea",
        "sc": "serum creatinine", "sod": "sodium", "pot": "potassium",
        "hemo": "haemoglobin", "pcv": "packed cell volume",
        "wbcc": "white cell count", "rbcc": "red cell count",
        "sg": "specific gravity", "al": "albumin", "su": "sugar",
        "rbc": "red blood cells; normal$\\to$1", "pc": "pus cells; normal$\\to$1",
        "pcc": "pus cell clumps; present$\\to$1", "ba": "bacteria; present$\\to$1",
        "htn": "hypertension; yes$\\to$1", "dm": "diabetes; yes$\\to$1",
        "cad": "coronary artery disease; yes$\\to$1", "appet": "appetite; good$\\to$1",
        "pe": "pedal oedema; yes$\\to$1", "ane": "anaemia; yes$\\to$1",
    },
    "sepsis": {
        "diagnosis_0EC_1M_2_AC": "0=EC, 1=M, 2=AC", "Group": "0=SIRS, 1=Sepsis",
    },
    "depression_hf": {"PHQ-9": "depression scale 0--25"},
}


# Variables removed from the specs in brief 16 (see
# docs/paper/todo/16_leakage_audit_report.md).  They are listed in the table
# as "excluded" rows so the reader sees what was left out and why.
EXCLUDED = {
    "sepsis": [
        ("LOS-ICU", "outcome-derived", "length of ICU stay"),
    ],
    "depression_hf": [
        ("Time from HF to Death (days)", "outcome-derived", "follow-up time to death"),
        ("Time from HF to hospitalization (days)", "outcome-derived",
         "follow-up time to first hospitalisation"),
        ("Hospitalized (1=Yes, 0=No)", "outcome-derived", "hospitalisation during follow-up"),
    ],
    "neuroblastoma": [
        ("time_months", "outcome-derived", "overall-survival time"),
    ],
    "diabetes_t1": [
        ("perc.body.fat", "data quality", "\\% body fat; corrupted values"),
    ],
}


def ckd_source_missing() -> dict:
    """Missing counts in the CKD ARFF file BEFORE load_ckd() encodes the
    binary columns.  Since brief 16, load_ckd() maps the binary labels
    explicitly and keeps missing values missing, so these counts must equal
    the NaN counts in X_raw (asserted in main()).
    Same parsing rules as preprocess_ckd.load_ckd()."""
    import preprocess_ckd as m
    col_names, rows, in_data = [], [], False
    with open(m.DATA_PATH, "r", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if line.lower().startswith("@attribute"):
                col_names.append(line.split()[1].strip("'"))
            elif line.lower() == "@data":
                in_data = True
            elif in_data:
                vals = [v.strip() or np.nan for v in line.rstrip(",").split(",")]
                if len(vals) == len(col_names):
                    rows.append(vals)
    df = pd.DataFrame(rows, columns=col_names).replace("?", np.nan)
    return df.isna().sum().to_dict()


def euclid_encoding(ftype: str, col: pd.Series) -> str:
    if ftype == "continuous":
        return "standardised"
    if ftype == "binary":
        return "kept 0/1"
    if ftype == "ordinal":
        obs = col.dropna()
        return f"$\\div$ max ({obs.min():g}--{obs.max():g})"
    if ftype == "nominal":
        k = col.dropna().nunique()
        return f"one-hot, {k - 1} of {k} levels"
    raise ValueError(ftype)


def tex_escape(s: str) -> str:
    return (s.replace("\\", "\\textbackslash{}").replace("_", "\\_")
             .replace("%", "\\%").replace("&", "\\&").replace("#", "\\#"))


def main():
    rows, summaries = [], []
    ckd_src = ckd_source_missing()

    for name, key, modname, loader, spec_name, imp_name in DATASETS:
        mod    = importlib.import_module(modname)
        spec   = getattr(pt, spec_name)
        impute = getattr(pt, imp_name)
        df     = getattr(mod, loader)()
        X_raw_check, raw_cols = mod.prepare_raw_for_gower(df)

        bundle = np.load(os.path.join(BUNDLES, f"{key}_bundle.npz"))
        with open(os.path.join(BUNDLES, f"{key}_meta.json")) as f:
            meta = json.load(f)

        # ---- Step 2.2 asserts ------------------------------------------
        X_raw = bundle["X_raw"]
        assert X_raw_check.shape == X_raw.shape, (name, X_raw_check.shape, X_raw.shape)
        np.testing.assert_array_equal(X_raw_check, X_raw)
        ftypes = pt.feature_type_map_for_gower(spec, df)
        assert ftypes == meta["gower_ftypes"], (name, ftypes, meta["gower_ftypes"])
        assert len(ftypes) == len(raw_cols) == X_raw.shape[1]
        assert None not in ftypes
        print(f"[{name}] asserts OK: X_raw {X_raw.shape}, {len(ftypes)} declared types")

        n, p = X_raw.shape
        obs  = ~np.isnan(X_raw)

        # ---- Step 2.4: no-common-feature pairs, zero-range features ------
        O = obs.astype(np.float64)
        common = O @ O.T                                   # features observed in both
        iu = np.triu_indices(n, k=1)
        n_pairs      = len(iu[0])
        n_no_common  = int((common[iu] == 0).sum())
        n_reduced    = int((common[iu] < p).sum())         # pairs with renormalised denominator
        min_common   = int(common[iu].min())
        gdc = GowerDistanceConstructor(distance_threshold=0.5, feature_types=ftypes,
                                       continuous_metric="range", verbose=False)
        D = gdc._gower_matrix(X_raw.astype(float), ftypes)
        assert np.all((D >= 0) & (D <= 1)) and not np.isnan(D).any()
        # every no-common pair must have D == 1.0
        assert np.all(D[iu][common[iu] == 0] == 1.0)
        zero_range = []
        for k, t in enumerate(ftypes):
            if t in ("continuous", "ordinal"):
                c = X_raw[obs[:, k], k]
                if len(c) < 2 or c.max() == c.min():
                    zero_range.append(raw_cols[k])

        summaries.append(dict(
            dataset=name, n=n, p=p, nan_cells=int((~obs).sum()),
            n_pairs=n_pairs, pairs_no_common=n_no_common,
            pairs_reduced_denominator=n_reduced, min_common_features=min_common,
            zero_range_features=len(zero_range),
            zero_range_names=";".join(zero_range),
            n_rows_with_nan=int((~obs).any(axis=1).sum()),
        ))

        # ---- Step 2.3: per-variable rows ---------------------------------
        for k, col in enumerate(raw_cols):
            t      = ftypes[k]
            n_miss = int((~obs[:, k]).sum())
            src_miss = n_miss
            note = ""
            if key == "ckd":
                src_miss = int(ckd_src.get(col, 0))
                assert src_miss == n_miss, (col, src_miss, n_miss)
            imp = impute.get(col, "")
            if n_miss == 0 and src_miss == 0:
                imp_eff = "--"
            elif n_miss == 0 and src_miss > 0:
                imp_eff = "coded 0"
            else:
                imp_eff = imp if imp else "NONE"
            gower_h = ("pairwise deletion" if n_miss > 0
                       else ("coded 0" if src_miss > 0 else "--"))
            rows.append(dict(
                dataset=name, variable=col, gloss=GLOSS.get(key, {}).get(col, ""),
                gower_type=t, euclidean_encoding=euclid_encoding(t, df[col]),
                missing_n=n_miss, missing_pct=round(100.0 * n_miss / n, 1),
                source_missing_n=src_miss,
                source_missing_pct=round(100.0 * src_miss / n, 1),
                impute_map=imp or "", euclidean_imputation=imp_eff,
                gower_handling=gower_h, note=note,
            ))
        for col, why, gloss in EXCLUDED.get(key, []):
            assert col in df.columns and col not in raw_cols, (name, col)
            rows.append(dict(
                dataset=name, variable=col, gloss=gloss,
                gower_type="excluded", euclidean_encoding=f"excluded ({why})",
                missing_n=int(df[col].isna().sum()), missing_pct=np.nan,
                source_missing_n=0, source_missing_pct=np.nan,
                impute_map="", euclidean_imputation="--",
                gower_handling="--", note=f"excluded ({why}), brief 16",
            ))

    tab = pd.DataFrame(rows)
    summ = pd.DataFrame(summaries)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    tab.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV}")
    print(summ.to_string(index=False))

    # Sanity: every variable with NaN has an imputation rule (else X has NaN)
    bad = tab[tab.euclidean_imputation == "NONE"]
    assert bad.empty, bad

    write_tex(tab, summ)
    print(f"Saved: {OUT_TEX}")


def write_tex(tab: pd.DataFrame, summ: pd.DataFrame):
    L = []
    L.append("% Generated by dev/experiments/clustering/make_feature_type_tables.py -- do not edit by hand.")
    L.append("% Per-variable declared Gower type, Euclidean encoding, missing values and their handling.")
    L.append("{\\footnotesize")
    L.append("\\setlength{\\tabcolsep}{4pt}")
    L.append("\\begin{longtable}{p{0.36\\textwidth}lp{0.19\\textwidth}rl}")
    L.append("\\caption{Declared feature type of every variable and missing-value handling, "
             "per dataset. \\emph{Gower type}: type passed to \\method{TaGra/Gower} and "
             "\\method{DBSCAN/Gower} (declared, not inferred). \\emph{Euclidean encoding}: "
             "transformation in the column-typed pipeline (\\autoref{app:preprocessing}) before the "
             "final MinMaxScaler; ordinal ranges are the observed codes. \\emph{Missing}: missing "
             "values as seen by the Gower pipeline, $n$ (\\%). \\emph{Euclidean imputation}: "
             "median/mode fill applied before encoding; in the Gower pipeline every missing value "
             "is handled by pairwise deletion. Rows marked \\emph{excluded} are variables of "
             "the source file that are not used: \\emph{outcome-derived} variables are measured "
             "during follow-up and encode the outcome or its timing; \\emph{data quality} marks "
             "a variable whose values are inconsistent with the source publication. "
             "Each dataset header gives the number of patients $n$, of variables $p$, of missing "
             "cells in the Gower input, and of patient pairs that share no observed variable "
             "(Gower distance set to~1).}")
    L.append("\\label{tab:si-feature-types}\\\\")
    header = ("\\toprule\nVariable & Gower type & Euclidean encoding & Missing & "
              "\\shortstack[l]{Euclidean\\\\imputation} \\\\\n\\midrule")
    L.append(header)
    L.append("\\endfirsthead")
    L.append("\\multicolumn{5}{l}{\\emph{(continued)}}\\\\")
    L.append(header)
    L.append("\\endhead")
    L.append("\\bottomrule")
    L.append("\\endfoot")

    for i, s in summ.iterrows():
        name = s["dataset"]
        if i > 0:
            L.append("\\midrule")
        L.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{\\dset{{{name}}}}}: $n={s['n']}$, "
                 f"$p={s['p']}$, {s['nan_cells']} missing cells; "
                 f"{s['pairs_no_common']} pairs without a common observed variable}}\\\\*")
        sub = tab[tab.dataset == name]
        for _, r in sub.iterrows():
            var = f"\\texttt{{{tex_escape(r['variable'])}}}"
            if r["gloss"]:
                var += f" ({r['gloss']})"
            if r["gower_type"] == "excluded":
                L.append(f"{var} & \\multicolumn{{4}}{{l}}{{\\emph{{{r['euclidean_encoding']}}}}} \\\\")
                continue
            if r["missing_n"] > 0:
                miss = f"{r['missing_n']} ({r['missing_pct']:.1f})"
            elif r["source_missing_n"] > 0:
                miss = f"{r['source_missing_n']} ({r['source_missing_pct']:.1f})$^\\dagger$"
            else:
                miss = "0"
            imp = r["euclidean_imputation"]
            if imp == "coded 0":
                imp = "coded 0$^\\dagger$"
            L.append(f"{var} & {r['gower_type']} & {r['euclidean_encoding']} & {miss} & {imp} \\\\")
    L.append("\\end{longtable}")
    L.append("}")
    with open(OUT_TEX, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
