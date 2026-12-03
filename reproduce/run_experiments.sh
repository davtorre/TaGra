#!/usr/bin/env bash
# Reproduce the clustering experiments, tables and figures of the paper.
# Usage: bash reproduce/run_experiments.sh [step ...]
#   steps: preprocess grid gower outcomes equivalence robustness   (default: all, in this order)
# Env:   PYTHON=<interpreter>   DRY_RUN=1 (print the commands only)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

preprocess() {            # raw data -> preprocessing/bundles/<ds>_bundle.npz + _meta.json
    local missing=0
    for f in "$REPO_ROOT/examples/datasets/UCI/heart_disease/processed.cleveland.data" \
             "$REPO_ROOT/examples/datasets/UCI/hcv/hcvdat0.csv" \
             "$REPO_ROOT/examples/datasets/UCI/Chronic_Kidney_Disease/chronic_kidney_disease_full.arff"; do
        [[ -e "$f" ]] || { echo "Missing raw file: $f" >&2; missing=1; }
    done
    [[ -d preprocessing/data/five_datasets_derived_from_EHRs_v2 ]] || {
        echo "Missing directory: $EXP_DIR/preprocessing/data/five_datasets_derived_from_EHRs_v2" >&2; missing=1; }
    (( missing == 0 )) || exit 1
    for ds in "${DATASETS[@]}"; do run_py "preprocessing/preprocess_${ds}.py"; done
}

grid() {                  # exhaustive grids of the six methods -> results/reports, all_results.csv
    for ds in "${DATASETS[@]}"; do
        run_py run.py --bundle "preprocessing/bundles/${ds}_bundle.npz" \
                      --config "config/config_${ds}.json" --top
    done
    run_py parse_results.py
}

gower() {                 # DBSCAN/HDBSCAN on the Gower matrix, Gower-space selection, Table 3/4
    run_py dbscan_on_gower.py
    run_py summarize_dbscan_gower.py
    run_py hdbscan_on_gower.py
    run_py compare_gower_dbscan.py
    run_py gower_dbcv_selection.py
    run_py make_best_summary_table.py
}

outcomes() {              # outcome association tests, SI tables, Figure 1, feature-type table
    run_py outcome_statistics.py
    run_py make_appendix_tables.py
    run_py make_figures.py
    run_py make_feature_type_tables.py
}

equivalence() {           # DBSCAN* = TaGra/Dist (delta = m-1) on every grid point + Fig. S1
    run_py check_equivalence_grid.py
    run_py make_equivalence_figure_star.py
}

robustness() {            # grid sensitivity and bootstrap cluster stability
    run_py grid_sensitivity.py
    run_py bootstrap_stability.py
}

STEPS=("$@"); (( ${#STEPS[@]} )) || STEPS=(preprocess grid gower outcomes equivalence robustness)
for s in "${STEPS[@]}"; do
    case "$s" in
        preprocess|grid|gower|outcomes|equivalence|robustness) step "STEP $s"; "$s" ;;
        *) echo "Unknown step: $s" >&2; exit 2 ;;
    esac
done
step "done"
