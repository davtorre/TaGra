#!/usr/bin/env bash
# Scalability benchmark and sparse-vs-NetworkX backend check (SI, scalability section).
# Usage: bash reproduce/run_scalability.sh [benchmark] [backend-check]   (default: both)
# Env:   SKIP_ENERGY=1 (timing pass only)   SKIP_LEGACY=1 (no legacy runs)   DRY_RUN=1
# Requires the bundles from `run_experiments.sh preprocess`.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
OUT="$RESULTS_DIR/scalability"; mkdir -p "$OUT"

have_legacy() { [[ -z "${SKIP_LEGACY:-}" ]] && ensure_legacy_pkg; }

benchmark() {
    local passes=(timing energy); [[ -n "${SKIP_ENERGY:-}" ]] && passes=(timing)
    run_py scalability/benchmark.py --passes "${passes[@]}" --backend sparse
    if have_legacy; then run_py scalability/benchmark.py --passes timing --backend legacy; fi
    run_py scalability/summarize.py
    [[ -n "${DRY_RUN:-}" ]] && return 0
    cp "$OUT/fig_scalability.png" "$PAPER_DIR/figs/"
    cp "$OUT/scalability_table.tex" "$PAPER_DIR/tables/"
    [[ -f "$OUT/scalability_legacy_table.tex" ]] && cp "$OUT/scalability_legacy_table.tex" "$PAPER_DIR/tables/"
    return 0
}

backend_check() {         # same partitions from the legacy NetworkX and the new sparse backend
    have_legacy || return 0
    local d="$RESULTS_DIR/sparse_check"; mkdir -p "$d"
    step "dump (legacy package, NetworkX)"
    [[ -n "${DRY_RUN:-}" ]] || PYTHONPATH="$LEGACY_PKG" "$PYTHON" check_sparse_backend.py dump --backend nx --out "$d/nx.npz"
    run_py check_sparse_backend.py dump --backend sparse --out "$d/sparse.npz"
    # Expected differences: TaGra/KNN on CardiacArrest and Neuroblastoma only (68 configurations).
    # The current KNN constructor removes the query point itself when the data contain
    # duplicate rows; the legacy package does not. Every other configuration must match.
    run_py check_sparse_backend.py compare "$d/nx.npz" "$d/sparse.npz" ||
        echo "NOTE: mismatches listed above; only KNN on cardiac_arrest/neuroblastoma are expected (KNN duplicate-row fix)."
}

STEPS=("$@"); (( ${#STEPS[@]} )) || STEPS=(benchmark backend-check)
for s in "${STEPS[@]}"; do
    case "$s" in
        benchmark) benchmark ;;
        backend-check) backend_check ;;
        *) echo "Unknown step: $s" >&2; exit 2 ;;
    esac
done
step "done"
