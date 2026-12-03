#!/usr/bin/env bash
# Shared settings for the reproduction scripts (sourced, not executed).
set -euo pipefail
REPRO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$REPRO_DIR/.." && pwd)"
EXP_DIR="$REPO_ROOT/dev/experiments/clustering"
RESULTS_DIR="$EXP_DIR/results"
PAPER_DIR="$REPO_ROOT/docs/paper/review_2"          # figures/tables read by the manuscript
DATASETS=(cleveland hcv ckd diabetes_t1 sepsis cardiac_arrest depression_hf neuroblastoma)
# Package before the scipy.sparse backend (used only for the legacy-vs-sparse comparisons).
LEGACY_COMMIT="d098fc99379af77f9c9760763e1325c447a43f1d"
LEGACY_PKG="$EXP_DIR/_snapshots/2026-12-03_pre-round2-onehot/tagra_legacy_pkg"

if [[ -z "${VIRTUAL_ENV:-}" && -f "$REPO_ROOT/venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/venv/bin/activate"
fi
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
mkdir -p "$RESULTS_DIR" "$PAPER_DIR/figs" "$PAPER_DIR/tables"
cd "$EXP_DIR"

step()   { echo; echo ">>> $* ($(date +%H:%M:%S))"; }
run_py() { step "python $*"; if [[ -n "${DRY_RUN:-}" ]]; then return 0; fi; "$PYTHON" "$@"; }

# Rebuild the pre-change package from git history if it is not already there.
ensure_legacy_pkg() {
    [[ -d "$LEGACY_PKG/tagra" ]] && return 0
    if git -C "$REPO_ROOT" cat-file -e "$LEGACY_COMMIT" 2>/dev/null; then
        mkdir -p "$LEGACY_PKG"
        git -C "$REPO_ROOT" archive "$LEGACY_COMMIT" tagra | tar -x -C "$LEGACY_PKG"
        echo "Legacy package extracted to $LEGACY_PKG"
    else
        echo "Legacy package not available (needs git history or LEGACY_PKG); skipping legacy runs." >&2
        return 1
    fi
}
