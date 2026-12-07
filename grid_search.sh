#!/usr/bin/env bash
ABS_TAGRA_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUST_REL_PATH="dev/experiments/clustering"
launch_cmd() {
    cmd=$1
    echo "Activating myself ⊹╰(⌣ʟ⌣)╯⊹"
    echo "${cmd}"
    eval "$cmd"         # Very dangerous ⎛⎝( ` ᢍ ´ )⎠⎞ᵐᵘʰᵃʰᵃ
    if [ $? == 1 ]; then
        echo "Error while launching ${cmd}"
        echo "Aborting... (╥ ᴗ ╥)"
        exit
    echo "Gracefully exit'd \( ﾟヮﾟ)/"
    fi
}

run_cmd() {
    file=$1
    bnameext=$(basename ${file})
    dataset_bundle=${bnameext%.*}
    dataset=${dataset_bundle%_*}
    echo "========================================="
    echo " Grid search on ${dataset}"
    echo "========================================="
    launch_cmd "python3 ${CLUST_REL_PATH}/run.py --bundle ${bundle_path}/${dataset_bundle}.npz --config ${CLUST_REL_PATH}/config/config_${dataset}.json"
}

launch_cmd "cd ${ABS_TAGRA_PATH} && source venv/bin/activate"
bundle_path=${CLUST_REL_PATH}/preprocessing/bundles
datasets="cleveland ckd hcv diabetes_t1"
for dataset in ${datasets}; do
    file=${bundle_path}/${dataset}_bundle.npz
    run_cmd ${file}
done
launch_cmd "deactivate"
