#!/usr/bin/env bash
# Sequentially runs `main.py --sample --evaluate` (full canonical set-metric
# suite: SDS/PFS/CPS/Set-Correlational/CoOb/etc + Discriminative/Predictive/
# Context-FID/Correlational) for each given experiment, one at a time so it
# doesn't pile extra GPU load on top of the still-running training jobs.
set -uo pipefail
cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/venv/main/bin/python}"

run_eval() {
    local name="$1" config="$2" gpu="$3"
    echo "[$(date +%T)] evaluating ${name} on gpu ${gpu}..."
    "$PYTHON_BIN" main.py \
        --name "$name" \
        --config_file "$config" \
        --gpu "$gpu" \
        --sample --evaluate \
        --milestone last \
        --max_eval_samples 2000 \
        --dataset_name eicu \
        > "output/${name}/eval_full_stdout.log" 2>&1
    echo "[$(date +%T)] done ${name} (exit $?)"
}

run_eval occasion_eicu_binary_ar_nfs       config/occasion/eicu_binary_ar_nfs.yaml       2
run_eval occasion_eicu_codebook_nfs        config/occasion/eicu_codebook_nfs.yaml        3
run_eval occasion_eicu_joint_tm            config/occasion/eicu_joint_tm.yaml            2
run_eval occasion_eicu_binary_ar_spike_nfs config/occasion/eicu_binary_ar_spike_nfs.yaml 3
run_eval occasion_eicu_binary_ar_selfdistill config/occasion/eicu_binary_ar_selfdistill.yaml 2

echo "all done"
