#!/usr/bin/env bash
# Launches the 8 OccasionFlow eICU experiments from this session, each on its
# own GPU, as detached background processes (same as they were launched
# manually). Run from the repo root:
#
#   bash scripts/run_occasion_experiments.sh
#
# Override PYTHON_BIN / GPU indices for a different machine (e.g. fewer or
# renumbered GPUs on an RTX 4090 box):
#
#   PYTHON_BIN=/path/to/env/bin/python bash scripts/run_occasion_experiments.sh
#
# Each run resumes from its own output/<name>/checkpoints/checkpoint-last.pt
# if one exists, so re-running this script is safe (it won't restart from
# scratch). To run only a subset, comment out the launch() lines you don't
# want.

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"

launch() {
    local name="$1" config="$2" gpu="$3"
    mkdir -p "output/${name}"
    nohup "$PYTHON_BIN" main.py \
        --name "$name" \
        --config_file "$config" \
        --gpu "$gpu" \
        --train \
        > "output/${name}/train_stdout.log" 2>&1 &
    disown
    echo "launched ${name} on gpu ${gpu} (pid $!)"
}

# --- original panel_head variants (binary_ar was the pre-session baseline;
#     codebook / spike_binary_ar are the two other pre-existing configs) ---
launch occasion_eicu_binary_ar_nfs       config/eicu/occasion_binary_ar.yaml       0
launch occasion_eicu_codebook_nfs        config/eicu/occasion_codebook.yaml        3
launch occasion_eicu_binary_ar_spike_nfs config/eicu/occasion_binary_ar_spike.yaml 4

# --- new count-head variant (intensity_head=count_head, count_head=binomial_fm) ---
launch occasion_eicu_count_binomial_fm   config/eicu/occasion_count_binomial_fm.yaml   1

# --- joint (Time+Panel) and fully-joint (Time+Panel+Value) architectures ---
launch occasion_eicu_joint_tm            config/eicu/occasion_joint_tm.yaml            2
launch occasion_eicu_joint_tmv           config/eicu/occasion_joint_tmv.yaml           5

# --- self-distillation (consistency regularization) ablations ---
launch occasion_eicu_binary_ar_selfdistill  config/eicu/occasion_binary_ar_selfdistill.yaml  6
launch occasion_eicu_joint_tm_selfdistill   config/eicu/occasion_joint_tm_selfdistill.yaml   7

echo "all 8 launched. tail -f output/<name>/train_stdout.log to watch progress."
