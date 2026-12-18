#!/usr/bin/env bash
# Parallel sample+eval across multiple GPUs.
# Each GPU gets its own sequential queue — exactly one process per GPU at a time.
#
# Usage:
#   bash scripts/sample_eval_all_models_parallel.sh
#   GPUS="4 5 6 7" bash scripts/sample_eval_all_models_parallel.sh
#   GPUS="4 5 6 7" bash scripts/sample_eval_all_models_parallel.sh --no_skip_sample

set -uo pipefail

GPUS=(${GPUS:-4 5 6 7})
OUTPUT="${OUTPUT:-output/all_models}"
SEED="${SEED:-0}"
MILESTONE="${MILESTONE:-last}"
SKIP_SAMPLE=true
for arg in "$@"; do
    [[ "$arg" == "--no_skip_sample" ]] && SKIP_SAMPLE=false
done

DATASETS=(mimic4 activity)
MODELS=(
    final
    final_conditional
    timegan
    timevae
    timevqvae
    diffusionts
    flowts
    tfm
)

# Build full job list
jobs=()
for ds in "${DATASETS[@]}"; do
    for m in "${MODELS[@]}"; do
        jobs+=("${ds} ${m}")
    done
done

run_queue() {
    local gpu=$1
    shift
    local queue=("$@")

    for entry in "${queue[@]}"; do
        local ds m
        read -r ds m <<< "$entry"
        local NAME="${ds}_${m}"
        local CONFIG="config/${ds}/${m}.yaml"
        local CKPT="${OUTPUT}/${NAME}/checkpoints/checkpoint-${MILESTONE}.pt"

        if [ ! -f "${CONFIG}" ]; then
            echo "[gpu${gpu}][SKIP] ${NAME}: config missing"; continue
        fi
        if [ ! -f "${CKPT}" ]; then
            echo "[gpu${gpu}][SKIP] ${NAME}: checkpoint missing"; continue
        fi

        local SAMPLE_FILE="${OUTPUT}/${NAME}/samples/generated_${NAME}_set_norm_seed${SEED}.npy"

        if [ "${SKIP_SAMPLE}" = "false" ] || [ ! -f "${SAMPLE_FILE}" ]; then
            echo "[gpu${gpu}] sample ${NAME}"
            python main.py --name "${NAME}" --config_file "${CONFIG}" \
                --output "${OUTPUT}" --gpu "${gpu}" --seed "${SEED}" \
                --milestone "${MILESTONE}" --sample
        else
            echo "[gpu${gpu}] reuse samples: ${SAMPLE_FILE}"
        fi

        echo "[gpu${gpu}] evaluate ${NAME}"
        python main.py --name "${NAME}" --config_file "${CONFIG}" \
            --output "${OUTPUT}" --gpu "${gpu}" --seed "${SEED}" \
            --milestone "${MILESTONE}" --evaluate
    done
}

# Launch all jobs at once, round-robin GPU assignment
n_gpus=${#GPUS[@]}
for ((i=0; i<${#jobs[@]}; i++)); do
    read -r ds m <<< "${jobs[$i]}"
    gpu="${GPUS[$((i % n_gpus))]}"
    run_queue "$gpu" "${jobs[$i]}" &
done

wait
echo "All done."
