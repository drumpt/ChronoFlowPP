#!/usr/bin/env bash
# Sample + evaluate every trained model for mimic4 and activity datasets,
# seed=0 only. Auto-skips combos whose checkpoint is missing
# (still training / failed / not yet trained).
# Sample count = train set size (configs no longer cap via n_samples_*).
#
# Usage:
#   bash scripts/sample_eval_all_models.sh [GPU_ID] [--no_skip_sample]
#
# Examples:
#   bash scripts/sample_eval_all_models.sh 5
#   bash scripts/sample_eval_all_models.sh 5 --no_skip_sample
#   GPU=2 bash scripts/sample_eval_all_models.sh

set -uo pipefail

GPU_ID=${GPU:-${1:-0}}
SKIP_SAMPLE=true
for arg in "$@"; do
    [[ "$arg" == "--no_skip_sample" ]] && SKIP_SAMPLE=false
done

OUTPUT="${OUTPUT:-output/all_models}"
SEED="${SEED:-0}"
MILESTONE="${MILESTONE:-last}"

DATASETS=(mimic4 activity)
MODELS=(
    final                            # ChronoFlow (Unconditional)
    final_conditional                # ChronoFlow (Conditional)
    timegan
    timevae
    timevqvae
    diffusionts
    flowts
    tfm
)

n_total=0; n_skip=0; n_run=0
for ds in "${DATASETS[@]}"; do
    for m in "${MODELS[@]}"; do
        n_total=$((n_total+1))
        NAME="${ds}_${m}"
        CONFIG="config/${ds}/${m}.yaml"
        CKPT="${OUTPUT}/${NAME}/checkpoints/checkpoint-${MILESTONE}.pt"

        if [ ! -f "${CONFIG}" ]; then
            echo "[SKIP] ${NAME}: config missing"
            n_skip=$((n_skip+1))
            continue
        fi
        if [ ! -f "${CKPT}" ]; then
            echo "[SKIP] ${NAME}: checkpoint missing"
            n_skip=$((n_skip+1))
            continue
        fi

        echo "=========================================="
        echo "  ${NAME}  seed=${SEED}"
        echo "=========================================="

        SAMPLE_FILE="${OUTPUT}/${NAME}/samples/generated_${NAME}_set_norm_seed${SEED}.npy"

        if [ "$SKIP_SAMPLE" = false ] || [ ! -f "${SAMPLE_FILE}" ]; then
            echo "--- sample ${NAME} ---"
            python main.py \
                --name "${NAME}" \
                --config_file "${CONFIG}" \
                --output "${OUTPUT}" \
                --gpu "${GPU_ID}" \
                --seed "${SEED}" \
                --milestone "${MILESTONE}" \
                --sample
        else
            echo "--- reuse samples: ${SAMPLE_FILE} ---"
        fi

        echo "--- evaluate ${NAME} ---"
        python main.py \
            --name "${NAME}" \
            --config_file "${CONFIG}" \
            --output "${OUTPUT}" \
            --gpu "${GPU_ID}" \
            --seed "${SEED}" \
            --milestone "${MILESTONE}" \
            --evaluate

        n_run=$((n_run+1))
    done
done

echo
echo "Done: ran=${n_run}/${n_total}  skipped=${n_skip}"
echo "Per-model metric summary CSVs: ${OUTPUT}/{ds}_{model}/logs/{ds}_metrics_summary_seed${SEED}.csv"
