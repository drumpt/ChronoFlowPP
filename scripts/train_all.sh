#!/usr/bin/env bash
# Train every (dataset, model) yaml under config/{dataset}/, optionally in
# parallel across multiple GPUs.
#
# (Optional) regenerate configs from templates first:
#     python -m scripts.generate_all_configs      # overwrites config/<dataset>/<model>.yaml
#
# Usage
# -----
#     bash scripts/train_all.sh                            # all eicu, gpu=0, sequential
#     GPUS="0 1 2 3" bash scripts/train_all.sh             # 4-way parallel
#     GPUS="2 3 4 5 6 7" SEED=12345 bash scripts/train_all.sh
#     DATASETS="p12 mimic3" bash scripts/train_all.sh      # subset by dataset
#     MODELS="tfm flowts final_conditional" bash scripts/train_all.sh   # subset by model
#     RUN_ID=$(date +%F) bash scripts/train_all.sh         # custom run id
#     SKIP_EXISTING=1 bash scripts/train_all.sh            # skip if log already present
#
# Parallelism: GPUS is space-separated GPU ids. Concurrency cap = number of
# GPUs (one run per GPU at a time). Each (ds, model) is round-robin assigned
# to a GPU, dispatched in background, and ``wait -n`` queues new jobs.
#
# Logs: per-(ds,model) run goes to its own log file (no terminal stream when
# parallel). results.csv aggregates exit codes; non-zero rcs do not abort.

set -uo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
# Backward-compat: prefer GPUS list; if only GPU is set, use it as the
# single-GPU sequential default. Default GPU set skips GPU 1 (often busy).
GPUS="${GPUS:-${GPU:-0 1 2 3 4 5 6 7}}"
# How many runs run concurrently. Default = 1 (sequential — runs one model
# at a time). Bump to N to use N GPUs in parallel (and watch for OOM if
# N > number of GPUs since some will share).
MAX_JOBS="${MAX_JOBS:-1}"
SEED="${SEED:-12345}"
RUN_ID="${RUN_ID:-$(date '+%Y%m%d_%H%M%S')}"
OUTPUT_ROOT="${OUTPUT_ROOT:-output/all_models_${RUN_ID}}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
EXTRA_OPTS="${EXTRA_OPTS:-}"

# DATASETS="${DATASETS:-p12 mimic3 mimic4 activity}"
DATASETS="${DATASETS:-eicu p12 mimic3 mimic4 activity}"
MODELS="${MODELS:-tfm timegan timevae timevqvae diffusionts flowts final final_conditional}"

mkdir -p "${OUTPUT_ROOT}"
SUITE_LOG="${OUTPUT_ROOT}/suite.log"
RESULTS_CSV="${OUTPUT_ROOT}/results.csv"
LOCK_FILE="${OUTPUT_ROOT}/results.lock"
echo "dataset,model,tag,gpu,exit_code,log_path" > "${RESULTS_CSV}"

log() { echo "$(date '+%F %T') $*" | tee -a "${SUITE_LOG}"; }

# Concurrent-safe append to RESULTS_CSV (multiple background runs).
append_result() {
    (
        flock -x 9
        echo "$1" >> "${RESULTS_CSV}"
    ) 9>>"${LOCK_FILE}"
}

resolve_yaml() {
    # Configs live at config/{dataset}/{model}.yaml after the cleanup.
    local ds="$1" model="$2"
    echo "config/${ds}/${model}.yaml"
}

train_one() {
    local ds="$1" model="$2" gpu="$3"
    local yaml
    yaml="$(resolve_yaml "$ds" "$model")"
    if [ ! -f "$yaml" ]; then
        log "[gpu ${gpu}] skip ${ds}/${model}: yaml missing (${yaml})"
        append_result "${ds},${model},?,${gpu},-1,(missing yaml: ${yaml})"
        return 1
    fi

    local name="${ds}_${model}"
    local run_log="${OUTPUT_ROOT}/${name}.log"

    if [ "${SKIP_EXISTING}" = "1" ] && [ -f "${run_log}" ]; then
        log "[gpu ${gpu}] skip ${ds}/${model}: log already exists"
        append_result "${ds},${model},,${gpu},-2,(skipped existing)"
        return 0
    fi

    log "[gpu ${gpu}] start ${ds}/${model}  yaml=${yaml}"

    local -a cmd=(
        "${PYTHON_BIN}" -u main.py
        --train
        --name "${name}"
        --config_file "${yaml}"
        --output "${OUTPUT_ROOT}"
        --gpu "${gpu}"
        --seed "${SEED}"
    )
    if [ -n "${EXTRA_OPTS}" ]; then
        # shellcheck disable=SC2206
        local -a opts=(${EXTRA_OPTS})
        cmd+=(--opts "${opts[@]}")
    fi

    # Stream each child's output to terminal AND its log file, prefixed with
    # [ds/model@gpu] so the 10 parallel streams are distinguishable. tqdm \r
    # progress bars are converted to \n so progress lines stay readable.
    # Set QUIET=1 to suppress terminal output (logs only).
    local prefix="[${ds}/${model}@gpu${gpu}]"
    if [ "${QUIET:-0}" = "1" ]; then
        "${cmd[@]}" >"${run_log}" 2>&1
    else
        "${cmd[@]}" 2>&1 \
            | stdbuf -oL tr '\r' '\n' \
            | stdbuf -oL awk -v p="${prefix}" '{print p" "$0; fflush()}' \
            | tee "${run_log}"
    fi
    local rc=${PIPESTATUS[0]}
    log "[gpu ${gpu}] done  ${ds}/${model}/${tag} rc=${rc} log=${run_log}"
    append_result "${ds},${model},${tag},${gpu},${rc},${run_log}"
    return ${rc}
}

declare -a GPU_ARR=(${GPUS})
N_GPU=${#GPU_ARR[@]}

log "train_all suite start"
log "gpus=${GPUS} (n=${N_GPU})  max_jobs=${MAX_JOBS}  seed=${SEED}  run_id=${RUN_ID}"
log "datasets: ${DATASETS}"
log "models:   ${MODELS}"
log "output:   ${OUTPUT_ROOT}"
# if (( MAX_JOBS > N_GPU )); then
#     log "NOTE: max_jobs (${MAX_JOBS}) > #gpus (${N_GPU}) — some GPUs will share two trainings. Watch for OOM."
# fi

job_i=0
for ds in ${DATASETS}; do
    for model in ${MODELS}; do
        gpu="${GPU_ARR[$((job_i % N_GPU))]}"
        train_one "${ds}" "${model}" "${gpu}" &
        ((job_i++))
        # Cap in-flight jobs at MAX_JOBS.
        if (( $(jobs -r | wc -l) >= MAX_JOBS )); then
            wait -n || true
        fi
    done
done

# Drain remaining background jobs.
wait

log "train_all suite done"
log "raw results: ${RESULTS_CSV}"

# Enrich summary by scraping each log for last loss / step / runtime.
SUMMARY_CSV="${OUTPUT_ROOT}/summary.csv"
"${PYTHON_BIN}" - "${RESULTS_CSV}" "${SUMMARY_CSV}" <<'PY'
import csv, os, re, sys

results_csv, summary_csv = sys.argv[1:]

LOSS_RE = re.compile(r"loss=([0-9.]+)")
STEP_RE = re.compile(r"\b(\d+)/(\d+)\s*\[")
TIME_RE = re.compile(r"\[(\d+:\d+(?::\d+)?)<")
ERR_RE  = re.compile(r"^(Traceback|.*Error:|.*OutOfMemory)", re.M)


def scrape_log(path):
    """Return dict of (last_loss, last_step, max_step, elapsed, error_msg)."""
    out = {"last_loss": "", "last_step": "", "max_step": "", "elapsed": "", "error": ""}
    if not path or not os.path.isfile(path):
        return out
    try:
        with open(path, "r", errors="replace") as f:
            text = f.read()
    except Exception:
        return out
    # tqdm uses \r within lines; flatten into proper newlines for grep.
    flat = text.replace("\r", "\n")
    losses = LOSS_RE.findall(flat)
    if losses:
        out["last_loss"] = losses[-1]
    steps = STEP_RE.findall(flat)
    if steps:
        out["last_step"], out["max_step"] = steps[-1]
    times = TIME_RE.findall(flat)
    if times:
        out["elapsed"] = times[-1]
    err_match = ERR_RE.search(flat)
    if err_match:
        # Take just the first error line for compactness.
        out["error"] = err_match.group(0).strip()[:120]
    return out


with open(results_csv) as f:
    rows = list(csv.DictReader(f))

out_rows = []
for r in rows:
    enriched = dict(r)
    enriched.update(scrape_log(r.get("log_path", "")))
    out_rows.append(enriched)

cols = ["dataset", "model", "tag", "gpu", "exit_code",
        "last_step", "max_step", "last_loss", "elapsed", "error", "log_path"]
with open(summary_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in out_rows:
        w.writerow({c: r.get(c, "") for c in cols})

print(f"summary saved to {summary_csv}\n")
# Pretty-print to stdout: trim error column for terminal width.
hdr = ["ds", "model", "tag", "gpu", "rc",
       "step", "max", "loss", "elapsed", "error"]
print("  ".join(f"{h:<10}" for h in hdr))
print("-" * 120)
for r in out_rows:
    err = (r.get("error", "") or "")[:30]
    print(
        f"{r['dataset']:<10}  "
        f"{r['model']:<26}  "
        f"{r['tag']:<10}  "
        f"{r['gpu']:<3}  "
        f"{r['exit_code']:<3}  "
        f"{r['last_step']:<8}  "
        f"{r['max_step']:<8}  "
        f"{r['last_loss']:<10}  "
        f"{r['elapsed']:<8}  "
        f"{err}"
    )
PY

log "rich summary: ${SUMMARY_CSV}"
