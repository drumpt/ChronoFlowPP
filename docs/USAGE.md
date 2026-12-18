# Running ChronoFlow++ (Snapshot Flow)

## 1. Environment and data

```bash
conda env create -f environment.yaml
conda activate chronoflow
```

Prepare the minute-resolution caches under `data/datasets/` with the scripts in
`data/` (see the dataset table in the top-level README of ChronoFlow).

## 2. Train

One run trains all three stages (30k steps, cosine schedule, a checkpoint every
2k steps):

```bash
for seed in 12345 12346 12347; do
  python main.py --name eicu_snapshotflow_seed$seed --dataset_name eicu \
    --config_file config/snapshotflow/eicu.yaml --seed $seed --gpu 0 --train \
    --output output
done
```

Configs: `config/snapshotflow/{eicu,p12,mimic3,mimic4,activity}.yaml`.
Training resumes from `checkpoint-last.pt` if the run directory exists.

## 3. Pick each stage's checkpoint

The minute stage over-fits early and the bag stage keeps improving, so each is
taken at its own validation minimum:

- bag stage: the validation loss of the bag term alone (size + snapshot contents);
- minute stage: the validation loss of the time-mask flow minus the bag term.

Then build the evaluated checkpoint, with stage 3 from the original ChronoFlow
run of the same training seed:

```bash
python scripts/compose_snapshotflow.py \
  output/eicu_snapshotflow_seed12345/checkpoints/checkpoint-10.pt \
  output/eicu_snapshotflow_seed12345/checkpoints/checkpoint-4.pt \
  path/to/chronoflow_eicu_seed12345/checkpoint-last.pt \
  eicu_seed12345_final.pt
```

(`checkpoint-k` is step 2000 k.)

## 4. Evaluate on TEST

```bash
for s in 12345 12346 12347; do
  python scripts/evaluate_paper_metrics.py --config config/snapshotflow/eicu.yaml \
    --checkpoint eicu_seed12345_final.pt --training-seed 12345 --split test \
    --sampling-seed $s --reference-seed 12345 --metric-seed 12345 \
    --mode full_joint --forecast none --fast --output results/eicu_s12345/sampling$s
done
```

Drop `--fast` for Set-Discr. (needs a large GPU on P12). Use
`--forecast one_step,prefix_half,interp_half` for the next-step, extrapolation
and interpolation MSE.

## 5. Extra metrics from the saved samples

```bash
# Count-W1 and Placement-MMD²
python scripts/metrics/pattern_split.py out.json ours='results/eicu_s12345/sampling*/events.npz'
# CoOb-MMD²
OBSFLOW_DATASET=eicu python scripts/metrics/coob_mmd.py 2 coob.json ours='results/eicu_s12345/sampling*/events.npz'
# TSTR (add "_trtr" to a label to also train on the real train records)
python scripts/metrics/tstr.py tstr.jsonl ours_trtr=results/eicu_s12345/sampling12345/events.npz
```

Each line reports the train-control "floor" (real train records scored as a
generator) next to the models.
