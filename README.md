# ChronoFlow++: Enhanced Flow Matching for Clinical Time Series Generation and Prediction

Research code for the follow-up to ChronoFlow (ICLR). Work in progress.

## Idea

An irregularly sampled multivariate record is an unordered collection of
**snapshots**. A snapshot is one time point together with the set of features
measured together at that time. Snapshot Flow generates a record in three
stages:

1. **What and how many.** The number of snapshots M, then the unordered bag of
   the M snapshot contents (no times), by a masked discrete flow over M
   exchangeable tokens. A snapshot's content is a set: its size is drawn first,
   then its members one at a time.
2. **When.** The minutes of the M snapshots given the bag, by a masked discrete
   flow over distinct minutes.
3. **Values.** ChronoFlow's ValueFlow, unchanged.

Both discrete flows reveal tokens with a slow-start schedule: a step reveals
`max(1, floor(0.5 * #revealed))` tokens, so the first few draws, which see the
least context, are made one at a time.

## Setup

```bash
conda env create -f environment.yaml
conda activate chronoflow
```

Dataset preparation is the same as in ChronoFlow: the scripts in `data/`
convert eICU, PhysioNet 2012, MIMIC-III, MIMIC-IV and Human Activity into
minute-resolution caches under `data/datasets/`.

## Training

```bash
python main.py --name eicu_snapshotflow_seed12345 --dataset_name eicu \
  --config_file config/snapshotflow/eicu.yaml --seed 12345 --gpu 0 --train
```

All stages are trained in one run (30k steps, cosine schedule) and a checkpoint
is written every 2k steps.

## Building the evaluated model

Each stage is taken at its own validation minimum, and stage 3 is the original
ChronoFlow ValueFlow of the same training seed:

```bash
python scripts/compose_snapshotflow.py BAG_CKPT MINUTE_CKPT CHRONOFLOW_CKPT out.pt
```

## Evaluation

```bash
python scripts/evaluate_paper_metrics.py --config config/snapshotflow/eicu.yaml \
  --checkpoint out.pt --training-seed 12345 --split test --output results/eicu
```

Additional metrics, computed from the saved `events.npz`:

| Script | Metrics |
|---|---|
| `scripts/metrics/pattern_split.py` | Count-W1 (record size M and per-feature counts) and Placement-MMD² (per feature, when it is measured, weighted to the real count distribution) |
| `scripts/metrics/coob_mmd.py` | CoOb-MMD² (per-record co-observation vectors) |
| `scripts/metrics/tstr.py` | TSTR next-snapshot value prediction |

## Documentation

- `docs/RESEARCH_LOG.md`: how the design was reached and what each experiment showed.
- `docs/USAGE.md`: training, checkpoint selection, evaluation.

## Code

- `models/panel_first_flow.py`: stages 1 and 2 (the bag of snapshot contents, then the minutes).
- `models/panel_set_tokens.py`: a snapshot's content as a set (size, then members).
- `models/feature_panel_flow.py`: the slow-start schedule.
- Other files under `models/` are ChronoFlow and the variants explored during the redesign.

## Acknowledgements

Baseline implementations of mTAN, Latent ODE, TFM and FlexTPP are vendored under
`models/baselines/vendor/` with their original licenses.
