# Metric validation experiment code

Portable copy of the executed controlled-corruption experiment. The model code,
training loaders, YAMLs, and default main.py pipeline are unchanged.

## Contents

- `validation.py` contains the corruption operators, direct-metric evaluator,
  optional SDS classifier evaluation, and hyperparameter sensitivity runs.
- `collect.py` aggregates local results, keeping undefined scores missing and
  recording valid repetition counts. It never contacts another server.
- `plot.py` reproduces the final five-metric sensitivity curves and heatmap
  arithmetic. It exports a standalone two-panel PDF and PNG. The later combined
  four-panel paper layout is not part of this script.
- `test_validation.py` checks observation masks, observed zeros, count preservation,
  value and adjacent-pair preservation, and agreement with metric functions.
- `manifest.example.json` records input hashes and a portable input layout.
- `sds_policy.json` specifies the explicit final classifier policy.

The original runner's archive-result lookup was removed. Fresh runs recompute
scores instead of trusting outputs in server-specific directories. Existing
results in the selected run directory are still reused. Use a new directory for
a changed source, input, or protocol. Do not mix result files from different runs.

The main-table generator seeds are distinct from corruption seeds. See
`docs/paper/seed_and_corruption_protocol.md` for full definitions and caveats.
The direct and sensitivity runners retain all eight historically implemented
operators, including exploratory operators. The final plot selects only Count
Dropout, CoOb Shift, Time Jitter, Value Noise, and Feature Shuffle. SDS is optional
and is excluded from that final plot. No generator training is launched here.

## Plot the already-published aggregate results

From the repository root, using an environment with NumPy and Matplotlib

```bash
python scripts/metric_validation/plot.py \
  --summary docs/paper/metric_validation_summary.csv \
  --out-dir output/metric_validation/figures
```

For Times New Roman, install it in the rendering environment or supply a directory
of licensed `.TTF` fonts using `--font-dir`. Without that font, Matplotlib may fall
back to another family. The script does not distribute font files.

## Recompute on existing evaluation caches

The data and calibration files are intentionally not committed. Use the existing
full-test real/control caches, not generator samples or freshly reshuffled
training subsets. A run directory should contain

```text
manifest.json
sds_policy.json
inputs/
  eicu/events.npz
  eicu/calibration.json
  activity/events.npz
  activity/calibration.json
  p12/events.npz
  p12/calibration.json
  mimic3/events.npz
  mimic3/calibration.json
  mimic4/events.npz
  mimic4/calibration.json
```

The NPZ keys are `real_values`, `real_mask`, `control_values`, and `control_mask`.
The masks must be explicit. The real/control sample counts and all input hashes
must match the manifest. Copy `manifest.example.json` as `manifest.json` and copy
`sds_policy.json` into the run directory. The example describes the actual paper
input hashes, so unrelated inputs correctly fail validation. Source hashes are
also verified. Line-ending conversion can change byte hashes. For an archived
source tree, use `--source-dir` with its matching source hashes rather than
silently bypassing the audit. The archived metric code and current repository
code were checked to have identical executable ASTs excluding docstrings during
this export.

```bash
python scripts/metric_validation/validation.py direct \
  --run-dir output/metric_validation --dataset eicu

python scripts/metric_validation/validation.py sensitivity \
  --run-dir output/metric_validation --dataset eicu

python scripts/metric_validation/validation.py sds \
  --run-dir output/metric_validation --dataset eicu \
  --kind value_noise --seed 12345 --level 0.5 --gpu 0

python scripts/metric_validation/collect.py \
  --run-dir output/metric_validation

python scripts/metric_validation/plot.py \
  --summary output/metric_validation/summary.csv \
  --out-dir output/metric_validation/figures
```

Repeat the direct/sensitivity commands with the other dataset identifiers as
needed. The optional SDS command evaluates one corruption cell. It uses LR
0.0003 and classifier seed 12345, independently of its corruption seed. It runs
100 epochs and selects minimum validation BCE rather than stopping early.

## Validation and interpretation

```bash
python -m pytest scripts/metric_validation/test_validation.py -q
```

The sensitivity endpoints equal one by normalization. Bands represent standard
deviation across normalized dataset curves, not across corruption seeds.
Heatmap cells average within-dataset relative positive endpoint responses.
Undefined metrics are omitted, and some P12 cross-response cells have fewer
valid seeds or datasets. Consult the committed summary's `n` and `complete`
columns rather than assuming every heatmap cell is based on 15 defined scores.
The final designated sensitivity pairs are complete on all five datasets.
