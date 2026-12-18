# Dataset rebuild & audit — handoff (2026-09-16/17)

Everything below is on this server (`/mnt/aitrics_ext/ext01/andy/ChronoFlow`) and mirrored on
NFS `/nfs/thena/shared/andy_to_tom/ChronoFlow/data/` (`datasets/` = caches, `scripts/` = the
preprocessors/tools). Local and NFS caches are byte-identical (md5 checked).
Commits `fcf8ced`, `6990656` already hold the model/loader fixes from 2026-09-15; the items
marked **(uncommitted)** are still in the working tree.

## 1. Canonical caches (the only ones any config uses now)

| dataset | cache (`data/datasets/…`) | N train / val / test | T | F | built by |
|---|---|---|---|---|---|
| eICU | `eicu/{min,hour}` | 15,163 / 3,790 / 4,739 | 1440 (24) | 11 | original dump + in-place fixes (§2.1) |
| MIMIC-III | `mimic3/{min,hour}` | 12,285 / 3,072 / 3,845 | 2880 (48) | 28 | `data/mimic3_preprocess.py` (other server) |
| MIMIC-IV | `mimic4/{min,hour}` | 15,852 / 3,964 / 4,955 | 2880 (48) | 28 | `data/mimic4_preprocess.py` |
| PhysioNet-12 | `physionet12/{min,hour}` | 7,672 / 1,918 / 2,397 | 2880 (48) | 35 | `data/physionet12_preprocess.py` |
| Activity | `activity/activity_{split}_{class,mask}{0..6}.npy` | 2,860 / 471 / 478 | 228 ticks | 12 | `data/activity_preprocess.py` |

Common layout (`{prefix}_{split}_{data,mask,label,static,pid}_{0,1}.npy` + `meta.json`; Activity
uses `class{c}`/`mask{c}` with 7 classes): values MinMax(-1,1) fit on train observed cells with
0.1/99.9-pct clip (Activity: raw metres), **0 = unobserved, mask is authoritative, nothing is
forward-filled**. `*_hour` = mean of the observed minute cells per 60-min block, mask = any
observation in the block (empty blocks stay 0/0). All loaded through
`data.eicu_dataset.EICUDataset(file_prefix=…)`; the old `Mimic3Dataset` / `Mimic4Dataset` /
`PhysioNet12Dataset` code paths are no longer referenced by any config.

Note on minute-level MIMIC-III: `filter_patients` drops 19 continuous-monitor stays
(occasions > T/2) at minute resolution → 12,266 / 3,844 in minute configs; the hourly cache is
exempt (`data/_filter.py::monitor_stream_cap`).

## 2. What changed per dataset

### 2.1 eICU (`min_true`, in place; originals in `_backup_pre_tempfix/`, `_backup_pre_plausible/`)
- 658 Fahrenheit temperatures (0.35%) → Celsius, Temp re-scaled (`scripts/fix_eicu_temperature_units.py`).
- Plausibility filter applied post hoc (`scripts/apply_eicu_plausibility.py`): RR=0 ×1,086,
  FiO2 junk ×268 dropped; 1,821 FiO2 fractions (0.21–1.0) ×100; MinMax refit. Limitation: junk
  that the original build already clipped to p0.1/p99.9 (HR 0→34, IBP-S 1119→217, …, ≤0.1% per
  feature) is indistinguishable from real boundary readings — a full rebuild needs the original
  dump `eICU_Benchmark_updated/no_bin_data` (not on this server; `~/hdd/data/eICU2` is a different
  cohort, 30,680 vs 23,692 patients, built as `eicu/min_v2` but NOT adopted).
- `data/eicu_preprocess.py` now has the F→C conversion, the `PLAUSIBLE` table (FiO2 fraction
  rescale, 2–20 L/min flows dropped) and keeps offset 0 (`0 <= offset < window`).
- Verified: no grid quantization (phase uniform), 15/30/60/120-min interval spikes = charting
  protocol; SpO2/FiO2/GCS boundary atoms are real ceilings.

### 2.2 PhysioNet-12 (`physionet12/min`, new)
- Rebuilt from the challenge txt (set-a/b/c, 12,000 → 11,987 records; 13 with no dynamic
  observation dropped) with exact hh:mm minutes. The old SPAM `.pt` cache was 0.016 h-quantized
  (120 of 2,880 minutes collided), set-a only, 41 features.
- Age/Gender/Height/ICUType/**Weight** → `*_static_*.npy` (Weight is the admission weight
  re-charted hourly: 98.5% exact repeats — not a vital); MechVent dropped (always 1).
  35 dynamic features, `feature_size: 35`, `max_events 1024 / max_occasions 256`.
- Plausibility ranges (`PLAUSIBLE` in the script), same-minute duplicates averaged, stratified
  64/16/20 split (seed 36).

### 2.3 MIMIC-IV (`mimic4/min`, new — ICU cohort)
- Rebuilt from raw `/nfs/thena/shared/MIMIC4/{ICUSTAYS,PATIENTS,ADMISSIONS,CHARTEVENTS,LABEVENTS}.csv`
  with **the MIMIC-III recipe** (`data/mimic4_preprocess.py` imports the constants of
  `data/mimic3_preprocess.py`; `data/mimic3_itemid_map.csv` reused — lab itemids are shared and
  the MetaVision chart itemids are the only ones MIMIC-IV has): first ICU stay, LOS ≥ 2 d,
  age 18–100, t = 0 = ICU INTIME, 20 labs + 8 vitals, mimic-code sanity ranges, last-write-wins
  per minute, stratified split seed 42. 24,771 stays, mortality 12.9%.
- The previous pipeline (`data/mimic4_v1_preprocess.py` + `data/mimic4.py`) was a
  hospital-admission cohort with inputevents/labs/outputs and no vitals, t = 0 = first event of
  any of 114 labels, 30-min infusion pseudo-events (45–94% repeated values), pH mixing blood and
  urine, raw units, no val cache, no label files. An intermediate fix of that pipeline is kept as
  `mimic4_admission` (+ `data/mimic4_admission_preprocess.py`) — unused.
- CHARTEVENTS has non-UTF-8 and NUL bytes and ~1.5k rows broken by stray quotes; the reader
  uses latin-1, strips NULs and skips unparsable rows.
- Configs: `feature_size 28`, `max_events 1024`, `max_occasions 256`.

### 2.4 MIMIC-III (`mimic3/min`, existing)
- 128 empty stays removed (19,330 → 19,202), `mimic3/hour` built; copied to local.
- All `config/mimic3/*`, tardiff, downstream configs repointed from `mimic3_1min`/`mimic3_hourly`
  (imputed .pkl, mask 1 everywhere, 32 features) to `mimic3/min`/`_hour` (28 features,
  `max_events 1024`).

### 2.5 Activity (`activity/`, rebuilt)
- Old cache: SPAM 50-step windows with stride 25 + window-level random split →
  **91.4% of test windows shared 25/50 steps with a train window**; every window exactly
  50 occasions × 3 features; SPAM label typo left 2,848 rows unlabeled.
- New (`data/activity_preprocess.py`, from raw `ConfLongDemo_JSI.txt`): fixed 2.28 s
  (228-tick, 10 ms) windows, split **by recording** (3/1/1 per subject), train stride T/2,
  val/test stride T, typo fixed. Cross-split shared subsequences: 0. Old cache kept at
  NFS `activity/_old_leaky_w228/`.
- Nature of the data (state it in the paper): each tag samples on a fixed 108.1 ms clock
  (99.4% of intervals are integer multiples), missing samples are bursty (chest tag 37%,
  others 15–17%, P(miss|prev miss) 0.6–0.9), one tag (xyz) per timestep. It is an asynchronous
  multi-sensor stream with dropout, not clinical-style irregular sampling.

## 3. Code changes (uncommitted unless noted)
- `data/_filter.py`: `monitor_stream_cap(window)` — the "> T/2 occasions" rule only on minute
  grids (it was deleting most patients of the T=24/48 hourly caches). Used by all 5 loaders.
- `utils/evaluate.py`: `to_hourly()`; Discriminative / Predictive / Context-FID / Correlational
  now run on hourly grids for both real (dataset mask) and fake (0-sentinel). Set metrics keep the
  minute-level event sets. Verified `to_hourly(real, mask)` == `<dataset>/hour` caches exactly.
- `utils/solver.py`: generated `_1min` grids written sparse (`do_ffill=False`), sentinel
  restored after `unnormalize`, mask-pop guard (part committed in `6990656`).
- Configs (85 files): `scripts/repoint_configs_true_data.py` rewrites every eICU / P12 /
  MIMIC-III / MIMIC-IV dataset block to the `<dataset>/min` caches (run it on the other server after
  pulling; it is idempotent). Also fixed 8 eICU baseline configs whose `val_dataset` had no
  `split:` and loaded the train split at the wrong resolution. eICU `max_events 428 → 672`.
- New tools: `scripts/audit_sparse_dataset.py` (A–E checks), `scripts/viz_dataset_overview.py`,
  `scripts/check_carry_forward.py`, `scripts/viz_before_after.py`, `scripts/build_hourly_cache.py`,
  `scripts/clean_mimic3_cache.py`, `scripts/apply_eicu_plausibility.py`,
  `scripts/fix_eicu_temperature_units.py`, `scripts/regrid_generated_sets.py`.
- Deleted caches (local + NFS): `physionet12` (old), `mimic3_1min`, `mimic3_hourly`, `eicu/min`,
  `eicu/hour`, `mimic4_v1/raw/*_q*.npy`, activity w50, `eicu_npz{,_no_quant,_quant,_quant_debug}`.
  Kept: `eicu_npz_min_quant_debug` (tardiff config), `mimic4_v1` CSV sources, `_backup_pre_*`.

## 4. How to verify on the other server
```bash
git pull   # then, if configs there still point at old paths:
python scripts/repoint_configs_true_data.py
# loaders (one line per dataset block; expects the N/T/F of the table above)
for f in config/eicu_true/final.yaml config/mimic3/min/final.yaml config/mimic4/final.yaml \
         config/p12_true/final.yaml config/activity_true/final.yaml config/mimic4/timegan.yaml; do
  python scripts/check_config_datasets.py $f; done      # see docs: prints OK N= T= F= mask=True per block
# data audit (any dataset)
python scripts/audit_sparse_dataset.py --root data/datasets/mimic4/min --prefix mimic4 --max_occasions 256 --max_events 1024
```
Rebuild commands: `python data/physionet12_preprocess.py`, `python -m data.mimic4_preprocess`
(needs `/nfs/thena/shared/MIMIC4`, ~25 min), `python data/activity_preprocess.py`,
`python scripts/build_hourly_cache.py --root <dir> --prefix <prefix>`.

## 5. Known limitations / deliberately left
- eICU: clip-absorbed junk ≤ 0.1%/feature (needs the original dump to remove).
- Sentinel collision: a real reading equal to the MinMax midpoint is stored as 0 (0.4–0.8% of
  observed cells, e.g. HCO3 = 25, GCS = 9). Harmless because every consumer reads the mask;
  keep it that way (never derive "observed" from `value != 0` on real data).
- Double normalization (MinMax in the cache + z-score in the loader) is affine and harmless (D).
- Training does not use `val_dataset` (fixed step budget, LR scheduler stepped per batch — E).
- MIMIC-III/IV ranges are the loose mimic-code ones (SpO2 100 ceiling = 22% real).
- Every experiment run before 2026-09-16 used pre-fix data; all must be retrained.
