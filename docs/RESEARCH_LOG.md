# ChronoFlow++ research log

How the Snapshot Flow design was reached, what was tried, and what each
experiment showed. Numbers are TEST results unless marked otherwise. Our side
is mostly one training seed (12345) with 3 sampling seeds; the original
ChronoFlow is 3 training seeds. All verdicts below are preliminary until the
3-seed tables are complete.

## Starting point

ChronoFlow (ICLR) generates an irregular record in three stages:
IntensityFlow (record size M and feature-wise rates, a continuous flow that is
rounded), PatternFlow (times and co-observation patterns jointly, a continuous
ODE whose times are clamped to [0, 1] and rounded to minutes) and ValueFlow.
The follow-up keeps the three-stage structure and replaces the first two
stages.

Constraints kept throughout: no autoregressive generation of the whole record,
no continuous relaxation of discrete variables, no data-derived lookup tables
at inference, no rounding of generated values, generation time no larger than
the original's, decisions on TEST only after selection on VAL.

## Unit of generation: the snapshot

A record is an unordered collection of snapshots; a snapshot is one time point
plus the set of features measured together then. Feature-level tokens (grid
cells or feature bits) produced impossible combinations and too-small
snapshots; the snapshot as the token fixed that. A snapshot's content is
generated as a set: its size first, then its members one at a time.

## Designs tried for stages 1-2

| design | stage 1 | stage 2 | outcome |
|---|---|---|---|
| u1 | M | one masked flow over (minute, content) tokens, minute first | best timing metrics, but loses co-observation on eICU (CoOb-MMD² 15.3 vs original 6.76) |
| u2 | M, then the bag of snapshot contents (no time) | the minutes of the given contents | the final design |
| u4, u4t, u4cp | M and feature-wise totals | contents dealt exactly from the totals, then minutes | totals hard to get right |
| u5, u5x | feature-wise totals (class model / masked flow over features) | minutes first, then contents dealt from the totals | P12: co-measured groups break (CoOb .111 vs .057) or patient regimes mix; over the time budget |
| u6, u6b | M, then the bag | the set of minutes from the bag's totals, then a matching of contents to minutes | no gain over u2 once a second training seed was run (eICU Pattern 3.14 -> 7.54), more parts, unstable across sampling seeds; dropped |

## Why u1 loses: diagnosis

On eICU (1024 test records, u1):

| context of the content predictor | pair-vector MMD² (x1e-4) |
|---|---|
| all revealed snapshots real | 1.0 |
| own rollout | 19-32 |
| own rollout, then 16 sweeps of re-masking 25% and redrawing | 51 |
| u2 own rollout | at the real-real floor |

The content predictor is calibrated on real contexts and drifts on its own
samples; redrawing makes it worse, so the cause is not "no second chance".
Context sensitivity (change of the predicted content when one revealed snapshot
is replaced): u2 falls like 1/n with the number n of revealed snapshots and
does not depend on time distance; u1 has the same far-field sensitivity but
2.2-2.5x more for temporal neighbours. Validation NLL of the whole pattern per
snapshot is lower for u2 on all datasets (eICU 8.78 vs 8.91, P12 10.84 vs
11.01, Activity 5.03 vs 5.34). Working theory for the paper: generation error =
learning error on real contexts + error of drawing dependent tokens in the same
step; composing contents first lowers both.

## Sampling schedule

Masked flows draw the tokens of one step independently. A slow start
(`max(1, floor(0.5 * #revealed))` tokens per step) keeps the first, least
informed draws sequential. P12 u1: CoOb-MMD² 59 -> 12.7. Drawing a snapshot's
members in parallel instead of one at a time: pair-vector MMD² 68.5 (all at
once), 16.6 (2 steps), 1.5 (4 steps), floor (one per step, 2x the time of a
4-step grid).

## Metrics

- CoOb was replaced by **CoOb-MMD²** (per-record co-observation vectors): the
  pooled CoOb scores a pooled-panel shuffle like a good model.
- The old Pattern-MMD² is driven by the realised record sizes: the same sample
  goes from 12.51 to 3.26 when its records are resampled to the test size
  histogram. It also measures the per-record feature mix. It was split into:
  - **Count-W1**: W1 of record sizes M and of per-feature counts.
  - **Placement-MMD²**: per feature, the shape of when it is measured (its mask
    on low time frequencies divided by its own count), generated records
    weighted to the real count distribution, mean over features. No bins.
- The original's evaluated M looks stable across sampling seeds only because
  its pattern stage loses about 2.2% of the drawn occasions (clamping to the
  window edges and minute collisions); 26% of its eICU records start at
  minute 0 (real 6%).
- Also computed: Set-Discr., Trans-MMD², Value-W1, Set-Corr., diversity
  (precision / recall / density / coverage), interpolation / next-step /
  extrapolation MSE, TSTR. TSTR does not separate models (eICU: all within
  0.5% of the train-on-real reference).

## Stage-wise checkpoints

Stages are trained jointly but over-fit at different times. The bag stage keeps
improving to about 18-20k steps; the minute stage over-fits from about 6-8k
(it memorises training records from their revealed minutes: with the bag
swapped, train NLL 4.98 vs val 5.82 at 20k). Each stage is therefore taken at
its own validation minimum. Training the bag longer fixed the deficit of a rare
regime on eICU (feature 1 at 0.78 of its real count at 8k, 1.05 after more bag
training); a training-t distribution matched to the sampling schedule did not
help (0.85).

## Value stage

Our jointly trained ValueFlow was undertrained (on real test patterns, Activity
Value-W1 .111 vs the original's .097). ValueFlow reads only (time, feature) of
the events, so the original ChronoFlow ValueFlow of the same training seed is
used unchanged. Activity Value-W1 .1169 -> .0927, eICU .0536 -> .0487.

## Other findings

- FlexTPP beats the real-real floor on Activity CoOb-MMD²: every Activity
  snapshot is one sensor, so the metric compares per-record sensor shares;
  FlexTPP's are near uniform and diffuse, and the test split happens to be more
  uniform than train (sensor 3: test .239, train .205, ours .199).
- Applying MDLM as is fails on this data; the paper should show the ladder from
  a plain MDLM baseline to Snapshot Flow.

## Status (2026-12-18)

- Final configuration: stage 1 at the bag validation minimum, stage 2 at the
  minute validation minimum, stage 3 = original ValueFlow of the same seed.
- Seed-12345 final checkpoints built for eICU and Activity; P12, MIMIC-III and
  MIMIC-IV being built. Seeds 12346 / 12347 trained for eICU, Activity, P12;
  MIMIC-III 12347 resumed after an unexplained stop.
- Open: 3-seed tables with 2-SE verdicts, baselines on the new metrics, MIMIC-IV,
  generation-time comparison, the MDLM baseline, the theory section, and the
  forecasting experiments the title promises.
