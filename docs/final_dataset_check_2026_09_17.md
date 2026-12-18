# Final dataset checklist (train split unless noted)

## eicu  (`data/datasets/eicu/min`)
**A. files**
| split | N | T x F | data | mask dtype/values | label rate / _0_1 order | NaN/inf |
|---|---|---|---|---|---|---|
| train | 15163 | 1440x11 | float32 | uint8 [0, 1] shape_ok=True | 0.089 order_ok=True | NaN=0 inf=0 |
| val | 3790 | 1440x11 | float32 | uint8 [0, 1] shape_ok=True | 0.089 order_ok=True | NaN=0 inf=0 |
| test | 4739 | 1440x11 | float32 | uint8 [0, 1] shape_ok=True | 0.089 order_ok=True | NaN=0 inf=0 |
- A3 cross-split duplicate rows: train∩val=0, train∩test=0, val∩test=0
- A7 static-looking names among features: none; static file: n/a
- B7/B8 [train] leak (mask0&data≠0) = 0; observed zeros = 16645 (0.80% of observed); B9 zero-obs patients = 0
- B7/B8 [val] leak (mask0&data≠0) = 0; observed zeros = 4286 (0.81% of observed); B9 zero-obs patients = 0
- B7/B8 [test] leak (mask0&data≠0) = 0; observed zeros = 4972 (0.78% of observed); B9 zero-obs patients = 0
- C11 stored range [-1.000, 1.000] (MinMax lo/hi in meta: yes); C16 test values outside train range: 0; outlier filter in meta: True
- C13/C14 features with >5% at a boundary (real ceilings): ['O2 Saturation=25%', 'FiO2=15%', 'GCS Total=55%']; tiny-std features: none
- D17 obs rate first 60 steps 1.598% vs rest 0.833%; D20 patients with obs at t=0: 6.3%
- D18 occasion times on multiples of 60: 1.71% (uniform 1.67%), of 5: 19.4% (uniform 20%) → NO grid quantization
- D19 gaps: median 30, exactly 60: 20.6%, 15/30/120: 18.0/8.5/1.7%
- carry-forward: adjacent-step identical observed cells overall 0.15%, within first 60 steps 0.34%; highest per-feature repeat rate: GCS Total=84%, FiO2=44%, O2 Saturation=39%
- E22 occasions/pt mean 34.4 p99 99 max 138; events/pt mean 137.0 p99 438 max 670
- E23 cap 384/672: 0.00% / 0.00% of patients over; E24 monitor streams (occ > T/2): 0; E25 features/occasion 3.98, singleton 23.4%
- hour cache: T=24, mask == any(minute mask in block): True, leak: 0, empty hour-cells 63.5% (no ffill), N=15163

## mimic3  (`data/datasets/mimic3/min`)
**A. files**
| split | N | T x F | data | mask dtype/values | label rate / _0_1 order | NaN/inf |
|---|---|---|---|---|---|---|
| train | 12285 | 2880x28 | float32 | uint8 [0, 1] shape_ok=True | 0.131 order_ok=True | NaN=0 inf=0 |
| val | 3072 | 2880x28 | float32 | uint8 [0, 1] shape_ok=True | 0.132 order_ok=True | NaN=0 inf=0 |
| test | 3845 | 2880x28 | float32 | uint8 [0, 1] shape_ok=True | 0.131 order_ok=True | NaN=0 inf=0 |
- A3 cross-split duplicate rows: train∩val=0, train∩test=0, val∩test=0
- A7 static-looking names among features: none; static file: ['age_years', 'gender_is_male']
- B7/B8 [train] leak (mask0&data≠0) = 0; observed zeros = 35038 (0.63% of observed); B9 zero-obs patients = 0
- B7/B8 [val] leak (mask0&data≠0) = 0; observed zeros = 8685 (0.61% of observed); B9 zero-obs patients = 0
- B7/B8 [test] leak (mask0&data≠0) = 0; observed zeros = 10154 (0.60% of observed); B9 zero-obs patients = 0
- C11 stored range [-1.000, 1.000] (MinMax lo/hi in meta: yes); C16 test values outside train range: 0; outlier filter in meta: True
- C13/C14 features with >5% at a boundary (real ceilings): ['SpO2=27%']; tiny-std features: none
- D17 obs rate first 60 steps 0.716% vs rest 0.558%; D20 patients with obs at t=0: 4.9%
- D18 occasion times on multiples of 60: 1.66% (uniform 1.67%), of 5: 20.2% (uniform 20%) → NO grid quantization
- D19 gaps: median 30, exactly 60: 34.4%, 15/30/120: 8.5/7.6/0.8%
- carry-forward: adjacent-step identical observed cells overall 1.17%, within first 60 steps 0.56%; highest per-feature repeat rate: SpO2=42%, CREATININE=29%, INR=29%
- E22 occasions/pt mean 79.2 p99 141 max 2868; events/pt mean 452.9 p99 806 max 16527
- E23 cap 256/1024: 0.15% / 0.20% of patients over; E24 monitor streams (occ > T/2): 19; E25 features/occasion 5.72, singleton 9.1%
- hour cache: T=48, mask == any(minute mask in block): True, leak: 0, empty hour-cells 73.5% (no ffill), N=12285

## mimic4  (`data/datasets/mimic4/min`)
**A. files**
| split | N | T x F | data | mask dtype/values | label rate / _0_1 order | NaN/inf |
|---|---|---|---|---|---|---|
| train | 15852 | 2880x28 | float32 | uint8 [0, 1] shape_ok=True | 0.129 order_ok=True | NaN=0 inf=0 |
| val | 3964 | 2880x28 | float32 | uint8 [0, 1] shape_ok=True | 0.129 order_ok=True | NaN=0 inf=0 |
| test | 4955 | 2880x28 | float32 | uint8 [0, 1] shape_ok=True | 0.129 order_ok=True | NaN=0 inf=0 |
- A3 cross-split duplicate rows: train∩val=0, train∩test=0, val∩test=0
- A7 static-looking names among features: none; static file: ['age_years', 'gender_is_male']
- B7/B8 [train] leak (mask0&data≠0) = 0; observed zeros = 47990 (0.72% of observed); B9 zero-obs patients = 0
- B7/B8 [val] leak (mask0&data≠0) = 0; observed zeros = 11918 (0.71% of observed); B9 zero-obs patients = 0
- B7/B8 [test] leak (mask0&data≠0) = 0; observed zeros = 14949 (0.71% of observed); B9 zero-obs patients = 0
- C11 stored range [-1.000, 1.000] (MinMax lo/hi in meta: yes); C16 test values outside train range: 0; outlier filter in meta: True
- C13/C14 features with >5% at a boundary (real ceilings): ['SpO2=22%']; tiny-std features: none
- D17 obs rate first 60 steps 0.962% vs rest 0.515%; D20 patients with obs at t=0: 9.1%
- D18 occasion times on multiples of 60: 1.95% (uniform 1.67%), of 5: 21.2% (uniform 20%) → NO grid quantization
- D19 gaps: median 30, exactly 60: 25.2%, 15/30/120: 3.9/2.6/0.2%
- carry-forward: adjacent-step identical observed cells overall 0.23%, within first 60 steps 0.66%; highest per-feature repeat rate: SpO2=36%, INR=34%, CREATININE=29%
- E22 occasions/pt mean 86.2 p99 159 max 423; events/pt mean 422.5 p99 756 max 2099
- E23 cap 256/1024: 0.06% / 0.11% of patients over; E24 monitor streams (occ > T/2): 0; E25 features/occasion 4.90, singleton 9.4%
- hour cache: T=48, mask == any(minute mask in block): True, leak: 0, empty hour-cells 73.0% (no ffill), N=15852

## physionet12  (`data/datasets/physionet12/min`)
**A. files**
| split | N | T x F | data | mask dtype/values | label rate / _0_1 order | NaN/inf |
|---|---|---|---|---|---|---|
| train | 7672 | 2880x35 | float32 | uint8 [0, 1] shape_ok=True | 0.142 order_ok=True | NaN=0 inf=0 |
| val | 1918 | 2880x35 | float32 | uint8 [0, 1] shape_ok=True | 0.142 order_ok=True | NaN=0 inf=0 |
| test | 2397 | 2880x35 | float32 | uint8 [0, 1] shape_ok=True | 0.142 order_ok=True | NaN=0 inf=0 |
- A3 cross-split duplicate rows: train∩val=0, train∩test=0, val∩test=0
- A7 static-looking names among features: none; static file: ['Age', 'Gender', 'Height', 'ICUType', 'Weight']
- B7/B8 [train] leak (mask0&data≠0) = 0; observed zeros = 19626 (0.65% of observed); B9 zero-obs patients = 0
- B7/B8 [val] leak (mask0&data≠0) = 0; observed zeros = 4966 (0.66% of observed); B9 zero-obs patients = 0
- B7/B8 [test] leak (mask0&data≠0) = 0; observed zeros = 6015 (0.64% of observed); B9 zero-obs patients = 0
- C11 stored range [-1.000, 1.000] (MinMax lo/hi in meta: yes); C16 test values outside train range: 0; outlier filter in meta: True
- C13/C14 features with >5% at a boundary (real ceilings): ['FiO2=11%', 'GCS=42%', 'TroponinI=6%']; tiny-std features: none
- D17 obs rate first 60 steps 0.408% vs rest 0.391%; D20 patients with obs at t=0: 2.2%
- D18 occasion times on multiples of 60: 1.64% (uniform 1.67%), of 5: 20.4% (uniform 20%) → NO grid quantization
- D19 gaps: median 31, exactly 60: 35.9%, 15/30/120: 11.6/10.5/1.2%
- carry-forward: adjacent-step identical observed cells overall 0.01%, within first 60 steps 0.00%; highest per-feature repeat rate: GCS=74%, FiO2=73%, SaO2=35%
- E22 occasions/pt mean 73.7 p99 137 max 202; events/pt mean 394.8 p99 714 max 1314
- E23 cap 256/1024: 0.00% / 0.03% of patients over; E24 monitor streams (occ > T/2): 0; E25 features/occasion 5.35, singleton 8.4%
- hour cache: T=48, mask == any(minute mask in block): True, leak: 0, empty hour-cells 80.5% (no ffill), N=7672

## activity  (`data/datasets/activity`)
- [train] N=2860 T=228 F=12 NaN=0 mask values=[0, 1] leak=0 observed zeros=0 empty windows=0 occasions/window 68.9 [49,75] events 207
- [val] N=471 T=228 F=12 NaN=0 mask values=[0, 1] leak=0 observed zeros=0 empty windows=0 occasions/window 68.8 [50,74] events 206
- [test] N=478 T=228 F=12 NaN=0 mask values=[0, 1] leak=0 observed zeros=0 empty windows=0 occasions/window 68.5 [49,75] events 206
- A3 duplicate rows: train∩val=0 train∩test=0 val∩test=0
- window-overlap leak (20-occasion value subsequences in >1 split): 0 of 36977
- carry-forward: adjacent-tick identical observed cells 0.00%; values raw metres range [-2.12, 5.71]; hour cache: n/a (10 ms ticks)
