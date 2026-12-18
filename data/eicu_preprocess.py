"""Rebuild eICU at true minute resolution from the eICU_Benchmark_updated dump.

The shipped ``data/datasets/eicu/min`` is ``data/datasets/eicu/hour`` repeated
60x, so every observation sits on an hour boundary and the minute axis carries
no information. This script goes back to the per-patient long-format CSVs in
``no_bin_data/<patientunitstayid>/{nc,lab}.csv``, which keep ``itemoffset`` in
minutes, and writes:

  eicu_{split}_data_{0,1}.npy   (N, 1440, 11) float32 — MinMax(-1,1) values,
                                0 where not observed. NOT forward-filled.
  eicu_{split}_mask_{0,1}.npy   (N, 1440, 11) uint8   — 1 = observed
  eicu_{split}_label_{0,1}.npy  (N,) int64

Unlike every other loader in this repo the mask is kept as a first-class
array instead of being re-derived downstream with change detection.
"""
import argparse
import csv
import json
import os

import numpy as np

# config.Config.dec_num from eICU_Benchmark_updated (11 dims).
# Body temperature above this is Fahrenheit (no human is 50 C); see read_events.
TEMP_F_THRESHOLD = 50.0

FEATURES = [
    "Heart Rate",
    "MAP (mmHg)",
    "Invasive BP Diastolic",
    "Invasive BP Systolic",
    "O2 Saturation",
    "Respiratory Rate",
    "Temperature (C)",
    "glucose",
    "FiO2",
    "pH",
    "GCS Total",
]
FEAT_IDX = {name: i for i, name in enumerate(FEATURES)}

# Plausibility bounds (inclusive), same spirit as data/physionet12_preprocess.py:
# wide enough to keep clinical extremes, tight enough to drop sentinels and
# unit/typo junk (raw eICU2 has HR/RR/SpO2 = 0, IBP diastolic = -50 / 805,
# systolic = 1119, Temp = -17.8 / 56705, FiO2 = 0 / 4000, pH = 731.8).
PLAUSIBLE = {
    "Heart Rate": (10, 300),
    "MAP (mmHg)": (20, 250),
    "Invasive BP Diastolic": (10, 200),
    "Invasive BP Systolic": (30, 300),
    "O2 Saturation": (20, 100),
    "Respiratory Rate": (1, 80),
    "Temperature (C)": (25, 45),
    "glucose": (10, 1500),
    "FiO2": (21, 100),        # percent; fractions (0.21-1.0) are rescaled first,
                              # 2-20 are O2 flow rates (L/min) charted as FiO2 -> dropped
    "pH": (6.5, 8.0),
    "GCS Total": (3, 15),
}


def read_pats(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return rows[0] if rows else None


def keep_patient(row):
    """Filters from utils.filter_mortality_data (gender, discharge status, LOS)."""
    try:
        gender = float(row["gender"])
        status = row["hospitaldischargestatus"].strip()
        unit_offset = float(row["unitdischargeoffset"])
    except (KeyError, ValueError, AttributeError):
        return None
    if gender == 0:
        return None
    if status in ("", "nan", "2", "2.0"):
        return None
    if unit_offset / 1440.0 < 2:
        return None
    return int(float(status))


def read_events(patient_dir, window):
    """Return (minute_idx, feature_idx, value, n_implausible) for observations in [0, window)."""
    times, feats, vals = [], [], []
    dropped = 0
    for fname in ("nc.csv", "lab.csv"):
        path = os.path.join(patient_dir, fname)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                continue
            for row in reader:
                if len(row) < 4:
                    continue
                name = row[2]
                fi = FEAT_IDX.get(name)
                if fi is None:
                    continue
                try:
                    offset = int(float(row[1]))
                    value = float(row[3])
                except ValueError:
                    continue
                # itemoffset is minutes from ICU admission: negative = recorded
                # before admission (ED etc.), 0 = the admission minute itself.
                # Keep [0, window): the admission-minute observations are part
                # of the stay (the first 30 min are the densest part of the
                # record), and minute `window` is the start of the next day.
                if not (0 <= offset < window):
                    continue
                if not np.isfinite(value):
                    continue
                if name == "Temperature (C)" and value > TEMP_F_THRESHOLD:
                    # eICU mixes units: 0.4% of temperatures come in Fahrenheit
                    # (97-99) alongside Celsius (36-38). Left as-is they set the
                    # 99.9th percentile to ~99, which squeezed every Celsius
                    # reading into 7% of the MinMax range.
                    value = (value - 32.0) * 5.0 / 9.0
                if name == "FiO2" and 0.21 <= value <= 1.0:
                    value *= 100.0   # charted as a fraction instead of percent
                lo, hi = PLAUSIBLE[name]
                if not (lo <= value <= hi):
                    dropped += 1
                    continue
                times.append(offset)
                feats.append(fi)
                vals.append(value)
    return times, feats, vals, dropped


def build(root, window, min_events):
    patients = sorted(os.listdir(root))
    records = []
    skipped = {"no_pats": 0, "filtered": 0, "too_few_events": 0}
    n_dropped = n_events = 0
    for n, pid in enumerate(patients):
        pdir = os.path.join(root, pid)
        ppath = os.path.join(pdir, "pats.csv")
        if not os.path.exists(ppath):
            skipped["no_pats"] += 1
            continue
        prow = read_pats(ppath)
        if prow is None:
            skipped["no_pats"] += 1
            continue
        label = keep_patient(prow)
        if label is None:
            skipped["filtered"] += 1
            continue
        t, f, v, dropped = read_events(pdir, window)
        n_dropped += dropped
        n_events += len(t)
        if len(t) < min_events:
            skipped["too_few_events"] += 1
            continue
        records.append((pid, label, np.asarray(t, np.int32),
                        np.asarray(f, np.int32), np.asarray(v, np.float32)))
        if (n + 1) % 5000 == 0:
            print(f"  scanned {n+1}/{len(patients)}, kept {len(records)}", flush=True)
    print(f"  implausible values dropped: {n_dropped} "
          f"({n_dropped / max(n_dropped + n_events, 1) * 100:.3f}% of in-window observations)", flush=True)
    return records, skipped


def to_grids(records, window):
    """Last-value-wins per (minute, feature). Values stay raw here."""
    n = len(records)
    vals = np.zeros((n, window, len(FEATURES)), np.float32)
    mask = np.zeros((n, window, len(FEATURES)), np.uint8)
    labels = np.zeros(n, np.int64)
    for i, (_pid, label, t, f, v) in enumerate(records):
        vals[i, t, f] = v
        mask[i, t, f] = 1
        labels[i] = label
    return vals, mask, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/andy/hdd/eICU_Benchmark_updated/no_bin_data")
    ap.add_argument("--out", default="data/datasets/eicu/min")
    ap.add_argument("--window", type=int, default=1440)
    ap.add_argument("--min_events", type=int, default=1)
    ap.add_argument("--val_frac", type=float, default=0.16)
    ap.add_argument("--test_frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=36)
    args = ap.parse_args()

    print(f"scanning {args.root} ...", flush=True)
    records, skipped = build(args.root, args.window, args.min_events)
    print(f"kept {len(records)} patients; skipped {skipped}", flush=True)

    vals, mask, labels = to_grids(records, args.window)
    pids = np.asarray([r[0] for r in records])
    print(f"grids: {vals.shape}  observed cells={int(mask.sum())} "
          f"({mask.mean()*100:.4f}%)  positives={int(labels.sum())}", flush=True)

    # Patient-level stratified split.
    rng = np.random.default_rng(args.seed)
    split = np.empty(len(labels), dtype=object)
    for cls in (0, 1):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * args.test_frac))
        n_val = int(round(len(idx) * args.val_frac))
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_val]] = "val"
        split[idx[n_test + n_val:]] = "train"

    # MinMax(-1,1) per feature, fit on observed train cells only.
    tr = split == "train"
    lo = np.zeros(len(FEATURES), np.float32)
    hi = np.zeros(len(FEATURES), np.float32)
    for j in range(len(FEATURES)):
        obs = vals[tr, :, j][mask[tr, :, j] == 1]
        if obs.size == 0:
            lo[j], hi[j] = 0.0, 1.0
            continue
        lo[j], hi[j] = np.percentile(obs, 0.1), np.percentile(obs, 99.9)
        if hi[j] <= lo[j]:
            hi[j] = lo[j] + 1.0
    scaled = np.zeros_like(vals)
    for j in range(len(FEATURES)):
        v = np.clip(vals[:, :, j], lo[j], hi[j])
        v = 2.0 * (v - lo[j]) / (hi[j] - lo[j]) - 1.0
        scaled[:, :, j] = np.where(mask[:, :, j] == 1, v, 0.0)

    os.makedirs(args.out, exist_ok=True)
    for name in ("train", "val", "test"):
        for cls in (0, 1):
            sel = (split == name) & (labels == cls)
            np.save(f"{args.out}/eicu_{name}_data_{cls}.npy", scaled[sel])
            np.save(f"{args.out}/eicu_{name}_mask_{cls}.npy", mask[sel])
            np.save(f"{args.out}/eicu_{name}_label_{cls}.npy", labels[sel])
            # patientunitstayid per row, so cohorts from different dumps can be compared
            np.save(f"{args.out}/eicu_{name}_pid_{cls}.npy", pids[sel])
            print(f"  {name}/{cls}: {int(sel.sum())} patients", flush=True)

    meta = {
        "features": FEATURES,
        "window": args.window,
        "minmax_lo": lo.tolist(),
        "minmax_hi": hi.tolist(),
        "plausible_ranges": PLAUSIBLE,
        "source": args.root,
        "forward_filled": False,
        "note": "mask is authoritative; values are 0 where mask==0",
    }
    with open(f"{args.out}/meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
