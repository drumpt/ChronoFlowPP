"""Rebuild MIMIC-III at true minute resolution from the raw v1.4 CSVs.

The shipped ``*_no_imputation.pkl`` carries a mask that is 1 on every
timestep with 96% of cells repeating the previous minute's value: it marks
"a value is available here", not "a measurement happened here". This script
goes back to CHARTEVENTS / LABEVENTS, which keep a CHARTTIME per measurement,
and writes values plus a real observation mask.

Cohort: adults (18-100 at ICU admission), first ICU stay per subject,
ICU LOS >= 2 days so the full 48h window is inside the stay.
Label: ADMISSIONS.HOSPITAL_EXPIRE_FLAG.

Outputs under ``--out``:
  mimic3_{split}_data_{0,1}.npy   (N, 2880, 28) float32 — MinMax(-1,1),
                                  0 where not observed, NOT forward-filled
  mimic3_{split}_mask_{0,1}.npy   (N, 2880, 28) uint8   — 1 = observed
  mimic3_{split}_label_{0,1}.npy  (N,) int64
  mimic3_{split}_static_{0,1}.npy (N, 3) float32 — age, gender, (unused)
  meta.json
"""
import argparse
import csv
import gzip
import json
import os
from array import array
from datetime import datetime

import numpy as np

WINDOW = 2880  # minutes (48h)

LAB_ORDER = ["ANION GAP", "ALBUMIN", "BICARBONATE", "BILIRUBIN", "CREATININE",
             "CHLORIDE", "GLUCOSE", "HEMATOCRIT", "HEMOGLOBIN", "LACTATE",
             "MAGNESIUM", "PHOSPHATE", "PLATELET", "POTASSIUM", "PTT",
             "INR", "PT", "SODIUM", "BUN", "WBC"]
VITAL_ORDER = ["HeartRate", "SysBP", "DiasBP", "MeanBP",
               "RespRate", "SpO2", "Glucose", "Temp"]
FEATURES = LAB_ORDER + VITAL_ORDER
FEAT_IDX = {f: i for i, f in enumerate(FEATURES)}

# Sanity ranges from mimic-code pivoted_vital.sql / labs_first_day.sql.
VITAL_RANGE = {"HeartRate": (0, 300), "SysBP": (0, 400), "DiasBP": (0, 300),
               "MeanBP": (0, 300), "RespRate": (0, 70), "SpO2": (0, 100),
               "Glucose": (0, float("inf")), "Temp": (10, 50)}
TEMP_F_ITEMS = {678, 223761}
LAB_MAX = {"ALBUMIN": 10, "ANION GAP": 10000, "BICARBONATE": 10000,
           "BILIRUBIN": 150, "CHLORIDE": 10000, "CREATININE": 150,
           "GLUCOSE": 10000, "HEMATOCRIT": 100, "HEMOGLOBIN": 50,
           "LACTATE": 50, "PLATELET": 10000, "POTASSIUM": 30, "PTT": 150,
           "INR": 50, "PT": 150, "SODIUM": 200, "BUN": 300, "WBC": 1000}


def parse_dt(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S") if s else None


def load_itemid_map(path):
    lab, vital = {}, {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            tgt = lab if row["source_table"] == "LABEVENTS" else vital
            tgt[int(row["itemid"])] = row["feature"]
    return lab, vital


def build_cohort(mimic_dir, min_los_days):
    patients = {}
    with gzip.open(f"{mimic_dir}/PATIENTS.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            patients[int(r["SUBJECT_ID"])] = (r["GENDER"], parse_dt(r["DOB"]))
    mort = {}
    with gzip.open(f"{mimic_dir}/ADMISSIONS.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            mort[int(r["HADM_ID"])] = int(r["HOSPITAL_EXPIRE_FLAG"])

    stays = []
    with gzip.open(f"{mimic_dir}/ICUSTAYS.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            stays.append((int(r["SUBJECT_ID"]), int(r["HADM_ID"]),
                          int(r["ICUSTAY_ID"]), parse_dt(r["INTIME"]),
                          float(r["LOS"] or 0)))
    first = {}
    for s in sorted(stays, key=lambda x: (x[0], x[3])):
        first.setdefault(s[0], s)

    cohort = {}          # icustay_id -> row index
    rows = []            # (icustay_id, hadm_id, intime, label, age, gender)
    for sid, (s, h, icu, intime, los) in sorted(first.items()):
        if h not in mort or intime is None:
            continue
        gender, dob = patients.get(s, (None, None))
        if dob is None:
            continue
        age = (intime - dob).days / 365.25
        if not (18 <= age <= 100):          # MIMIC shifts 89+ to ~300
            continue
        if los < min_los_days:
            continue
        cohort[icu] = len(rows)
        rows.append((icu, h, intime, mort[h], age,
                     1.0 if gender == "M" else 0.0))
    return cohort, rows


def scan_events(mimic_dir, cohort, rows, lab_map, vital_map, log_every):
    """Return parallel arrays of (row_idx, minute, feature_idx, value)."""
    idx_a, min_a, feat_a, val_a = array("i"), array("i"), array("b"), array("f")
    intime_by_row = [r[2] for r in rows]
    hadm_to_row = {r[1]: i for i, r in enumerate(rows)}

    def emit(row_idx, charttime, feature, value):
        delta = charttime - intime_by_row[row_idx]
        minute = int(delta.total_seconds() // 60)
        if not (0 <= minute < WINDOW):
            return
        idx_a.append(row_idx)
        min_a.append(minute)
        feat_a.append(FEAT_IDX[feature])
        val_a.append(value)

    # --- CHARTEVENTS (vitals) ---
    with gzip.open(f"{mimic_dir}/CHARTEVENTS.csv.gz", "rt") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        col = {c: i for i, c in enumerate(header)}
        c_icu, c_item = col["ICUSTAY_ID"], col["ITEMID"]
        c_time, c_num, c_err = col["CHARTTIME"], col["VALUENUM"], col.get("ERROR")
        for n, r in enumerate(reader):
            if log_every and n % log_every == 0:
                print(f"  CHARTEVENTS {n:,} rows, kept {len(idx_a):,}", flush=True)
            icu = r[c_icu]
            if not icu:
                continue
            row_idx = cohort.get(int(icu))
            if row_idx is None:
                continue
            feature = vital_map.get(int(r[c_item]))
            if feature is None:
                continue
            if c_err is not None and r[c_err] == "1":
                continue
            try:
                v = float(r[c_num])
            except ValueError:
                continue
            if feature == "Temp" and int(r[c_item]) in TEMP_F_ITEMS:
                if not (70 < v < 120):
                    continue
                v = (v - 32) / 1.8
            lo, hi = VITAL_RANGE[feature]
            if not (lo < v <= hi if feature == "SpO2" else lo < v < hi):
                continue
            t = parse_dt(r[c_time])
            if t is not None:
                emit(row_idx, t, feature, v)

    print(f"  CHARTEVENTS done: {len(idx_a):,} events", flush=True)

    # --- LABEVENTS ---
    with gzip.open(f"{mimic_dir}/LABEVENTS.csv.gz", "rt") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        col = {c: i for i, c in enumerate(header)}
        c_hadm, c_item = col["HADM_ID"], col["ITEMID"]
        c_time, c_num = col["CHARTTIME"], col["VALUENUM"]
        for r in reader:
            hadm = r[c_hadm]
            if not hadm:
                continue
            row_idx = hadm_to_row.get(int(hadm))
            if row_idx is None:
                continue
            feature = lab_map.get(int(r[c_item]))
            if feature is None:
                continue
            try:
                v = float(r[c_num])
            except ValueError:
                continue
            cap = LAB_MAX.get(feature)
            if v < 0 or (cap is not None and v > cap):
                continue
            t = parse_dt(r[c_time])
            if t is not None:
                emit(row_idx, t, feature, v)

    print(f"  + LABEVENTS: {len(idx_a):,} events total", flush=True)
    return (np.frombuffer(idx_a, dtype=np.int32).copy(),
            np.frombuffer(min_a, dtype=np.int32).copy(),
            np.frombuffer(feat_a, dtype=np.int8).copy(),
            np.frombuffer(val_a, dtype=np.float32).copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic_dir",
                    default="/home/andy/hdd/datasets/mimiciii/physionet.org/files/mimiciii/1.4")
    ap.add_argument("--itemid_map", default="data/mimic3_itemid_map.csv")
    ap.add_argument("--out", default="data/datasets/mimic3/min")
    ap.add_argument("--min_los_days", type=float, default=2.0)
    ap.add_argument("--val_frac", type=float, default=0.16)
    ap.add_argument("--test_frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=20_000_000)
    args = ap.parse_args()

    lab_map, vital_map = load_itemid_map(args.itemid_map)
    print(f"itemid map: {len(lab_map)} lab + {len(vital_map)} chart", flush=True)

    cohort, rows = build_cohort(args.mimic_dir, args.min_los_days)
    labels = np.array([r[3] for r in rows], dtype=np.int64)
    static = np.array([[r[4], r[5]] for r in rows], dtype=np.float32)
    print(f"cohort: {len(rows)} stays, {int(labels.sum())} deaths "
          f"({labels.mean()*100:.1f}%)", flush=True)

    ev_idx, ev_min, ev_feat, ev_val = scan_events(
        args.mimic_dir, cohort, rows, lab_map, vital_map, args.log_every)

    # Drop stays with nothing measured in the window: they train on an all-zero
    # grid, force M to be clamped to 1, and make every such stay hash-identical
    # across splits.
    seen = np.zeros(len(rows), dtype=bool)
    seen[ev_idx] = True
    if not seen.all():
        remap = -np.ones(len(rows), dtype=np.int64)
        remap[seen] = np.arange(int(seen.sum()))
        print(f"dropping {int((~seen).sum())} stays with no observation "
              f"in the window ({(~seen).mean()*100:.2f}%)", flush=True)
        ev_idx = remap[ev_idx].astype(np.int32)
        labels = labels[seen]
        static = static[seen]
        rows = [r for r, k in zip(rows, seen) if k]

    # Split by patient, stratified.
    rng = np.random.default_rng(args.seed)
    split = np.empty(len(rows), dtype=object)
    for cls in (0, 1):
        ids = np.flatnonzero(labels == cls)
        rng.shuffle(ids)
        n_test = int(round(len(ids) * args.test_frac))
        n_val = int(round(len(ids) * args.val_frac))
        split[ids[:n_test]] = "test"
        split[ids[n_test:n_test + n_val]] = "val"
        split[ids[n_test + n_val:]] = "train"

    # MinMax(-1,1) per feature on observed train values (0.1/99.9 pct clip).
    is_train_row = np.isin(ev_idx, np.flatnonzero(split == "train"))
    lo = np.zeros(len(FEATURES), np.float32)
    hi = np.ones(len(FEATURES), np.float32)
    for j in range(len(FEATURES)):
        sel = (ev_feat == j) & is_train_row
        vals = ev_val[sel]
        if vals.size:
            lo[j], hi[j] = np.percentile(vals, 0.1), np.percentile(vals, 99.9)
            if hi[j] <= lo[j]:
                hi[j] = lo[j] + 1.0
    del is_train_row

    os.makedirs(args.out, exist_ok=True)
    counts = {}
    for name in ("train", "val", "test"):
        for cls in (0, 1):
            sel_rows = np.flatnonzero((split == name) & (labels == cls))
            remap = -np.ones(len(rows), dtype=np.int64)
            remap[sel_rows] = np.arange(len(sel_rows))
            take = remap[ev_idx] >= 0
            r = remap[ev_idx[take]]
            m = ev_min[take]
            f = ev_feat[take].astype(np.int64)
            v = ev_val[take]
            v = np.clip(v, lo[f], hi[f])
            v = 2.0 * (v - lo[f]) / (hi[f] - lo[f]) - 1.0

            vals = np.zeros((len(sel_rows), WINDOW, len(FEATURES)), np.float32)
            mask = np.zeros((len(sel_rows), WINDOW, len(FEATURES)), np.uint8)
            vals[r, m, f] = v          # last write wins within a minute
            mask[r, m, f] = 1
            np.save(f"{args.out}/mimic3_{name}_data_{cls}.npy", vals)
            np.save(f"{args.out}/mimic3_{name}_mask_{cls}.npy", mask)
            np.save(f"{args.out}/mimic3_{name}_label_{cls}.npy", labels[sel_rows])
            np.save(f"{args.out}/mimic3_{name}_static_{cls}.npy", static[sel_rows])
            counts[f"{name}/{cls}"] = len(sel_rows)
            print(f"  {name}/{cls}: {len(sel_rows)} stays, "
                  f"{int(mask.sum())} observations", flush=True)
            del vals, mask

    json.dump({"features": FEATURES, "window": WINDOW,
               "minmax_lo": lo.tolist(), "minmax_hi": hi.tolist(),
               "cohort": {"first_icu_stay_per_subject": True,
                          "age_range": [18, 100],
                          "min_los_days": args.min_los_days,
                          "label": "ADMISSIONS.HOSPITAL_EXPIRE_FLAG"},
               "static_columns": ["age_years", "gender_is_male"],
               "itemid_map": args.itemid_map,
               "forward_filled": False,
               "counts": counts},
              open(f"{args.out}/meta.json", "w"), indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
