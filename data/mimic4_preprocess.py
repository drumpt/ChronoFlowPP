"""Rebuild MIMIC-IV (v1.0 flat-CSV dump) with the MIMIC-III true recipe.

Same cohort, features, ranges, window and output layout as
data/mimic3_preprocess.py so the two datasets are directly comparable:

  cohort   adults (18-100 at ICU admission), first ICU stay per subject,
           ICU LOS >= 2 days; label = ADMISSIONS.HOSPITAL_EXPIRE_FLAG
  t = 0    ICU INTIME, window [0, 2880) minutes
  features the 28 of data/mimic3_itemid_map.csv (20 labs + 8 vitals). The
           lab itemids are shared between MIMIC-III and MIMIC-IV and the
           MetaVision chart itemids are the only ones MIMIC-IV uses, so the
           map is reused verbatim (CareVue ids simply never match).
  values   MinMax(-1,1) on train observed cells (0.1/99.9 pct clip), 0 where
           not observed, NOT forward-filled; last write wins within a minute.

MIMIC-IV specifics: files are uncompressed UPPERCASE ``*.csv`` under
``--mimic_dir``; ICUSTAYS has STAY_ID (not ICUSTAY_ID); PATIENTS has no DOB,
age = ANCHOR_AGE + (INTIME.year - ANCHOR_YEAR); CHARTEVENTS has no ERROR
column. This replaces the admission-level build (data/mimic4_admission_preprocess.py:
hospital admissions, inputevents/labs/outputs, 30-min infusion pseudo-events).

Outputs under ``--out``: mimic4_{split}_{data,mask,label,static,pid}_{0,1}.npy + meta.json
"""
import argparse
import csv
import json
import os
from array import array
from datetime import datetime

import numpy as np

from data.mimic3_preprocess import (FEATURES, FEAT_IDX, LAB_MAX, TEMP_F_ITEMS, VITAL_RANGE,
                                    WINDOW, load_itemid_map)


def parse_dt(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S") if s else None


def build_cohort(mimic_dir, min_los_days):
    patients = {}
    with open(f"{mimic_dir}/PATIENTS.csv") as fh:
        for r in csv.DictReader(fh):
            patients[int(r["SUBJECT_ID"])] = (r["GENDER"], int(r["ANCHOR_AGE"]), int(r["ANCHOR_YEAR"]))
    mort = {}
    with open(f"{mimic_dir}/ADMISSIONS.csv") as fh:
        for r in csv.DictReader(fh):
            mort[int(r["HADM_ID"])] = int(r["HOSPITAL_EXPIRE_FLAG"])

    stays = []
    with open(f"{mimic_dir}/ICUSTAYS.csv") as fh:
        for r in csv.DictReader(fh):
            stays.append((int(r["SUBJECT_ID"]), int(r["HADM_ID"]), int(r["STAY_ID"]),
                          parse_dt(r["INTIME"]), float(r["LOS"] or 0)))
    first = {}
    for s in sorted(stays, key=lambda x: (x[0], x[3])):
        first.setdefault(s[0], s)

    cohort, rows = {}, []          # stay_id -> row index; (stay_id, hadm_id, intime, label, age, gender)
    for sid, (s, h, stay, intime, los) in sorted(first.items()):
        if h not in mort or intime is None or s not in patients:
            continue
        gender, anchor_age, anchor_year = patients[s]
        age = anchor_age + (intime.year - anchor_year)
        if not (18 <= age <= 100):          # 89+ are shifted to 91 in MIMIC-IV
            continue
        if los < min_los_days:
            continue
        cohort[stay] = len(rows)
        rows.append((stay, h, intime, mort[h], age, 1.0 if gender == "M" else 0.0))
    return cohort, rows


def scan_events(mimic_dir, cohort, rows, lab_map, vital_map, log_every):
    """Return parallel arrays of (row_idx, minute, feature_idx, value)."""
    idx_a, min_a, feat_a, val_a = array("i"), array("i"), array("b"), array("f")
    intime_by_row = [r[2] for r in rows]
    hadm_to_row = {r[1]: i for i, r in enumerate(rows)}

    def emit(row_idx, charttime, feature, value):
        minute = int((charttime - intime_by_row[row_idx]).total_seconds() // 60)
        if not (0 <= minute < WINDOW):
            return
        idx_a.append(row_idx); min_a.append(minute); feat_a.append(FEAT_IDX[feature]); val_a.append(value)

    with open(f"{mimic_dir}/CHARTEVENTS.csv", encoding="latin-1") as fh:   # free-text VALUE has non-UTF-8 and NUL bytes
        reader = csv.reader(line.replace("\0", "") for line in fh)
        col = {c: i for i, c in enumerate(next(reader))}
        c_stay, c_item, c_time, c_num = col["STAY_ID"], col["ITEMID"], col["CHARTTIME"], col["VALUENUM"]
        n_bad = 0
        for n, r in enumerate(reader):
            if log_every and n % log_every == 0:
                print(f"  CHARTEVENTS {n:,} rows, kept {len(idx_a):,}, malformed {n_bad:,}", flush=True)
            try:
                stay = r[c_stay]
                if not stay:
                    continue
                row_idx = cohort.get(int(float(stay)))
                if row_idx is None:
                    continue
                item = int(r[c_item])
                feature = vital_map.get(item)
                if feature is None:
                    continue
                v = float(r[c_num])
                t = parse_dt(r[c_time])
            except (ValueError, IndexError):     # rows broken by stray quotes / NULs in free-text VALUE
                n_bad += 1
                continue
            if feature == "Temp" and item in TEMP_F_ITEMS:
                if not (70 < v < 120):
                    continue
                v = (v - 32) / 1.8
            lo, hi = VITAL_RANGE[feature]
            if not (lo < v <= hi if feature == "SpO2" else lo < v < hi):
                continue
            if t is not None:
                emit(row_idx, t, feature, v)
    print(f"  CHARTEVENTS done: {len(idx_a):,} events ({n_bad:,} malformed rows skipped)", flush=True)

    with open(f"{mimic_dir}/LABEVENTS.csv", encoding="latin-1") as fh:
        reader = csv.reader(line.replace("\0", "") for line in fh)
        col = {c: i for i, c in enumerate(next(reader))}
        c_hadm, c_item, c_time, c_num = col["HADM_ID"], col["ITEMID"], col["CHARTTIME"], col["VALUENUM"]
        for r in reader:
            try:
                hadm = r[c_hadm]
                if not hadm:
                    continue
                row_idx = hadm_to_row.get(int(float(hadm)))
                if row_idx is None:
                    continue
                feature = lab_map.get(int(r[c_item]))
                if feature is None:
                    continue
                v = float(r[c_num])
                t = parse_dt(r[c_time])
            except (ValueError, IndexError):
                continue
            cap = LAB_MAX.get(feature)
            if v < 0 or (cap is not None and v > cap):
                continue
            if t is not None:
                emit(row_idx, t, feature, v)
    print(f"  + LABEVENTS: {len(idx_a):,} events total", flush=True)
    return (np.frombuffer(idx_a, dtype=np.int32).copy(), np.frombuffer(min_a, dtype=np.int32).copy(),
            np.frombuffer(feat_a, dtype=np.int8).copy(), np.frombuffer(val_a, dtype=np.float32).copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic_dir", default="/nfs/thena/shared/MIMIC4")
    ap.add_argument("--itemid_map", default="data/mimic3_itemid_map.csv")
    ap.add_argument("--out", default="data/datasets/mimic4/min")
    ap.add_argument("--min_los_days", type=float, default=2.0)
    ap.add_argument("--val_frac", type=float, default=0.16)
    ap.add_argument("--test_frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=20_000_000)
    args = ap.parse_args()

    lab_map, vital_map = load_itemid_map(args.itemid_map)
    cohort, rows = build_cohort(args.mimic_dir, args.min_los_days)
    labels = np.array([r[3] for r in rows], dtype=np.int64)
    static = np.array([[r[4], r[5]] for r in rows], dtype=np.float32)
    pids = np.array([r[0] for r in rows], dtype=np.int64)
    print(f"cohort: {len(rows)} stays, {int(labels.sum())} deaths ({labels.mean() * 100:.1f}%)", flush=True)

    ev_idx, ev_min, ev_feat, ev_val = scan_events(args.mimic_dir, cohort, rows, lab_map, vital_map, args.log_every)

    seen = np.zeros(len(rows), dtype=bool); seen[ev_idx] = True
    if not seen.all():
        remap = -np.ones(len(rows), dtype=np.int64); remap[seen] = np.arange(int(seen.sum()))
        print(f"dropping {int((~seen).sum())} stays with no observation in the window ({(~seen).mean() * 100:.2f}%)", flush=True)
        ev_idx = remap[ev_idx].astype(np.int32)
        labels, static, pids = labels[seen], static[seen], pids[seen]
        rows = [r for r, k in zip(rows, seen) if k]

    rng = np.random.default_rng(args.seed)
    split = np.empty(len(rows), dtype=object)
    for cls in (0, 1):
        ids = np.flatnonzero(labels == cls); rng.shuffle(ids)
        n_test = int(round(len(ids) * args.test_frac)); n_val = int(round(len(ids) * args.val_frac))
        split[ids[:n_test]] = "test"; split[ids[n_test:n_test + n_val]] = "val"; split[ids[n_test + n_val:]] = "train"

    is_train_row = np.isin(ev_idx, np.flatnonzero(split == "train"))
    lo = np.zeros(len(FEATURES), np.float32); hi = np.ones(len(FEATURES), np.float32)
    for j in range(len(FEATURES)):
        vals = ev_val[(ev_feat == j) & is_train_row]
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
            remap = -np.ones(len(rows), dtype=np.int64); remap[sel_rows] = np.arange(len(sel_rows))
            take = remap[ev_idx] >= 0
            r, m, f, v = remap[ev_idx[take]], ev_min[take], ev_feat[take].astype(np.int64), ev_val[take]
            v = np.clip(v, lo[f], hi[f]); v = 2.0 * (v - lo[f]) / (hi[f] - lo[f]) - 1.0
            vals = np.zeros((len(sel_rows), WINDOW, len(FEATURES)), np.float32)
            mask = np.zeros((len(sel_rows), WINDOW, len(FEATURES)), np.uint8)
            vals[r, m, f] = v          # last write wins within a minute
            mask[r, m, f] = 1
            np.save(f"{args.out}/mimic4_{name}_data_{cls}.npy", vals)
            np.save(f"{args.out}/mimic4_{name}_mask_{cls}.npy", mask)
            np.save(f"{args.out}/mimic4_{name}_label_{cls}.npy", labels[sel_rows])
            np.save(f"{args.out}/mimic4_{name}_static_{cls}.npy", static[sel_rows])
            np.save(f"{args.out}/mimic4_{name}_pid_{cls}.npy", pids[sel_rows])
            counts[f"{name}/{cls}"] = len(sel_rows)
            print(f"  {name}/{cls}: {len(sel_rows)} stays, {int(mask.sum())} observations", flush=True)
            del vals, mask

    json.dump({"features": FEATURES, "window": WINDOW,
               "minmax_lo": lo.tolist(), "minmax_hi": hi.tolist(),
               "cohort": {"first_icu_stay_per_subject": True, "age_range": [18, 100],
                          "min_los_days": args.min_los_days, "label": "ADMISSIONS.HOSPITAL_EXPIRE_FLAG",
                          "origin": "ICUSTAYS.INTIME"},
               "static_columns": ["age_years", "gender_is_male"], "pid": "ICUSTAYS.STAY_ID",
               "itemid_map": args.itemid_map, "source": args.mimic_dir,
               "forward_filled": False, "counts": counts,
               "note": "mask is authoritative; values are 0 where mask==0; same recipe as mimic3_true"},
              open(f"{args.out}/meta.json", "w"), indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
