"""Rebuild PhysioNet/CinC 2012 at true minute resolution from the challenge txt files.

The shipped ``physionet12/*_qnone_w2880_*`` caches came from SPAM/latent-ODE
``.pt`` dumps whose timestamps were quantized to 0.016 h (0.96 min): 120 of
the 2880 minutes collide and hourly charting gaps smear over 57-60 min. The
raw records carry exact ``hh:mm`` stamps, so this script goes back to them
and writes the same layout as data/eicu_preprocess.py:

  physionet12_{split}_data_{0,1}.npy    (N, 2880, 35) float32 — MinMax(-1,1), 0 = unobserved
  physionet12_{split}_mask_{0,1}.npy    (N, 2880, 35) uint8   — 1 = observed
  physionet12_{split}_label_{0,1}.npy   (N,) int64             — In-hospital_death
  physionet12_{split}_static_{0,1}.npy  (N, 5) float32         — Age, Gender, Height, ICUType, Weight (-1 = missing)
  physionet12_{split}_pid_{0,1}.npy     (N,) int64             — RecordID
  meta.json

Compared with the old cache: the admission descriptors are no longer
time-series features (they were a fake "everything measured at minute 0"
occasion in every record), MechVent is dropped (its value is always 1, so it
only carried timing), implausible values are removed (the raw files contain
Temp = -17.8 / 0 / 2.0, Weight = -1, pH = 0 ...), and all three sets
(a/b/c, 12,000 records) are used now that their outcomes are public.
Weight is not a vital: in the raw files the admission weight is re-charted
hourly next to the vitals (98.5% exact repeats, 62% of records carry a single
value ~37 times), so it goes to the static file as the 00:00 value.
"""
import argparse
import csv
import json
import os

import numpy as np

STATIC = ["Age", "Gender", "Height", "ICUType", "Weight"]   # Weight: admission value at 00:00
DROP = {"RecordID", "MechVent"}
FEATURES = [
    "Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN", "Cholesterol", "Creatinine",
    "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "Mg",
    "MAP", "Na", "NIDiasABP", "NIMAP", "NISysABP", "PaCO2", "PaO2", "pH", "Platelets",
    "RespRate", "SaO2", "SysABP", "Temp", "TroponinI", "TroponinT", "Urine", "WBC",
]
FEAT_IDX = {f: i for i, f in enumerate(FEATURES)}

# Plausibility bounds (inclusive). Deliberately wide: they remove sentinels
# and unit/typo junk, not clinical extremes. Anything outside is dropped.
PLAUSIBLE = {
    "Albumin": (0.5, 6.0), "ALP": (5, 3000), "ALT": (1, 15000), "AST": (1, 15000),
    "Bilirubin": (0.1, 80), "BUN": (1, 250), "Cholesterol": (50, 500), "Creatinine": (0.1, 30),
    "DiasABP": (10, 200), "FiO2": (0.21, 1.0), "GCS": (3, 15), "Glucose": (10, 1500),
    "HCO3": (3, 60), "HCT": (10, 70), "HR": (10, 300), "K": (1.0, 12.0), "Lactate": (0.1, 40),
    "Mg": (0.3, 8.0), "MAP": (20, 250), "Na": (100, 200), "NIDiasABP": (10, 200),
    "NIMAP": (20, 250), "NISysABP": (30, 300), "PaCO2": (5, 150), "PaO2": (10, 800),
    "pH": (6.5, 8.0), "Platelets": (5, 1500), "RespRate": (1, 80), "SaO2": (20, 100),
    "SysABP": (30, 300), "Temp": (25, 45), "TroponinI": (0.0, 100), "TroponinT": (0.0, 50),
    "Urine": (0.0, 5000), "WBC": (0.1, 200),
}


def read_outcomes(path):
    out = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            out[int(row["RecordID"])] = int(row["In-hospital_death"])
    return out


def read_record(path, window):
    """Return (static[4], times, feats, vals, n_dropped)."""
    static = [-1.0] * len(STATIC)
    times, feats, vals = [], [], []
    dropped = 0
    with open(path) as fh:
        r = csv.reader(fh)
        next(r, None)
        for row in r:
            if len(row) < 3:
                continue
            t, p, v = row[0], row[1], row[2]
            if p in DROP:
                continue
            try:
                v = float(v)
            except ValueError:
                continue
            if p in STATIC:
                if t == "00:00":
                    static[STATIC.index(p)] = v
                continue
            fi = FEAT_IDX.get(p)
            if fi is None:
                continue
            hh, mm = t.split(":")
            minute = int(hh) * 60 + int(mm)
            if not (0 <= minute < window):
                continue
            lo, hi = PLAUSIBLE[p]
            if not (np.isfinite(v) and lo <= v <= hi):
                dropped += 1
                continue
            times.append(minute); feats.append(fi); vals.append(v)
    return static, np.asarray(times, np.int32), np.asarray(feats, np.int32), np.asarray(vals, np.float32), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/hdd/SPAM/data/physionet/PhysioNet/raw"))
    ap.add_argument("--sets", default="a,b,c")
    ap.add_argument("--out", default="data/datasets/physionet12/min")
    ap.add_argument("--window", type=int, default=2880)
    ap.add_argument("--min_events", type=int, default=1)
    ap.add_argument("--val_frac", type=float, default=0.16)
    ap.add_argument("--test_frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=36)
    args = ap.parse_args()

    records = []
    n_dropped = n_events = 0
    skipped = {"no_outcome": 0, "too_few_events": 0}
    for s in args.sets.split(","):
        outcomes = read_outcomes(os.path.join(args.root, f"Outcomes-{s}.txt"))
        sdir = os.path.join(args.root, f"set-{s}")
        for fname in sorted(os.listdir(sdir)):
            rid = int(fname.split(".")[0])
            if rid not in outcomes:
                skipped["no_outcome"] += 1
                continue
            static, t, f, v, dropped = read_record(os.path.join(sdir, fname), args.window)
            n_dropped += dropped; n_events += len(t)
            if len(t) < args.min_events:
                skipped["too_few_events"] += 1
                continue
            records.append((rid, outcomes[rid], np.asarray(static, np.float32), t, f, v))
        print(f"set-{s}: cumulative kept {len(records)}", flush=True)
    print(f"kept {len(records)} records; skipped {skipped}; implausible values dropped: {n_dropped} "
          f"({n_dropped / max(n_dropped + n_events, 1) * 100:.3f}% of parsed observations)", flush=True)

    n, T, F = len(records), args.window, len(FEATURES)
    vals = np.zeros((n, T, F), np.float32)
    mask = np.zeros((n, T, F), np.uint8); labels = np.zeros(n, np.int64)
    static = np.zeros((n, len(STATIC)), np.float32); pids = np.zeros(n, np.int64)
    n_dup = 0
    for i, (rid, label, st, t, f, v) in enumerate(records):
        cnt = np.zeros((T, F), np.int16)
        np.add.at(vals[i], (t, f), v); np.add.at(cnt, (t, f), 1)   # duplicates in a minute -> mean
        vals[i] /= np.maximum(cnt, 1); n_dup += int((cnt > 1).sum())
        mask[i, t, f] = 1; labels[i] = label; static[i] = st; pids[i] = rid
    print(f"cells with >1 reading in the same minute (averaged): {n_dup}", flush=True)
    print(f"grids: {vals.shape}  observed cells={int(mask.sum())} ({mask.mean() * 100:.4f}%)  "
          f"positives={int(labels.sum())} ({labels.mean() * 100:.1f}%)", flush=True)

    rng = np.random.default_rng(args.seed)
    split = np.empty(n, dtype=object)
    for cls in (0, 1):
        idx = np.flatnonzero(labels == cls); rng.shuffle(idx)
        n_test = int(round(len(idx) * args.test_frac)); n_val = int(round(len(idx) * args.val_frac))
        split[idx[:n_test]] = "test"; split[idx[n_test:n_test + n_val]] = "val"; split[idx[n_test + n_val:]] = "train"

    # MinMax(-1,1) per feature, fit on observed train cells (0.1 / 99.9 pct clip)
    tr = split == "train"
    lo = np.zeros(F, np.float32); hi = np.zeros(F, np.float32)
    for j in range(F):
        obs = vals[tr, :, j][mask[tr, :, j] == 1]
        if obs.size == 0:
            lo[j], hi[j] = 0.0, 1.0; continue
        lo[j], hi[j] = np.percentile(obs, 0.1), np.percentile(obs, 99.9)
        if hi[j] <= lo[j]:
            hi[j] = lo[j] + 1.0
    scaled = np.zeros_like(vals)
    for j in range(F):
        v = np.clip(vals[:, :, j], lo[j], hi[j])
        v = 2.0 * (v - lo[j]) / (hi[j] - lo[j]) - 1.0
        scaled[:, :, j] = np.where(mask[:, :, j] == 1, v, 0.0)

    os.makedirs(args.out, exist_ok=True)
    counts = {}
    for name in ("train", "val", "test"):
        for cls in (0, 1):
            sel = (split == name) & (labels == cls)
            np.save(f"{args.out}/physionet12_{name}_data_{cls}.npy", scaled[sel])
            np.save(f"{args.out}/physionet12_{name}_mask_{cls}.npy", mask[sel])
            np.save(f"{args.out}/physionet12_{name}_label_{cls}.npy", labels[sel])
            np.save(f"{args.out}/physionet12_{name}_static_{cls}.npy", static[sel])
            np.save(f"{args.out}/physionet12_{name}_pid_{cls}.npy", pids[sel])
            counts[f"{name}/{cls}"] = int(sel.sum())
            print(f"  {name}/{cls}: {int(sel.sum())} records", flush=True)
    meta = {
        "features": FEATURES, "static_columns": STATIC, "dropped_parameters": sorted(DROP),
        "window": args.window, "sets": args.sets.split(","), "source": args.root,
        "minmax_lo": lo.tolist(), "minmax_hi": hi.tolist(), "plausible_ranges": PLAUSIBLE,
        "forward_filled": False, "counts": counts,
        "note": "mask is authoritative; values are 0 where mask==0; timestamps are exact hh:mm minutes; "
                "static descriptors live in *_static_*.npy (-1 = missing)",
    }
    json.dump(meta, open(f"{args.out}/meta.json", "w"), indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
