"""Build the MIMIC-IV sparse minute cache (mimic4_admission) from the processed event tables.

Input: the ``raw_out`` of data/mimic4_v1_preprocess.py (``admissions_processed.csv``,
``lab_processed.csv``, ``inputs_processed.csv``, ``outputs_processed.csv``) — the
event tables *with itemids*, not the per-patient ``time_series.csv`` pivots that
data/mimic4.py binned. Same 29 features in the same order as
``data.mimic4.IMPORTANT_FEATURE_NAMES`` (Vasopressin never appears), so
``feature_size: 29`` configs carry over.

Output layout matches data/eicu_preprocess.py (load with
``EICUDataset(file_prefix="mimic4")``):

  mimic4_{split}_data_{0,1}.npy    (N, 2880, 29) float32 — MinMax(-1,1), 0 = unobserved
  mimic4_{split}_mask_{0,1}.npy    (N, 2880, 29) uint8
  mimic4_{split}_label_{0,1}.npy   (N,) int64  — hospital_expire_flag
  mimic4_{split}_static_{0,1}.npy  (N, 1) float32 — anchor_age
  mimic4_{split}_pid_{0,1}.npy     (N,) int64  — hadm_id
  meta.json

What changes vs the ``*_qnone_w2880_*`` caches:
  * t = 0 is the hospital admission time (``--origin admittime``; ``first_event``
    reproduces the old "first charted event of any of the 114 labels" origin).
  * label "pH" mixed blood-gas pH (itemid 50820) with urine pH (51491, 51094)
    and other-fluid pH (50831); "Glucose" mixed blood (50809, 50931) with urine
    glucose (51478). Only the blood itemids are kept.
  * plausibility ranges (PLAUSIBLE) drop sentinels / typos (Base Excess -413,
    K 26.5, Mg 86, Heparin 99,999 units, negative infusion amounts, ...).
  * admissions with no observation in the window are dropped, the split is
    stratified by mortality, and label / static / pid files are written.
Same (minute, feature) duplicates are averaged, as data/mimic4.py did.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

# name -> (table, itemids, (lo, hi)); order = data.mimic4.IMPORTANT_FEATURE_NAMES minus Vasopressin
FEATURES = [
    ("Dextrose 5%",          "inputs",  [220949], (0.0, 2000)),
    ("Sterile Water",        "inputs",  [225944], (0.0, 2000)),
    ("Fentanyl",             "inputs",  [221744], (0.0, 2500)),
    ("Heparin Sodium",       "inputs",  [225152], (0.0, 30000)),
    ("Solution",             "inputs",  [225943], (0.0, 2000)),
    ("Propofol",             "inputs",  [222168], (0.0, 1000)),
    ("Phenylephrine",        "inputs",  [221749], (0.0, 50)),
    ("Foley",                "outputs", [226559], (0.0, 5000)),
    ("Norepinephrine",       "inputs",  [221906], (0.0, 10)),
    ("Midazolam (Versed)",   "inputs",  [221668], (0.0, 100)),
    ("pH",                   "lab",     [50820],  (6.5, 8.0)),
    ("Base Excess",          "lab",     [50802],  (-40, 40)),
    ("Calculated Total CO2", "lab",     [50804],  (1, 60)),
    ("pCO2",                 "lab",     [50818],  (5, 200)),
    ("pO2",                  "lab",     [50821],  (10, 800)),
    ("Glucose",              "lab",     [50809, 50931], (10, 1500)),
    ("Sodium",               "lab",     [50983],  (100, 200)),
    ("Bicarbonate",          "lab",     [50882],  (2, 60)),
    ("Chloride",             "lab",     [50902],  (60, 160)),
    ("Urea Nitrogen",        "lab",     [51006],  (1, 300)),
    ("Creatinine",           "lab",     [50912],  (0.1, 30)),
    ("Potassium",            "lab",     [50971],  (1.0, 12.0)),
    ("Anion Gap",            "lab",     [50868],  (0, 60)),
    ("Magnesium",            "lab",     [50960],  (0.3, 10)),
    ("Calcium, Total",       "lab",     [50893],  (2, 20)),
    ("Phosphate",            "lab",     [50970],  (0.2, 20)),
    ("Gastric Meds",         "inputs",  [225799], (0.0, 4000)),
    ("Insulin - Regular",    "inputs",  [223258], (0.0, 100)),
    ("Piggyback",            "inputs",  [226089], (0.0, 1000)),
]
NAMES = [f[0] for f in FEATURES]
# Infusion / medication amounts: 0 or negative is a charting artefact, not a dose.
# Foley (urine output) 0 mL is a real reading and stays.
EXCLUSIVE_ZERO = {n for n, tbl, _, _ in FEATURES if tbl == "inputs"}
VALUE_COL = {"lab": "valuenum", "inputs": "amount", "outputs": "value"}


def load_events(root, table):
    df = pd.read_csv(os.path.join(root, f"{table}_processed.csv"),
                     usecols=["hadm_id", "charttime", "itemid", VALUE_COL[table]], low_memory=False)
    df = df.rename(columns={VALUE_COL[table]: "value"})
    df["hadm_id"] = pd.to_numeric(df["hadm_id"], errors="coerce")
    df["itemid"] = pd.to_numeric(df["itemid"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["charttime"] = pd.to_datetime(df["charttime"], errors="coerce")
    return df.dropna(subset=["hadm_id", "itemid", "value", "charttime"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/datasets/mimic4_v1/raw")
    ap.add_argument("--out", default="data/datasets/mimic4_admission/min")
    ap.add_argument("--window", type=int, default=2880)
    ap.add_argument("--origin", choices=["admittime", "first_event"], default="admittime")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    adm = pd.read_csv(os.path.join(args.root, "admissions_processed.csv"),
                      usecols=["hadm_id", "admittime", "hospital_expire_flag", "anchor_age"])
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    adm = adm.drop_duplicates("hadm_id").set_index("hadm_id")
    print(f"admissions: {len(adm)}", flush=True)

    tables = {t: load_events(args.root, t) for t in ("lab", "inputs", "outputs")}
    for t, df in tables.items():
        print(f"  {t}: {len(df)} events", flush=True)

    if args.origin == "admittime":
        origin = adm["admittime"]
    else:  # first charted event of any label in any table (old data/mimic4_v1 convention)
        origin = pd.concat([df.groupby("hadm_id")["charttime"].min() for df in tables.values()], axis=1).min(axis=1)
        presc = pd.read_csv(os.path.join(args.root, "prescriptions_processed.csv"), usecols=["hadm_id", "charttime"])
        presc["charttime"] = pd.to_datetime(presc["charttime"], errors="coerce")
        origin = pd.concat([origin, presc.groupby("hadm_id")["charttime"].min()], axis=1).min(axis=1)

    # events -> (hadm, minute, feature, value) with itemid restriction + plausibility
    parts = []
    dropped = {n: 0 for n in NAMES}
    for j, (name, table, itemids, (lo, hi)) in enumerate(FEATURES):
        df = tables[table]
        df = df[df["itemid"].isin(itemids)]
        ok = (df["value"] >= lo) & (df["value"] <= hi)
        if name in EXCLUSIVE_ZERO:
            ok &= df["value"] > 0
        dropped[name] = int((~ok).sum())
        df = df.loc[ok, ["hadm_id", "charttime", "value"]].copy()
        df["feature"] = j
        parts.append(df)
    ev = pd.concat(parts, ignore_index=True)
    n_before_window = len(ev)
    ev = ev[ev["hadm_id"].isin(adm.index)]
    ev["minute"] = ((ev["charttime"] - origin.reindex(ev["hadm_id"]).to_numpy()).dt.total_seconds() // 60).astype(np.int64)
    ev = ev[(ev["minute"] >= 0) & (ev["minute"] < args.window)]
    print(f"events after itemid+plausibility: {n_before_window}; in window [0,{args.window}): {len(ev)} "
          f"| implausible dropped per feature: { {k: v for k, v in dropped.items() if v} }", flush=True)

    # per-(hadm, minute, feature) mean
    agg = ev.groupby(["hadm_id", "minute", "feature"], sort=True)["value"].agg(["mean", "size"]).reset_index()
    n_dup = int((agg["size"] > 1).sum())
    hadm_ids = np.sort(agg["hadm_id"].unique().astype(np.int64))
    n_empty = len(adm) - len(hadm_ids)
    print(f"admissions with >=1 observation in window: {len(hadm_ids)} (dropped {n_empty} empty); "
          f"(minute,feature) cells with >1 reading averaged: {n_dup}", flush=True)

    row = {h: i for i, h in enumerate(hadm_ids)}
    n, T, F = len(hadm_ids), args.window, len(FEATURES)
    vals = np.zeros((n, T, F), np.float32); mask = np.zeros((n, T, F), np.uint8)
    r = agg["hadm_id"].map(row).to_numpy(); t = agg["minute"].to_numpy(); f = agg["feature"].to_numpy()
    vals[r, t, f] = agg["mean"].to_numpy(np.float32); mask[r, t, f] = 1
    labels = adm.loc[hadm_ids, "hospital_expire_flag"].to_numpy(np.int64)
    static = adm.loc[hadm_ids, ["anchor_age"]].to_numpy(np.float32)
    print(f"grids {vals.shape}: observed cells {int(mask.sum())} ({mask.mean() * 100:.4f}%), mortality {labels.mean() * 100:.2f}%", flush=True)

    rng = np.random.default_rng(args.seed)
    split = np.empty(n, dtype=object)
    for cls in (0, 1):
        idx = np.flatnonzero(labels == cls); rng.shuffle(idx)
        n_test = int(round(len(idx) * args.test_frac)); n_val = int(round(len(idx) * args.val_frac))
        split[idx[:n_test]] = "test"; split[idx[n_test:n_test + n_val]] = "val"; split[idx[n_test + n_val:]] = "train"

    tr = split == "train"
    lo = np.zeros(F, np.float32); hi = np.zeros(F, np.float32)
    for j in range(F):
        obs = vals[tr, :, j][mask[tr, :, j] == 1]
        lo[j], hi[j] = np.percentile(obs, 0.1), np.percentile(obs, 99.9)
        if hi[j] <= lo[j]:
            hi[j] = lo[j] + 1.0
    for j in range(F):
        v = np.clip(vals[:, :, j], lo[j], hi[j])
        vals[:, :, j] = np.where(mask[:, :, j] == 1, 2.0 * (v - lo[j]) / (hi[j] - lo[j]) - 1.0, 0.0)

    os.makedirs(args.out, exist_ok=True)
    counts = {}
    for name in ("train", "val", "test"):
        for cls in (0, 1):
            sel = (split == name) & (labels == cls)
            np.save(f"{args.out}/mimic4_{name}_data_{cls}.npy", vals[sel])
            np.save(f"{args.out}/mimic4_{name}_mask_{cls}.npy", mask[sel])
            np.save(f"{args.out}/mimic4_{name}_label_{cls}.npy", labels[sel])
            np.save(f"{args.out}/mimic4_{name}_static_{cls}.npy", static[sel])
            np.save(f"{args.out}/mimic4_{name}_pid_{cls}.npy", hadm_ids[sel])
            counts[f"{name}/{cls}"] = int(sel.sum())
            print(f"  {name}/{cls}: {int(sel.sum())}", flush=True)
    meta = {
        "features": NAMES, "feature_itemids": {n: ids for n, _, ids, _ in FEATURES},
        "plausible_ranges": {n: list(rg) for n, _, _, rg in FEATURES}, "exclusive_zero": sorted(EXCLUSIVE_ZERO),
        "window": args.window, "origin": args.origin, "source": args.root,
        "minmax_lo": lo.tolist(), "minmax_hi": hi.tolist(), "forward_filled": False,
        "static_columns": ["anchor_age"], "label": "ADMISSIONS.hospital_expire_flag", "counts": counts,
        "dropped_empty_admissions": int(n_empty), "implausible_dropped": dropped,
        "note": "mask is authoritative; values are 0 where mask==0; t=0 is the hospital admission time; "
                "infusions longer than 30 min were split into 30-min bins upstream (data/mimic4_v1_preprocess.py)",
    }
    json.dump(meta, open(f"{args.out}/meta.json", "w"), indent=2)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
