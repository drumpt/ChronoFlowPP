"""Apply data/eicu_preprocess.PLAUSIBLE to an existing eICU min_true cache.

The cache was built from a raw dump that is no longer on this server, so the
filter is applied post hoc: unscale with meta minmax_lo/hi, drop observed
cells outside the plausible range (mask -> 0, value -> 0), rescale FiO2
fractions (0.21-1.0) to percent, refit MinMax(-1,1) on train observed cells
and rewrite every split. Originals go to _backup_pre_plausible/.

Limitation: the original build clipped values to the 0.1/99.9 percentiles, so
junk *above* p99.9 (e.g. IBP systolic 1119 -> 217) is already indistinguishable
from a real reading at the clip boundary and cannot be removed here; only
junk that survived the clip (RR = 0, FiO2 = 0, values below range) is.

    python scripts/apply_eicu_plausibility.py --root data/datasets/eicu/min [--dry_run]
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.eicu_preprocess import FEATURES, PLAUSIBLE  # noqa: E402

SPLITS = ("train", "val", "test")
EPS = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prefix", default="eicu")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.root, "meta.json")))
    assert meta["features"] == FEATURES, "feature list mismatch"
    if meta.get("plausibility_filtered"):
        print("already filtered; nothing to do"); return
    lo0, hi0 = np.asarray(meta["minmax_lo"], np.float64), np.asarray(meta["minmax_hi"], np.float64)

    raw, mask = {}, {}
    for sp in SPLITS:
        for c in (0, 1):
            d = np.load(os.path.join(args.root, f"{args.prefix}_{sp}_data_{c}.npy")).astype(np.float64)
            m = np.load(os.path.join(args.root, f"{args.prefix}_{sp}_mask_{c}.npy")).astype(bool)
            raw[(sp, c)] = (d + 1.0) / 2.0 * (hi0 - lo0) + lo0   # unscale (valid where mask)
            mask[(sp, c)] = m

    fi_fio2 = FEATURES.index("FiO2")
    dropped = np.zeros(len(FEATURES), np.int64); total = np.zeros(len(FEATURES), np.int64); n_frac = 0
    for key in raw:
        v, m = raw[key], mask[key]
        frac = m[:, :, fi_fio2] & (v[:, :, fi_fio2] >= 0.21 - EPS) & (v[:, :, fi_fio2] <= 1.0 + EPS)
        v[:, :, fi_fio2] = np.where(frac, v[:, :, fi_fio2] * 100.0, v[:, :, fi_fio2]); n_frac += int(frac.sum())
        for j, name in enumerate(FEATURES):
            lo, hi = PLAUSIBLE[name]
            bad = m[:, :, j] & ((v[:, :, j] < lo - EPS) | (v[:, :, j] > hi + EPS))
            dropped[j] += int(bad.sum()); total[j] += int(m[:, :, j].sum())
            m[:, :, j] &= ~bad
        v[~m] = 0.0
    print(f"FiO2 fractions rescaled to percent: {n_frac}")
    print(f"{'feature':24s} {'observed':>10} {'dropped':>8} {'%':>7}")
    for j, name in enumerate(FEATURES):
        print(f"{name:24s} {total[j]:10d} {dropped[j]:8d} {dropped[j] / max(total[j], 1) * 100:7.3f}")
    print(f"{'TOTAL':24s} {total.sum():10d} {dropped.sum():8d} {dropped.sum() / total.sum() * 100:7.3f}")
    empty = {k: int((mask[k].reshape(len(mask[k]), -1).sum(1) == 0).sum()) for k in mask}
    print("patients left with zero observations:", empty)

    tr_v = np.concatenate([raw[("train", c)] for c in (0, 1)]); tr_m = np.concatenate([mask[("train", c)] for c in (0, 1)])
    lo = np.zeros(len(FEATURES)); hi = np.zeros(len(FEATURES))
    for j in range(len(FEATURES)):
        obs = tr_v[:, :, j][tr_m[:, :, j]]
        lo[j], hi[j] = np.percentile(obs, 0.1), np.percentile(obs, 99.9)
        if hi[j] <= lo[j]:
            hi[j] = lo[j] + 1.0
        print(f"  {FEATURES[j]:24s} lo {lo0[j]:9.3f} -> {lo[j]:9.3f}   hi {hi0[j]:9.3f} -> {hi[j]:9.3f}")
    if args.dry_run:
        return

    bdir = os.path.join(args.root, "_backup_pre_plausible"); os.makedirs(bdir, exist_ok=True)
    for (sp, c), v in raw.items():
        m = mask[(sp, c)]
        s = np.clip(v, lo, hi); s = 2.0 * (s - lo) / (hi - lo) - 1.0
        s = np.where(m, s, 0.0).astype(np.float32)
        for kind in ("data", "mask"):
            name = f"{args.prefix}_{sp}_{kind}_{c}.npy"
            if not os.path.exists(os.path.join(bdir, name)):
                shutil.copy2(os.path.join(args.root, name), os.path.join(bdir, name))
        np.save(os.path.join(args.root, f"{args.prefix}_{sp}_data_{c}.npy"), s)
        np.save(os.path.join(args.root, f"{args.prefix}_{sp}_mask_{c}.npy"), m.astype(np.uint8))
    shutil.copy2(os.path.join(args.root, "meta.json"), os.path.join(bdir, "meta.json"))
    meta["minmax_lo"], meta["minmax_hi"] = lo.tolist(), hi.tolist()
    meta["plausible_ranges"] = PLAUSIBLE
    meta["plausibility_filtered"] = True
    meta["plausibility_note"] = (f"{int(dropped.sum())} observed cells outside PLAUSIBLE dropped post hoc "
                                 f"({dropped.sum() / total.sum() * 100:.3f}%), {n_frac} FiO2 fractions x100, MinMax refit on train; "
                                 "originals in _backup_pre_plausible/. Junk above the original p99.9 clip is not recoverable.")
    json.dump(meta, open(os.path.join(args.root, "meta.json"), "w"), indent=2)
    print("saved ->", args.root)


if __name__ == "__main__":
    main()
