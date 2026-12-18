"""Retroactively convert Fahrenheit temperatures to Celsius in an eICU min_true cache.

data/eicu_preprocess.py now converts at read time, but re-running it needs
the raw eICU_Benchmark_updated CSVs. This applies the same correction to an
already-built cache, feature "Temperature (C)" only:

  1. undo the stored MinMax(-1,1) with meta.json's minmax_lo/hi
  2. value > 50  ->  (value - 32) * 5/9
  3. refit lo/hi on the TRAIN split's observed cells (0.1 / 99.9 percentile,
     exactly as the preprocessor does), clip, rescale every split
  4. rewrite the six *_data_*.npy files, keep originals in _backup_pre_tempfix/,
     update meta.json

Masks, labels and every other feature are untouched. Values that the
original run clipped at the boundaries (+1 = 98.98 F, -1 = 30.9 C; 0.1% each)
cannot be un-clipped and stay at those bounds after conversion.

    python scripts/fix_eicu_temperature_units.py --root <min_true dir> [--dry_run]
"""
import argparse
import json
import os
import shutil

import numpy as np

FEATURE = "Temperature (C)"
F_THRESHOLD = 50.0
SPLITS = ("train", "val", "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prefix", default="eicu")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    meta_path = os.path.join(args.root, "meta.json")
    meta = json.load(open(meta_path))
    if meta.get("temperature_units_fixed"):
        print("already fixed (meta.temperature_units_fixed); nothing to do"); return
    f = meta["features"].index(FEATURE)
    lo, hi = float(meta["minmax_lo"][f]), float(meta["minmax_hi"][f])
    print(f"feature {f} '{FEATURE}': stored MinMax lo={lo:.3f} hi={hi:.3f}")

    # load everything for this feature
    data, mask = {}, {}
    for sp in SPLITS:
        for c in (0, 1):
            data[(sp, c)] = np.load(os.path.join(args.root, f"{args.prefix}_{sp}_data_{c}.npy"))
            mask[(sp, c)] = np.load(os.path.join(args.root, f"{args.prefix}_{sp}_mask_{c}.npy")).astype(bool)

    def to_raw(v):
        return (v + 1.0) / 2.0 * (hi - lo) + lo

    # step 1-2: raw temperatures, converted
    raw = {}
    n_f_total = n_total = 0
    for k, d in data.items():
        m = mask[k][:, :, f]
        r = to_raw(d[:, :, f].astype(np.float64))
        fahr = m & (r > F_THRESHOLD)
        r = np.where(fahr, (r - 32.0) * 5.0 / 9.0, r)
        raw[k] = r
        n_f_total += int(fahr.sum()); n_total += int(m.sum())
    print(f"converted {n_f_total} Fahrenheit readings out of {n_total} temperature observations ({n_f_total / max(n_total, 1) * 100:.2f}%)")

    # step 3: refit on train observed cells
    tr_obs = np.concatenate([raw[("train", c)][mask[("train", c)][:, :, f]] for c in (0, 1)])
    new_lo, new_hi = np.percentile(tr_obs, 0.1), np.percentile(tr_obs, 99.9)
    if new_hi <= new_lo:
        new_hi = new_lo + 1.0
    print(f"new MinMax for '{FEATURE}': lo={new_lo:.3f} hi={new_hi:.3f}  (train observed: min {tr_obs.min():.2f} median {np.median(tr_obs):.2f} max {tr_obs.max():.2f})")

    # step 4: rescale + write
    if args.dry_run:
        print("dry run: not writing"); return
    bdir = os.path.join(args.root, "_backup_pre_tempfix"); os.makedirs(bdir, exist_ok=True)
    for (sp, c), d in data.items():
        m = mask[(sp, c)][:, :, f]
        v = np.clip(raw[(sp, c)], new_lo, new_hi)
        v = 2.0 * (v - new_lo) / (new_hi - new_lo) - 1.0
        d[:, :, f] = np.where(m, v, 0.0).astype(d.dtype)
        name = f"{args.prefix}_{sp}_data_{c}.npy"
        src = os.path.join(args.root, name)
        if not os.path.exists(os.path.join(bdir, name)):
            shutil.copy2(src, os.path.join(bdir, name))
        np.save(src, d)
        print(f"  wrote {name}  temp obs std now {d[:, :, f][m].std():.3f}")
    shutil.copy2(meta_path, os.path.join(bdir, "meta.json"))
    meta["minmax_lo"][f] = float(new_lo); meta["minmax_hi"][f] = float(new_hi)
    meta["temperature_units_fixed"] = True
    meta["temperature_units_note"] = (f"{n_f_total} Fahrenheit readings (>{F_THRESHOLD:.0f}) converted to Celsius and "
                                      f"'{FEATURE}' re-scaled with lo/hi refit on train; originals in _backup_pre_tempfix/")
    json.dump(meta, open(meta_path, "w"), indent=2)
    print("meta.json updated")


if __name__ == "__main__":
    main()
