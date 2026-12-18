"""Derive the hourly cache (<dataset>/hour) from the minute cache (<dataset>/min).

Same rule as scripts/clean_mimic3_cache.py used for MIMIC-III:
data = mean of the observed minute cells in each 60-minute block (0 if none),
mask = any observation in the block. label / static / pid files are copied
unchanged, meta gets window=T/60 and "hourly": true.

    python scripts/build_hourly_cache.py --root data/datasets/eicu/min --prefix eicu
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prefix", required=True)
    args = ap.parse_args()
    root = args.root.rstrip("/")
    hroot = os.path.join(os.path.dirname(root), "hour") if os.path.basename(root) == "min" else root + "_hour"
    os.makedirs(hroot, exist_ok=True)
    meta = json.load(open(os.path.join(root, "meta.json")))
    T = int(meta["window"]); H = T // 60
    for dpath in sorted(glob.glob(os.path.join(root, f"{args.prefix}_*_data_*.npy"))):
        name = os.path.basename(dpath)
        d = np.load(dpath); m = np.load(dpath.replace("_data_", "_mask_")).astype(bool)
        blk = d[:, :H * 60].reshape(len(d), H, 60, d.shape[-1]); mblk = m[:, :H * 60].reshape(len(m), H, 60, m.shape[-1])
        cnt = mblk.sum(2)
        hdata = np.where(cnt > 0, (blk * mblk).sum(2) / np.maximum(cnt, 1), 0.0).astype(np.float32)
        np.save(os.path.join(hroot, name), hdata)
        np.save(os.path.join(hroot, name.replace("_data_", "_mask_")), (cnt > 0).astype(np.uint8))
        print(f"{name}: {d.shape} -> {hdata.shape}, obs cells {int(m.sum())} -> {int((cnt > 0).sum())}")
    for kind in ("label", "static", "pid"):
        for p in glob.glob(os.path.join(root, f"{args.prefix}_*_{kind}_*.npy")):
            shutil.copy2(p, hroot)
    meta["window"] = H; meta["hourly"] = True
    meta["hourly_note"] = "data = mean of observed minute cells per hour (0 if none); mask = any observation in the hour; derived from the minute cache"
    json.dump(meta, open(os.path.join(hroot, "meta.json"), "w"), indent=2)
    print("->", hroot)


if __name__ == "__main__":
    main()
