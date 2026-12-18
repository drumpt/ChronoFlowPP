"""Remove duplicate / empty stays from the mimic3_true cache and build an hourly version.

1. Drops stays with no observation in the window (all-zero grids; they are
   hash-identical to each other across splits, which is what the cross-split
   duplicate check catches) and any exact duplicate rows within a split.
   data / mask / label / static stay aligned; originals go to _backup_pre_clean/.
2. Writes ``<root>_hour``: T = window/60 bins, data = mean of the observed
   cells in each hour (0 if none), mask = any observation in the hour. Same
   file layout and meta (with "hourly": true), so every loader can point at it.

    python scripts/clean_mimic3_cache.py --root <mimic3_true dir> [--dry_run]
"""
import argparse
import json
import os
import shutil

import numpy as np

SPLITS = ("train", "val", "test")
KINDS = ("data", "mask", "label", "static")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prefix", default="mimic3")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--skip_hourly", action="store_true")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.root, "meta.json")))
    T = int(meta["window"])

    bdir = os.path.join(args.root, "_backup_pre_clean")
    hroot = args.root.rstrip("/") + "_hour"
    if not args.dry_run:
        os.makedirs(bdir, exist_ok=True)
        if not args.skip_hourly:
            os.makedirs(hroot, exist_ok=True)
    counts = {}
    for sp in SPLITS:
        for c in (0, 1):
            arrs = {}
            for k in KINDS:
                path = os.path.join(args.root, f"{args.prefix}_{sp}_{k}_{c}.npy")
                if os.path.exists(path):
                    arrs[k] = np.load(path)
            d, m = arrs["data"], arrs["mask"]
            n = len(d)
            empty = m.reshape(n, -1).sum(1) == 0
            # exact duplicate (non-empty) rows within this file
            seen, dup = set(), np.zeros(n, bool)
            for i in range(n):
                if empty[i]:
                    continue
                h = hash(d[i].tobytes())
                if h in seen:
                    dup[i] = True
                seen.add(h)
            keep = ~(empty | dup)
            counts[f"{sp}/{c}"] = int(keep.sum())
            print(f"[{sp}/{c}] N={n}: dropping {int(empty.sum())} empty + {int(dup.sum())} duplicate -> {int(keep.sum())}")
            if args.dry_run:
                continue
            for k, a in arrs.items():
                name = f"{args.prefix}_{sp}_{k}_{c}.npy"
                src = os.path.join(args.root, name)
                if not os.path.exists(os.path.join(bdir, name)):
                    shutil.copy2(src, os.path.join(bdir, name))
                np.save(src, a[keep])
            if not args.skip_hourly:
                dk, mk = d[keep], m[keep].astype(bool)
                H = T // 60
                blk = dk[:, :H * 60].reshape(len(dk), H, 60, dk.shape[-1])
                mblk = mk[:, :H * 60].reshape(len(mk), H, 60, mk.shape[-1])
                cnt = mblk.sum(2)
                hdata = np.where(cnt > 0, (blk * mblk).sum(2) / np.maximum(cnt, 1), 0.0).astype(np.float32)
                hmask = (cnt > 0).astype(np.uint8)
                np.save(os.path.join(hroot, f"{args.prefix}_{sp}_data_{c}.npy"), hdata)
                np.save(os.path.join(hroot, f"{args.prefix}_{sp}_mask_{c}.npy"), hmask)
                for k in ("label", "static"):
                    if k in arrs:
                        np.save(os.path.join(hroot, f"{args.prefix}_{sp}_{k}_{c}.npy"), arrs[k][keep])
    if args.dry_run:
        return
    shutil.copy2(os.path.join(args.root, "meta.json"), os.path.join(bdir, "meta.json"))
    meta["counts"] = counts
    meta["cleaned"] = "empty stays and exact duplicate rows removed; originals in _backup_pre_clean/"
    json.dump(meta, open(os.path.join(args.root, "meta.json"), "w"), indent=2)
    if not args.skip_hourly:
        hmeta = dict(meta); hmeta["window"] = T // 60; hmeta["hourly"] = True
        hmeta["hourly_note"] = "data = mean of observed minute cells per hour (0 if none); mask = any observation in the hour; derived from the minute cache"
        json.dump(hmeta, open(os.path.join(hroot, "meta.json"), "w"), indent=2)
        for extra in ("panel_codebook_K256.npy",):
            pass
        print("hourly cache ->", hroot)
    print("done; counts:", counts)


if __name__ == "__main__":
    main()
