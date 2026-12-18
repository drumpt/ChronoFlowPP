"""Rebuild generated_*_1min.npy / _1hour.npy from the saved _set_norm.npy.

The grids written before 2026-09-16 were forward-filled (utils/solver.py
set_to_grid_mean_ffill(do_ffill=True)) and so 100% dense, while the real
grids are ~1% dense with 0 = unobserved. This re-derives them with the
current (sparse) conversion so existing runs can be re-evaluated without
resampling. The old files are kept as *_1min_ffill.npy / *_1hour_ffill.npy.

    python scripts/regrid_generated_sets.py --config config/eicu/occasion_binary_ar_nfs.yaml \
        --run_dir output/occasion_eicu_binary_ar_nfs [--seed 12345]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.io_utils import instantiate_from_config, load_yaml_config
from utils.solver import set_to_grid_mean_ffill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--seed", type=int, default=None, help="only this seed's files (default: all)")
    args = ap.parse_args()

    config = load_yaml_config(args.config)
    spec = dict(config["dataloader"]["train_dataset"])
    spec["params"] = dict(spec["params"], output_dir=args.run_dir, save2npy=False)
    ds = instantiate_from_config(spec)
    T, F = int(ds.window), int(ds.var_num)

    pattern = os.path.join(args.run_dir, "samples", f"generated_*_seed{args.seed}_set_norm.npy" if args.seed is not None else "generated_*_set_norm.npy")
    for set_norm_path in sorted(glob.glob(pattern)):
        stem = set_norm_path[: -len("_set_norm.npy")]
        set_norm = np.load(set_norm_path)
        grid_norm = set_to_grid_mean_ffill(set_norm, window=T, var_num=F, time_is_standardized_index=True, do_ffill=False)
        raw = ds.unnormalize(grid_norm)
        raw = np.where(grid_norm == 0, 0.0, raw).astype(np.float32, copy=False)
        blk = raw.reshape(raw.shape[0], T // 60, 60, F) if T % 60 == 0 else None
        for suffix, arr in (("_1min", raw),
                            ("_1hour", None if blk is None else
                             np.where((blk != 0).sum(2) > 0, blk.sum(2) / np.maximum((blk != 0).sum(2), 1), 0.0).astype(np.float32))):
            if arr is None:
                continue
            dst = f"{stem}{suffix}.npy"
            if os.path.exists(dst) and not os.path.exists(f"{stem}{suffix}_ffill.npy"):
                os.rename(dst, f"{stem}{suffix}_ffill.npy")
            np.save(dst, arr)
        dens = (raw != 0).mean() * 100
        print(f"{os.path.basename(stem)}: rewrote _1min/_1hour  shape={raw.shape}  nonzero={dens:.2f}%  events/pt={(set_norm != 0).any(-1).sum(1).mean():.0f}")


if __name__ == "__main__":
    main()
