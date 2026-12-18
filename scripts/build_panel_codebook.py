#!/usr/bin/env python
"""Precompute the panel codebook (top-K observation patterns) for a dataset.

Kept out of the training loop so the codebook is deterministic, inspectable and
identical across runs; the config then points at the saved .npy.
"""
import argparse, os, sys
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.io_utils import instantiate_from_config
from models.occasion_utils import (
    build_panel_codebook, grid_to_occasions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--max_occasions", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ds = instantiate_from_config(cfg["dataloader"]["train_dataset"])
    mask = torch.from_numpy(np.asarray(ds.obs_mask)).bool()
    _, panel, valid, _, _ = grid_to_occasions(mask, args.max_occasions)
    panels = panel[valid].cpu().numpy()
    cb, cov = build_panel_codebook(panels, args.K)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, cb)
    print(f"occasions={len(panels)}  K={args.K}  coverage={cov:.6f}  -> {args.out}")
    print(f"codebook {cb.shape}, 상위 5개 패턴:")
    for row in cb[:5]:
        print("   ", "".join(str(int(v)) for v in row))


if __name__ == "__main__":
    main()
