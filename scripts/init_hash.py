"""Hash the model parameters BEFORE any training step.

Isolates 'parameter init divergence' from 'training-step op divergence' for
cross-server reproducibility debugging.

Usage:
    python scripts/init_hash.py --config_file config/eicu/final_conditional.yaml --gpu 0 --seed 12345
"""
import argparse
import hashlib
import os
import sys

# Ensure repo root is importable when run as `python scripts/init_hash.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from utils.io_utils import (
    load_yaml_config,
    seed_everything,
    instantiate_from_config,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_file", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="Hash params on this device. 'cpu' isolates init RNG; "
                         "'cuda' captures any cuda transfer-time differences too.")
    args = ap.parse_args()

    seed_everything(args.seed)
    config = load_yaml_config(args.config_file)
    model = instantiate_from_config(config["model"])
    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        model = model.to(f"cuda:{args.gpu}")

    sd = model.state_dict()
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    print(h.hexdigest())
    print(f"  device={args.device}  num_params={len(sd)}", file=sys.stderr)


if __name__ == "__main__":
    main()
