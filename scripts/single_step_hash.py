"""Run exactly ONE training step (one batch, one forward+backward+optimizer)
and hash the resulting parameter state.

Compare across servers to see if a single GPU step is bit-deterministic
across hardware. If hashes match here but full-epoch hashes differ, the
divergence comes from cumulative fp32 noise (Adam moments etc), not from
any single op.

Usage:
    python scripts/single_step_hash.py --config_file config/eicu/final_conditional.yaml --gpu 0 --seed 12345
"""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from utils.io_utils import load_yaml_config, seed_everything, instantiate_from_config
from data.build_dataloader import build_dataloader


def hash_state_dict(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_file", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    seed_everything(args.seed)
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    config = load_yaml_config(args.config_file)

    # Build model + dataloader (mimic main.py order).
    class _Args:
        save_dir = "/tmp/single_step_hash_workdir"
    os.makedirs(_Args.save_dir, exist_ok=True)
    dl_info = build_dataloader(config, _Args())
    model = instantiate_from_config(config["model"]).to(device)

    # Pre-step hash (sanity: should match init_hash.py result).
    print("init        :", hash_state_dict(model.state_dict()))

    # Build optimizer the same way Trainer does (default AdamW).
    base_lr = float(config["solver"]["base_lr"])
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr)
    opt.zero_grad(set_to_none=True)

    # Pull exactly one batch.
    batch = next(iter(dl_info["dataloader"]))
    if isinstance(batch, (tuple, list)):
        x = batch[0].to(device)
        cond = batch[1].to(device) if len(batch) > 1 else None
    else:
        x = batch.to(device)
        cond = None

    # One forward + backward + optimizer step.
    # Break down per-flow loss to localize which component diverges.
    from models.hierarchical_rectified_flow_final import grid_to_set
    sparse_set = grid_to_set(x, N_max=model.max_events)
    print("sparse_set sum:", float(sparse_set.sum()))
    count_l = model.count_flow._train_loss(sparse_set, condition=cond)
    if model._use_time_registers:
        time_l, time_ctx = model.time_flow._train_loss(sparse_set, condition=cond, return_registers=True)
    else:
        time_l = model.time_flow._train_loss(sparse_set, condition=cond)
        time_ctx = None
    value_l = model.value_flow._train_loss(sparse_set, context=time_ctx, condition=cond)
    print(f"count_loss  : {float(count_l):.10f}")
    print(f"time_loss   : {float(time_l):.10f}")
    print(f"value_loss  : {float(value_l):.10f}")
    loss = count_l + time_l + value_l
    print("loss        :", float(loss))
    loss.backward()

    # Hash gradients before optimizer step (catches backward op divergence).
    grad_h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.grad is None:
            continue
        grad_h.update(name.encode())
        grad_h.update(p.grad.detach().cpu().numpy().tobytes())
    print("grad        :", grad_h.hexdigest())

    opt.step()

    # Hash params after one step.
    print("after_step  :", hash_state_dict(model.state_dict()))


if __name__ == "__main__":
    main()
