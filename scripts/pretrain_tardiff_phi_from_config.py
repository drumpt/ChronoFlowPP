#!/usr/bin/env python3
"""Pre-train TarDiff TimesNet phi/G from a dataset config.

The original eICU-only Stage A loader expects eicu_train_data_*.npy files.
This variant instantiates the train/val datasets from a YAML config so the same
TarDiff Stage A can be run for P12, MIMIC-III, and MIMIC-IV.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from aug_methods.tardiff.influence import compute_G
from aug_methods.tardiff.timesnet import _TimesNet
from utils.io_utils import instantiate_from_config, load_yaml_config, seed_everything


def _dataset_from_config(config: dict, split: str, output_dir: str):
    dl_cfg = config["dataloader"]
    key = f"{split}_dataset"
    ds_cfg = dl_cfg[key] if key in dl_cfg else dl_cfg["train_dataset"]
    params = dict(ds_cfg["params"])
    params["output_dir"] = output_dir
    params["split"] = split
    params["period"] = split
    if split == "train":
        params["return_labels"] = True
    return instantiate_from_config({"target": ds_cfg["target"], "params": params})


def _tensor_dataset(ds) -> TensorDataset:
    x = np.asarray(ds.samples, dtype=np.float32)
    y = np.asarray(ds.labels, dtype=np.int64)
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def _auroc_binary(logits: torch.Tensor, y: torch.Tensor) -> float:
    if len(y.unique()) < 2:
        return float("nan")
    score = logits.softmax(dim=-1)[:, 1].cpu().numpy()
    y_np = y.cpu().numpy()
    order = np.argsort(score)
    y_sorted = y_np[order]
    pos = y_sorted.sum()
    neg = len(y_sorted) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = np.arange(1, len(y_sorted) + 1)
    pos_rank_sum = ranks[y_sorted == 1].sum()
    u = pos_rank_sum - pos * (pos + 1) / 2
    return float(u / (pos * neg))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--dataset_output_dir", default="output/tardiff_phi_dataset_cache")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=12345)
    args = p.parse_args()

    seed_everything(args.seed)
    config = load_yaml_config(args.config_file)
    model_cfg = config["model"]["params"]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = _dataset_from_config(config, "train", args.dataset_output_dir)
    val_ds = _dataset_from_config(config, "val", args.dataset_output_dir)
    train_loader = DataLoader(_tensor_dataset(train_ds), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(_tensor_dataset(val_ds), batch_size=args.batch_size, shuffle=False)

    device = torch.device(args.device)
    phi = _TimesNet(
        seq_length=int(model_cfg["seq_length"]),
        feature_size=int(model_cfg["feature_size"]),
        num_classes=int(model_cfg.get("num_classes", 2)),
        n_blocks=int(model_cfg.get("timesnet_blocks", 6)),
        d_model=int(model_cfg.get("timesnet_d_model", 64)),
        d_ff=int(model_cfg.get("timesnet_d_ff", 64)),
        top_k=int(model_cfg.get("timesnet_top_k", 5)),
    ).to(device)

    opt = torch.optim.Adam(phi.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)

    best_auroc = -1.0
    best_ckpt = out_dir / "checkpoint_best.pt"
    for epoch in range(args.epochs):
        phi.train()
        for _batch in train_loader:
            x, y = _batch[0], _batch[1]
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(phi(x), y)
            loss.backward()
            opt.step()

        phi.eval()
        logits, labels = [], []
        with torch.no_grad():
            for _batch in val_loader:
                x, y = _batch[0], _batch[1]
                logits.append(phi(x.to(device)).cpu())
                labels.append(y)
        auroc = _auroc_binary(torch.cat(logits), torch.cat(labels))
        scheduler.step(auroc)
        print(f"[stage_a:{Path(args.config_file).stem}] epoch={epoch} val_auroc={auroc:.4f}", flush=True)
        if auroc > best_auroc:
            best_auroc = auroc
            torch.save(phi.state_dict(), best_ckpt)

    if not best_ckpt.exists():
        torch.save(phi.state_dict(), best_ckpt)

    phi.load_state_dict(torch.load(best_ckpt, map_location=device))
    G = compute_G(phi, val_loader, device=device)
    torch.save(G, out_dir / "G_cache.pt")
    print(f"[stage_a] wrote {best_ckpt} and {out_dir / 'G_cache.pt'} best_val_auroc={best_auroc:.4f}", flush=True)


if __name__ == "__main__":
    main()
