#!/usr/bin/env python3
"""Stage A of TarDiff: pre-train TimesNet φ* and cache influence vector G.

Outputs:
    <output_dir>/checkpoint_best.pt   -- best val-AUROC TimesNet state dict
    <output_dir>/G_cache.pt           -- flat fp32 tensor (1D) of size |φ params|
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from aug_methods.tardiff.influence import compute_G
from aug_methods.tardiff.timesnet import _TimesNet


def _load_raw_split(data_root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    x0 = np.load(data_root / f"eicu_{split}_data_0.npy").astype(np.float32)
    x1 = np.load(data_root / f"eicu_{split}_data_1.npy").astype(np.float32)
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([np.zeros(len(x0), dtype=np.int64), np.ones(len(x1), dtype=np.int64)])
    return x, y


def _fit_standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = x.reshape(-1, x.shape[-1])
    mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = flat.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def _to_dataset(x: np.ndarray, y: np.ndarray, mean: np.ndarray | None, std: np.ndarray | None) -> TensorDataset:
    if mean is not None and std is not None:
        x = (x - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def _auroc_binary(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Rank-based AUROC for binary labels without sklearn dependency."""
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
    # Mann-Whitney U
    ranks = np.arange(1, len(y_sorted) + 1)
    pos_rank_sum = ranks[y_sorted == 1].sum()
    u = pos_rank_sum - pos * (pos + 1) / 2
    return float(u / (pos * neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--seq_length", type=int, default=1440)
    ap.add_argument("--feature_size", type=int, default=11)
    ap.add_argument("--num_classes", type=int, default=2)
    ap.add_argument("--n_blocks", type=int, default=6)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--d_ff", type=int, default=64)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--no_standardize",
        action="store_true",
        help="Disable train-split StandardScaler normalization. Default matches TarDiff Stage B input scale.",
    )
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    train_x, train_y = _load_raw_split(data_root, "train")
    val_x, val_y = _load_raw_split(data_root, "val")
    if args.no_standardize:
        mean, std = None, None
    else:
        mean, std = _fit_standardizer(train_x)
        torch.save(
            {"mean": torch.from_numpy(mean), "std": torch.from_numpy(std)},
            out_dir / "standardizer.pt",
        )
    train_ds = _to_dataset(train_x, train_y, mean, std)
    val_ds = _to_dataset(val_x, val_y, mean, std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    phi = _TimesNet(
        seq_length=args.seq_length,
        feature_size=args.feature_size,
        num_classes=args.num_classes,
        n_blocks=args.n_blocks,
        d_model=args.d_model,
        d_ff=args.d_ff,
        top_k=args.top_k,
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
        all_logits, all_y = [], []
        with torch.no_grad():
            for _batch in val_loader:
                x, y = _batch[0], _batch[1]
                all_logits.append(phi(x.to(device)).cpu())
                all_y.append(y)
        auroc = _auroc_binary(torch.cat(all_logits), torch.cat(all_y))
        scheduler.step(auroc)
        print(f"[stage_a] epoch={epoch} val_auroc={auroc:.4f}")
        if auroc > best_auroc:
            best_auroc = auroc
            torch.save(phi.state_dict(), best_ckpt)

    # Always ensure a checkpoint exists, even if val has single-class (rare edge case)
    if not best_ckpt.exists():
        torch.save(phi.state_dict(), best_ckpt)

    # Compute G on the val split
    phi.load_state_dict(torch.load(best_ckpt, map_location=device))
    G = compute_G(phi, val_loader, device=device)
    torch.save(G, out_dir / "G_cache.pt")
    print(f"[stage_a] wrote {best_ckpt} and {out_dir / 'G_cache.pt'} (best_val_auroc={best_auroc:.4f})")


if __name__ == "__main__":
    main()
