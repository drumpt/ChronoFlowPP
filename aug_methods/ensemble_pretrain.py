#!/usr/bin/env python
"""Pretrain real-only classifier ensemble. One-shot; outputs reused by guided fake sampling."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from aug_methods.eval import (
    SetMulticlassClassifier,
    _load_dataset_split,
    _normalize_grid,
    _train_classifier,
)
from utils.io_utils import load_yaml_config, seed_everything
from utils.set_metrics import eventize_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", default="output")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seeds", default="12345,12346,12347,12348,12349")
    parser.add_argument("--classifier_steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_events", type=int, default=512)
    parser.add_argument("--encoder_dim", type=int, default=128)
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")
    config = load_yaml_config(args.config_file)
    args.save_dir = os.path.join(args.output, args.name)

    if args.out_dir is None:
        args.out_dir = os.path.join(args.save_dir, "pretrained_ensemble")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = _load_dataset_split(config, args, "train")
    val_ds = _load_dataset_split(config, args, "val")
    real_train = train_ds.rawdata.astype(np.float32)
    real_train_labels = train_ds.labels.astype(np.int64)
    real_val = val_ds.rawdata.astype(np.float32)
    real_val_labels = val_ds.labels.astype(np.int64)
    var_num = real_train.shape[-1]
    num_classes = int(np.unique(real_train_labels).size)
    T = real_train.shape[1]

    real_train_norm = _normalize_grid(real_train, train_ds)
    real_val_norm = _normalize_grid(real_val, train_ds)
    keep = ("values", "times", "types", "mask")
    real_train_set = eventize_dataset(train_ds, real_train_norm, args.max_events, keep)
    val_set = eventize_dataset(val_ds, real_val_norm, args.max_events, keep)

    metadata = {
        "num_classes": num_classes,
        "num_types": var_num,
        "encoder_dim": args.encoder_dim,
        "max_events": args.max_events,
        "T": int(T),
        "real_class_counts": np.bincount(real_train_labels, minlength=num_classes).astype(np.int64).tolist(),
        "seeds": seeds,
        "classifier_steps": args.classifier_steps,
    }

    with (out_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    for seed in seeds:
        ckpt_path = out_dir / f"seed_{seed}.pt"
        if ckpt_path.exists():
            print(f"[pretrain] seed={seed}: checkpoint exists at {ckpt_path}, skipping")
            continue
        print(f"[pretrain] training seed={seed}")
        seed_everything(seed)
        model = SetMulticlassClassifier(
            num_classes=num_classes,
            num_types=var_num,
            d_model=args.encoder_dim,
            n_heads=4,
            n_layers=2,
            dropout=0.1,
        ).to(device)
        _train_classifier(
            model,
            real_train_set,
            real_train_labels,
            val_set,
            real_val_labels,
            args.classifier_steps,
            args.batch_size,
            device,
            seed,
        )
        torch.save({"state_dict": model.state_dict(), "seed": seed}, ckpt_path)
        print(f"[pretrain] saved seed={seed} to {ckpt_path}")

    print(f"[pretrain] done; ensemble dir = {out_dir}")


if __name__ == "__main__":
    main()
