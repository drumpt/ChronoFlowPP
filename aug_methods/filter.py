#!/usr/bin/env python
"""Build filtered synthetic subsets for downstream augmentation search."""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch

from aug_methods.eval import (
    SetMulticlassClassifier,
    _load_dataset_split,
    _normalize_grid,
    _set_array_to_dict,
    _train_classifier,
)
from utils.io_utils import load_yaml_config, seed_everything
from utils.set_metrics import eventize_dataset, slice_set_batch


def _score_fake(
    model: SetMulticlassClassifier,
    fake_set: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, fake_set["values"].shape[0], batch_size):
            idx = np.arange(start, min(start + batch_size, fake_set["values"].shape[0]), dtype=np.int64)
            values, times, types, mask = slice_set_batch(fake_set, idx, device)
            logits = model(values, times, types, mask)
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def _save_subset(
    out_dir: Path,
    name: str,
    fake_arr: np.ndarray,
    fake_labels: np.ndarray,
    idx: np.ndarray,
    metadata_rows: list[dict[str, object]],
    probs: np.ndarray,
    aleatoric_arr: np.ndarray | None = None,
) -> None:
    idx = np.asarray(idx, dtype=np.int64)
    subset_dir = out_dir / name
    subset_dir.mkdir(parents=True, exist_ok=True)
    np.save(subset_dir / "set_norm.npy", fake_arr[idx].astype(np.float32))
    np.save(subset_dir / "labels.npy", fake_labels[idx].astype(np.int64))
    if aleatoric_arr is not None:
        np.save(subset_dir / "soft_labels.npy", probs[idx].astype(np.float32))
        np.save(subset_dir / "aleatoric.npy", aleatoric_arr[idx].astype(np.float32))

    kept_labels = fake_labels[idx]
    row = {
        "candidate": name,
        "n": int(len(idx)),
        "n0": int((kept_labels == 0).sum()),
        "n1": int((kept_labels == 1).sum()),
        "mean_label_prob": float(probs[idx, kept_labels].mean()) if len(idx) else float("nan"),
        "mean_p1": float(probs[idx, 1].mean()) if len(idx) else float("nan"),
        "set_path": str(subset_dir / "set_norm.npy"),
        "labels_path": str(subset_dir / "labels.npy"),
    }
    metadata_rows.append(row)


def _unique_concat(parts: list[np.ndarray]) -> np.ndarray:
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate([np.asarray(p, dtype=np.int64) for p in parts]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", default="output")
    parser.add_argument("--fake_data_path", required=True)
    parser.add_argument("--labels_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--classifier_steps", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_events", type=int, default=512)
    parser.add_argument("--encoder_dim", type=int, default=128)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")
    config = load_yaml_config(args.config_file)
    args.save_dir = os.path.join(args.output, args.name)

    print(f"[filter] device={device}")
    train_ds = _load_dataset_split(config, args, "train")
    val_ds = _load_dataset_split(config, args, "val")

    real_train = train_ds.rawdata.astype(np.float32)
    real_train_labels = train_ds.labels.astype(np.int64)
    real_val = val_ds.rawdata.astype(np.float32)
    real_val_labels = val_ds.labels.astype(np.int64)
    var_num = real_train.shape[-1]
    num_classes = int(np.unique(real_train_labels).size)

    real_train_norm = _normalize_grid(real_train, train_ds)
    real_val_norm = _normalize_grid(real_val, train_ds)
    keep = ("values", "times", "types", "mask")
    real_train_set = eventize_dataset(train_ds, real_train_norm, args.max_events, keep)
    val_set = eventize_dataset(val_ds, real_val_norm, args.max_events, keep)

    model = SetMulticlassClassifier(
        num_classes=num_classes,
        num_types=var_num,
        d_model=args.encoder_dim,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
    ).to(device)
    print("[filter] training real-only selector")
    _train_classifier(
        model,
        real_train_set,
        real_train_labels,
        val_set,
        real_val_labels,
        args.classifier_steps,
        args.batch_size,
        device,
        args.seed + 4242,
    )

    fake_arr = np.load(args.fake_data_path).astype(np.float32)
    fake_labels = np.load(args.labels_path).astype(np.int64)
    fake_set = _set_array_to_dict(fake_arr, var_num)
    T = real_train.shape[1]
    fake_set["times"] = np.round(fake_set["times"] * (T - 1)) / (T - 1)
    probs = _score_fake(model, fake_set, args.batch_size, device)
    pred = probs.argmax(axis=1)
    label_prob = probs[np.arange(len(fake_labels)), fake_labels]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    pos_idx = np.where(fake_labels == 1)[0]
    pos_order = pos_idx[np.argsort(-probs[pos_idx, 1])]
    for k in (16, 32, 64, 128, len(pos_order)):
        if k > 0:
            _save_subset(out_dir, f"pos_top{k}", fake_arr, fake_labels, pos_order[:k], rows, probs)

    pos_uncertain_order = pos_idx[np.argsort(np.abs(probs[pos_idx, 1] - 0.5))]
    for k in (32, 64, 128):
        k = min(k, len(pos_uncertain_order))
        if k > 0:
            _save_subset(out_dir, f"pos_uncertain{k}", fake_arr, fake_labels, pos_uncertain_order[:k], rows, probs)

    neg_idx = np.where(fake_labels == 0)[0]
    neg_order = neg_idx[np.argsort(-probs[neg_idx, 0])]
    for k in (32, 64, 128):
        k = min(k, len(neg_order))
        if k > 0:
            _save_subset(out_dir, f"neg_top{k}", fake_arr, fake_labels, neg_order[:k], rows, probs)

    neg_uncertain_order = neg_idx[np.argsort(np.abs(probs[neg_idx, 1] - 0.5))]
    for k in (32, 64, 128):
        k = min(k, len(neg_uncertain_order))
        if k > 0:
            _save_subset(out_dir, f"neg_uncertain{k}", fake_arr, fake_labels, neg_uncertain_order[:k], rows, probs)

    rng = np.random.default_rng(args.seed)
    for name, source_idx in (("random_pos", pos_idx), ("random_neg", neg_idx), ("random_all", np.arange(len(fake_labels)))):
        for k in (64, 128):
            if len(source_idx) >= k:
                idx = rng.choice(source_idx, size=k, replace=False)
                _save_subset(out_dir, f"{name}{k}", fake_arr, fake_labels, idx, rows, probs)

    for conf_k, unc_k in ((64, 64), (96, 32), (32, 96)):
        idx = _unique_concat([pos_order[:conf_k], pos_uncertain_order[:unc_k]])
        if len(idx):
            _save_subset(
                out_dir,
                f"hybrid_pos{conf_k}_uncertain{unc_k}",
                fake_arr,
                fake_labels,
                idx,
                rows,
                probs,
            )

    match_idx = np.where(pred == fake_labels)[0]
    match_order = match_idx[np.argsort(-label_prob[match_idx])]
    for k in (128, 256, 512, 1024, len(match_order)):
        if k > 0:
            _save_subset(out_dir, f"match_top{k}", fake_arr, fake_labels, match_order[:k], rows, probs)

    for threshold in (0.55, 0.60, 0.65, 0.70):
        idx = np.where((pred == fake_labels) & (label_prob >= threshold))[0]
        if len(idx):
            _save_subset(out_dir, f"match_conf{int(threshold * 100):02d}", fake_arr, fake_labels, idx, rows, probs)

    with (out_dir / "candidates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[filter] wrote {len(rows)} candidates to {out_dir}")
    for row in rows:
        print(
            f"[filter] {row['candidate']}: n={row['n']} n1={row['n1']} "
            f"mean_label_prob={row['mean_label_prob']:.4f}"
        )


if __name__ == "__main__":
    main()
