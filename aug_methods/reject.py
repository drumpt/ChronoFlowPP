"""Rejection filter for generated fake samples.

Train a classifier on REAL and drop fake samples whose predicted class
does not match their conditional label. Writes the filtered
`set_norm.npy` and `labels.npy` to `<save_dir>/samples_rejected/` so
`aug_evaluate` can load them via --aug_fake_data_path / --aug_labels_path.
"""
import argparse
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
from utils.set_metrics import (
    eventize_dataset,
    slice_set_batch,
)


def _predict_labels(model, set_data, batch_size, device):
    model.eval()
    n = set_data["values"].shape[0]
    out = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = np.arange(start, min(start + batch_size, n), dtype=np.int64)
            values, times, types, mask = slice_set_batch(set_data, idx, device)
            out.append(model(values, times, types, mask).argmax(-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--save_dir", default=None)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--classifier_steps", type=int, default=300)
    ap.add_argument("--max_events", type=int, default=512)
    ap.add_argument("--encoder_dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--change_quantile", type=float, default=0.10)
    ap.add_argument("--suffix", default="rejected",
                    help="Output subdir name under save_dir (default: 'rejected').")
    args = ap.parse_args()

    if args.save_dir is None:
        args.save_dir = os.path.join("output", args.name)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    config = load_yaml_config(args.config)

    print("[reject] Loading real datasets...")
    train_ds = _load_dataset_split(config, args, "train")
    val_ds = _load_dataset_split(config, args, "val")
    real_train = train_ds.rawdata.astype(np.float32)
    real_val = val_ds.rawdata.astype(np.float32)
    real_train_lbl = train_ds.labels
    real_val_lbl = val_ds.labels
    num_classes = int(np.unique(real_train_lbl).size)
    var_num = real_train.shape[-1]

    sample_dir = os.path.join(args.save_dir, "samples")
    fake_norm_path = os.path.join(sample_dir, f"generated_{args.name}_set_norm.npy")
    fake_raw_path = os.path.join(sample_dir, f"generated_{args.name}_set.npy")
    lbl_path = os.path.join(sample_dir, f"generated_{args.name}_labels.npy")
    for p in (fake_norm_path, fake_raw_path, lbl_path):
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    fake_norm = np.load(fake_norm_path).astype(np.float32)
    fake_raw = np.load(fake_raw_path).astype(np.float32)
    fake_labels = np.load(lbl_path).astype(np.int64)
    print(f"[reject] fake loaded: n={len(fake_labels)} norm.shape={fake_norm.shape}")

    # Build the eventized dict the classifier expects
    T = real_train.shape[1]
    fake_set = _set_array_to_dict(fake_norm, var_num)
    fake_set["times"] = np.round(fake_set["times"] * (T - 1)) / (T - 1)

    # Train classifier on real
    print("[reject] Normalizing + eventizing real train/val...")
    real_train_n = _normalize_grid(real_train, train_ds)
    real_val_n = _normalize_grid(real_val, train_ds)
    _keep = ("values", "times", "types", "mask")
    real_train_set = eventize_dataset(train_ds, real_train_n, args.max_events, _keep)
    real_val_set = eventize_dataset(val_ds, real_val_n, args.max_events, _keep)

    print("[reject] Training classifier on real...")
    model = SetMulticlassClassifier(
        num_classes=num_classes, num_types=var_num,
        d_model=args.encoder_dim, n_heads=4, n_layers=2, dropout=0.1,
    ).to(device)
    _train_classifier(
        model, real_train_set, real_train_lbl, real_val_set, real_val_lbl,
        args.classifier_steps, args.batch_size, device, args.seed,
        lr=args.lr, patience=args.patience,
    )

    # Predict and filter
    print("[reject] Predicting on fake...")
    preds = _predict_labels(model, fake_set, args.batch_size, device)
    keep = preds == fake_labels

    print(f"\n[reject] Kept {keep.sum()}/{len(keep)} ({100*keep.mean():.1f}%)")
    for c in range(num_classes):
        mask_c = fake_labels == c
        kept_c = keep & mask_c
        print(f"  class {c}: {kept_c.sum()}/{mask_c.sum()} "
              f"({100*kept_c.sum()/max(mask_c.sum(),1):.1f}%)")

    # Save filtered arrays
    out_dir = os.path.join(args.save_dir, f"samples_{args.suffix}")
    os.makedirs(out_dir, exist_ok=True)
    out_norm = os.path.join(out_dir, f"generated_{args.name}_set_norm.npy")
    out_raw = os.path.join(out_dir, f"generated_{args.name}_set.npy")
    out_lbl = os.path.join(out_dir, f"generated_{args.name}_labels.npy")
    np.save(out_norm, fake_norm[keep])
    np.save(out_raw, fake_raw[keep])
    np.save(out_lbl, fake_labels[keep])
    print(f"[reject] Saved filtered samples to {out_dir}")


if __name__ == "__main__":
    main()
