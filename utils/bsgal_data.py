"""
Data utilities for BSGAL (Batched Streaming Generative Active Learning)
adapted for time series classification.

Handles loading real eICU splits and pre-generated synthetic samples,
building separate DataLoaders for real / synthetic / validation streams.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.io_utils import instantiate_from_config


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_dataset_split(config: dict, args, split: str):
    """Instantiate the eICU dataset for the given split."""
    key = f"{split}_dataset"
    dl_cfg = config["dataloader"]
    ds_cfg = dl_cfg.get(key, dl_cfg["train_dataset"])
    params = dict(ds_cfg["params"])
    params["output_dir"] = args.save_dir
    params["split"] = split
    params["period"] = split
    params.pop("missing_ratio", None)
    params.pop("predict_length", None)
    return instantiate_from_config({"target": ds_cfg["target"], "params": params})


def load_real_splits(config: dict, args):
    """Load train / val / test datasets and return normalized grids + labels.

    Returns
    -------
    dict with keys: train_data, train_labels, val_data, val_labels,
                    test_data, test_labels, var_num, window, scaler
    """
    train_ds = _load_dataset_split(config, args, "train")
    val_ds = _load_dataset_split(config, args, "val")
    test_ds = _load_dataset_split(config, args, "test")

    def _norm(grid, ds):
        N, T, F = grid.shape
        return ((grid - ds.scaler.mean_) / ds.scaler.scale_).reshape(N, T, F).astype(np.float32)

    return {
        "train_data": _norm(train_ds.rawdata, train_ds),
        "train_labels": train_ds.labels.astype(np.int64),
        "val_data": _norm(val_ds.rawdata, train_ds),
        "val_labels": val_ds.labels.astype(np.int64),
        "test_data": _norm(test_ds.rawdata, train_ds),
        "test_labels": test_ds.labels.astype(np.int64),
        "var_num": train_ds.var_num,
        "window": train_ds.window,
        "scaler": train_ds.scaler,
        "train_ds": train_ds,
    }


def load_synthetic_pool(
    fake_data_path: str,
    labels_path: str,
    scaler=None,
    window: int = 1440,
    var_num: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Load pre-generated synthetic grid samples and labels.

    Expects ``fake_data_path`` to point to a (B, T, F) grid .npy and
    ``labels_path`` to a (B,) label .npy.

    If scaler is provided, normalizes the grid with the same scaler used
    for real data (since generated samples are saved in original scale).

    Returns
    -------
    (data, labels) – both as numpy arrays ready for training.
    """
    if not os.path.exists(fake_data_path):
        raise FileNotFoundError(f"Synthetic data not found: {fake_data_path}")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Synthetic labels not found: {labels_path}")

    data = np.load(fake_data_path).astype(np.float32)
    labels = np.load(labels_path).astype(np.int64)

    if data.ndim != 3:
        raise ValueError(f"Expected (B, T, F) grid, got shape {data.shape}")

    # Normalize with training scaler if provided
    if scaler is not None:
        N, T, F = data.shape
        data = ((data - scaler.mean_) / scaler.scale_).reshape(N, T, F).astype(np.float32)

    print(f"[bsgal_data] Loaded synthetic pool: {data.shape}, labels dist: "
          f"{ {int(c): int((labels == c).sum()) for c in np.unique(labels)} }")
    return data, labels


# ---------------------------------------------------------------------------
# DataLoader construction
# ---------------------------------------------------------------------------

def build_bsgal_dataloaders(
    real_train: np.ndarray,
    real_labels: np.ndarray,
    syn_data: np.ndarray,
    syn_labels: np.ndarray,
    val_data: np.ndarray,
    val_labels: np.ndarray,
    batch_size: int = 64,
    syn_batch_size: int = 32,
    val_batch_size: int = 64,
    seed: int = 12345,
) -> dict:
    """Create DataLoaders for real, synthetic, and validation streams.

    Returns dict with keys: real_loader, syn_loader, val_loader.
    """
    g = torch.Generator()
    g.manual_seed(seed)

    real_ds = TensorDataset(
        torch.from_numpy(real_train).float(),
        torch.from_numpy(real_labels).long(),
    )
    real_loader = DataLoader(
        real_ds, batch_size=batch_size, shuffle=True,
        drop_last=True, generator=g,
    )

    syn_ds = TensorDataset(
        torch.from_numpy(syn_data).float(),
        torch.from_numpy(syn_labels).long(),
    )
    syn_loader = DataLoader(
        syn_ds, batch_size=syn_batch_size, shuffle=True,
        drop_last=True, generator=g,
    )

    val_ds = TensorDataset(
        torch.from_numpy(val_data).float(),
        torch.from_numpy(val_labels).long(),
    )
    val_loader = DataLoader(
        val_ds, batch_size=val_batch_size, shuffle=False,
        drop_last=False,
    )

    return {
        "real_loader": real_loader,
        "syn_loader": syn_loader,
        "val_loader": val_loader,
    }
