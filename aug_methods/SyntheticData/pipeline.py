"""
SyntheticData pipeline for time series.

Adapted from "Is synthetic data from generative models ready for image
recognition?" (He et al., ICLR 2023) to irregular multivariate time series.

Two modes
---------
zsl  Train the downstream classifier on synthetic data only, using soft label
     KD regularization from a teacher trained on the same synthetic data.

fsl  Train with separate real (few-shot) and synthetic dataloaders.
     Optional ts2ts (SDEdit on Rectified Flow) can generate additional
     augmented variants directly from real samples.

Public entry point
------------------
    aug_evaluate_synthetic_data(config, args, save_dir, mode="fsl", ...)
Returns the same dict as utils.aug_eval.aug_evaluate:
    {"auroc": ..., "auprc": ...}  or  {"accuracy": ..., "f1": ...}
"""

from __future__ import annotations

import csv
import datetime
import os
from typing import Optional

import numpy as np
import torch

from aug_methods.eval import (
    SetMulticlassClassifier,
    _load_dataset_split,
    _normalize_grid,
    _set_array_to_dict,
    _evaluate_classifier,
)
from aug_methods._helpers import concat_set_dicts as _concat_set_dicts
from utils.set_metrics import (
    eventize_dataset,
)
from utils.io_utils import seed_everything

from aug_methods.SyntheticData.sampler import generate_ts2ts
from aug_methods.SyntheticData.trainer import train_zsl, train_fsl


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_fake_set(
    fake_data_path: str,
    labels_path: str,
    var_num: int,
    T: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load pre-generated set samples and normalise time axis."""
    fake_arr = np.load(fake_data_path).astype(np.float32)   # (B, N, 3)
    fake_labels = np.load(labels_path).astype(np.int64)
    fake_set = _set_array_to_dict(fake_arr, var_num)
    fake_set["times"] = np.round(fake_set["times"] * (T - 1)) / (T - 1)
    return fake_set, fake_labels


def _eventize_real(dataset, grid: np.ndarray, max_events: int) -> dict:
    _keep = ("values", "times", "types", "mask")
    return eventize_dataset(dataset, grid, max_events, _keep)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def aug_evaluate_synthetic_data(
    config: dict,
    args,
    save_dir: str,
    mode: str = "fsl",
    # ts2ts
    generative_model=None,
    use_ts2ts: bool = False,
    t_start: float = 0.8,
    n_variants: int = 5,
    ts2ts_steps: int = 20,
    ts2ts_batch_size: int = 32,
    # pre-generated fake data
    fake_data_path: Optional[str] = None,
    labels_path: Optional[str] = None,
    # trainer
    sl: float = 0.5,
    sl_T: float = 2.0,
    loss_weight_real: float = 1.0,
    loss_weight_syn: float = 1.0,
    # misc
    seed: int = 12345,
    gpu: int = 0,
    set_metric_options: Optional[dict] = None,
) -> dict[str, float]:
    """Run the SyntheticData augmentation evaluation.

    Parameters
    ----------
    config:           Loaded YAML config dict.
    args:             Parsed argparse namespace (needs args.name, args.save_dir).
    save_dir:         Directory where generated samples are stored.
    mode:             "zsl" (synthetic data only) or "fsl" (real few-shot + syn).
    generative_model: Pre-loaded HierarchicalRectifiedFlowFinalConditional.
                      Required when use_ts2ts=True.
    use_ts2ts:        Generate additional ts2ts variants from real training data.
    t_start:          SDEdit noise level for ts2ts (higher = closer to real).
    n_variants:       ts2ts variants per real sample.
    ts2ts_steps:      ValueFlow ODE steps for ts2ts.
    ts2ts_batch_size: Batch size for ts2ts inference.
    fake_data_path:   Path to pre-generated set_norm .npy (B, N, 3).
                      Defaults to <save_dir>/samples/generated_{name}_set_norm.npy.
    labels_path:      Path to pre-generated labels .npy.
    sl:               Soft label weight (0=hard CE, 1=KL only).
    sl_T:             KD temperature.
    loss_weight_real: FSL real-batch loss scale.
    loss_weight_syn:  FSL synthetic-batch loss scale.
    seed:             Random seed.
    gpu:              GPU index.
    set_metric_options: Dict with keys max_events, change_quantile, change_eps,
                        batch_size, encoder_dim, classifier_steps, lr, patience.

    Returns
    -------
    dict with keys auroc+auprc (binary) or accuracy+f1 (multiclass).
    """
    if mode not in ("zsl", "fsl"):
        raise ValueError(f"mode must be 'zsl' or 'fsl', got '{mode}'")

    opts = set_metric_options or {}
    max_events       = opts.get("max_events", 512)
    batch_size       = opts.get("batch_size", 64)
    encoder_dim      = opts.get("encoder_dim", 128)
    classifier_steps = opts.get("classifier_steps", 300)
    lr               = opts.get("lr", 1e-3)
    patience         = opts.get("patience", 30)

    device = torch.device(
        f"cuda:{gpu}" if gpu is not None and gpu >= 0 and torch.cuda.is_available() else "cpu"
    )
    seed_everything(seed)
    print(f"[SyntheticData] mode={mode}  use_ts2ts={use_ts2ts}  device={device}")

    # ------------------------------------------------------------------
    # 1. Load real datasets
    # ------------------------------------------------------------------
    print("[SyntheticData] Loading datasets...")
    train_ds = _load_dataset_split(config, args, "train")
    val_ds   = _load_dataset_split(config, args, "val")
    test_ds  = _load_dataset_split(config, args, "test")

    real_train      = train_ds.rawdata.astype(np.float32)
    real_train_lbls = train_ds.labels
    real_val        = val_ds.rawdata.astype(np.float32)
    real_val_lbls   = val_ds.labels
    real_test       = test_ds.rawdata.astype(np.float32)
    real_test_lbls  = test_ds.labels

    num_classes = int(np.unique(real_train_lbls).size)
    var_num     = real_train.shape[-1]
    T           = real_train.shape[1]
    print(
        f"[SyntheticData] train={len(real_train_lbls)}, val={len(real_val_lbls)}, "
        f"test={len(real_test_lbls)}, classes={num_classes}, features={var_num}"
    )

    # ------------------------------------------------------------------
    # 2. Normalise real data and eventise
    # ------------------------------------------------------------------
    print("[SyntheticData] Normalising and eventising real data...")
    real_train_norm = _normalize_grid(real_train, train_ds)
    real_val_norm   = _normalize_grid(real_val,   train_ds)
    real_test_norm  = _normalize_grid(real_test,  train_ds)

    real_train_set = _eventize_real(train_ds, real_train_norm, max_events)
    val_set        = _eventize_real(val_ds,   real_val_norm,   max_events)
    test_set       = _eventize_real(test_ds,  real_test_norm,  max_events)

    # ------------------------------------------------------------------
    # 3. Load pre-generated synthetic data (if provided)
    # ------------------------------------------------------------------
    sample_dir = os.path.join(save_dir, "samples")
    if fake_data_path is None:
        fake_data_path = os.path.join(sample_dir, f"generated_{args.name}_set_norm.npy")
    if labels_path is None:
        labels_path = os.path.join(sample_dir, f"generated_{args.name}_labels.npy")

    has_fake = os.path.exists(fake_data_path) and os.path.exists(labels_path)
    if has_fake:
        print(f"[SyntheticData] Loading pre-generated fake data from {fake_data_path}")
        fake_set, fake_labels = _load_fake_set(fake_data_path, labels_path, var_num, T)
        print(f"[SyntheticData] fake samples={len(fake_labels)}, "
              f"avg events={fake_set['mask'].sum(1).mean():.1f}")
    else:
        print("[SyntheticData] No pre-generated fake data found.")
        fake_set    = None
        fake_labels = np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------
    # 4. ts2ts generation (SDEdit on real training data)
    # ------------------------------------------------------------------
    ts2ts_set    = None
    ts2ts_labels = np.zeros(0, dtype=np.int64)
    if use_ts2ts:
        if generative_model is None:
            raise ValueError("generative_model must be provided when use_ts2ts=True")
        print(
            f"[SyntheticData] ts2ts: t_start={t_start}, n_variants={n_variants}, "
            f"steps={ts2ts_steps}"
        )
        ts2ts_set, ts2ts_labels = generate_ts2ts(
            model=generative_model,
            real_set=real_train_set,
            real_labels=real_train_lbls,
            t_start=t_start,
            n_variants_per_sample=n_variants,
            device=device,
            batch_size=ts2ts_batch_size,
            steps=ts2ts_steps,
        )
        print(f"[SyntheticData] ts2ts generated {len(ts2ts_labels)} samples")

    # ------------------------------------------------------------------
    # 5. Assemble synthetic dataset
    # ------------------------------------------------------------------
    parts_set    = [s for s in [fake_set, ts2ts_set] if s is not None]
    parts_labels = [l for l in [fake_labels, ts2ts_labels] if len(l) > 0]

    if not parts_set:
        raise RuntimeError(
            "No synthetic data available. Provide fake_data_path or set use_ts2ts=True."
        )

    syn_set = parts_set[0]
    for extra in parts_set[1:]:
        syn_set = _concat_set_dicts(syn_set, extra)
    syn_labels = np.concatenate(parts_labels, axis=0).astype(np.int64)
    print(f"[SyntheticData] total syn samples={len(syn_labels)}")

    # ------------------------------------------------------------------
    # 6. Build and train classifier
    # ------------------------------------------------------------------
    model = SetMulticlassClassifier(
        num_classes=num_classes,
        num_types=var_num,
        d_model=encoder_dim,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
    ).to(device)

    if mode == "zsl":
        print("[SyntheticData] Training ZSL classifier (syn only + soft label)...")
        train_zsl(
            model=model,
            syn_set=syn_set,
            syn_labels=syn_labels,
            val_set=val_set,
            val_labels=real_val_lbls,
            steps=classifier_steps,
            batch_size=batch_size,
            device=device,
            seed=seed,
            lr=lr,
            patience=patience,
            sl=sl,
            sl_T=sl_T,
        )
    else:  # fsl
        print("[SyntheticData] Training FSL classifier (real + syn, weighted loss)...")
        train_fsl(
            model=model,
            real_set=real_train_set,
            real_labels=real_train_lbls,
            syn_set=syn_set,
            syn_labels=syn_labels,
            val_set=val_set,
            val_labels=real_val_lbls,
            steps=classifier_steps,
            batch_size_real=min(batch_size // 2, len(real_train_lbls)),
            batch_size_syn=batch_size,
            device=device,
            seed=seed,
            lr=lr,
            patience=patience,
            sl=sl,
            sl_T=sl_T,
            loss_weight_real=loss_weight_real,
            loss_weight_syn=loss_weight_syn,
        )

    # ------------------------------------------------------------------
    # 7. Evaluate on real test set
    # ------------------------------------------------------------------
    print("[SyntheticData] Evaluating on real test set...")
    results = _evaluate_classifier(model, test_set, real_test_lbls, batch_size, device)

    if "auroc" in results:
        print(
            f"[SyntheticData] RESULT  mode={mode}  "
            f"AUROC={results['auroc']:.4f}  AUPRC={results['auprc']:.4f}"
        )
    else:
        print(
            f"[SyntheticData] RESULT  mode={mode}  "
            f"Acc={results['accuracy']:.4f}  F1={results['f1']:.4f}"
        )

    # ------------------------------------------------------------------
    # 8. Save to CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(save_dir, "aug_eval_results.csv")
    row = {
        "timestamp":    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method":       f"synthetic_data_{mode}" + ("_ts2ts" if use_ts2ts else ""),
        "t_start":      t_start if use_ts2ts else "",
        "n_variants":   n_variants if use_ts2ts else "",
        "sl":           sl,
        "sl_T":         sl_T,
        "loss_w_real":  loss_weight_real if mode == "fsl" else "",
        "loss_w_syn":   loss_weight_syn  if mode == "fsl" else "",
        "train_real":   len(real_train_lbls),
        "train_fake":   len(syn_labels),
        "test_size":    len(real_test_lbls),
        **results,
    }
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"[SyntheticData] Results saved to {csv_path}")

    return results
