"""
Augmentation evaluation: train a downstream set-transformer classifier on
real + synthetic data and test on held-out real data.

Real data  : grid (N, T, F) + dataset obs_mask → set dict
Fake data  : generated_{name}_set_norm.npy (B, N, 3) [value, feat_id, time]
             loaded directly as set, no re-eventization needed.

Supported aug_method values
---------------------------
none          Baseline: train on real train data only.
append        Concatenate all synthetic samples to real train data.
oversample    Concatenate synthetic samples, then oversample each class so
              that every class has as many samples as the largest real class.
synthetic_only Train only on synthetic data (diagnostic upper-bound check).
"""

from __future__ import annotations

import csv
import datetime
import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, f1_score
from torch import nn
from tqdm import tqdm

from utils.io_utils import instantiate_from_config, seed_everything
from utils.set_metrics import (
    SetMetricEncoder,
    eventize_dataset,
    slice_set_batch,
    random_choice,
)

from aug_methods import AUG_METHODS, build_aug_set as _build_aug_set
from aug_methods import latent_mixup


# ---------------------------------------------------------------------------
# Multiclass classifier head
# ---------------------------------------------------------------------------

class SetMulticlassClassifier(nn.Module):
    def __init__(self, num_classes: int, num_types: int, **encoder_kwargs):
        super().__init__()
        self.encoder = SetMetricEncoder(num_types=num_types, use_value=True, **encoder_kwargs)
        d_model = encoder_kwargs.get("d_model", 128)
        self.head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        values: torch.Tensor,
        times: torch.Tensor,
        types: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        pooled = self.encoder(values, times, types, mask)
        return self.head(pooled)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load_dataset_split(config: dict, args, split: str):
    """Instantiate the dataset for the given split ('train', 'val', or 'test').
    Falls back to train_dataset config with split overridden when val_dataset is absent.
    """
    key = f"{split}_dataset"
    dl_cfg = config["dataloader"]
    if key in dl_cfg:
        ds_cfg = dl_cfg[key]
    else:
        # Use train config as template, override split
        ds_cfg = dl_cfg["train_dataset"]
    params = dict(ds_cfg["params"])
    params["output_dir"] = args.save_dir
    params["split"] = split
    params["period"] = split
    params.pop("missing_ratio", None)
    params.pop("predict_length", None)
    ds_cfg_copy = {"target": ds_cfg["target"], "params": params}
    return instantiate_from_config(ds_cfg_copy)


def _normalize_grid(grid: np.ndarray, dataset) -> np.ndarray:
    """Normalize a (N, T, F) grid using the dataset's scaler.

    Cells whose original (un-normalized) value is exactly 0 are preserved
    as 0 after normalization. This keeps the missing-cell sentinel of 0
    consistent with the dataset's __getitem__ output and lets the
    downstream `(grid != 0)` filter correctly identify missing cells.
    """
    N, T, F = grid.shape
    flat = grid.reshape(-1, F).astype(np.float64)
    flat_norm = dataset.scaler.transform(flat)
    flat_norm = np.where(flat == 0, 0.0, flat_norm)
    return flat_norm.reshape(N, T, F).astype(np.float32)



def _set_array_to_dict(set_arr: np.ndarray, var_num: int) -> dict[str, np.ndarray]:
    """Convert (B, N, 3) set array [value, feat_id, time] to set dict.

    Columns: 0=value, 1=feat_id, 2=time  (same layout as solver.py set_samples).
    Mask: events where any of the three fields is non-zero.
    """
    mask = np.any(set_arr != 0, axis=-1)  # (B, N)
    types = np.clip(np.round(set_arr[:, :, 1]), 0, var_num - 1).astype(np.int64)
    return {
        "values": set_arr[:, :, 0].astype(np.float32),
        "times": set_arr[:, :, 2].astype(np.float32),
        "types": types,
        "mask": mask,
    }


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def _val_loss(
    model: SetMulticlassClassifier,
    set_data: dict[str, np.ndarray],
    labels: np.ndarray,
    val_idx: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(val_idx), batch_size):
            idx = val_idx[start : start + batch_size]
            values, times, types, mask = slice_set_batch(set_data, idx, device)
            tgt = torch.from_numpy(labels[idx]).long().to(device)
            loss = F.cross_entropy(model(values, times, types, mask), tgt, reduction="sum")
            total += loss.item()
            count += len(idx)
    model.train()
    return total / max(count, 1)


def _train_classifier(
    model: SetMulticlassClassifier,
    set_data: dict[str, np.ndarray],
    labels: np.ndarray,
    val_set: dict[str, np.ndarray],
    val_labels: np.ndarray,
    steps: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    lr: float = 1e-3,
    patience: int = 30,
    val_check_every: int = 10,
    soft_targets: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
    distill_lambda: float = 0.0,
    distill_temperature: float = 2.0,
    use_ema: bool = False,
    ema_decay: float = 0.999,
    latent_mixup_lambda: float = 0.0,
    latent_mixup_alpha: float = 0.4,
    latent_mixup_pair_mode: str = "pos_pos",
    n_real: int = 0,
    curriculum_synth_decay: bool = False,
    class_balanced_sampler: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    n = len(labels)
    all_idx = np.arange(n, dtype=np.int64)
    batch_probs = None
    if class_balanced_sampler:
        cls, counts = np.unique(labels, return_counts=True)
        cls_weight = {int(c): 1.0 / float(n_cls) for c, n_cls in zip(cls, counts)}
        weights = np.array([cls_weight[int(y)] for y in labels], dtype=np.float64)
        batch_probs = weights / weights.sum()

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0

    ema_state = None
    if use_ema:
        ema_state = {k: v.clone().detach() for k, v in model.state_dict().items()}

    # Latent mixup setup (modes documented in aug_methods.latent_mixup).
    mixup_state = (
        latent_mixup.setup(labels, n_real, latent_mixup_pair_mode)
        if latent_mixup_lambda > 0 else None
    )

    pbar = tqdm(range(steps), desc="Training classifier", unit="step", dynamic_ncols=True)
    for step in pbar:
        if batch_probs is None:
            idx = random_choice(rng, all_idx, batch_size)
        else:
            idx = rng.choice(all_idx, size=batch_size, replace=n < batch_size, p=batch_probs)
        values, times, types, mask = slice_set_batch(set_data, idx, device)
        logits = model(values, times, types, mask)
        if soft_targets is not None:
            if distill_lambda > 0.0:
                # Hinton-style: hard CE + lambda * KL(soft || softmax(logits/T)) * T^2
                hard_tgt = torch.from_numpy(labels[idx]).long().to(device)
                s = torch.from_numpy(soft_targets[idx]).float().to(device)
                T = float(distill_temperature)
                hard_loss_per = F.cross_entropy(logits, hard_tgt, reduction="none")
                log_probs_T = F.log_softmax(logits / T, dim=-1)
                s_clip = torch.clamp(s, min=1e-12)
                # KL(s || p_T) = sum(s log s) - sum(s log p_T)
                soft_loss_per = -(s * log_probs_T).sum(dim=-1) + (s * torch.log(s_clip)).sum(dim=-1)
                soft_loss_per = (T * T) * soft_loss_per
                per_sample_loss = hard_loss_per + distill_lambda * soft_loss_per
            else:
                s = torch.from_numpy(soft_targets[idx]).float().to(device)
                log_probs = F.log_softmax(logits, dim=-1)
                per_sample_loss = -(s * log_probs).sum(dim=-1)
            if sample_weights is not None:
                w = torch.from_numpy(sample_weights[idx]).float().to(device)
                loss = (per_sample_loss * w).sum() / w.sum().clamp(min=1e-8)
            else:
                loss = per_sample_loss.mean()
        else:
            tgt = torch.from_numpy(labels[idx]).long().to(device)
            if curriculum_synth_decay and n_real > 0:
                is_synth = (idx >= n_real).astype(np.float32)
                decay = max(0.0, 1.0 - 2.0 * step / max(steps, 1))
                w_step = (1.0 - is_synth) + is_synth * decay
                w_t = torch.from_numpy(w_step).float().to(device)
                ce = F.cross_entropy(logits, tgt, reduction="none")
                loss = (ce * w_t).sum() / w_t.sum().clamp(min=1e-8)
            else:
                loss = F.cross_entropy(logits, tgt)

        if mixup_state is not None:
            mixup_loss = latent_mixup.compute_loss(
                model, set_data, mixup_state, batch_size,
                latent_mixup_alpha, device, rng,
            )
            loss = loss + latent_mixup_lambda * mixup_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ema_state is not None:
            with torch.no_grad():
                cur = model.state_dict()
                for k, v in ema_state.items():
                    if v.dtype.is_floating_point:
                        v.mul_(ema_decay).add_(cur[k].detach(), alpha=1.0 - ema_decay)
                    else:
                        ema_state[k] = cur[k].clone().detach()

        if step % max(1, val_check_every) == 0:
            val_idx = np.arange(len(val_labels), dtype=np.int64)
            val_loss = _val_loss(model, val_set, val_labels, val_idx, batch_size, device)
            pbar.set_postfix(train_loss=f"{loss.item():.4f}", val_loss=f"{val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    pbar.set_description(f"Early stop at step {step}")
                    break

    if use_ema and ema_state is not None:
        model.load_state_dict(ema_state)
    else:
        model.load_state_dict(best_state)


def _classifier_probs(
    model: SetMulticlassClassifier,
    set_data: dict[str, np.ndarray],
    labels: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    all_logits = []
    n = len(labels)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = np.arange(start, min(start + batch_size, n), dtype=np.int64)
            values, times, types, mask = slice_set_batch(set_data, idx, device)
            logits = model(values, times, types, mask)
            all_logits.append(logits.cpu().numpy())
    all_logits = np.concatenate(all_logits, axis=0)
    return torch.softmax(torch.from_numpy(all_logits), dim=-1).numpy()


def _metrics_from_probs(probs_all: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = probs_all.argmax(axis=1)
    num_classes = probs_all.shape[1]
    results: dict[str, float] = {}
    if num_classes == 2:
        pos_probs = probs_all[:, 1]
        try:
            results["auroc"] = float(roc_auc_score(labels, pos_probs))
        except ValueError:
            results["auroc"] = float("nan")
        try:
            results["auprc"] = float(average_precision_score(labels, pos_probs))
        except ValueError:
            results["auprc"] = float("nan")
    else:
        results["accuracy"] = float(accuracy_score(labels, preds))
        results["f1"] = float(f1_score(labels, preds, average="macro", zero_division=0))
    return results


def _evaluate_classifier(
    model: SetMulticlassClassifier,
    set_data: dict[str, np.ndarray],
    labels: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    probs_all = _classifier_probs(model, set_data, labels, batch_size, device)
    preds = probs_all.argmax(axis=1)
    num_classes = probs_all.shape[1]

    results = {}
    if num_classes == 2:
        pos_probs = probs_all[:, 1]
        try:
            results["auroc"] = float(roc_auc_score(labels, pos_probs))
        except ValueError:
            results["auroc"] = float("nan")
        try:
            results["auprc"] = float(average_precision_score(labels, pos_probs))
        except ValueError:
            results["auprc"] = float("nan")
    else:
        results["accuracy"] = float(accuracy_score(labels, preds))
        results["f1"] = float(f1_score(labels, preds, average="macro"))

    return results


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def aug_evaluate(
    config: dict,
    args,
    save_dir: str,
    aug_method: str = "append",
    fake_data_path: Optional[str] = None,
    labels_path: Optional[str] = None,
    soft_labels_path: Optional[str] = None,
    aleatoric_path: Optional[str] = None,
    soft_alpha: float = 0.0,
    final_n_models: int = 1,
    distill_lambda: float = 0.0,
    distill_temperature: float = 2.0,
    weight_mode: str = "aleatoric",
    pretrained_ensemble_dir: Optional[str] = None,
    use_ema: bool = False,
    ema_decay: float = 0.999,
    latent_mixup_lambda: float = 0.0,
    latent_mixup_alpha: float = 0.4,
    latent_mixup_pair_mode: str = "pos_pos",
    curriculum_synth_decay: bool = False,
    seed: int = 12345,
    gpu: int = 0,
    set_metric_options: Optional[dict] = None,
) -> dict[str, float]:
    """
    Run the augmentation evaluation experiment.

    Parameters
    ----------
    config        : Loaded YAML config dict.
    args          : Parsed argparse namespace (needs args.name, args.save_dir).
    save_dir      : Directory where generated samples are stored.
    aug_method    : One of 'none', 'append', 'oversample', 'synthetic_only'.
    fake_data_path: Path to generated set_norm samples (.npy, shape B,N,3).
                    Defaults to <save_dir>/samples/generated_{name}_set_norm.npy.
    labels_path   : Path to generated labels (.npy). Defaults to
                    <save_dir>/samples/generated_{name}_labels.npy.
    seed          : Random seed.
    gpu           : GPU index.
    set_metric_options: Dict with keys max_events, change_quantile, change_eps,
                        batch_size, encoder_dim, classifier_steps.

    Returns
    -------
    dict with keys: auroc + auprc (binary) or accuracy + f1 (multiclass).
    """
    opts = set_metric_options or {}
    max_events = opts.get("max_events", 512)
    batch_size = opts.get("batch_size", 64)
    encoder_dim = opts.get("encoder_dim", 128)
    classifier_steps = opts.get("classifier_steps", 300)
    classifier_epochs = opts.get("classifier_epochs", None)
    lr = opts.get("lr", 1e-3)
    patience = opts.get("patience", 30)
    patience_epochs = opts.get("patience_epochs", None)
    class_balanced_sampler = bool(opts.get("class_balanced_sampler", False))
    # val_check_every is in optimizer steps. Default 10 keeps the legacy
    # behavior; if patience_epochs is set we switch to once-per-epoch checks
    # so that "patience" cleanly counts epochs.
    val_check_every = 10

    device = torch.device(f"cuda:{gpu}" if gpu is not None and gpu >= 0 and torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    print(f"[aug_eval] method={aug_method}  device={device}")
    print(f"[aug_eval] class_balanced_sampler={class_balanced_sampler}")

    # ------------------------------------------------------------------
    # 1. Load real train / test datasets
    # ------------------------------------------------------------------
    print("[aug_eval] Loading datasets...")
    train_ds = _load_dataset_split(config, args, "train")
    val_ds   = _load_dataset_split(config, args, "val")
    test_ds  = _load_dataset_split(config, args, "test")

    real_train = train_ds.rawdata.astype(np.float32)
    real_train_labels = train_ds.labels
    real_val = val_ds.rawdata.astype(np.float32)
    real_val_labels = val_ds.labels
    real_test = test_ds.rawdata.astype(np.float32)
    real_test_labels = test_ds.labels

    num_classes = int(np.unique(real_train_labels).size)
    var_num = real_train.shape[-1]
    print(f"[aug_eval] real train={len(real_train_labels)}, val={len(real_val_labels)}, test={len(real_test_labels)}, classes={num_classes}, features={var_num}")

    # ------------------------------------------------------------------
    # 2. Load fake set samples (normalized, arbitrary time)
    # ------------------------------------------------------------------
    sample_dir = os.path.join(save_dir, "samples")
    seed_tag = f"_seed{int(seed)}"
    if fake_data_path is None:
        # Prefer seed-tagged path (new convention); fall back to seed-less
        # path for backward compatibility with samples saved before seed
        # tagging was added.
        candidate = os.path.join(sample_dir, f"generated_{args.name}{seed_tag}_set_norm.npy")
        legacy = os.path.join(sample_dir, f"generated_{args.name}_set_norm.npy")
        fake_data_path = candidate if os.path.exists(candidate) else legacy
    if labels_path is None:
        candidate = os.path.join(sample_dir, f"generated_{args.name}{seed_tag}_labels.npy")
        legacy = os.path.join(sample_dir, f"generated_{args.name}_labels.npy")
        labels_path = candidate if os.path.exists(candidate) else legacy

    if aug_method != "none":
        if not os.path.exists(fake_data_path):
            raise FileNotFoundError(f"Generated set samples not found: {fake_data_path}")
        if not os.path.exists(labels_path):
            raise FileNotFoundError(
                f"Generated labels not found: {labels_path}\n"
                "Run --sample first to generate samples with labels."
            )
        print(f"[aug_eval] Loading fake data from {fake_data_path}...")
        fake_arr = np.load(fake_data_path).astype(np.float32)   # (B, N, 3)
        fake_labels = np.load(labels_path).astype(np.int64)
        fake_set = _set_array_to_dict(fake_arr, var_num)
        T = real_train.shape[1]
        fake_set["times"] = np.round(fake_set["times"] * (T - 1)) / (T - 1)
        fake_avg_events = fake_set["mask"].sum(axis=1).mean()
        fake_label_dist = {int(c): int((fake_labels == c).sum()) for c in np.unique(fake_labels)}
        print(f"[aug_eval] fake samples={len(fake_labels)}, avg events/sample={fake_avg_events:.1f}, label dist={fake_label_dist}")
    else:
        fake_set = {"values": np.zeros((0, 1), dtype=np.float32),
                    "times":  np.zeros((0, 1), dtype=np.float32),
                    "types":  np.zeros((0, 1), dtype=np.int64),
                    "mask":   np.zeros((0, 1), dtype=bool)}
        fake_labels = np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------
    # 3. Normalize real data and convert to set format
    # ------------------------------------------------------------------
    print("[aug_eval] Normalizing real data...")
    real_train_norm = _normalize_grid(real_train, train_ds)
    real_val_norm   = _normalize_grid(real_val,   train_ds)
    real_test_norm  = _normalize_grid(real_test,  train_ds)

    _keep = ("values", "times", "types", "mask")
    print("[aug_eval] Eventizing real data...")
    real_train_set = eventize_dataset(train_ds, real_train_norm, max_events, _keep)
    val_set        = eventize_dataset(val_ds,   real_val_norm,   max_events, _keep)
    test_set       = eventize_dataset(test_ds,  real_test_norm,  max_events, _keep)
    real_avg_events = real_train_set["mask"].sum(axis=1).mean()
    real_label_dist = {int(c): int((real_train_labels == c).sum()) for c in np.unique(real_train_labels)}
    print(f"[aug_eval] real train avg events/sample={real_avg_events:.1f}, label dist={real_label_dist}")

    # ------------------------------------------------------------------
    # 4. Build augmented training set
    # ------------------------------------------------------------------
    aug_set, aug_labels = _build_aug_set(
        real_train_set, real_train_labels,
        fake_set, fake_labels,
        aug_method, seed,
    )
    print(f"[aug_eval] aug train size={len(aug_labels)} (real={len(real_train_labels)}, fake={len(fake_labels)})")

    soft_targets = None
    sample_weights = None
    if aug_method == "full_distill":
        if pretrained_ensemble_dir is None:
            raise ValueError("aug_method='full_distill' requires --aug_pretrained_ensemble_dir")
        import json as _json
        from pathlib import Path as _Path
        ed = _Path(pretrained_ensemble_dir)
        if not ed.exists():
            raise FileNotFoundError(f"pretrained ensemble dir not found: {ed}")
        # Load all member checkpoints
        ensemble_models = []
        for ckpt_path in sorted(ed.glob("seed_*.pt")):
            ckpt = torch.load(ckpt_path, map_location=device)
            m = SetMulticlassClassifier(
                num_classes=num_classes, num_types=var_num,
                d_model=encoder_dim, n_heads=4, n_layers=2, dropout=0.1,
            ).to(device)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            ensemble_models.append(m)
        if not ensemble_models:
            raise FileNotFoundError(f"no seed_*.pt under {ed}")
        print(f"[aug_eval] full_distill: loaded {len(ensemble_models)} teacher members from {ed}")

        def _stack_p1(set_dict, n):
            ps = []
            for tm in ensemble_models:
                pr = _classifier_probs(tm, set_dict, np.zeros(n, dtype=np.int64), batch_size, device)
                ps.append(pr[:, 1])
            return np.stack(ps, axis=0)

        eps_ = 1e-12
        real_p1 = _stack_p1(real_train_set, len(real_train_labels))
        fake_p1 = _stack_p1(fake_set, len(fake_labels))
        def _mean_aleo(p1):
            mp = p1.mean(axis=0)
            mpc = np.clip(mp, eps_, 1 - eps_)
            pc = np.clip(p1, eps_, 1 - eps_)
            per_H = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
            aleo = per_H.mean(axis=0)
            return mp, aleo
        real_mean_p1, real_aleo = _mean_aleo(real_p1)
        fake_mean_p1, fake_aleo = _mean_aleo(fake_p1)
        log_C = float(np.log(max(num_classes, 2)))
        real_soft = np.stack([1.0 - real_mean_p1, real_mean_p1], axis=1).astype(np.float32)
        fake_soft = np.stack([1.0 - fake_mean_p1, fake_mean_p1], axis=1).astype(np.float32)
        real_weight = np.clip(1.0 - real_aleo / log_C, 0.0, 1.0).astype(np.float32)
        fake_weight = np.clip(1.0 - fake_aleo / log_C, 0.0, 1.0).astype(np.float32)
        soft_targets = np.concatenate([real_soft, fake_soft], axis=0)
        sample_weights = np.concatenate([real_weight, fake_weight], axis=0)
        print(
            f"[aug_eval] full_distill: distill_lambda={distill_lambda:.3f} T={distill_temperature:.2f}; "
            f"real_w mean={real_weight.mean():.3f} fake_w mean={fake_weight.mean():.3f}"
        )
    elif aug_method == "soft_distill":
        if soft_labels_path is None or aleatoric_path is None:
            raise ValueError(
                "aug_method='soft_distill' requires both soft_labels_path and aleatoric_path"
            )
        if not os.path.exists(soft_labels_path):
            raise FileNotFoundError(f"soft labels not found: {soft_labels_path}")
        if not os.path.exists(aleatoric_path):
            raise FileNotFoundError(f"aleatoric values not found: {aleatoric_path}")
        fake_soft = np.load(soft_labels_path).astype(np.float32)
        fake_aleo = np.load(aleatoric_path).astype(np.float32)
        if fake_soft.shape[0] != len(fake_labels) or fake_aleo.shape[0] != len(fake_labels):
            raise ValueError(
                f"soft_distill: shape mismatch fake={len(fake_labels)} "
                f"soft={fake_soft.shape[0]} aleo={fake_aleo.shape[0]}"
            )
        log_C = float(np.log(max(num_classes, 2)))
        # weight_mode: aleatoric (1 - aleo/log C) | epistemic (BALD/log C) | both (product)
        eps = 1e-12
        mean_p1 = np.clip(fake_soft[:, 1], eps, 1.0 - eps)
        predictive_H = -(mean_p1 * np.log(mean_p1) + (1.0 - mean_p1) * np.log(1.0 - mean_p1))
        fake_bald = np.clip(predictive_H - fake_aleo, 0.0, None)
        aleo_w = np.clip(1.0 - fake_aleo / log_C, 0.0, 1.0)
        bald_max = max(float(fake_bald.max()), 1e-12)
        epi_w = np.clip(fake_bald / bald_max, 0.0, 1.0)
        if weight_mode == "epistemic":
            fake_weight = epi_w.astype(np.float32)
        elif weight_mode == "both":
            fake_weight = (aleo_w * epi_w).astype(np.float32)
        else:
            fake_weight = aleo_w.astype(np.float32)
        real_one_hot = np.eye(num_classes, dtype=np.float32)[real_train_labels.astype(np.int64)]
        fake_one_hot = np.eye(num_classes, dtype=np.float32)[fake_labels.astype(np.int64)]
        # alpha-blend hard label and ensemble soft label (only on fake; real keeps one-hot).
        alpha = float(np.clip(soft_alpha, 0.0, 1.0))
        fake_target = alpha * fake_one_hot + (1.0 - alpha) * fake_soft
        real_weight = np.ones(len(real_train_labels), dtype=np.float32)
        soft_targets = np.concatenate([real_one_hot, fake_target], axis=0)
        sample_weights = np.concatenate([real_weight, fake_weight], axis=0)
        print(
            f"[aug_eval] soft_distill: alpha={alpha:.2f} (hard fraction on fake), "
            f"weight_mode={weight_mode}, distill_lambda={distill_lambda:.3f}, T={distill_temperature:.2f}, "
            f"fake_w mean={fake_weight.mean():.4f} min={fake_weight.min():.4f} max={fake_weight.max():.4f}"
        )

    # ------------------------------------------------------------------
    # 5. Train classifier on augmented data, evaluate on real test
    # ------------------------------------------------------------------
    model = SetMulticlassClassifier(
        num_classes=num_classes,
        num_types=var_num,
        d_model=encoder_dim,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
    ).to(device)

    # If classifier_epochs / patience_epochs are provided, override the
    # step-based defaults using the actual aug_set size. 1 epoch = ceil(
    # n_aug_train / batch_size) optimizer steps. The epoch-based knobs make
    # behavior comparable across datasets of different sizes.
    n_aug = max(1, len(aug_labels))
    steps_per_epoch = max(1, (n_aug + batch_size - 1) // batch_size)
    if classifier_epochs is not None and classifier_epochs > 0:
        classifier_steps = int(classifier_epochs) * steps_per_epoch
        print(
            f"[aug_eval] classifier_epochs={classifier_epochs} → "
            f"classifier_steps={classifier_steps} "
            f"(n_aug={n_aug}, batch_size={batch_size}, "
            f"steps/epoch={steps_per_epoch})"
        )
    if patience_epochs is not None and patience_epochs > 0:
        # Once-per-epoch val check; patience counts epochs directly.
        val_check_every = steps_per_epoch
        patience = int(patience_epochs)
        print(
            f"[aug_eval] patience_epochs={patience_epochs} → "
            f"val_check_every={val_check_every} steps, patience={patience} epochs"
        )

    n_final = max(1, int(final_n_models))
    if n_final == 1:
        _train_classifier(model, aug_set, aug_labels, val_set, real_val_labels,
                          classifier_steps, batch_size, device, seed, lr=lr, patience=patience,
                          val_check_every=val_check_every,
                          soft_targets=soft_targets, sample_weights=sample_weights,
                          distill_lambda=distill_lambda, distill_temperature=distill_temperature,
                          use_ema=use_ema, ema_decay=ema_decay,
                          latent_mixup_lambda=latent_mixup_lambda,
                          latent_mixup_alpha=latent_mixup_alpha,
                          latent_mixup_pair_mode=latent_mixup_pair_mode,
                          n_real=len(real_train_labels),
                          curriculum_synth_decay=curriculum_synth_decay,
                          class_balanced_sampler=class_balanced_sampler)
        print("[aug_eval] Evaluating on real test set...")
        results = _evaluate_classifier(model, test_set, real_test_labels, batch_size, device)
    else:
        print(f"[aug_eval] Final ensemble: training {n_final} classifiers and averaging predictions on test set...")
        all_test_probs = []
        for k in range(n_final):
            member_seed = seed + 7919 * k
            m = SetMulticlassClassifier(
                num_classes=num_classes, num_types=var_num,
                d_model=encoder_dim, n_heads=4, n_layers=2, dropout=0.1,
            ).to(device)
            _train_classifier(m, aug_set, aug_labels, val_set, real_val_labels,
                              classifier_steps, batch_size, device, member_seed,
                              lr=lr, patience=patience,
                              val_check_every=val_check_every,
                              soft_targets=soft_targets, sample_weights=sample_weights,
                              distill_lambda=distill_lambda, distill_temperature=distill_temperature,
                          use_ema=use_ema, ema_decay=ema_decay,
                          latent_mixup_lambda=latent_mixup_lambda,
                          latent_mixup_alpha=latent_mixup_alpha,
                          latent_mixup_pair_mode=latent_mixup_pair_mode,
                          n_real=len(real_train_labels),
                          curriculum_synth_decay=curriculum_synth_decay,
                          class_balanced_sampler=class_balanced_sampler)
            test_probs = _classifier_probs(m, test_set, real_test_labels, batch_size, device)
            all_test_probs.append(test_probs)
            print(f"[aug_eval]   member k={k} (seed={member_seed}) done")
        avg_probs = np.mean(all_test_probs, axis=0)
        results = _metrics_from_probs(avg_probs, real_test_labels)

    # Diagnostic: train a real-only classifier and evaluate on fake samples
    # This tells us if fake samples are class-discriminative, independent of aug_method
    if len(fake_labels) > 0:
        ref_model = SetMulticlassClassifier(
            num_classes=num_classes, num_types=var_num,
            d_model=encoder_dim, n_heads=4, n_layers=2, dropout=0.1,
        ).to(device)
        _train_classifier(ref_model, real_train_set, real_train_labels,
                          val_set, real_val_labels,
                          classifier_steps, batch_size, device, seed + 999,
                          lr=lr, patience=patience,
                          val_check_every=val_check_every)
        ref_model.eval()
        fake_idx = np.arange(len(fake_labels), dtype=np.int64)
        all_logits = []
        with torch.no_grad():
            for start in range(0, len(fake_idx), batch_size):
                idx = fake_idx[start : start + batch_size]
                values, times, types, mask = slice_set_batch(fake_set, idx, device)
                all_logits.append(ref_model(values, times, types, mask).cpu().numpy())
        fake_preds = np.concatenate(all_logits, axis=0).argmax(axis=1)
        print("[aug_eval] Fake quality (real-only classifier):")
        for c in np.unique(fake_labels):
            c = int(c)
            mask_c = fake_labels == c
            acc_c = float((fake_preds[mask_c] == c).mean())
            print(f"[aug_eval]   fake class {c}: n={mask_c.sum()}, acc={acc_c:.4f}")

    if "auroc" in results:
        print(
            f"[aug_eval] RESULT  method={aug_method}  "
            f"AUROC={results['auroc']:.4f}  AUPRC={results['auprc']:.4f}"
        )
    else:
        print(
            f"[aug_eval] RESULT  method={aug_method}  "
            f"Acc={results['accuracy']:.4f}  F1={results['f1']:.4f}"
        )

    # ------------------------------------------------------------------
    # 6. Save results to CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(save_dir, f"aug_eval_results_seed{int(seed)}.csv")
    row = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": aug_method,
        "train_real": len(real_train_labels),
        "train_fake": len(fake_labels),
        "train_total": len(aug_labels),
        "test_size": len(real_test_labels),
        **results,
    }
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"[aug_eval] Results saved to {csv_path}")

    return results
