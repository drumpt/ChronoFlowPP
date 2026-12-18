"""
BSGAL Trainer for Time Series Classification.

Implements Batched Streaming Generative Active Learning (BSGAL, ICML 2024)
adapted from vision/segmentation to time series classification.

Core idea: at each training step, compare the gradient alignment of
(real + synthetic) vs (real only) against a cached validation gradient.
Only train on the augmented batch when its gradient better aligns with
the validation objective.

Reference: Zhu et al., "Generative Active Learning for Long-tailed
Instance Segmentation", ICML 2024.  arXiv:2406.02435
"""

from __future__ import annotations

import csv
import datetime
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score

from aug_methods.tardiff.timesnet import _TimesNet
from utils.io_utils import seed_everything


# ---------------------------------------------------------------------------
# Gradient utilities
# ---------------------------------------------------------------------------

def _flatten_gradients(model: torch.nn.Module) -> torch.Tensor:
    """Flatten all parameter gradients into a single 1-D tensor."""
    grads = []
    for p in model.parameters():
        if p.requires_grad:
            if p.grad is not None:
                grads.append(p.grad.detach().clone().flatten())
            else:
                grads.append(torch.zeros(p.numel(), device=p.device))
    return torch.cat(grads)


def _compute_loss_gradients(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute CE loss and parameter gradients without updating weights.

    Returns (flat_grad, loss_value).
    """
    model.zero_grad()
    logits = model(x.to(device))
    loss = F.cross_entropy(logits, y.to(device), weight=class_weights)
    loss.backward()
    grad = _flatten_gradients(model)
    return grad, loss.item()


def _cosine_similarity(g1: torch.Tensor, g2: torch.Tensor) -> float:
    """Cosine similarity between two flat gradient vectors."""
    sim = (g1 * g2).sum() / (g1.norm() * g2.norm() + 1e-8)
    return sim.item()


# ---------------------------------------------------------------------------
# Gradient cache (momentum EMA of validation gradient)
# ---------------------------------------------------------------------------

class GradientCache:
    """Maintains a momentum-updated EMA of the validation gradient.

    Matches the ``grad_bank`` mechanism in the reference BSGAL code
    (``update_grad_bank`` with ``MOMENTUM`` mode).
    """

    def __init__(self, grad_size: int, momentum: float = 0.1, device: torch.device = None):
        self.momentum = momentum
        self.cache = torch.zeros(grad_size, device=device)
        self.initialized = False

    def update(self, grad: torch.Tensor) -> torch.Tensor:
        """Update cache with new validation gradient and return current cache."""
        with torch.no_grad():
            if not self.initialized:
                self.cache.copy_(grad)
                self.initialized = True
            else:
                self.cache.mul_(self.momentum).add_(grad, alpha=1.0 - self.momentum)
        return self.cache.clone()

    def get(self) -> torch.Tensor:
        return self.cache.clone()


# ---------------------------------------------------------------------------
# Infinite loader helper
# ---------------------------------------------------------------------------

def _cycle(loader: DataLoader):
    """Infinite iterator over a DataLoader."""
    while True:
        for batch in loader:
            yield batch


# ---------------------------------------------------------------------------
# BSGAL Trainer
# ---------------------------------------------------------------------------

class BSGALTrainer:
    """Gradient-based active selection trainer for time series classification.

    Parameters
    ----------
    real_train, real_labels : np.ndarray
        Normalized real training data (N, T, F) and labels (N,).
    syn_data, syn_labels : np.ndarray
        Normalized synthetic data (M, T, F) and labels (M,).
    val_data, val_labels : np.ndarray
        Normalized validation data and labels.
    test_data, test_labels : np.ndarray
        Normalized test data and labels (for final evaluation).
    seq_length, feature_size : int
        Time series dimensions.
    num_classes : int
        Number of output classes (default 2 for eICU binary).
    batch_size : int
        Real data batch size.
    syn_batch_size : int
        Synthetic data batch size per step.
    epochs : int
        Number of training epochs.
    lr : float
        Learning rate for downstream classifier.
    grad_momentum : float
        Momentum for gradient cache EMA (default 0.1, matching BSGAL paper).
    grad_norm : bool
        Whether to L2-normalize gradients before cosine sim (default True).
    val_grad_interval : int
        Steps between validation gradient cache updates.
    timesnet_kwargs : dict | None
        Kwargs for TimesNet model.
    device : torch.device
        Device for training.
    save_dir : str
        Directory for saving results and checkpoints.
    seed : int
        Random seed.
    """

    def __init__(
        self,
        real_train: np.ndarray,
        real_labels: np.ndarray,
        syn_data: np.ndarray,
        syn_labels: np.ndarray,
        val_data: np.ndarray,
        val_labels: np.ndarray,
        test_data: np.ndarray,
        test_labels: np.ndarray,
        seq_length: int,
        feature_size: int,
        num_classes: int = 2,
        batch_size: int = 64,
        syn_batch_size: int = 32,
        batch_mode: str = "over_batch",
        epochs: int = 50,
        total_steps: int | None = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        grad_momentum: float = 0.1,
        grad_norm: bool = True,
        val_grad_interval: int = 1,
        timesnet_kwargs: dict | None = None,
        device: torch.device = None,
        save_dir: str = "./output/bsgal",
        seed: int = 12345,
    ):
        self.device = device or torch.device("cpu")
        self.epochs = epochs
        self.total_steps_override = total_steps
        self.lr = lr
        self.weight_decay = weight_decay
        self.grad_momentum = grad_momentum
        self.grad_norm = grad_norm
        self.val_grad_interval = val_grad_interval
        self.save_dir = save_dir
        self.seed = seed
        self.num_classes = num_classes
        self.batch_mode = batch_mode

        os.makedirs(save_dir, exist_ok=True)

        # Store test data for final evaluation
        self.test_data = test_data
        self.test_labels = test_labels
        self.val_labels_np = val_labels

        # ------------------------------------------------------------------
        # Resolve effective batch sizes based on batch_mode
        # ------------------------------------------------------------------
        n_real = len(real_train)
        n_syn = len(syn_data)

        if batch_mode == "over_batch":
            # Original: real_bs and syn_bs are independent.
            # accept → total = real_bs + syn_bs, reject → real_bs.
            real_bs = batch_size
            syn_bs = syn_batch_size
        elif batch_mode == "under_batch":
            # Fixed total = batch_size.
            # real_bs = batch_size - syn_batch_size, syn_bs = syn_batch_size.
            syn_bs = min(syn_batch_size, batch_size - 1)
            real_bs = batch_size - syn_bs
        elif batch_mode == "same_ratio":
            # Fixed total = batch_size, split auto by pool size ratio.
            ratio_syn = n_syn / (n_real + n_syn)
            syn_bs = max(1, round(batch_size * ratio_syn))
            real_bs = batch_size - syn_bs
        else:
            raise ValueError(f"Unknown batch_mode: {batch_mode}")

        self.real_bs = real_bs
        self.syn_bs = syn_bs
        print(f"[BSGAL] batch_mode={batch_mode}: "
              f"real_bs={real_bs}, syn_bs={syn_bs}, "
              f"accept_total={real_bs + syn_bs}, reject_total={real_bs}")

        # Build data loaders
        g = torch.Generator()
        g.manual_seed(seed)

        real_ds = TensorDataset(
            torch.from_numpy(real_train).float(),
            torch.from_numpy(real_labels).long(),
        )
        self.real_loader = DataLoader(
            real_ds, batch_size=real_bs, shuffle=True,
            drop_last=True, generator=g,
        )

        # Reference gradient loader: random batches from real training data
        # for computing the reference gradient (matching original BSGAL paper
        # which samples test_image from the training pool, not a holdout set).
        g_ref = torch.Generator()
        g_ref.manual_seed(seed + 1)  # different shuffle order
        self.ref_loader = DataLoader(
            real_ds, batch_size=real_bs, shuffle=True,
            drop_last=True, generator=g_ref,
        )

        syn_ds = TensorDataset(
            torch.from_numpy(syn_data).float(),
            torch.from_numpy(syn_labels).long(),
        )
        self.syn_loader = DataLoader(
            syn_ds, batch_size=syn_bs, shuffle=True,
            drop_last=True, generator=g,
        )

        val_ds = TensorDataset(
            torch.from_numpy(val_data).float(),
            torch.from_numpy(val_labels).long(),
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            drop_last=False,
        )

        # Build model
        tn_kwargs = dict(n_blocks=6, d_model=64, d_ff=64, top_k=5)
        if timesnet_kwargs:
            tn_kwargs.update(timesnet_kwargs)
        self.model = _TimesNet(
            seq_length=seq_length,
            feature_size=feature_size,
            num_classes=num_classes,
            **tn_kwargs,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay,
        )

        class_counts = np.bincount(real_labels.astype(np.int64), minlength=num_classes).astype(np.float32)
        class_counts[class_counts == 0.0] = 1.0
        class_weights = class_counts.sum() / (num_classes * class_counts)
        self.class_weights = torch.from_numpy(class_weights).float().to(self.device)
        print(f"[BSGAL] class_weights={class_weights.tolist()}")

        # Compute gradient size
        grad_size = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.grad_cache = GradientCache(
            grad_size=grad_size,
            momentum=grad_momentum,
            device=self.device,
        )

        # Statistics
        self.paste_count = 0
        self.not_paste_count = 0
        self.history = []

    # -------------------------------------------------------------------
    # Reference gradient computation (from real training data)
    # -------------------------------------------------------------------

    def _compute_ref_gradient(self, ref_iter) -> torch.Tensor:
        """Compute gradient on a random batch from real training data.

        Matches the original BSGAL paper which samples ``test_image`` from
        the training pool (not a holdout validation set) to obtain the
        reference gradient for the gradient cache.
        """
        self.model.train()
        x_ref, y_ref = next(ref_iter)
        self.model.zero_grad()
        logits = self.model(x_ref.to(self.device))
        loss = F.cross_entropy(logits, y_ref.to(self.device), weight=self.class_weights)
        loss.backward()
        return _flatten_gradients(self.model)

    # -------------------------------------------------------------------
    # Validation loss for early stopping
    # -------------------------------------------------------------------

    def _compute_val_loss(self) -> float:
        self.model.eval()
        total_loss, count = 0.0, 0
        with torch.no_grad():
            for _batch in self.val_loader:
                x_val, y_val = _batch[0], _batch[1]
                logits = self.model(x_val.to(self.device))
                loss = F.cross_entropy(
                    logits,
                    y_val.to(self.device),
                    weight=self.class_weights,
                    reduction="sum",
                )
                total_loss += loss.item()
                count += len(y_val)
        self.model.train()
        return total_loss / max(count, 1)

    def _compute_val_score(self) -> float:
        """Validation score used for model selection."""
        if self.num_classes != 2:
            return -self._compute_val_loss()
        self.model.eval()
        all_probs = []
        with torch.no_grad():
            for _batch in self.val_loader:
                x_val = _batch[0]
                logits = self.model(x_val.to(self.device))
                probs = torch.softmax(logits, dim=-1)[:, 1]
                all_probs.append(probs.cpu().numpy())
        self.model.train()
        pos_probs = np.concatenate(all_probs, axis=0)
        try:
            return float(roc_auc_score(self.val_labels_np, pos_probs))
        except ValueError:
            return float("-inf")

    # -------------------------------------------------------------------
    # Main training loop
    # -------------------------------------------------------------------

    def train(self) -> dict:
        """Run BSGAL training and return test metrics."""
        seed_everything(self.seed)

        print(f"[BSGAL] Starting training: "
              f"batch_mode={self.batch_mode}, "
              f"real_bs={self.real_bs}, syn_bs={self.syn_bs}, "
              f"real={len(self.real_loader.dataset)}, "
              f"syn={len(self.syn_loader.dataset)}, "
              f"grad_momentum={self.grad_momentum}")

        real_iter = _cycle(self.real_loader)
        syn_iter = _cycle(self.syn_loader)

        steps_per_epoch = len(self.real_loader)

        # total_steps override takes precedence over epochs
        if self.total_steps_override is not None:
            total_steps = self.total_steps_override
            effective_epochs = (total_steps + steps_per_epoch - 1) // steps_per_epoch
            print(f"[BSGAL] Using total_steps={total_steps} "
                  f"(~{effective_epochs} epochs, steps_per_epoch={steps_per_epoch})")
        else:
            total_steps = self.epochs * steps_per_epoch
            print(f"[BSGAL] Using epochs={self.epochs}, "
                  f"total_steps={total_steps} (steps_per_epoch={steps_per_epoch})")

        # Reference gradient iterator (random batches from real train)
        ref_iter = _cycle(self.ref_loader)

        # Warm-up: initialize gradient cache
        print("[BSGAL] Warming up gradient cache...")
        ref_grad = self._compute_ref_gradient(ref_iter)
        g_val = self.grad_cache.update(ref_grad)

        self.model.train()
        step = 0
        current_epoch = 0
        current_val_loss = float("nan")
        best_val_score = float("-inf")
        best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        log_path = os.path.join(self.save_dir, "bsgal_log.txt")

        pbar = tqdm(range(total_steps), desc="BSGAL [ep 0]", unit="step", dynamic_ncols=True)
        for step_idx in pbar:
            # 1. Sample batches
            x_real, y_real = next(real_iter)
            x_syn, y_syn = next(syn_iter)

            x_real = x_real.to(self.device)
            y_real = y_real.to(self.device)
            x_syn = x_syn.to(self.device)
            y_syn = y_syn.to(self.device)

            # 2. Compute gradient: real only
            g_real, loss_real = _compute_loss_gradients(
                self.model, x_real, y_real, self.device, self.class_weights,
            )

            # 3. Compute gradient: real + synthetic
            x_aug = torch.cat([x_real, x_syn], dim=0)
            y_aug = torch.cat([y_real, y_syn], dim=0)
            g_aug, loss_aug = _compute_loss_gradients(
                self.model, x_aug, y_aug, self.device, self.class_weights,
            )

            # 4. Compare gradient alignment with validation
            sim_real = _cosine_similarity(g_val, g_real)
            sim_aug = _cosine_similarity(g_val, g_aug)

            # 5. Decide: use augmented or real-only
            use_synthetic = sim_aug > sim_real

            if use_synthetic:
                # Train on augmented batch
                self.model.zero_grad()
                logits = self.model(x_aug)
                loss = F.cross_entropy(logits, y_aug, weight=self.class_weights)
                self.paste_count += 1
            else:
                # Train on real only
                self.model.zero_grad()
                logits = self.model(x_real)
                loss = F.cross_entropy(logits, y_real, weight=self.class_weights)
                self.not_paste_count += 1

            loss.backward()
            self.optimizer.step()

            # 6. Update gradient cache periodically
            if (step_idx + 1) % self.val_grad_interval == 0:
                ref_grad = self._compute_ref_gradient(ref_iter)
                g_val = self.grad_cache.update(ref_grad)

            # Logging
            step += 1
            accept_rate = self.paste_count / max(self.paste_count + self.not_paste_count, 1)

            # Update progress bar every step
            postfix = {
                "loss": f"{loss.item():.4f}",
                "sim_a": f"{sim_aug:.3f}",
                "sim_r": f"{sim_real:.3f}",
                "acc": f"{accept_rate:.0%}",
                "p/np": f"{self.paste_count}/{self.not_paste_count}",
            }
            if not np.isnan(current_val_loss):
                postfix["v_loss"] = f"{current_val_loss:.4f}"
            pbar.set_postfix(postfix)

            # Write to log file periodically
            if step_idx % 50 == 0:
                with open(log_path, "a") as f:
                    f.write(
                        f"step={step_idx} epoch={current_epoch} "
                        f"loss={loss.item():.4f} "
                        f"sim_aug={sim_aug:.4f} sim_real={sim_real:.4f} "
                        f"use_syn={int(use_synthetic)} "
                        f"accept_rate={accept_rate:.4f} "
                        f"val_loss={current_val_loss:.4f}\n"
                    )

            # End of epoch: compute and log validation loss
            if (step_idx + 1) % steps_per_epoch == 0:
                current_epoch = (step_idx + 1) // steps_per_epoch
                current_val_loss = self._compute_val_loss()
                current_val_score = self._compute_val_score()
                if current_val_score > best_val_score:
                    best_val_score = current_val_score
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                pbar.set_description(f"BSGAL [ep {current_epoch}]")
                print(
                    f"[BSGAL] Epoch {current_epoch}  "
                    f"val_loss={current_val_loss:.4f}  "
                    f"val_score={current_val_score:.4f}  "
                    f"accept={self.paste_count}/{self.paste_count + self.not_paste_count} "
                    f"({accept_rate:.2%})"
                )

        if best_val_score > -float("inf"):
            self.model.load_state_dict(best_state)
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        ckpt_path = os.path.join(self.save_dir, "bsgal_best.pt")
        torch.save({"model": best_state, "best_val_score": best_val_score}, ckpt_path)
        print(f"[BSGAL] Best model saved to {ckpt_path} (val_score={best_val_score:.4f})")

        # Final evaluation on test set
        results = self._evaluate_test()
        print(
            f"[BSGAL] FINAL  "
            f"paste={self.paste_count}  not_paste={self.not_paste_count}  "
            f"accept_rate={self.paste_count / max(self.paste_count + self.not_paste_count, 1):.2%}"
        )

        # Save results
        self._save_results(results)
        return results

    # -------------------------------------------------------------------
    # Test evaluation
    # -------------------------------------------------------------------

    def _evaluate_test(self) -> dict:
        """Evaluate on test set. Returns AUROC/AUPRC for binary, acc/f1 for multiclass."""
        self.model.eval()
        x_test = torch.from_numpy(self.test_data).float().to(self.device)
        y_test = self.test_labels

        all_logits = []
        batch_size = 128
        with torch.no_grad():
            for start in range(0, len(x_test), batch_size):
                end = min(start + batch_size, len(x_test))
                logits = self.model(x_test[start:end])
                all_logits.append(logits.cpu().numpy())

        all_logits = np.concatenate(all_logits, axis=0)
        probs = torch.softmax(torch.from_numpy(all_logits), dim=-1).numpy()

        results = {}
        if self.num_classes == 2:
            pos_probs = probs[:, 1]
            try:
                results["auroc"] = float(roc_auc_score(y_test, pos_probs))
            except ValueError:
                results["auroc"] = float("nan")
            try:
                results["auprc"] = float(average_precision_score(y_test, pos_probs))
            except ValueError:
                results["auprc"] = float("nan")
        else:
            from sklearn.metrics import accuracy_score, f1_score
            preds = all_logits.argmax(axis=1)
            results["accuracy"] = float(accuracy_score(y_test, preds))
            results["f1"] = float(f1_score(y_test, preds, average="macro"))

        if "auroc" in results:
            print(f"[BSGAL] Test AUROC={results['auroc']:.4f}  AUPRC={results['auprc']:.4f}")
        else:
            print(f"[BSGAL] Test Acc={results['accuracy']:.4f}  F1={results['f1']:.4f}")

        self.model.train()
        return results

    # -------------------------------------------------------------------
    # Results CSV
    # -------------------------------------------------------------------

    def _save_results(self, results: dict):
        csv_path = os.path.join(self.save_dir, "bsgal_results.csv")
        row = {
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "method": "bsgal",
            "train_real": len(self.real_loader.dataset),
            "train_syn": len(self.syn_loader.dataset),
            "batch_mode": self.batch_mode,
            "real_bs": self.real_bs,
            "syn_bs": self.syn_bs,
            "total_steps": self.paste_count + self.not_paste_count,
            "paste_count": self.paste_count,
            "not_paste_count": self.not_paste_count,
            "accept_rate": self.paste_count / max(self.paste_count + self.not_paste_count, 1),
            "grad_momentum": self.grad_momentum,
            **results,
        }
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"[BSGAL] Results saved to {csv_path}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _flatten_existing_grads(model: torch.nn.Module) -> torch.Tensor:
    grads = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            grads.append(torch.zeros(p.numel(), device=p.device))
        else:
            grads.append(p.grad.detach().flatten())
    return torch.cat(grads)


def _run_set_bsgal(
    config: dict,
    args,
    save_dir: str,
    fake_data_path: str,
    labels_path: str,
    seed: int = 12345,
    gpu: int = 0,
) -> dict:
    """Fast BSGAL path using the same set classifier as downstream evaluation."""
    from aug_methods.eval import (
        SetMulticlassClassifier,
        _classifier_probs,
        _load_dataset_split,
        _metrics_from_probs,
        _normalize_grid,
        _set_array_to_dict,
    )
    from utils.set_metrics import eventize_dataset, slice_set_batch

    os.makedirs(save_dir, exist_ok=True)
    seed_everything(seed)
    device = torch.device(f"cuda:{gpu}" if gpu is not None and gpu >= 0 and torch.cuda.is_available() else "cpu")

    print(f"[BSGAL-SET] Loading datasets... device={device}")
    train_ds = _load_dataset_split(config, args, "train")
    val_ds = _load_dataset_split(config, args, "val")
    test_ds = _load_dataset_split(config, args, "test")

    real_train = train_ds.rawdata.astype(np.float32)
    real_val = val_ds.rawdata.astype(np.float32)
    real_test = test_ds.rawdata.astype(np.float32)
    real_train_labels = train_ds.labels.astype(np.int64)
    real_val_labels = val_ds.labels.astype(np.int64)
    real_test_labels = test_ds.labels.astype(np.int64)
    num_classes = int(np.unique(real_train_labels).size)
    var_num = real_train.shape[-1]

    opts = getattr(args, "opts", None) or {}
    max_events = int(getattr(args, "set_metric_max_events", 512))
    encoder_dim = int(getattr(args, "set_metric_encoder_dim", 128))
    batch_size = int(getattr(args, "bsgal_batch_size", 64))
    syn_batch_size = int(getattr(args, "bsgal_syn_batch_size", 32))
    total_steps = int(getattr(args, "bsgal_total_steps", 300) or 300)
    lr = float(getattr(args, "bsgal_lr", 1e-3))
    weight_decay = float(getattr(args, "bsgal_weight_decay", 1e-4))
    momentum = float(getattr(args, "bsgal_grad_momentum", 0.1))

    real_train_norm = _normalize_grid(real_train, train_ds)
    real_val_norm = _normalize_grid(real_val, train_ds)
    real_test_norm = _normalize_grid(real_test, train_ds)
    keep = ("values", "times", "types", "mask")
    real_set = eventize_dataset(train_ds, real_train_norm, max_events, keep)
    val_set = eventize_dataset(val_ds, real_val_norm, max_events, keep)
    test_set = eventize_dataset(test_ds, real_test_norm, max_events, keep)

    fake_arr = np.load(fake_data_path).astype(np.float32)
    fake_labels = np.load(labels_path).astype(np.int64)
    fake_set = _set_array_to_dict(fake_arr, var_num)
    T = real_train.shape[1]
    fake_set["times"] = np.round(fake_set["times"] * (T - 1)) / (T - 1)
    print(
        f"[BSGAL-SET] real={len(real_train_labels)} fake={len(fake_labels)} "
        f"val={len(real_val_labels)} test={len(real_test_labels)}"
    )

    model = SetMulticlassClassifier(
        num_classes=num_classes,
        num_types=var_num,
        d_model=encoder_dim,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    counts = np.bincount(real_train_labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0.0] = 1.0
    class_weights = torch.from_numpy(counts.sum() / (num_classes * counts)).float().to(device)

    rng = np.random.default_rng(seed)
    grad_cache = None
    paste_count = 0
    not_paste_count = 0
    best_score = -float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def loss_and_grad(set_dict, labels, idx):
        model.zero_grad(set_to_none=True)
        values, times, types, mask = slice_set_batch(set_dict, idx, device)
        y = torch.from_numpy(labels[idx]).long().to(device)
        loss = F.cross_entropy(model(values, times, types, mask), y, weight=class_weights)
        loss.backward()
        return loss, _flatten_existing_grads(model)

    def val_score():
        probs = _classifier_probs(model, val_set, real_val_labels, batch_size, device)
        if probs.shape[1] == 2:
            try:
                return float(roc_auc_score(real_val_labels, probs[:, 1]))
            except ValueError:
                return -float("inf")
        return -float("inf")

    def pad_pair(a: torch.Tensor, b: torch.Tensor, fill_value=0):
        if a.shape[1] == b.shape[1]:
            return a, b
        n = max(a.shape[1], b.shape[1])
        def _pad(x):
            if x.shape[1] == n:
                return x
            pad_shape = (x.shape[0], n - x.shape[1], *x.shape[2:])
            pad = torch.full(pad_shape, fill_value, dtype=x.dtype, device=x.device)
            return torch.cat([x, pad], dim=1)
        return _pad(a), _pad(b)
        return -float("inf")

    log_path = os.path.join(save_dir, "bsgal_log.txt")
    pbar = tqdm(range(total_steps), desc="BSGAL-SET", unit="step", dynamic_ncols=True)
    for step in pbar:
        real_idx = rng.choice(len(real_train_labels), size=batch_size, replace=len(real_train_labels) < batch_size)
        syn_idx = rng.choice(len(fake_labels), size=syn_batch_size, replace=len(fake_labels) < syn_batch_size)
        ref_idx = rng.choice(len(real_val_labels), size=batch_size, replace=len(real_val_labels) < batch_size)

        _, g_ref = loss_and_grad(val_set, real_val_labels, ref_idx)
        grad_cache = g_ref if grad_cache is None else grad_cache.mul(momentum).add(g_ref, alpha=1.0 - momentum)

        real_loss, g_real = loss_and_grad(real_set, real_train_labels, real_idx)

        aug_values_r, aug_times_r, aug_types_r, aug_mask_r = slice_set_batch(real_set, real_idx, device)
        aug_values_s, aug_times_s, aug_types_s, aug_mask_s = slice_set_batch(fake_set, syn_idx, device)
        aug_values_r, aug_values_s = pad_pair(aug_values_r, aug_values_s, 0.0)
        aug_times_r, aug_times_s = pad_pair(aug_times_r, aug_times_s, 0.0)
        aug_types_r, aug_types_s = pad_pair(aug_types_r, aug_types_s, 0)
        aug_mask_r, aug_mask_s = pad_pair(aug_mask_r, aug_mask_s, False)
        y_aug_np = np.concatenate([real_train_labels[real_idx], fake_labels[syn_idx]], axis=0)
        model.zero_grad(set_to_none=True)
        logits_aug = model(
            torch.cat([aug_values_r, aug_values_s], dim=0),
            torch.cat([aug_times_r, aug_times_s], dim=0),
            torch.cat([aug_types_r, aug_types_s], dim=0),
            torch.cat([aug_mask_r, aug_mask_s], dim=0),
        )
        y_aug = torch.from_numpy(y_aug_np).long().to(device)
        aug_loss = F.cross_entropy(logits_aug, y_aug, weight=class_weights)
        aug_loss.backward()
        g_aug = _flatten_existing_grads(model)

        sim_real = _cosine_similarity(grad_cache, g_real)
        sim_aug = _cosine_similarity(grad_cache, g_aug)
        use_syn = sim_aug > sim_real

        model.zero_grad(set_to_none=True)
        if use_syn:
            loss = F.cross_entropy(logits_aug.detach().clone(), y_aug, weight=class_weights)
            logits_aug = model(
                torch.cat([aug_values_r, aug_values_s], dim=0),
                torch.cat([aug_times_r, aug_times_s], dim=0),
                torch.cat([aug_types_r, aug_types_s], dim=0),
                torch.cat([aug_mask_r, aug_mask_s], dim=0),
            )
            loss = F.cross_entropy(logits_aug, y_aug, weight=class_weights)
            paste_count += 1
        else:
            values, times, types, mask = slice_set_batch(real_set, real_idx, device)
            y_real = torch.from_numpy(real_train_labels[real_idx]).long().to(device)
            loss = F.cross_entropy(model(values, times, types, mask), y_real, weight=class_weights)
            not_paste_count += 1
        loss.backward()
        opt.step()

        if (step + 1) % 10 == 0 or step + 1 == total_steps:
            score = val_score()
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            with open(log_path, "a") as f:
                f.write(
                    f"step={step+1} loss={loss.item():.4f} sim_aug={sim_aug:.4f} "
                    f"sim_real={sim_real:.4f} use_syn={int(use_syn)} val_auc={score:.4f}\n"
                )
            pbar.set_postfix(loss=f"{loss.item():.4f}", val=f"{score:.3f}", acc=f"{paste_count/max(paste_count+not_paste_count,1):.0%}")

    model.load_state_dict(best_state)
    torch.save({"model": best_state, "best_val_score": best_score}, os.path.join(save_dir, "bsgal_best.pt"))
    probs = _classifier_probs(model, test_set, real_test_labels, batch_size, device)
    results = _metrics_from_probs(probs, real_test_labels)
    accept_rate = paste_count / max(paste_count + not_paste_count, 1)
    row = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "bsgal",
        "train_real": len(real_train_labels),
        "train_syn": len(fake_labels),
        "train_total": len(real_train_labels) + int(round(accept_rate * len(fake_labels))),
        "test_size": len(real_test_labels),
        "batch_mode": "set_gradient",
        "real_bs": batch_size,
        "syn_bs": syn_batch_size,
        "total_steps": total_steps,
        "paste_count": paste_count,
        "not_paste_count": not_paste_count,
        "accept_rate": accept_rate,
        "grad_momentum": momentum,
        "best_val_score": best_score,
        **results,
    }
    csv_path = os.path.join(save_dir, "bsgal_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(f"[BSGAL-SET] RESULT AUROC={results.get('auroc', float('nan')):.4f} AUPRC={results.get('auprc', float('nan')):.4f}")
    return results

def run_bsgal(
    config: dict,
    args,
    save_dir: str,
    fake_data_path: str,
    labels_path: str,
    seed: int = 12345,
    gpu: int = 0,
) -> dict:
    """Run the full BSGAL pipeline.

    1. Load real data splits
    2. Load synthetic pool
    3. Train downstream classifier with gradient-based active selection
    4. Evaluate and return test metrics

    Parameters
    ----------
    config : dict
        Loaded YAML config dict.
    args : argparse.Namespace
        Must have: bsgal_epochs, bsgal_batch_size, bsgal_lr,
        bsgal_syn_batch_size, bsgal_grad_momentum, bsgal_grad_norm,
        bsgal_val_grad_interval, save_dir, name.
    save_dir : str
        Output directory.
    fake_data_path : str
        Path to pre-generated synthetic grid .npy (B, T, F).
    labels_path : str
        Path to synthetic labels .npy (B,).
    seed : int
        Random seed.
    gpu : int
        GPU index.
    """
    fake_probe = np.load(fake_data_path, mmap_mode="r")
    if fake_probe.ndim == 3 and fake_probe.shape[-1] == 3:
        return _run_set_bsgal(config, args, save_dir, fake_data_path, labels_path, seed=seed, gpu=gpu)

    from utils.bsgal_data import load_real_splits, load_synthetic_pool

    device = torch.device(f"cuda:{gpu}" if gpu is not None and gpu >= 0 and torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    print(f"[BSGAL] Loading data...  device={device}")

    # Load real data
    real = load_real_splits(config, args)

    # Load synthetic pool (normalize with same scaler)
    syn_data, syn_labels = load_synthetic_pool(
        fake_data_path, labels_path,
        scaler=real["scaler"],
        window=real["window"],
        var_num=real["var_num"],
    )

    print(f"[BSGAL] Real train: {real['train_data'].shape}, "
          f"Val: {real['val_data'].shape}, "
          f"Test: {real['test_data'].shape}")
    print(f"[BSGAL] Synthetic pool: {syn_data.shape}")

    # Build trainer
    timesnet_kwargs = {}
    if hasattr(args, "bsgal_timesnet_kwargs") and args.bsgal_timesnet_kwargs:
        timesnet_kwargs = args.bsgal_timesnet_kwargs

    num_classes = int(np.unique(real["train_labels"]).size)

    trainer = BSGALTrainer(
        real_train=real["train_data"],
        real_labels=real["train_labels"],
        syn_data=syn_data,
        syn_labels=syn_labels,
        val_data=real["val_data"],
        val_labels=real["val_labels"],
        test_data=real["test_data"],
        test_labels=real["test_labels"],
        seq_length=real["window"],
        feature_size=real["var_num"],
        num_classes=num_classes,
        batch_size=getattr(args, "bsgal_batch_size", 64),
        syn_batch_size=getattr(args, "bsgal_syn_batch_size", 32),
        batch_mode=getattr(args, "bsgal_batch_mode", "over_batch"),
        epochs=getattr(args, "bsgal_epochs", 50),
        total_steps=getattr(args, "bsgal_total_steps", None),
        lr=getattr(args, "bsgal_lr", 1e-3),
        weight_decay=getattr(args, "bsgal_weight_decay", 1e-4),
        grad_momentum=getattr(args, "bsgal_grad_momentum", 0.1),
        grad_norm=getattr(args, "bsgal_grad_norm", True),
        val_grad_interval=getattr(args, "bsgal_val_grad_interval", 1),
        timesnet_kwargs=timesnet_kwargs,
        device=device,
        save_dir=save_dir,
        seed=seed,
    )

    results = trainer.train()
    return results
