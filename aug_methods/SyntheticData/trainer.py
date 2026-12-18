"""
Downstream classifier training with soft label regularization.

Implements the two fine-tuning strategies from "Is synthetic data from generative
models ready for image recognition?" (He et al., ICLR 2023), adapted for
irregular multivariate time series.

ZSL mode: train only on synthetic data.
  loss = sl * KL(student/T ‖ teacher/T) + (1-sl) * CE(student, hard_label)

FSL mode: separate real / synthetic dataloaders with weighted loss.
  loss = λ_real * CE(real) + λ_syn * [sl * KL(syn/T ‖ teacher/T) + (1-sl) * CE(syn, hard)]
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.set_metrics import slice_set_batch


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

def _soft_ce_loss(
    logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    hard_labels: torch.Tensor,
    sl: float,
    T: float,
) -> torch.Tensor:
    """sl * KL(student/T || teacher/T) + (1-sl) * CE(student, hard)."""
    hard_loss = F.cross_entropy(logits, hard_labels)
    if sl <= 0.0:
        return hard_loss
    log_p = F.log_softmax(logits / T, dim=-1)
    q = F.softmax(teacher_logits.detach() / T, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean") * (T ** 2)
    return sl * kl + (1.0 - sl) * hard_loss


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

def _val_loss(
    model,
    set_data: dict[str, np.ndarray],
    labels: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    total, count = 0.0, 0
    n = len(labels)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = np.arange(start, min(start + batch_size, n), dtype=np.int64)
            values, times, types, mask = slice_set_batch(set_data, idx, device)
            tgt = torch.from_numpy(labels[idx]).long().to(device)
            loss = F.cross_entropy(model(values, times, types, mask), tgt, reduction="sum")
            total += loss.item()
            count += len(idx)
    model.train()
    return total / max(count, 1)


# ---------------------------------------------------------------------------
# Teacher pre-training on synthetic data only
# ---------------------------------------------------------------------------

def _train_teacher(
    model,
    syn_set: dict[str, np.ndarray],
    syn_labels: np.ndarray,
    val_set: dict[str, np.ndarray],
    val_labels: np.ndarray,
    steps: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    lr: float,
    patience: int,
) -> None:
    """Train teacher with standard CE loss on synthetic data."""
    rng = np.random.default_rng(seed)
    n = len(syn_labels)
    all_idx = np.arange(n, dtype=np.int64)

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0

    pbar = tqdm(range(steps), desc="[teacher] training", unit="step", dynamic_ncols=True)
    for step in pbar:
        idx = rng.choice(all_idx, size=batch_size, replace=True)
        values, times, types, mask = slice_set_batch(syn_set, idx, device)
        tgt = torch.from_numpy(syn_labels[idx]).long().to(device)
        loss = F.cross_entropy(model(values, times, types, mask), tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 10 == 0:
            vl = _val_loss(model, val_set, val_labels, batch_size, device)
            pbar.set_postfix(train=f"{loss.item():.4f}", val=f"{vl:.4f}")
            if vl < best_val:
                best_val = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    pbar.set_description(f"[teacher] early stop @ {step}")
                    break

    model.load_state_dict(best_state)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_zsl(
    model,
    syn_set: dict[str, np.ndarray],
    syn_labels: np.ndarray,
    val_set: dict[str, np.ndarray],
    val_labels: np.ndarray,
    steps: int = 300,
    batch_size: int = 64,
    device: torch.device | None = None,
    seed: int = 12345,
    lr: float = 1e-3,
    patience: int = 30,
    sl: float = 0.5,
    sl_T: float = 2.0,
) -> None:
    """Train student on synthetic data only with soft label KD from a teacher.

    The teacher is a fresh copy of ``model`` trained first with standard CE.
    The student (``model``) is then trained with the soft-label loss.
    Both share the same architecture; after this call ``model`` holds the
    best student checkpoint.

    Args:
        model:      SetMulticlassClassifier (modified in-place).
        syn_set:    Synthetic set data dict.
        syn_labels: Synthetic labels.
        val_set:    Real validation set (for early stopping).
        val_labels: Real validation labels.
        steps:      Training steps for both teacher and student.
        batch_size: Mini-batch size.
        device:     Torch device.
        seed:       Random seed.
        lr:         Learning rate.
        patience:   Early stopping patience (in units of 10 steps).
        sl:         Soft label weight (0 = hard CE only, 1 = KL only).
        sl_T:       KD temperature.
    """
    if device is None:
        device = next(model.parameters()).device

    # --- train teacher ---
    teacher = copy.deepcopy(model).to(device)
    _train_teacher(
        teacher, syn_set, syn_labels, val_set, val_labels,
        steps, batch_size, device, seed, lr, patience,
    )
    teacher.eval()

    # --- train student with soft labels ---
    rng = np.random.default_rng(seed + 1)
    n = len(syn_labels)
    all_idx = np.arange(n, dtype=np.int64)

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0

    pbar = tqdm(range(steps), desc="[student-zsl] training", unit="step", dynamic_ncols=True)
    for step in pbar:
        idx = rng.choice(all_idx, size=batch_size, replace=True)
        values, times, types, mask = slice_set_batch(syn_set, idx, device)
        tgt = torch.from_numpy(syn_labels[idx]).long().to(device)

        logits = model(values, times, types, mask)
        with torch.no_grad():
            teacher_logits = teacher(values, times, types, mask)

        loss = _soft_ce_loss(logits, teacher_logits, tgt, sl=sl, T=sl_T)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 10 == 0:
            vl = _val_loss(model, val_set, val_labels, batch_size, device)
            pbar.set_postfix(train=f"{loss.item():.4f}", val=f"{vl:.4f}")
            if vl < best_val:
                best_val = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    pbar.set_description(f"[student-zsl] early stop @ {step}")
                    break

    model.load_state_dict(best_state)


def train_fsl(
    model,
    real_set: dict[str, np.ndarray],
    real_labels: np.ndarray,
    syn_set: dict[str, np.ndarray],
    syn_labels: np.ndarray,
    val_set: dict[str, np.ndarray],
    val_labels: np.ndarray,
    steps: int = 300,
    batch_size_real: int = 32,
    batch_size_syn: int = 64,
    device: torch.device | None = None,
    seed: int = 12345,
    lr: float = 1e-3,
    patience: int = 30,
    sl: float = 0.5,
    sl_T: float = 2.0,
    loss_weight_real: float = 1.0,
    loss_weight_syn: float = 1.0,
) -> None:
    """Train student with separate real / synthetic dataloaders and weighted loss.

    Teacher is pre-trained on synthetic data only, then used as soft-label source
    for the synthetic mini-batches. Real mini-batches use standard CE loss.

    Args:
        model:            SetMulticlassClassifier (modified in-place).
        real_set:         Real (few-shot) training set dict.
        real_labels:      Real training labels.
        syn_set:          Synthetic set dict (pre-generated or ts2ts).
        syn_labels:       Synthetic labels.
        val_set:          Real validation set dict.
        val_labels:       Real validation labels.
        steps:            Total training steps for the student.
        batch_size_real:  Batch size for real mini-batches.
        batch_size_syn:   Batch size for synthetic mini-batches.
        device:           Torch device.
        seed:             Random seed.
        lr:               Learning rate.
        patience:         Early stopping patience (in units of 10 steps).
        sl:               Soft label weight on synthetic batches.
        sl_T:             KD temperature.
        loss_weight_real: Scale factor for real CE loss.
        loss_weight_syn:  Scale factor for synthetic soft-label loss.
    """
    if device is None:
        device = next(model.parameters()).device

    # --- train teacher on syn only ---
    teacher = copy.deepcopy(model).to(device)
    _train_teacher(
        teacher, syn_set, syn_labels, val_set, val_labels,
        steps, batch_size_syn, device, seed, lr, patience,
    )
    teacher.eval()

    # --- train student ---
    rng = np.random.default_rng(seed + 1)
    n_real = len(real_labels)
    n_syn  = len(syn_labels)
    real_idx = np.arange(n_real, dtype=np.int64)
    syn_idx  = np.arange(n_syn,  dtype=np.int64)

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0

    pbar = tqdm(range(steps), desc="[student-fsl] training", unit="step", dynamic_ncols=True)
    for step in pbar:
        # --- synthetic batch ---
        s_idx = rng.choice(syn_idx, size=batch_size_syn, replace=True)
        sv, st, sty, sm = slice_set_batch(syn_set, s_idx, device)
        s_tgt = torch.from_numpy(syn_labels[s_idx]).long().to(device)
        s_logits = model(sv, st, sty, sm)
        with torch.no_grad():
            t_logits = teacher(sv, st, sty, sm)
        loss_syn = _soft_ce_loss(s_logits, t_logits, s_tgt, sl=sl, T=sl_T)

        # --- real batch ---
        r_idx = rng.choice(real_idx, size=batch_size_real, replace=(n_real < batch_size_real))
        rv, rt, rty, rm = slice_set_batch(real_set, r_idx, device)
        r_tgt = torch.from_numpy(real_labels[r_idx]).long().to(device)
        r_logits = model(rv, rt, rty, rm)
        loss_real = F.cross_entropy(r_logits, r_tgt)

        loss = loss_weight_real * loss_real + loss_weight_syn * loss_syn

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 10 == 0:
            vl = _val_loss(model, val_set, val_labels, batch_size_syn, device)
            pbar.set_postfix(
                real=f"{loss_real.item():.4f}",
                syn=f"{loss_syn.item():.4f}",
                val=f"{vl:.4f}",
            )
            if vl < best_val:
                best_val = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    pbar.set_description(f"[student-fsl] early stop @ {step}")
                    break

    model.load_state_dict(best_state)
