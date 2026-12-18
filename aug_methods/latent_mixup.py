"""Latent-space mixup of real × synthetic samples for downstream classifier
training.

Done at forward time inside the training loop: encoder produces latent
representations for a real and a synthetic batch independently, then they
are linearly interpolated with a Beta(α, α) coefficient. The classifier
head sees the mixed latent and the loss target depends on ``pair_mode``:

  - ``pos_pos``    real_pos × synth_pos, hard target = 1.
  - ``any_any``    random real × random synth, soft target =
                   α·onehot(y_real) + (1−α)·onehot(y_synth).
  - ``same_class`` per-pair Bernoulli class draw → real_c × synth_c with
                   hard target = c.

Usage::

    state = setup(labels, n_real, pair_mode)
    if state is not None:
        loss = base_loss + lam * compute_loss(model, set_data, state,
                                              batch_size, alpha, device, rng)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from utils.set_metrics import slice_set_batch


VALID_MODES = ("pos_pos", "any_any", "same_class")


def setup(labels, n_real: int, pair_mode: str) -> dict | None:
    """Pre-compute pair-pool indices. Returns ``None`` if mixup cannot run
    (no real samples, or one of the required class buckets is empty)."""
    if n_real <= 0:
        return None
    if pair_mode not in VALID_MODES:
        raise ValueError(
            f"latent_mixup_pair_mode must be one of {VALID_MODES}; got {pair_mode!r}"
        )

    labels_arr = np.asarray(labels)
    all_idx = np.arange(len(labels_arr))
    real_mask = all_idx < n_real
    synth_mask = all_idx >= n_real

    state = {"pair_mode": pair_mode}
    if pair_mode == "pos_pos":
        rp = np.where((labels_arr == 1) & real_mask)[0]
        sp = np.where((labels_arr == 1) & synth_mask)[0]
        if len(rp) == 0 or len(sp) == 0:
            return None
        state["real_pos_idx"] = rp
        state["synth_pos_idx"] = sp
    elif pair_mode == "same_class":
        rp = np.where((labels_arr == 1) & real_mask)[0]
        sp = np.where((labels_arr == 1) & synth_mask)[0]
        rn = np.where((labels_arr == 0) & real_mask)[0]
        sn = np.where((labels_arr == 0) & synth_mask)[0]
        if min(len(rp), len(sp), len(rn), len(sn)) == 0:
            return None
        state["real_pos_idx"] = rp
        state["synth_pos_idx"] = sp
        state["real_neg_idx"] = rn
        state["synth_neg_idx"] = sn
    else:  # any_any
        ra = np.where(real_mask)[0]
        sa = np.where(synth_mask)[0]
        if len(ra) == 0 or len(sa) == 0:
            return None
        state["real_any_idx"] = ra
        state["synth_any_idx"] = sa
        state["real_label_vec"] = labels_arr[ra].astype(np.int64)
        state["synth_label_vec"] = labels_arr[sa].astype(np.int64)
    return state


def compute_loss(model, set_data, state: dict, batch_size: int,
                 alpha: float, device, rng) -> torch.Tensor:
    """Run one mixup forward step and return the auxiliary loss term.

    The model must expose ``.encoder(values, times, types, mask) -> z`` and
    ``.head(z) -> logits``.
    """
    pair_mode = state["pair_mode"]
    n_mix = batch_size
    hard_target_np = None
    rp_local = sp_local = None

    if pair_mode == "pos_pos":
        rp = rng.choice(state["real_pos_idx"], size=n_mix, replace=True)
        sp = rng.choice(state["synth_pos_idx"], size=n_mix, replace=True)
    elif pair_mode == "same_class":
        cls_choice = rng.integers(0, 2, size=n_mix)
        rp = np.empty(n_mix, dtype=np.int64)
        sp = np.empty(n_mix, dtype=np.int64)
        pos_mask = cls_choice == 1
        neg_mask = ~pos_mask
        n_pos_pairs = int(pos_mask.sum())
        n_neg_pairs = int(neg_mask.sum())
        if n_pos_pairs > 0:
            rp[pos_mask] = rng.choice(state["real_pos_idx"], size=n_pos_pairs, replace=True)
            sp[pos_mask] = rng.choice(state["synth_pos_idx"], size=n_pos_pairs, replace=True)
        if n_neg_pairs > 0:
            rp[neg_mask] = rng.choice(state["real_neg_idx"], size=n_neg_pairs, replace=True)
            sp[neg_mask] = rng.choice(state["synth_neg_idx"], size=n_neg_pairs, replace=True)
        hard_target_np = cls_choice.astype(np.int64)
    else:  # any_any
        rp_local = rng.integers(0, len(state["real_any_idx"]), size=n_mix)
        sp_local = rng.integers(0, len(state["synth_any_idx"]), size=n_mix)
        rp = state["real_any_idx"][rp_local]
        sp = state["synth_any_idx"][sp_local]

    alphas_np = rng.beta(alpha, alpha, size=n_mix).astype(np.float32)
    rv, rt, rty, rm = slice_set_batch(set_data, rp, device)
    sv, st, sty, sm = slice_set_batch(set_data, sp, device)

    z_real = model.encoder(rv, rt, rty, rm)
    z_synth = model.encoder(sv, st, sty, sm)
    a_t = torch.from_numpy(alphas_np).to(device).unsqueeze(1)
    z_mix = a_t * z_real + (1.0 - a_t) * z_synth
    logits_mix = model.head(z_mix)

    if pair_mode == "pos_pos":
        pos_target = torch.ones(n_mix, dtype=torch.long, device=device)
        return F.cross_entropy(logits_mix, pos_target)
    if pair_mode == "same_class":
        tgt = torch.from_numpy(hard_target_np).to(device)
        return F.cross_entropy(logits_mix, tgt)

    # any_any: soft target = α·onehot(y_real) + (1−α)·onehot(y_synth)
    yr = state["real_label_vec"][rp_local]
    ys = state["synth_label_vec"][sp_local]
    num_classes = int(logits_mix.shape[-1])
    yr_oh = np.zeros((n_mix, num_classes), dtype=np.float32)
    yr_oh[np.arange(n_mix), yr] = 1.0
    ys_oh = np.zeros((n_mix, num_classes), dtype=np.float32)
    ys_oh[np.arange(n_mix), ys] = 1.0
    soft_t = alphas_np[:, None] * yr_oh + (1.0 - alphas_np[:, None]) * ys_oh
    soft_t_t = torch.from_numpy(soft_t).to(device)
    log_probs = F.log_softmax(logits_mix, dim=-1)
    return -(soft_t_t * log_probs).sum(dim=-1).mean()
