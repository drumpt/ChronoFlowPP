"""Occasion representation: (B,T,F) grid + observation mask -> measurement occasions.

An *occasion* is one timestamp at which at least one feature was measured.
A sample becomes:

    M        number of occasions
    tau      (M,)   occasion times, ascending, normalised to [0, 1]
    b        (M, F) which features were measured at that occasion
    r        (F,)   fraction of this sample's occasions containing feature f

``r`` is what lets a per-occasion panel model reproduce the per-feature count
overdispersion (31.8x on eICU) without any autoregressive state: it is observed
in the data, so it is a supervised target rather than a latent.
"""
from __future__ import annotations

import numpy as np
import torch


def _linspace_keep(rank: torch.Tensor, n_full: torch.Tensor, n_keep: torch.Tensor):
    """Per-row membership of ``rank`` in linspace(0, n_full-1, n_keep) (rounded).

    rank, n_full, n_keep broadcast to the same shape; ranks >= n_full or in
    rows with n_keep >= n_full are kept as-is. Returns (keep_mask, new_rank)
    where new_rank is the position among kept ranks (0..n_keep-1).
    """
    n_full = n_full.to(torch.float64)
    n_keep = n_keep.to(torch.float64)
    r = rank.to(torch.float64)
    all_kept = n_keep >= n_full
    step = (n_full - 1) / (n_keep - 1).clamp(min=1)          # spacing between kept ranks
    k = torch.round(r / step.clamp(min=1e-9))                 # nearest linspace index
    k = k.clamp(min=0)
    k = torch.minimum(k, (n_keep - 1).clamp(min=0))
    hit = torch.round(k * step) == r
    single = n_keep <= 1
    keep = torch.where(all_kept, torch.ones_like(hit), torch.where(single, r == 0, hit))
    new_rank = torch.where(all_kept, r, torch.where(single, torch.zeros_like(r), k))
    return keep, new_rank.long()


def uniform_occasion_subset(sizes: torch.Tensor, valid: torch.Tensor,
                            max_occasions=None, max_events=None):
    """Choose a time-uniform subset of occasions that fits both caps.

    sizes : (B, M) long   number of events in each occasion slot (0 where invalid)
    valid : (B, M) bool   real occasion vs padding; slots are assumed to be in
                          time order within each row.
    Returns keep : (B, M) bool. Rows already within both caps are returned
    untouched, so this is a no-op for the overwhelming majority of patients
    and bit-for-bit identical to the old behaviour for them.

    Over-long rows used to keep their *first* max_occasions / max_events
    entries, i.e. the start of the stay only; a patient with a 48h record
    truncated to 384 events kept a few hours. Here the kept occasions are
    spread evenly over the row's occasions (deterministic linspace over
    occasion rank), so a truncated patient is a uniformly thinned version of
    the whole stay, and every kept occasion keeps its full panel so
    co-occurrence is untouched.
    """
    sizes = sizes.long() * valid.long()
    M_full = valid.sum(dim=1)                                   # (B,)
    E_full = sizes.sum(dim=1)                                   # (B,)
    M_keep = M_full.clone()
    if max_occasions is not None:
        M_keep = torch.minimum(M_keep, torch.full_like(M_keep, int(max_occasions)))
    if max_events is not None:
        over = E_full > int(max_events)
        # proportional occasion budget, then a second pass if the variance
        # in panel sizes still leaves the row over the event cap
        prop = torch.floor(M_full.double() * int(max_events) / E_full.double().clamp(min=1)).long()
        M_keep = torch.where(over, torch.minimum(M_keep, prop), M_keep)
    M_keep = M_keep.clamp(min=1)

    rank = valid.long().cumsum(dim=1) - 1                       # (B, M)
    keep, _ = _linspace_keep(rank, M_full.unsqueeze(1), M_keep.unsqueeze(1))
    keep = keep & valid

    if max_events is not None:
        kept_E = (sizes * keep.long()).sum(dim=1)
        over = kept_E > int(max_events)
        if bool(over.any()):
            shrink = torch.floor(M_keep.double() * int(max_events) / kept_E.double().clamp(min=1)).long()
            M_keep = torch.where(over, torch.minimum(M_keep, shrink), M_keep).clamp(min=1)
            keep, _ = _linspace_keep(rank, M_full.unsqueeze(1), M_keep.unsqueeze(1))
            keep = keep & valid
    return keep


def grid_to_occasions(obs_mask: torch.Tensor, max_occasions: int):
    """(B, T, F) bool mask -> occasion tensors.

    Returns
    -------
    tau   : (B, M_max) float   occasion time in [0, 1]; 0 where padded
    panel : (B, M_max, F) bool which features were measured
    valid : (B, M_max) bool    real occasion vs padding
    M     : (B,) long          occasions per sample (before truncation)
    r     : (B, F) float       per-feature occasion-occupancy rate

    Samples with more than ``max_occasions`` occasions keep a time-uniform
    subset of them (see uniform_occasion_subset), not the first ones.
    """
    if obs_mask.dtype != torch.bool:
        obs_mask = obs_mask > 0.5
    B, T, F = obs_mask.shape
    device = obs_mask.device

    occupied = obs_mask.any(dim=-1)                        # (B, T)
    M_full = occupied.sum(dim=1)                            # (B,)
    M_max = int(min(max_occasions, max(int(M_full.max().item()), 1)))

    keep = uniform_occasion_subset(obs_mask.sum(dim=-1), occupied, max_occasions=M_max)
    # rank of each kept timestep within its sample -> slot index
    rank = keep.long().cumsum(dim=1) - 1                    # (B, T)
    b_idx, t_idx = keep.nonzero(as_tuple=True)
    slot = rank[b_idx, t_idx]

    tau = torch.zeros(B, M_max, device=device)
    panel = torch.zeros(B, M_max, F, dtype=torch.bool, device=device)
    valid = torch.zeros(B, M_max, dtype=torch.bool, device=device)

    denom = max(T - 1, 1)
    tau[b_idx, slot] = t_idx.to(tau.dtype) / denom
    panel[b_idx, slot] = obs_mask[b_idx, t_idx]
    valid[b_idx, slot] = True

    M_kept = valid.sum(dim=1).clamp(min=1)
    r = panel.sum(dim=1).float() / M_kept.unsqueeze(-1).float()
    return tau, panel, valid, M_full, r


def occasions_to_events(tau, panel, valid):
    """Inverse direction: occasion tensors -> the (time, feature) event list.

    Returns ``(b_idx, slot_idx, feat_idx)`` so callers can scatter into whatever
    layout they need; ``tau[b_idx, slot_idx]`` gives each event's time.
    """
    live = panel & valid.unsqueeze(-1)
    return live.nonzero(as_tuple=True)


def build_panel_codebook(panels: np.ndarray, K: int):
    """Top-K most frequent observation patterns, most frequent first.

    Parameters
    ----------
    panels : (N, F) bool — one row per occasion (all samples concatenated)
    K      : codebook size

    Returns
    -------
    codebook : (K, F) float32 — 1 where the feature is in that panel
    coverage : fraction of occasions exactly matching one of the K patterns
    """
    panels = np.asarray(panels, dtype=bool)
    if panels.ndim != 2:
        raise ValueError(f"panels must be (N, F), got {panels.shape}")
    packed = np.packbits(panels, axis=1)
    uniq, inverse, counts = np.unique(packed, axis=0, return_inverse=True,
                                      return_counts=True)
    order = np.argsort(-counts)[:K]
    rows = []
    for u in order:
        member = np.flatnonzero(inverse == u)[0]
        rows.append(panels[member])
    codebook = np.zeros((K, panels.shape[1]), dtype=np.float32)
    codebook[:len(rows)] = np.asarray(rows, dtype=np.float32)
    coverage = float(counts[order].sum() / max(counts.sum(), 1))
    return codebook, coverage


def nearest_code(panel: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Hamming-nearest codebook index for each panel. panel (..., F) bool."""
    p = panel.float()
    c = codebook.to(p.dtype)
    # |p - c| summed over F, computed as p + c - 2pc
    dist = p.sum(-1, keepdim=True) + c.sum(-1) - 2.0 * (p @ c.t())
    return dist.argmin(dim=-1)
