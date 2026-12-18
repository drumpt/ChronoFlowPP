"""Influence cache G = (1/|D_val|) · Σ ∇_φ CE(φ(x), y) (TarDiff Eq. 22)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.enable_grad()
def compute_G(phi: nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Flatten and sum per-example parameter gradients of CE loss over ``loader``,
    then normalize by the total number of examples.

    Returns a 1D fp32 tensor with length equal to ``sum(p.numel() for p in phi.parameters())``.
    """
    phi = phi.to(device)
    phi.eval()
    for p in phi.parameters():
        p.requires_grad_(True)

    total = sum(p.numel() for p in phi.parameters())
    G = torch.zeros(total, dtype=torch.float32, device=device)
    n_examples = 0

    for _batch in loader:
        x, y = _batch[0], _batch[1]
        x = x.to(device)
        y = y.to(device).long()
        phi.zero_grad(set_to_none=True)
        logits = phi(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        loss.backward()
        offset = 0
        for p in phi.parameters():
            # Always advance the offset so parameters without gradients keep
            # every later parameter aligned with its slice of G.
            if p.grad is not None:
                g_flat = p.grad.detach().reshape(-1).to(torch.float32)
                G[offset:offset + g_flat.numel()] += g_flat
            offset += p.numel()
        n_examples += y.numel()

    if n_examples == 0:
        raise ValueError("compute_G received an empty loader")
    return (G / n_examples).detach().cpu()
