"""Paper-faithful TimesNet predictor (Wu et al., ICLR 2023).

https://arxiv.org/abs/2210.02186
Reference code: https://github.com/thuml/Time-Series-Library (MIT)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _InceptionBlock2D(nn.Module):
    """Parallel Conv2d with kernels {1, 3, 5, 7}; sum the branches.

    Each branch preserves spatial dims via symmetric padding. Outputs of
    the four branches are summed (not concatenated) so ``out_channels``
    is the final channel count, matching the reference implementation.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(in_channels, out_channels, kernel_size=k, padding=k // 2)
                for k in (1, 3, 5, 7)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(branch(x) for branch in self.branches)


def _fft_top_k_periods(x: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k dominant periods via real FFT over the time axis.

    Args:
        x: (B, T, d_model) input.
        top_k: number of periods to return.

    Returns:
        periods: (top_k,) int64 period lengths.
        weights: (B, top_k) amplitude weights (per-sample) for soft combining.
    """
    B, T, D = x.shape
    # rfft over time axis -> (B, T//2+1, D)
    freq = torch.fft.rfft(x, dim=1)
    amp = freq.abs().mean(dim=-1)  # average across channels -> (B, T//2+1)
    amp_batch = amp.mean(dim=0)    # batch-average for period selection -> (T//2+1,)
    amp_batch[0] = 0.0             # drop DC
    k = min(top_k, amp_batch.numel() - 1)
    top_idx = torch.topk(amp_batch, k).indices  # (k,)
    periods = (T // top_idx.clamp_min(1)).to(torch.long)
    # per-sample weights at the selected frequencies
    weights = amp[:, top_idx]  # (B, k)
    return periods, weights


class _TimesBlock(nn.Module):
    """One TimesBlock: FFT -> top-k period reshape -> 2D Inception -> weighted sum."""

    def __init__(self, seq_length: int, d_model: int, d_ff: int, top_k: int):
        super().__init__()
        self.seq_length = seq_length
        self.top_k = top_k
        self.conv = nn.Sequential(
            _InceptionBlock2D(d_model, d_ff),
            nn.GELU(),
            _InceptionBlock2D(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        periods, weights = _fft_top_k_periods(x, self.top_k)
        out_per_period = []
        for p in periods.tolist():
            p = max(int(p), 1)
            # pad T to multiple of p
            pad = (p - T % p) % p
            if pad > 0:
                x_pad = F.pad(x, (0, 0, 0, pad))
            else:
                x_pad = x
            L = x_pad.shape[1] // p
            # reshape to (B, D, L, p) 2D grid
            grid = x_pad.reshape(B, L, p, D).permute(0, 3, 1, 2).contiguous()
            y = self.conv(grid)  # (B, D, L, p)
            y = y.permute(0, 2, 3, 1).reshape(B, L * p, D)  # back to (B, T_pad, D)
            y = y[:, :T, :]  # crop to original length
            out_per_period.append(y)
        # softmax-weighted combine across periods, per-sample
        stacked = torch.stack(out_per_period, dim=-1)        # (B, T, D, top_k)
        w = F.softmax(weights, dim=-1).view(B, 1, 1, -1)     # (B, 1, 1, top_k)
        combined = (stacked * w).sum(dim=-1)                 # (B, T, D)
        return x + combined  # residual


class _TimesNet(nn.Module):
    """Paper-faithful TimesNet classifier head.

    Stack of ``n_blocks`` TimesBlocks with residual + LayerNorm,
    mean-pool over time, linear head to num_classes logits.
    """

    def __init__(
        self,
        seq_length: int,
        feature_size: int,
        num_classes: int,
        n_blocks: int = 6,
        d_model: int = 64,
        d_ff: int = 64,
        top_k: int = 5,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.feature_size = feature_size
        self.num_classes = num_classes
        self.in_proj = nn.Linear(feature_size, d_model)
        self.blocks = nn.ModuleList(
            [_TimesBlock(seq_length, d_model, d_ff, top_k) for _ in range(n_blocks)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_blocks)])
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)  # (B, T, d_model)
        for blk, norm in zip(self.blocks, self.norms):
            h = norm(blk(h))
        h = h.mean(dim=1)  # (B, d_model)
        return self.head(h)
