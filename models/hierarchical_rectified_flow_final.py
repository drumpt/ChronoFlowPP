"""
Final model: full backbone support (the retired enhanced_enhanced model), scalar-value ValueFlow.

ValueFlow runs rectified flow directly on the event value. It used to run on a
kernel trend/seasonal/residual split, but the backbone only ever saw the summed
components, so the per-channel split was unconstrained at sampling time and
added an irreducible (K-1)/K loss floor; ``season_*`` and ``value_velocity_dim``
in old configs are now ignored.
All value-backbone options from the retired enhanced_enhanced model are supported.
TimeFlow/TimeFlowWithRegisters and CountFlow are unchanged from enhanced_enhanced.
"""

import os
import math
from typing import Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as nnF

from models.set_transformer import (
    Encoder,
    EncoderBlock,
    FullAttention,
    FourierTimeEmbedding,
    ValueRegisterTransformer,
)
from models.model_utils import AdaLayerNorm
from models.occasion_utils import uniform_occasion_subset
from utils.mlflow_utils import (
    MLFLOW_AVAILABLE,
    log_metrics_safe,
    log_params_safe,
    setup_or_resume_mlflow,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sample_t(batch_size: int, device: torch.device, shape=None):
    """Sample flow time t in [0, 1] via logit-normal (sigmoid of Gaussian)."""
    if shape is None:
        shape = (batch_size,)
    t = torch.sigmoid(torch.randn(*shape, device=device))
    return t


def grid_to_set(x_grid, N_max, obs_mask=None):
    """Convert a (B,T,F) grid to a (B,N,3) event set.

    ``obs_mask`` (B,T,F) is the dataset's real observation mask when it has
    one. Without it the mask is guessed from forward-filled values, which
    marks every feature observed at t=0, misses re-measurements that repeat a
    value, and drops observations whose normalized value is exactly 0.
    """
    B, T, F = x_grid.shape
    device = x_grid.device

    if obs_mask is None:
        raise ValueError(
            "grid_to_set requires obs_mask. Inferring observations from value "
            "changes marks every feature observed at t=0, misses re-measurements "
            "that repeat a value, and drops observations whose normalised value "
            "is exactly 0. Set return_mask=True on the dataset."
        )
    mask = obs_mask.to(device=device, dtype=torch.bool)
    # Over the event cap, thin occasions (timesteps) uniformly in time with
    # their full panels, instead of keeping the first N_max events (= the
    # start of the stay only). No-op for samples within the cap.
    keep_t = uniform_occasion_subset(mask.sum(-1), mask.any(-1), max_events=N_max)
    mask = mask & keep_t.unsqueeze(-1)
    indices = mask.nonzero()

    if indices.shape[0] == 0:
        return torch.zeros(B, N_max, 3, device=device)

    batch_idx = indices[:, 0]
    t_idx = indices[:, 1]
    f_idx = indices[:, 2]

    counts = torch.zeros(B, dtype=torch.long, device=device)
    counts.scatter_add_(0, batch_idx, torch.ones_like(batch_idx))

    N_actual = min(N_max, max(1, int(counts.max().item())))

    counts_cumsum = torch.cumsum(counts, dim=0)
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=device), counts_cumsum[:-1]]
    )
    local_idx = torch.arange(indices.size(0), device=device) - offsets[batch_idx]
    valid = local_idx < N_actual

    batch_idx = batch_idx[valid]
    t_idx = t_idx[valid]
    f_idx = f_idx[valid]
    local_idx = local_idx[valid]

    t_range = torch.arange(T, device=device).float()
    t_mean, t_std = t_range.mean(), t_range.std()

    sparse_set = torch.zeros(B, N_actual, 3, device=device)
    sparse_set[batch_idx, local_idx, 0] = x_grid[batch_idx, t_idx, f_idx]
    sparse_set[batch_idx, local_idx, 1] = f_idx.float()
    sparse_set[batch_idx, local_idx, 2] = (t_idx.float() - t_mean) / t_std

    return sparse_set


def _patch_value_backbone_multi_velocity(
    model: nn.Module, backbone: str, nhidden: int, n_embd: int, k: int
) -> None:
    """Swap final projection to k velocity channels."""
    model.out_head = nn.Sequential(
        nn.LayerNorm(n_embd),
        nn.Linear(n_embd, k),
    )


class TimeFlowDecoderBlock(nn.Module):
    def __init__(
        self,
        n_embd: int = 512,
        n_head: int = 8,
        attn_pdrop: float = 0.1,
        resid_pdrop: float = 0.1,
        mlp_hidden_times: int = 4,
        activate: str = "GELU",
    ):
        super().__init__()
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln1_1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

        self.attn1 = FullAttention(
            n_embd=n_embd, n_head=n_head, attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop
        )
        self.cross_attn = CrossAttention(n_embd, n_head, attn_pdrop, resid_pdrop)

        if activate not in ["GELU", "GELU2"]:
            raise ValueError("activate must be GELU or GELU2")

        act = nn.GELU() if activate == "GELU" else nn.SiLU()

        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd),
            act,
            nn.Linear(mlp_hidden_times * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        timestep: torch.Tensor,
        mask: torch.Tensor | None = None,
        label_emb=None,
    ):
        attn1_out, _ = self.attn1(self.ln1(x, timestep, label_emb), mask=mask)
        x = x + attn1_out
        cross_attn_out = self.cross_attn(
            self.ln1_1(x, timestep, label_emb), encoder_output, mask=mask
        )
        x = x + cross_attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class CrossAttention(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop):
        super().__init__()
        assert n_embd % n_head == 0
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.attn_pdrop = attn_pdrop
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x, encoder_output, mask=None):
        B, T, C = x.size()
        B_E, T_E, C_E = encoder_output.size()
        assert C == C_E

        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = self.key(encoder_output).view(B_E, T_E, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(encoder_output).view(B_E, T_E, self.n_head, C // self.n_head).transpose(1, 2)

        attn_mask = None
        if mask is not None:
            mask_bool = mask.bool() if mask.dtype != torch.bool else mask
            # SDPA bool mask: True = attend, False = mask out. Our mask is over
            # encoder keys: True = valid. Shape (B,1,1,T_E) broadcasts.
            attn_mask = mask_bool.unsqueeze(1).unsqueeze(2)

        y = nnF.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_pdrop if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.proj(y))
        return y


# ---------------------------------------------------------------------------
# CountFlow (unchanged)
# ---------------------------------------------------------------------------

class CountFlow(nn.Module):
    def __init__(self, feature_size, d_model=256, count_mlp_hidden=128, **kwargs):
        super().__init__()
        self.feature_size = feature_size

        self.t_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, d_model))

        self.net = nn.Sequential(
            nn.Linear(feature_size + d_model, count_mlp_hidden),
            nn.SiLU(),
            nn.Linear(count_mlp_hidden, count_mlp_hidden),
            nn.SiLU(),
            nn.Linear(count_mlp_hidden, feature_size),
        )

    def output(self, z_t, flow_t):
        t_emb = self.t_mlp(flow_t.unsqueeze(-1))
        x = torch.cat([z_t, t_emb], dim=-1)
        return self.net(x)

    def _train_loss(self, sparse_set):
        B, N, _ = sparse_set.shape
        device = sparse_set.device
        F = self.feature_size

        event_mask = (sparse_set != 0).any(dim=-1).float()
        raw_feature_ids = sparse_set[:, :, 1]
        valid_feature_ids = (
            torch.isfinite(raw_feature_ids)
            & (raw_feature_ids >= 0)
            & (raw_feature_ids < F)
        )
        feature_ids = torch.where(
            valid_feature_ids, raw_feature_ids, torch.zeros_like(raw_feature_ids)
        ).long()
        event_mask = event_mask * valid_feature_ids.float()

        x_start = torch.zeros((B, F), device=device)
        x_start.scatter_add_(1, feature_ids, event_mask)

        x_target = torch.log1p(x_start)

        t = sample_t(B, device)
        z0 = torch.randn_like(x_target)

        zt = (1 - t.view(B, 1)) * z0 + t.view(B, 1) * x_target

        v_pred = self.output(zt, t)

        return nnF.mse_loss(v_pred, x_target - z0)

    def forward(self, sparse_set: torch.Tensor, **kwargs) -> torch.Tensor:
        return self._train_loss(sparse_set=sparse_set)

    @torch.no_grad()
    def sample(self, batch_size: int, steps=20):
        device = next(self.parameters()).device
        z = torch.randn((batch_size, self.feature_size), device=device)

        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            v = self.output(z, t)
            z = z + v * dt

        counts = torch.expm1(z)
        return torch.clamp(counts, min=0.0)


# ---------------------------------------------------------------------------
# TimeFlow (inherited from the retired enhanced_enhanced model)
# ---------------------------------------------------------------------------

class TimeFlow(nn.Module):
    def __init__(
        self, seq_length, feature_size, d_model=512, n_layer_dec=2, n_heads=8, **kwargs
    ):
        super().__init__()
        self.seq_length = seq_length
        self.feature_size = feature_size
        self.d_model = d_model

        self.time_proj = nn.Sequential(
            nn.Linear(1, d_model // 4), nn.SiLU(), nn.Linear(d_model // 4, d_model)
        )
        self.type_embedder = nn.Embedding(feature_size, d_model)
        self.flow_t_embedder = nn.Sequential(
            nn.Linear(1, d_model // 4), nn.SiLU(), nn.Linear(d_model // 4, d_model)
        )

        self.decoder_blocks = nn.ModuleList(
            [
                TimeFlowDecoderBlock(n_embd=d_model, n_head=n_heads, mlp_hidden_times=4)
                for _ in range(n_layer_dec)
            ]
        )

        self.velocity_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def output(self, z_tau, type_ids, flow_t, mask):
        B, N, _ = z_tau.shape
        type_ids = torch.clamp(type_ids.long(), min=0, max=self.feature_size - 1)

        type_emb = self.type_embedder(type_ids)
        time_emb = self.time_proj(z_tau)
        t_emb = self.flow_t_embedder(flow_t.view(B, 1, 1)).expand(-1, N, -1)

        x = time_emb + type_emb + t_emb

        t_input = flow_t.view(-1)
        for block in self.decoder_blocks:
            x = block(x=x, encoder_output=type_emb, timestep=t_input, mask=mask)

        v_pred = self.velocity_head(x)
        return v_pred * mask.unsqueeze(-1)

    def _train_loss(self, sparse_set):
        B, N, _ = sparse_set.shape
        device = sparse_set.device

        x_start = sparse_set[:, :, 2]
        type_ids = sparse_set[:, :, 1].long()
        event_mask = (sparse_set != 0).any(dim=-1).float()

        z0 = torch.randn_like(x_start.unsqueeze(-1)).squeeze(-1)

        # Monotone transport: sort z0 and x_start independently within each
        # feature bucket, then match by rank. This guarantees the largest z0
        # in feature k maps to the largest x_T in feature k, so the learned
        # velocity always points back toward the target (no ODE divergence).
        large_offset = 1e6
        combined_offset = (
            type_ids.float() * large_offset
            + (1.0 - event_mask) * (large_offset * (self.feature_size + 1))
        )

        z0_sort_idx = torch.argsort(z0 + combined_offset, dim=1)
        z0_sorted = torch.gather(z0, 1, z0_sort_idx)
        type_ids_sorted = torch.gather(type_ids, 1, z0_sort_idx)
        event_mask_sorted = torch.gather(event_mask, 1, z0_sort_idx)

        x_sort_idx = torch.argsort(x_start + combined_offset, dim=1)
        x_sorted = torch.gather(x_start, 1, x_sort_idx)

        target_v = x_sorted - z0_sorted

        t = sample_t(B, device)
        t_expanded = t.view(B, 1)
        zt = (1 - t_expanded) * z0_sorted + t_expanded * x_sorted

        v_pred = self.output(zt.unsqueeze(-1), type_ids_sorted, t, event_mask_sorted).squeeze(-1)

        mse_all = (v_pred - target_v) ** 2
        loss = (mse_all * event_mask_sorted).sum() / event_mask_sorted.sum().clamp(min=1.0)
        return loss

    def forward(self, sparse_set: torch.Tensor, **kwargs) -> torch.Tensor:
        return self._train_loss(sparse_set=sparse_set)

    @torch.no_grad()
    def sample_with_counts(
        self, counts, steps: int = 50, max_events: Optional[int] = None
    ):
        import time as _time

        self.eval()
        B, F = counts.shape
        device = counts.device

        counts = counts.round().clamp(min=0).long()
        total_counts = counts.sum(dim=1)
        if max_events is not None:
            scale = torch.clamp(max_events / total_counts.float().clamp(min=1), max=1.0)
            counts = (counts.float() * scale.unsqueeze(1)).round().long().clamp(min=0)
            total_counts = counts.sum(dim=1)
        N_max = int(total_counts.max().item()) or 1

        flatten_counts = counts.reshape(-1)
        feature_ids_base = torch.arange(F, device=device).repeat(B)
        all_p_types = torch.repeat_interleave(feature_ids_base, flatten_counts)

        p_type = torch.zeros(B, N_max, dtype=torch.long, device=device)
        event_mask = torch.zeros(B, N_max, device=device)

        batch_indices = torch.repeat_interleave(torch.arange(B, device=device), total_counts)
        cum_counts = torch.cat(
            [torch.zeros(1, device=device, dtype=torch.long), total_counts.cumsum(0)[:-1]]
        )
        local_idx = torch.arange(all_p_types.size(0), device=device) - cum_counts[batch_indices]

        p_type[batch_indices, local_idx] = all_p_types
        event_mask[batch_indices, local_idx] = 1.0

        z = torch.randn(B, N_max, 1, device=device)

        # Sort z within each feature bucket to match the monotone transport
        # training scheme (rank-i noise → rank-i target within each feature).
        large_offset = float(1e6)
        sort_key = (
            z.squeeze(-1)
            + p_type.float() * large_offset
            + (1.0 - event_mask) * (large_offset * (F + 1))
        )
        sort_idx = torch.argsort(sort_key, dim=1)
        z = torch.gather(z, 1, sort_idx.unsqueeze(-1))
        p_type = torch.gather(p_type, 1, sort_idx)
        event_mask = torch.gather(event_mask, 1, sort_idx)

        dt = 1.0 / steps
        for i in range(steps):
            t_curr = torch.full((B,), i / steps, device=device)
            z = z + self.output(z, p_type, t_curr, event_mask) * dt

        return z.squeeze(-1), p_type, event_mask


# ---------------------------------------------------------------------------
# TimeFlowWithRegisters (inherited from the retired enhanced_enhanced model)
# ---------------------------------------------------------------------------

class TimeFlowWithRegisters(nn.Module):
    """TimeFlow with learnable register tokens for global context aggregation."""

    def __init__(
        self,
        seq_length,
        feature_size,
        d_model=512,
        n_layer_dec=2,
        n_heads=8,
        n_registers=8,
        **kwargs,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.feature_size = feature_size
        self.d_model = d_model
        self.n_registers = n_registers

        self.time_proj = nn.Sequential(
            nn.Linear(1, d_model // 4), nn.SiLU(), nn.Linear(d_model // 4, d_model)
        )
        self.type_embedder = nn.Embedding(feature_size, d_model)
        self.flow_t_embedder = nn.Sequential(
            nn.Linear(1, d_model // 4), nn.SiLU(), nn.Linear(d_model // 4, d_model)
        )

        self.register_tokens = nn.Parameter(torch.randn(1, n_registers, d_model) * 0.02)

        self.decoder_blocks = nn.ModuleList(
            [
                TimeFlowDecoderBlock(n_embd=d_model, n_head=n_heads, mlp_hidden_times=4)
                for _ in range(n_layer_dec)
            ]
        )

        self.velocity_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def output(self, z_tau, type_ids, flow_t, mask, return_registers=False):
        B, N, _ = z_tau.shape
        type_ids = torch.clamp(type_ids.long(), min=0, max=self.feature_size - 1)

        type_emb = self.type_embedder(type_ids)
        time_emb = self.time_proj(z_tau)
        t_emb = self.flow_t_embedder(flow_t.view(B, 1, 1)).expand(-1, N, -1)

        x = time_emb + type_emb + t_emb

        regs = self.register_tokens.expand(B, -1, -1)
        x = torch.cat([regs, x], dim=1)

        reg_mask = mask.new_ones(B, self.n_registers)
        extended_mask = torch.cat([reg_mask, mask], dim=1)

        type_emb_ext = torch.cat([regs, type_emb], dim=1)

        t_input = flow_t.view(-1)
        for block in self.decoder_blocks:
            x = block(x=x, encoder_output=type_emb_ext, timestep=t_input, mask=extended_mask)

        reg_out = x[:, :self.n_registers, :]
        event_out = x[:, self.n_registers:, :]

        v_pred = self.velocity_head(event_out)
        v_pred = v_pred * mask.unsqueeze(-1)

        if return_registers:
            return v_pred, reg_out
        return v_pred

    def _train_loss(self, sparse_set, return_registers=False):
        B, N, _ = sparse_set.shape
        device = sparse_set.device

        x_start = sparse_set[:, :, 2]
        type_ids = sparse_set[:, :, 1].long()
        event_mask = (sparse_set != 0).any(dim=-1).float()

        z0 = torch.randn_like(x_start.unsqueeze(-1)).squeeze(-1)

        # Monotone transport: sort z0 and x_start independently within each
        # feature bucket, then match by rank.
        large_offset = 1e6
        combined_offset = (
            type_ids.float() * large_offset
            + (1.0 - event_mask) * (large_offset * (self.feature_size + 1))
        )

        z0_sort_idx = torch.argsort(z0 + combined_offset, dim=1)
        z0_sorted = torch.gather(z0, 1, z0_sort_idx)
        type_ids_sorted = torch.gather(type_ids, 1, z0_sort_idx)
        event_mask_sorted = torch.gather(event_mask, 1, z0_sort_idx)

        x_sort_idx = torch.argsort(x_start + combined_offset, dim=1)
        x_sorted = torch.gather(x_start, 1, x_sort_idx)

        target_v = x_sorted - z0_sorted

        t = sample_t(B, device)
        t_expanded = t.view(B, 1)
        zt = (1 - t_expanded) * z0_sorted + t_expanded * x_sorted

        result = self.output(
            zt.unsqueeze(-1), type_ids_sorted, t, event_mask_sorted,
            return_registers=return_registers,
        )

        if return_registers:
            v_pred_raw, reg_out = result
        else:
            v_pred_raw = result
            reg_out = None

        v_pred = v_pred_raw.squeeze(-1)

        mse_all = (v_pred - target_v) ** 2
        loss = (mse_all * event_mask_sorted).sum() / event_mask_sorted.sum().clamp(min=1.0)

        if return_registers:
            return loss, reg_out.detach()
        return loss

    def forward(self, sparse_set: torch.Tensor, **kwargs) -> torch.Tensor:
        return self._train_loss(sparse_set=sparse_set)

    @torch.no_grad()
    def sample_with_counts(
        self,
        counts,
        steps: int = 50,
        max_events: Optional[int] = None,
        return_registers: bool = False,
    ):
        self.eval()
        B, F = counts.shape
        device = counts.device

        counts = counts.round().clamp(min=0).long()
        total_counts = counts.sum(dim=1)
        if max_events is not None:
            scale = torch.clamp(max_events / total_counts.float().clamp(min=1), max=1.0)
            counts = (counts.float() * scale.unsqueeze(1)).round().long().clamp(min=0)
            total_counts = counts.sum(dim=1)
        N_max = int(total_counts.max().item()) or 1

        flatten_counts = counts.reshape(-1)
        feature_ids_base = torch.arange(F, device=device).repeat(B)
        all_p_types = torch.repeat_interleave(feature_ids_base, flatten_counts)

        p_type = torch.zeros(B, N_max, dtype=torch.long, device=device)
        event_mask = torch.zeros(B, N_max, device=device)

        batch_indices = torch.repeat_interleave(torch.arange(B, device=device), total_counts)
        cum_counts = torch.cat(
            [torch.zeros(1, device=device, dtype=torch.long), total_counts.cumsum(0)[:-1]]
        )
        local_idx = torch.arange(all_p_types.size(0), device=device) - cum_counts[batch_indices]

        p_type[batch_indices, local_idx] = all_p_types
        event_mask[batch_indices, local_idx] = 1.0

        z = torch.randn(B, N_max, 1, device=device)

        # Sort z within each feature bucket for monotone transport inference.
        large_offset = float(1e6)
        sort_key = (
            z.squeeze(-1)
            + p_type.float() * large_offset
            + (1.0 - event_mask) * (large_offset * (F + 1))
        )
        sort_idx = torch.argsort(sort_key, dim=1)
        z = torch.gather(z, 1, sort_idx.unsqueeze(-1))
        p_type = torch.gather(p_type, 1, sort_idx)
        event_mask = torch.gather(event_mask, 1, sort_idx)

        dt = 1.0 / steps
        reg_out = None
        for i in range(steps):
            t_curr = torch.full((B,), i / steps, device=device)
            if i == steps - 1 and return_registers:
                v_pred, reg_out = self.output(z, p_type, t_curr, event_mask, return_registers=True)
                z = z + v_pred * dt
            else:
                z = z + self.output(z, p_type, t_curr, event_mask) * dt

        result = (z.squeeze(-1), p_type, event_mask)
        if return_registers:
            return result + (reg_out,)
        return result


# ---------------------------------------------------------------------------
# ValueFlow — scalar value target, full backbone support
# ---------------------------------------------------------------------------

class ValueFlow(nn.Module):
    """
    ValueFlow over the scalar event value, with full backbone support.

    The backbone predicts a single velocity channel for the value at each
    event, conditioned on its feature id and timestamp.

    Backbone: register_transformer (ValueRegisterTransformer). The ablation
    backbones (set/FiLM/plain/RoPE/relative-time/context variants) were removed;
    `context` arguments are still accepted for signature compatibility.
    """

    def __init__(
        self,
        seq_length,
        feature_size,
        n_layer_enc=3,
        d_model=None,
        n_heads=4,
        mlp_hidden_times=4,
        attn_pd=0.0,
        resid_pd=0.0,
        timesteps=1000,
        sampling_timesteps=100,
        **kwargs,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.feature_size = feature_size

        # ValueFlow runs directly on the scalar event value. The old
        # trend/seasonal/residual split fed only the summed components to the
        # backbone, so the per-channel split was unidentifiable at sampling
        # time (independent noise per channel, sum-only input and output) and
        # carried an irreducible (K-1)/K per-channel loss floor.
        # season_* / value_velocity_dim in old configs are ignored.

        # Time augmentation (simple: add noise to event times only)
        self.use_time_aug = bool(kwargs.get("use_time_aug", True))
        self.time_aug_sigma = float(kwargs.get("time_aug_sigma", 0.005))

        # Consistency regularization (self-distillation) against upstream
        # exposure bias: ValueFlow always conditions on ground-truth
        # (feature, time) during training but on a *sampled* (feature, time)
        # at inference (from OccasionTimeFlow / OccasionTimeMaskFlow). There
        # is no ground-truth value for a hypothetical model-sampled time, so
        # instead of trying to supervise that branch against a wrong target,
        # train the network to agree with its own (clean-conditioned) output
        # under a small perturbation of the time input -- a vicinal-risk
        # argument: if the perturbation covers the scale of the upstream
        # model's real sampling error, the network's behaviour generalises
        # into that neighbourhood without ever needing a label for it.
        # Off by default (weight=0): zero effect on any existing config.
        self.value_consistency_sigma = float(kwargs.get("value_consistency_sigma", 0.0))
        self.value_consistency_weight = float(kwargs.get("value_consistency_weight", 0.0))

        self.time_scalar = float(kwargs.get("time_scalar", 1000.0))
        self.alpha = float(kwargs.get("alpha", 1.0))
        # sampling ODE solver: "euler" (default, unchanged) or "heun" (2nd order: an Euler predictor and a
        # trapezoid corrector per step, plain Euler on the last step, so 2 * steps - 1 network calls)
        self.solver = str(kwargs.get("value_solver", "euler"))
        self.num_timesteps = int(
            os.environ.get("hucfg_num_steps", str(sampling_timesteps))
        )

        if d_model is None:
            d_model = int(kwargs.get("n_embd", 512))

        device = kwargs.get("device", "cuda")
        nhidden = int(kwargs.get("nhidden", min(d_model, 128)))

        self.value_backbone = str(kwargs.get("value_backbone", "register_transformer")).lower()
        total_transformer_layers = int(n_layer_enc) + int(kwargs.get("n_layer_dec", 6))
        n_embd = int(d_model)

        # Track backbone-internal embedding dim for the head below
        _backbone_embd = n_embd

        if self.value_backbone != "register_transformer":
            raise ValueError(
                f"Unknown value_backbone '{self.value_backbone}'. Only "
                "'register_transformer' is supported; the ablation backbones "
                "(set/FiLM/plain/RoPE/relative-time/context variants) were removed."
            )
        _backbone_embd = int(kwargs.get("value_transformer_dim", d_model))
        self.model = ValueRegisterTransformer(
            num_types=feature_size,
            d_x=1,
            n_embd=_backbone_embd,
            n_layer=total_transformer_layers,
            n_heads=n_heads,
            n_registers=int(kwargs.get("value_n_registers", 8)),
            attn_pdrop=attn_pd,
            resid_pdrop=resid_pd,
            mlp_hidden_times=mlp_hidden_times,
        )

        # Single velocity channel: one scalar value per event.
        _patch_value_backbone_multi_velocity(
            self.model, self.value_backbone, nhidden, _backbone_embd, 1
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _run_value_model(self, s_input, flow_t, mask_bool, context=None):
        # `context` is accepted for signature compatibility; the register
        # backbone does not consume an external context.
        return self.model(s_input, flow_t, event_mask=mask_bool)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _train_loss(self, sparse_set, context=None, event_mask=None):
        """
        sparse_set: (B, N, 3) -> [Value, Feature_ID, Time]
        Rectified flow on the scalar event value.
        """
        device = sparse_set.device
        B, N, _ = sparse_set.shape

        vals_start = sparse_set[:, :, 0:1]
        fids = sparse_set[:, :, 1:2]
        times = sparse_set[:, :, 2:3]

        if event_mask is None:
            mask = (sparse_set != 0).any(dim=-1).float()
        else:
            if event_mask.shape != sparse_set.shape[:2]:
                raise ValueError("event_mask must match the sparse event dimensions")
            # [value=0, feature=0, standardized time=0] is a valid observation.
            mask = event_mask.to(device=device, dtype=sparse_set.dtype)
        mask_bool = mask > 0

        # Optional: perturb event times (does not change values). The jitter is
        # shared by every event at the same timestamp, so a measurement occasion
        # stays a single point in time. Drawing it i.i.d. per event scatters
        # co-measured features by ~2 minutes at sigma=0.005 (T=1440), which hides
        # the fact that they were recorded together.
        if self.use_time_aug and self.time_aug_sigma > 0.0:
            t_flat = times.squeeze(-1)                       # (B, N)
            uniq_noise = torch.randn_like(t_flat) * self.time_aug_sigma
            # Rank events by time within each sample, then give every event the
            # noise drawn for the first event carrying its timestamp.
            order = torch.argsort(t_flat, dim=1)
            t_sorted = torch.gather(t_flat, 1, order)
            is_new = torch.ones_like(t_sorted, dtype=torch.bool)
            is_new[:, 1:] = t_sorted[:, 1:] != t_sorted[:, :-1]
            group = torch.cumsum(is_new.long(), dim=1) - 1   # occasion id in sorted order
            group_unsorted = torch.empty_like(group)
            group_unsorted.scatter_(1, order, group)
            shared = torch.gather(uniq_noise, 1, group_unsorted)
            times = times + (shared * mask).unsqueeze(-1)

        # Flow matching on the scalar value
        tau = sample_t(B, device, shape=(B, 1, 1))
        x1 = vals_start                                   # (B, N, 1)
        z0 = torch.randn_like(x1)
        z_tau = tau * x1 + (1.0 - tau) * z0
        target_v = x1 - z0

        s_input = torch.cat([z_tau, fids, times], dim=-1)
        flow_t = tau.squeeze(-1).squeeze(-1) * self.time_scalar

        v_pred = self._run_value_model(s_input, flow_t, mask_bool, context=context)

        loss = (v_pred - target_v) ** 2
        loss = (loss * mask.unsqueeze(-1)).sum() / mask.sum().clamp(min=1.0)

        if self.value_consistency_weight > 0.0:
            # Same (z_tau, flow_t) target, only the *time condition* is
            # perturbed -- v_pred (teacher, detached) is the trusted output
            # under the real time; the student sees a nearby-but-wrong time
            # and is pulled toward the teacher's prediction, not toward a
            # (nonexistent) ground truth for that wrong time.
            times_noisy = times + torch.randn_like(times) * self.value_consistency_sigma
            s_input_noisy = torch.cat([z_tau, fids, times_noisy], dim=-1)
            v_pred_noisy = self._run_value_model(s_input_noisy, flow_t, mask_bool, context=context)
            cons = (v_pred_noisy - v_pred.detach()) ** 2
            cons = (cons * mask.unsqueeze(-1)).sum() / mask.sum().clamp(min=1.0)
            loss = loss + self.value_consistency_weight * cons

        return loss

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample(self, pattern_time, pattern_type, event_mask, steps=20, context=None):
        """
        Generates values for a given sparse event pattern.
        Returns (B, N, 1) summed over K decomposition components.
        """
        self.eval()
        device = next(self.parameters()).device
        B, N = pattern_time.shape

        x_val = torch.randn((B, N, 1), device=device)
        fids = pattern_type.unsqueeze(-1).float()
        times = pattern_time.unsqueeze(-1)
        event_mask_bool = event_mask.bool() if event_mask.dtype != torch.bool else event_mask
        m_exp = event_mask_bool.unsqueeze(-1).to(dtype=x_val.dtype)

        timesteps = torch.linspace(0, 1, steps + 1, device=device)
        t_shifted = 1 - (self.alpha * timesteps) / (1 + (self.alpha - 1) * timesteps)
        t_shifted = t_shifted.flip(0)

        def velocity(x, t):
            flow_t = torch.full((B,), float(t * self.time_scalar), device=device)
            return self.model(torch.cat([x, fids, times], dim=-1), flow_t, event_mask=event_mask_bool)

        heun = getattr(self, "solver", "euler") == "heun"
        for i, (t_curr, t_prev) in enumerate(zip(t_shifted[:-1], t_shifted[1:])):
            step = t_prev - t_curr
            v = velocity(x_val, t_curr)
            if heun and i < steps - 1:
                x_pred = x_val + step * v * m_exp
                v = 0.5 * (v + velocity(x_pred, t_prev))
            x_val = x_val + step * v * m_exp

        return x_val

    def forward(self, sparse_set: torch.Tensor, **kwargs) -> torch.Tensor:
        return self._train_loss(sparse_set=sparse_set, context=kwargs.get("context"))


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class HierarchicalRectifiedFlowFinal(nn.Module):
    """
    Final hierarchical rectified-flow model.

    Combines:
    - Full backbone support (register_transformer, etc.)
    - Register-based TimeFlow → context passthrough to ValueFlow
    """

    def __init__(
        self,
        seq_length,
        feature_size,
        max_events,
        pattern_n_layer_enc=3,
        value_n_layer_enc=3,
        n_layer_dec=2,
        d_model=256,
        n_heads=4,
        mlp_hidden_times=4,
        attn_pd=0.0,
        resid_pd=0.0,
        timesteps=1000,
        sampling_timesteps=100,
        **kwargs,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.feature_size = feature_size
        self.max_events = max_events
        self.step = 0

        # Alias: support both old names (time_n_layer_enc / value_n_layer_enc) and yaml names
        time_n_layer_enc = int(kwargs.pop("time_n_layer_enc", pattern_n_layer_enc))
        time_n_layer_dec = int(kwargs.pop("time_n_layer_dec", n_layer_dec))
        value_n_layer_dec = int(kwargs.pop("value_n_layer_dec", 1))
        count_n_layer_dec = int(kwargs.pop("count_n_layer_dec", 6))
        count_mlp_hidden = int(kwargs.pop("count_mlp_hidden", 128))

        time_d_model = kwargs.pop("time_d_model", None)
        value_d_model = kwargs.pop("value_d_model", None)
        _time_d = time_d_model if time_d_model is not None else d_model
        _value_d = value_d_model if value_d_model is not None else d_model

        # MLflow
        if MLFLOW_AVAILABLE:
            self._setup_mlflow(
                pattern_n_layer_enc=pattern_n_layer_enc,
                value_n_layer_enc=value_n_layer_enc,
                n_layer_dec=n_layer_dec,
                d_model=d_model,
                n_heads=n_heads,
                mlp_hidden_times=mlp_hidden_times,
                attn_pd=attn_pd,
                timesteps=timesteps,
                sampling_timesteps=sampling_timesteps,
                **kwargs,
            )

        # CountFlow
        self.count_flow = CountFlow(
            feature_size=feature_size,
            d_model=d_model,
            n_layer_dec=count_n_layer_dec,
            n_heads=n_heads,
            count_mlp_hidden=count_mlp_hidden,
        )

        # TimeFlow — use the register variant only when explicitly requested
        self._use_time_registers = bool(kwargs.get("time_registers", False))
        _time_n_registers = int(kwargs.get("time_n_registers", 8))

        if self._use_time_registers:
            self.time_flow = TimeFlowWithRegisters(
                seq_length=seq_length,
                feature_size=feature_size,
                d_model=_time_d,
                n_layer_dec=time_n_layer_dec,
                n_heads=n_heads,
                n_registers=_time_n_registers,
            )
        else:
            self.time_flow = TimeFlow(
                seq_length=seq_length,
                feature_size=feature_size,
                n_layer_enc=time_n_layer_enc,
                d_model=_time_d,
                n_layer_dec=time_n_layer_dec,
                n_heads=n_heads,
            )

        # ValueFlow — scalar value target + full backbone
        value_kwargs = {**kwargs, "n_layer_dec": value_n_layer_dec}
        self.value_flow = ValueFlow(
            seq_length=seq_length,
            feature_size=feature_size,
            n_layer_enc=value_n_layer_enc,
            d_model=_value_d,
            n_heads=n_heads,
            mlp_hidden_times=mlp_hidden_times,
            attn_pd=attn_pd,
            resid_pd=resid_pd,
            timesteps=timesteps,
            sampling_timesteps=sampling_timesteps,
            **value_kwargs,
        )

        # Sampling step config (used by sample()). Mirrors the pattern in
        # the retired enhanced_enhanced model so callers can override
        # per-sub-flow via either kwargs (sample_count_steps / sample_time_steps
        # / sample_value_steps), env vars (FLOWMATCHING_SAMPLE_STEPS or its
        # _COUNT_/_TIME_/_VALUE_ variants), or the sample() arg `sampling_steps`.
        # The previous version hard-coded steps=20 for all three sub-flows,
        # ignoring config sampling_timesteps.
        default_sample_steps = int(sampling_timesteps)
        self.sampling_timesteps = default_sample_steps
        self.sample_count_steps = int(kwargs.get("sample_count_steps", default_sample_steps))
        self.sample_time_steps = int(kwargs.get("sample_time_steps", default_sample_steps))
        self.sample_value_steps = int(kwargs.get("sample_value_steps", default_sample_steps))

    @torch.no_grad()
    def _resolve_sample_steps(self, override=None):
        base = int(override) if override is not None else None
        shared = os.environ.get("FLOWMATCHING_SAMPLE_STEPS")
        count = os.environ.get("FLOWMATCHING_SAMPLE_COUNT_STEPS")
        time_steps = os.environ.get("FLOWMATCHING_SAMPLE_TIME_STEPS")
        value = os.environ.get("FLOWMATCHING_SAMPLE_VALUE_STEPS")

        if base is not None:
            return base, base, base
        if shared is not None:
            base = int(shared)
            return (
                int(count) if count is not None else base,
                int(time_steps) if time_steps is not None else base,
                int(value) if value is not None else base,
            )
        return (
            int(count) if count is not None else self.sample_count_steps,
            int(time_steps) if time_steps is not None else self.sample_time_steps,
            int(value) if value is not None else self.sample_value_steps,
        )

    def _setup_mlflow(self, **kwargs):
        if not MLFLOW_AVAILABLE:
            return

        tags = {
            "model_type": "hierarchical_rectified_flow_final",
            "seq_length": str(self.seq_length),
            "feature_size": str(self.feature_size),
        }
        if kwargs.get("value_backbone") is not None:
            tags["value_backbone"] = str(kwargs["value_backbone"])
        self.mlflow_run = setup_or_resume_mlflow(
            run_name=os.environ.get(
                "FLOWMATCHING_MLFLOW_RUN_NAME",
                "hierarchical_rectified_flow_final",
            ),
            tags=tags,
        )
        params = {k: v for k, v in kwargs.items() if v is not None}
        params.update({"max_events": self.max_events})
        log_params_safe(params)

    def forward(self, x: torch.Tensor, obs_mask: Optional[torch.Tensor] = None,
                **kwargs) -> torch.Tensor:
        sparse_set = grid_to_set(x, N_max=self.max_events, obs_mask=obs_mask)
        del x

        count_loss = self.count_flow._train_loss(sparse_set)

        time_context = None
        if self._use_time_registers:
            time_loss, time_context = self.time_flow._train_loss(
                sparse_set, return_registers=True
            )
        else:
            time_loss = self.time_flow._train_loss(sparse_set)

        value_loss = self.value_flow._train_loss(sparse_set, context=time_context)

        total_loss = count_loss + time_loss + value_loss

        if MLFLOW_AVAILABLE:
            if self.step % 1 == 0:
                log_metrics_safe(
                    {
                        "train/count_loss": count_loss.item(),
                        "train/time_loss": time_loss.item(),
                        "train/value_loss": value_loss.item(),
                        "train/total_loss": total_loss.item(),
                    },
                    step=self.step,
                )
            self.step += 1

        return total_loss

    @torch.no_grad()
    def sample(self, batch_size: int, sampling_steps: Optional[int] = None) -> torch.Tensor:
        self.eval()
        device = next(self.parameters()).device

        # Resolve per-sub-flow step counts from config / env / arg override.
        # (Previously each sub-flow was hard-coded to steps=20, ignoring
        # config sampling_timesteps. Match the contract used by
        # the retired enhanced_enhanced model.)
        count_steps, time_steps, value_steps = self._resolve_sample_steps(sampling_steps)

        sampled_counts = self.count_flow.sample(batch_size, steps=count_steps)

        time_context = None
        if self._use_time_registers:
            pattern_time, pattern_type, event_mask, time_context = (
                self.time_flow.sample_with_counts(
                    sampled_counts, steps=time_steps, max_events=self.max_events,
                    return_registers=True,
                )
            )
        else:
            pattern_time, pattern_type, event_mask = self.time_flow.sample_with_counts(
                sampled_counts, steps=time_steps, max_events=self.max_events
            )

        # Clamp generated timestamps to valid normalized range [(0-t_mean)/t_std, (T-1-t_mean)/t_std]
        T = self.time_flow.seq_length
        t_norm_bound = float((T - 1) / 2.0 / (torch.arange(T, dtype=torch.float32).std(unbiased=False).item()))
        pattern_time = pattern_time.clamp(-t_norm_bound, t_norm_bound)

        x_val = self.value_flow.sample(
            pattern_time=pattern_time,
            pattern_type=pattern_type,
            event_mask=event_mask,
            steps=value_steps,
            context=time_context,
        )

        B, N = pattern_time.shape
        valid_mask = (event_mask == 1).to(dtype=x_val.dtype, device=device)
        sparse_set = torch.zeros((B, N, 3), device=device, dtype=x_val.dtype)
        sparse_set[:, :, 0] = x_val.squeeze(-1) * valid_mask
        sparse_set[:, :, 1] = pattern_type.to(dtype=x_val.dtype, device=device) * valid_mask
        sparse_set[:, :, 2] = pattern_time.to(dtype=x_val.dtype, device=device) * valid_mask

        return sparse_set

    def generate_mts(self, batch_size=16, **kwargs):
        return self.sample(batch_size)
