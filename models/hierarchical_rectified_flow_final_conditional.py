"""
HierarchicalRectifiedFlowFinalConditional

Extends HierarchicalRectifiedFlowFinal with optional conditional generation.
Conditioning mechanism mirrors hierarchical_rectified_flow_conditional.py:
  - CountFlow:              FiLM affine on MLP hidden layer
  - TimeFlow:               label_emb → decoder block AdaLayerNorm
  - TimeFlowWithRegisters:  label_emb → decoder block AdaLayerNorm
  - ValueFlow:              label_emb → backbone via zero-init label_to_backbone Linear
"""

import torch
import torch.nn.functional as nnF
from torch import nn

from models.hierarchical_rectified_flow_final import (
    CountFlow as _FinalCountFlow,
    TimeFlow as _FinalTimeFlow,
    TimeFlowWithRegisters as _FinalTimeFlowWithRegisters,
    ValueFlow as _FinalValueFlow,
    HierarchicalRectifiedFlowFinal as _FinalModel,
    sample_t,
    grid_to_set,
)
from utils.mlflow_utils import (
    MLFLOW_AVAILABLE,
    log_metrics_safe,
    train_metric_log_interval,
)


# ---------------------------------------------------------------------------
# CountFlow
# ---------------------------------------------------------------------------

# Condition helpers (moved from the retired hierarchical_rectified_flow_conditional.py)
class _ConditionEncoder(nn.Module):
    """
    Encodes condition labels to a dense vector.
    If num_classes is provided, labels are first converted to one-hot vectors,
    then passed through an MLP.
    """

    def __init__(self, out_dim: int, cond_dim: int = 1, num_classes: int | None = None):
        super().__init__()
        self.out_dim = out_dim
        self.cond_dim = int(cond_dim)
        self.num_classes = int(num_classes) if num_classes is not None else None
        in_dim = self.num_classes if self.num_classes is not None else self.cond_dim
        hidden = max(out_dim, 32)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, condition: torch.Tensor | None, batch_size: int, device: torch.device):
        if condition is None:
            return torch.zeros(batch_size, self.out_dim, device=device)

        if self.num_classes is not None:
            cond_idx = condition.view(batch_size).long().to(device)
            cond = nnF.one_hot(cond_idx, num_classes=self.num_classes).float()
            return self.encoder(cond)

        cond = condition.to(device)
        if cond.dim() == 1:
            cond = cond.unsqueeze(-1)
        cond = cond.view(batch_size, -1).float()
        if cond.size(1) != self.cond_dim:
            raise ValueError(
                f"condition dim mismatch: expected {self.cond_dim}, got {cond.size(1)}"
            )
        return self.encoder(cond)


def _zero_init_last_linear(seq: nn.Sequential) -> None:
    """Identity affine at init: x * (1 + scale) + bias with scale=bias=0."""
    last = seq[-1]
    if isinstance(last, nn.Linear):
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)




class CountFlow(_FinalCountFlow):
    def __init__(
        self,
        feature_size,
        d_model=256,
        count_mlp_hidden=128,
        condition_dim: int = 1,
        num_classes: int | None = None,
        **kwargs,
    ):
        super().__init__(
            feature_size=feature_size,
            d_model=d_model,
            count_mlp_hidden=count_mlp_hidden,
            **kwargs,
        )
        self.condition_encoder = _ConditionEncoder(
            out_dim=d_model, cond_dim=condition_dim, num_classes=num_classes
        )
        self.z_to_d = nn.Linear(feature_size, d_model)
        self.pre_ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.fc1 = nn.Linear(d_model, count_mlp_hidden)
        self.cond_hidden_affine = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * count_mlp_hidden),
        )
        _zero_init_last_linear(self.cond_hidden_affine)
        self.fc2 = nn.Linear(count_mlp_hidden, count_mlp_hidden)
        self.fc3 = nn.Linear(count_mlp_hidden, feature_size)

    def output(self, z_t, flow_t, condition=None):
        t_emb = self.t_mlp(flow_t.unsqueeze(-1))
        c_emb = self.condition_encoder(condition, z_t.size(0), z_t.device)
        x = self.pre_ln(self.z_to_d(z_t) + t_emb)
        h = nnF.silu(self.fc1(x))
        aff = self.cond_hidden_affine(c_emb)
        scale, bias = aff.chunk(2, dim=-1)
        h = h * (1 + scale) + bias
        h = nnF.silu(self.fc2(h))
        return self.fc3(h)

    def _train_loss(self, sparse_set, condition=None):
        B, _, _ = sparse_set.shape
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
        v_pred = self.output(zt, t, condition=condition)
        return nnF.mse_loss(v_pred, x_target - z0)

    @torch.no_grad()
    def sample(self, batch_size: int, steps=20, condition=None,
               guidance_scale=1.0, baseline_condition=None):
        device = next(self.parameters()).device
        z = torch.randn((batch_size, self.feature_size), device=device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            v = self.output(z, t, condition=condition)
            if guidance_scale != 1.0 and baseline_condition is not None:
                v_base = self.output(z, t, condition=baseline_condition)
                v = v + (guidance_scale - 1.0) * (v - v_base)
            z = z + v * dt
        return torch.clamp(torch.expm1(z), min=0.0)


# ---------------------------------------------------------------------------
# TimeFlow
# ---------------------------------------------------------------------------

class TimeFlow(_FinalTimeFlow):
    def __init__(
        self,
        seq_length,
        feature_size,
        d_model=512,
        n_layer_dec=2,
        n_heads=8,
        condition_dim: int = 1,
        num_classes: int | None = None,
        **kwargs,
    ):
        super().__init__(
            seq_length=seq_length,
            feature_size=feature_size,
            d_model=d_model,
            n_layer_dec=n_layer_dec,
            n_heads=n_heads,
            **kwargs,
        )
        self.condition_encoder = _ConditionEncoder(
            out_dim=d_model, cond_dim=condition_dim, num_classes=num_classes
        )

    def output(self, z_tau, type_ids, flow_t, mask, condition=None):
        B, N, _ = z_tau.shape
        type_ids = torch.clamp(type_ids.long(), min=0, max=self.feature_size - 1)

        type_emb = self.type_embedder(type_ids)
        time_emb = self.time_proj(z_tau)
        t_emb = self.flow_t_embedder(flow_t.view(B, 1, 1)).expand(-1, N, -1)
        c_emb = self.condition_encoder(condition, B, z_tau.device)

        x = time_emb + type_emb + t_emb
        t_input = flow_t.view(-1)
        for block in self.decoder_blocks:
            x = block(x=x, encoder_output=type_emb, timestep=t_input, mask=mask, label_emb=c_emb)

        v_pred = self.velocity_head(x)
        return v_pred * mask.unsqueeze(-1)

    def _train_loss(self, sparse_set, condition=None):
        B, N, _ = sparse_set.shape
        device = sparse_set.device

        x_start = sparse_set[:, :, 2]
        type_ids = sparse_set[:, :, 1].long()
        event_mask = (sparse_set != 0).any(dim=-1).float()

        z0 = torch.randn_like(x_start.unsqueeze(-1)).squeeze(-1)
        t = sample_t(B, device)
        t_expanded = t.view(B, 1)
        zt = (1 - t_expanded) * z0 + t_expanded * x_start

        v_pred = self.output(
            zt.unsqueeze(-1), type_ids, t, event_mask, condition=condition
        ).squeeze(-1)
        target_v = x_start - z0

        large_offset = 1e6
        offset_per_feature = type_ids.float() * large_offset
        invalid_mask_offset = (1.0 - event_mask) * (large_offset * (self.feature_size + 1))
        combined_offset = offset_per_feature + invalid_mask_offset

        v_pred_sorted, _ = torch.sort(v_pred + combined_offset, dim=1)
        target_v_sorted, _ = torch.sort(target_v + combined_offset, dim=1)
        mse_all = (v_pred_sorted - target_v_sorted) ** 2
        valid_elements_mask = (target_v_sorted < (large_offset * self.feature_size)).float()
        return (mse_all * valid_elements_mask).sum() / valid_elements_mask.sum().clamp(min=1.0)

    @torch.no_grad()
    def sample_with_counts(self, counts, steps: int = 50, max_events=None, condition=None):
        sampled_time, sampled_type, event_mask = super().sample_with_counts(
            counts=counts, steps=steps, max_events=max_events
        )
        if condition is None:
            return sampled_time, sampled_type, event_mask

        # One refinement pass with condition at t=1
        B = sampled_time.size(0)
        device = sampled_time.device
        t_curr = torch.full((B,), 1.0, device=device)
        z = sampled_time.unsqueeze(-1)
        v = self.output(z, sampled_type, t_curr, event_mask, condition=condition)
        return (z + v * 0.01).squeeze(-1), sampled_type, event_mask


# ---------------------------------------------------------------------------
# TimeFlowWithRegisters
# ---------------------------------------------------------------------------

class TimeFlowWithRegisters(_FinalTimeFlowWithRegisters):
    def __init__(
        self,
        seq_length,
        feature_size,
        d_model=512,
        n_layer_dec=2,
        n_heads=8,
        n_registers=8,
        condition_dim: int = 1,
        num_classes: int | None = None,
        **kwargs,
    ):
        super().__init__(
            seq_length=seq_length,
            feature_size=feature_size,
            d_model=d_model,
            n_layer_dec=n_layer_dec,
            n_heads=n_heads,
            n_registers=n_registers,
            **kwargs,
        )
        self.condition_encoder = _ConditionEncoder(
            out_dim=d_model, cond_dim=condition_dim, num_classes=num_classes
        )

    def output(self, z_tau, type_ids, flow_t, mask, condition=None, return_registers=False):
        B, N, _ = z_tau.shape
        type_ids = torch.clamp(type_ids.long(), min=0, max=self.feature_size - 1)

        type_emb = self.type_embedder(type_ids)
        time_emb = self.time_proj(z_tau)
        t_emb = self.flow_t_embedder(flow_t.view(B, 1, 1)).expand(-1, N, -1)
        c_emb = self.condition_encoder(condition, B, z_tau.device)

        x = time_emb + type_emb + t_emb

        regs = self.register_tokens.expand(B, -1, -1)
        x = torch.cat([regs, x], dim=1)
        reg_mask = mask.new_ones(B, self.n_registers)
        extended_mask = torch.cat([reg_mask, mask], dim=1)
        type_emb_ext = torch.cat([regs, type_emb], dim=1)

        t_input = flow_t.view(-1)
        for block in self.decoder_blocks:
            x = block(x=x, encoder_output=type_emb_ext, timestep=t_input, mask=extended_mask, label_emb=c_emb)

        reg_out = x[:, :self.n_registers, :]
        event_out = x[:, self.n_registers:, :]

        v_pred = self.velocity_head(event_out) * mask.unsqueeze(-1)

        if return_registers:
            return v_pred, reg_out
        return v_pred

    def _train_loss(self, sparse_set, condition=None, return_registers=False):
        B, N, _ = sparse_set.shape
        device = sparse_set.device

        x_start = sparse_set[:, :, 2]
        type_ids = sparse_set[:, :, 1].long()
        event_mask = (sparse_set != 0).any(dim=-1).float()

        z0 = torch.randn_like(x_start.unsqueeze(-1)).squeeze(-1)
        t = sample_t(B, device)
        t_expanded = t.view(B, 1)
        zt = (1 - t_expanded) * z0 + t_expanded * x_start

        result = self.output(
            zt.unsqueeze(-1), type_ids, t, event_mask,
            condition=condition, return_registers=return_registers,
        )
        if return_registers:
            v_pred_raw, reg_out = result
        else:
            v_pred_raw = result
            reg_out = None

        v_pred = v_pred_raw.squeeze(-1)
        target_v = x_start - z0

        large_offset = 1e6
        offset_per_feature = type_ids.float() * large_offset
        invalid_mask_offset = (1.0 - event_mask) * (large_offset * (self.feature_size + 1))
        combined_offset = offset_per_feature + invalid_mask_offset

        v_pred_sorted, _ = torch.sort(v_pred + combined_offset, dim=1)
        target_v_sorted, _ = torch.sort(target_v + combined_offset, dim=1)
        mse_all = (v_pred_sorted - target_v_sorted) ** 2
        valid_elements_mask = (target_v_sorted < (large_offset * self.feature_size)).float()
        loss = (mse_all * valid_elements_mask).sum() / valid_elements_mask.sum().clamp(min=1.0)

        if return_registers:
            return loss, reg_out.detach()
        return loss

    @torch.no_grad()
    def sample_with_counts(
        self, counts, steps: int = 50, max_events=None, condition=None, return_registers=False
    ):
        # Run unconditional ODE sampling via parent, then refine with condition
        result = super(_FinalTimeFlowWithRegisters, self).sample_with_counts(
            counts=counts, steps=steps, max_events=max_events,
            return_registers=return_registers,
        )
        if return_registers:
            sampled_time, sampled_type, event_mask, reg_out = result
        else:
            sampled_time, sampled_type, event_mask = result
            reg_out = None

        if condition is not None:
            B = sampled_time.size(0)
            device = sampled_time.device
            t_curr = torch.full((B,), 1.0, device=device)
            z = sampled_time.unsqueeze(-1)
            if return_registers:
                v, reg_out = self.output(z, sampled_type, t_curr, event_mask,
                                         condition=condition, return_registers=True)
                reg_out = reg_out.detach()
            else:
                v = self.output(z, sampled_type, t_curr, event_mask, condition=condition)
            sampled_time = (z + v * 0.01).squeeze(-1)

        if return_registers:
            return sampled_time, sampled_type, event_mask, reg_out
        return sampled_time, sampled_type, event_mask


# ---------------------------------------------------------------------------
# ValueFlow
# ---------------------------------------------------------------------------

class ValueFlow(_FinalValueFlow):
    def __init__(
        self,
        seq_length,
        feature_size,
        n_layer_enc=3,
        d_model=None,
        n_heads=4,
        condition_dim: int = 1,
        num_classes: int | None = None,
        **kwargs,
    ):
        super().__init__(
            seq_length=seq_length,
            feature_size=feature_size,
            n_layer_enc=n_layer_enc,
            d_model=d_model,
            n_heads=n_heads,
            **kwargs,
        )
        self.condition_encoder = _ConditionEncoder(
            out_dim=64, cond_dim=condition_dim, num_classes=num_classes
        )
        backbone_dim = self._backbone_adanorm_width()
        self.label_to_backbone = nn.Linear(64, backbone_dim)
        nn.init.zeros_(self.label_to_backbone.weight)
        nn.init.zeros_(self.label_to_backbone.bias)

    def _backbone_adanorm_width(self) -> int:
        m = self.model
        if hasattr(m, "encoder_blocks"):
            return m.encoder_blocks[0].ln1.layernorm.normalized_shape[0]
        return m.encoder.blocks[0].ln1.layernorm.normalized_shape[0]

    def _get_label_emb(self, condition, batch_size, device):
        if condition is None:
            return None
        c = self.condition_encoder(condition, batch_size, device)
        return self.label_to_backbone(c)

    def _run_value_model(self, s_input, flow_t, mask_bool, context=None, label_emb=None):
        return self.model(s_input, flow_t, event_mask=mask_bool, label_emb=label_emb)

    def _train_loss(self, sparse_set, context=None, condition=None):
        device = sparse_set.device
        B, N, _ = sparse_set.shape

        vals_start = sparse_set[:, :, 0:1]
        fids = sparse_set[:, :, 1:2]
        times = sparse_set[:, :, 2:3]

        mask = (sparse_set != 0).any(dim=-1).float()
        mask_bool = mask > 0

        if self.use_time_aug and self.time_aug_sigma > 0.0:
            time_noise = torch.randn_like(times) * self.time_aug_sigma
            times = times + time_noise * mask.unsqueeze(-1)

        tau = sample_t(B, device, shape=(B, 1, 1))
        x1 = vals_start
        z0 = torch.randn_like(x1)
        z_tau = tau * x1 + (1.0 - tau) * z0
        target_v = x1 - z0

        s_input = torch.cat([z_tau, fids, times], dim=-1)
        flow_t = tau.squeeze(-1).squeeze(-1) * self.time_scalar
        label_emb = self._get_label_emb(condition, B, device)

        v_pred = self._run_value_model(s_input, flow_t, mask_bool, context=context, label_emb=label_emb)

        loss = (v_pred - target_v) ** 2
        return (loss * mask.unsqueeze(-1)).sum() / mask.sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, pattern_time, pattern_type, event_mask, steps=20, context=None, condition=None,
               sampler_type="deterministic", stochastic_scale=0.0, fks_step_fn=None,
               x_init=None, t_start=None):
        self.eval()
        device = next(self.parameters()).device
        B, N = pattern_time.shape

        fids = pattern_type.unsqueeze(-1).float()
        times = pattern_time.unsqueeze(-1)
        event_mask_bool = event_mask.bool() if event_mask.dtype != torch.bool else event_mask

        timesteps = torch.linspace(0, 1, steps + 1, device=device)
        t_shifted = 1 - (self.alpha * timesteps) / (1 + (self.alpha - 1) * timesteps)
        t_shifted = t_shifted.flip(0)

        if x_init is not None and t_start is not None:
            # SDEdit: start from noisy real data at t_start. x_init: (B, N, 1)
            noise = torch.randn((B, N, 1), device=device, dtype=x_init.dtype)
            x_val = t_start * x_init + (1.0 - t_start) * noise
            # Only run ODE steps from t_start onward
            t_shifted = t_shifted[t_shifted >= t_start - 1e-6]
            if t_shifted.numel() < 2:
                t_shifted = torch.tensor([t_start, 1.0], device=device)
        else:
            x_val = torch.randn((B, N, 1), device=device)

        m_exp = event_mask_bool.unsqueeze(-1).to(dtype=x_val.dtype)
        label_emb = self._get_label_emb(condition, B, device)

        use_context = False  # register backbone takes no external context

        for i, (t_curr, t_prev) in enumerate(zip(t_shifted[:-1], t_shifted[1:])):
            import math
            step = t_prev - t_curr
            flow_t = torch.full((B,), float(t_curr * self.time_scalar), device=device)
            s_input = torch.cat([x_val, fids, times], dim=-1)

            if use_context:
                v = self.model(s_input, flow_t, event_mask=event_mask_bool, context=context, label_emb=label_emb)
            else:
                v = self.model(s_input, flow_t, event_mask=event_mask_bool, label_emb=label_emb)

            if sampler_type == "edm_stochastic" and stochastic_scale > 0.0 and i < len(t_shifted) - 2:
                gamma = stochastic_scale * math.sqrt(2 * step)
                t_hat = t_curr + gamma
                noise = torch.randn_like(x_val) * m_exp
                if t_hat > t_curr:
                    x_val = x_val + math.sqrt(t_hat**2 - t_curr**2) * noise

                flow_t_hat = torch.full((B,), float(t_hat * self.time_scalar), device=device)
                s_input_hat = torch.cat([x_val, fids, times], dim=-1)

                if use_context:
                    v = self.model(s_input_hat, flow_t_hat, event_mask=event_mask_bool, context=context, label_emb=label_emb)
                else:
                    v = self.model(s_input_hat, flow_t_hat, event_mask=event_mask_bool, label_emb=label_emb)
                t_curr = t_hat

            elif sampler_type == "ldm_ancestral" and stochastic_scale > 0.0 and i < len(t_shifted) - 2:
                noise = torch.randn_like(x_val) * m_exp
                beta = step * stochastic_scale
                x_val = x_val + math.sqrt(beta) * noise
                v = v + 0.5 * math.sqrt(beta) * noise / max(step, 1e-5)

            if fks_step_fn is not None:
                x_val, pattern_time, pattern_type, event_mask, fids, times, m_exp = fks_step_fn(
                    x_val, v, t_curr, m_exp,
                    pattern_time, pattern_type, event_mask, fids, times
                )
                event_mask_bool = event_mask.bool() if event_mask.dtype != torch.bool else event_mask
                if condition is not None and condition.size(0) != x_val.size(0):
                    condition = condition.repeat_interleave(x_val.size(0) // condition.size(0), dim=0)
                    label_emb = self._get_label_emb(condition, x_val.size(0), device)
                if context is not None and context.size(0) != x_val.size(0):
                    context = context.repeat_interleave(x_val.size(0) // context.size(0), dim=0)

            x_val = x_val + step * v * m_exp

        return x_val

    def forward(self, sparse_set: torch.Tensor, **kwargs) -> torch.Tensor:
        return self._train_loss(
            sparse_set=sparse_set,
            context=kwargs.get("context"),
            condition=kwargs.get("condition"),
        )


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class HierarchicalRectifiedFlowFinalConditional(_FinalModel):
    """
    Conditional variant of HierarchicalRectifiedFlowFinal.
    Condition is passed to all three flows (count / time / value).
    Unconditional generation is preserved: pass condition=None.
    """

    def __init__(self, *args, condition_dim: int = 1, num_classes: int | None = None,
                 mlflow_log_every: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.condition_dim = int(condition_dim)
        self.num_classes = num_classes
        self.mlflow_log_every = train_metric_log_interval(mlflow_log_every)

        # Re-read resolved d_model / layer counts from kwargs
        d_model = kwargs.get("d_model", 256)
        n_heads = kwargs.get("n_heads", 4)
        pattern_n_layer_enc = int(kwargs.get("pattern_n_layer_enc", 3))
        value_n_layer_enc = int(kwargs.get("value_n_layer_enc", 3))
        time_n_layer_dec = int(kwargs.get("time_n_layer_dec", kwargs.get("n_layer_dec", 2)))
        value_n_layer_dec = int(kwargs.get("value_n_layer_dec", 1))
        count_n_layer_dec = int(kwargs.get("count_n_layer_dec", 6))
        count_mlp_hidden = int(kwargs.get("count_mlp_hidden", 128))
        time_n_registers = int(kwargs.get("time_n_registers", 8))
        seq_length = args[0] if args else kwargs.get("seq_length")
        feature_size = args[1] if len(args) > 1 else kwargs.get("feature_size")

        time_d_model = kwargs.get("time_d_model", d_model)
        value_d_model = kwargs.get("value_d_model", d_model)

        cond_kw = dict(condition_dim=condition_dim, num_classes=num_classes)

        self.count_flow = CountFlow(
            feature_size=feature_size,
            d_model=d_model,
            n_layer_dec=count_n_layer_dec,
            n_heads=n_heads,
            count_mlp_hidden=count_mlp_hidden,
            **cond_kw,
        )

        if self._use_time_registers:
            self.time_flow = TimeFlowWithRegisters(
                seq_length=seq_length,
                feature_size=feature_size,
                d_model=time_d_model,
                n_layer_dec=time_n_layer_dec,
                n_heads=n_heads,
                n_registers=time_n_registers,
                **cond_kw,
            )
        else:
            self.time_flow = TimeFlow(
                seq_length=seq_length,
                feature_size=feature_size,
                n_layer_enc=pattern_n_layer_enc,
                d_model=time_d_model,
                n_layer_dec=time_n_layer_dec,
                n_heads=n_heads,
                **cond_kw,
            )

        value_kwargs = {k: v for k, v in kwargs.items()
                        if k not in ("seq_length", "feature_size", "n_layer_enc",
                                     "d_model", "n_heads", "n_layer_dec")}
        value_kwargs["n_layer_dec"] = value_n_layer_dec
        self.value_flow = ValueFlow(
            seq_length=seq_length,
            feature_size=feature_size,
            n_layer_enc=value_n_layer_enc,
            d_model=value_d_model,
            n_heads=n_heads,
            **cond_kw,
            **value_kwargs,
        )

    def _resolve_condition(self, condition=None, **kwargs):
        if condition is not None:
            return condition
        for key in ("label", "labels", "y", "condition"):
            if key in kwargs and kwargs[key] is not None:
                return kwargs[key]
        return None

    def forward(self, x: torch.Tensor, condition=None, obs_mask=None, **kwargs) -> torch.Tensor:
        condition = self._resolve_condition(condition=condition, **kwargs)
        # obs_mask comes from the dataset (solver passes it in model_kwargs);
        # grid_to_set refuses to infer observations from the values.
        sparse_set = grid_to_set(x, N_max=self.max_events, obs_mask=obs_mask)

        count_loss = self.count_flow._train_loss(sparse_set, condition=condition)

        time_context = None
        if self._use_time_registers:
            time_loss, time_context = self.time_flow._train_loss(
                sparse_set, condition=condition, return_registers=True
            )
        else:
            time_loss = self.time_flow._train_loss(sparse_set, condition=condition)

        value_loss = self.value_flow._train_loss(sparse_set, context=time_context, condition=condition)

        total_loss = count_loss + time_loss + value_loss

        if MLFLOW_AVAILABLE and self.step % self.mlflow_log_every == 0:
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
    def sample(self, batch_size: int, condition=None, sampling_steps=None, **kwargs) -> torch.Tensor:
        self.eval()
        device = next(self.parameters()).device

        model_kwargs = kwargs.get('model_kwargs') or {}
        sampler_type = model_kwargs.get('sampler_type', 'deterministic')
        stochastic_scale = model_kwargs.get('stochastic_scale', 0.0)
        fks_guidance = model_kwargs.get('fks_guidance', None)
        fks_num_particles = model_kwargs.get('fks_num_particles', 1)

        # Resolve per-sub-flow step counts from config / env / arg override.
        # (Previously hard-coded steps=20, ignoring config sampling_timesteps.)
        count_steps, time_steps, value_steps = self._resolve_sample_steps(sampling_steps)

        sampled_counts = self.count_flow.sample(batch_size, steps=count_steps, condition=condition)

        time_context = None
        if self._use_time_registers:
            pattern_time, pattern_type, event_mask, time_context = (
                self.time_flow.sample_with_counts(
                    sampled_counts, steps=time_steps, max_events=24 * 60,
                    condition=condition, return_registers=True,
                )
            )
        else:
            pattern_time, pattern_type, event_mask = self.time_flow.sample_with_counts(
                sampled_counts, steps=time_steps, max_events=24 * 60, condition=condition
            )

        fks_step_fn = None
        if fks_guidance is not None and fks_num_particles > 1:
            pattern_time = pattern_time.repeat_interleave(fks_num_particles, dim=0)
            pattern_type = pattern_type.repeat_interleave(fks_num_particles, dim=0)
            event_mask = event_mask.repeat_interleave(fks_num_particles, dim=0)
            if condition is not None:
                condition = condition.repeat_interleave(fks_num_particles, dim=0)
            if time_context is not None:
                time_context = time_context.repeat_interleave(fks_num_particles, dim=0)
            fks_step_fn = fks_guidance.resample

        x_val = self.value_flow.sample(
            pattern_time=pattern_time,
            pattern_type=pattern_type,
            event_mask=event_mask,
            steps=value_steps,
            context=time_context,
            condition=condition,
            sampler_type=sampler_type,
            stochastic_scale=stochastic_scale,
            fks_step_fn=fks_step_fn,
        )

        B, N = pattern_time.shape
        valid_mask = (event_mask == 1).to(dtype=x_val.dtype, device=device)
        sparse_set = torch.zeros((B, N, 3), device=device, dtype=x_val.dtype)
        sparse_set[:, :, 0] = x_val.squeeze(-1) * valid_mask
        sparse_set[:, :, 1] = pattern_type.to(dtype=x_val.dtype, device=device) * valid_mask
        sparse_set[:, :, 2] = pattern_time.to(dtype=x_val.dtype, device=device) * valid_mask

        if fks_guidance is not None and fks_num_particles > 1:
            sparse_set = sparse_set.view(batch_size, fks_num_particles, N, 3)
            sparse_set = sparse_set[:, 0]

        return sparse_set

    def generate_mts(self, batch_size=16, condition=None, **kwargs):
        condition = self._resolve_condition(condition=condition, **kwargs)
        return self.sample(batch_size, condition=condition, **kwargs)

    @torch.no_grad()
    def generate_mts_from_real(
        self,
        real_set: torch.Tensor,
        t_start: float = 0.8,
        n_variants: int = 1,
        condition=None,
        steps: int = 20,
    ) -> torch.Tensor:
        """SDEdit-style ts2ts generation.

        Keeps the temporal structure (counts, times, types) of each real sample
        and perturbs only the value space via the ValueFlow ODE starting from a
        noisy interpolation between the real values and Gaussian noise.

        Args:
            real_set:  (B, N, 3) set tensor [value, feat_id, time].
            t_start:   Noise level in (0, 1). Higher = closer to real data.
                       Maps to 1 - refer_img_iters/total_steps from the paper.
            n_variants: Number of synthetic variants per real sample.
            condition:  Class label tensor (B,) or (B, cond_dim).
            steps:      ODE integration steps.

        Returns:
            (B * n_variants, N, 3) set tensor.
        """
        self.eval()
        device = next(self.parameters()).device
        B, N, _ = real_set.shape

        if n_variants > 1:
            real_set = real_set.repeat_interleave(n_variants, dim=0)
            if condition is not None:
                condition = condition.repeat_interleave(n_variants, dim=0)
        Bv = real_set.size(0)

        real_values = real_set[:, :, 0:1].to(device)    # (Bv, N, 1)
        pattern_type = real_set[:, :, 1].long().to(device)
        pattern_time = real_set[:, :, 2].to(device)
        event_mask = (real_set != 0).any(dim=-1).long().to(device)

        condition = self._resolve_condition(condition=condition)

        x_val = self.value_flow.sample(
            pattern_time=pattern_time,
            pattern_type=pattern_type,
            event_mask=event_mask,
            steps=steps,
            condition=condition,
            x_init=real_values,
            t_start=t_start,
        )

        valid_mask = (event_mask == 1).to(dtype=x_val.dtype, device=device)
        sparse_set = torch.zeros((Bv, N, 3), device=device, dtype=x_val.dtype)
        sparse_set[:, :, 0] = x_val.squeeze(-1) * valid_mask
        sparse_set[:, :, 1] = pattern_type.to(dtype=x_val.dtype) * valid_mask
        sparse_set[:, :, 2] = pattern_time * valid_mask
        return sparse_set
