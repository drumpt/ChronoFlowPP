"""Occasion-layout continuous-relaxation baselines for factorization ablations.

JointAll: jointly flow occasion presence, time, binary panel and masked values.
PatternValue: jointly flow presence/time/panel, then the existing ValueFlow.
IntensityPatternValue: existing (M,r) flow, joint time/panel, then ValueFlow.
ValueFirst: existing (M,r) flow, THEN a dense (occasion, feature) value prior,
THEN presence/time/panel conditioned on that value grid -- the reverse of every
other factorization here, which all generate values last. A slot's value target
is 0 wherever panel says absent (same convention _encode() already uses for
JointAll's dense values), so the value prior is free to disagree with panel
about which slots "look" occupied; panel is a separate flow that only reads the
value grid as context, it never derives presence from it deterministically.

Discrete coordinates are relaxed to {-1,+1} during flow training. This objective
differs from BinaryAR BCE, so comparisons are system ablations, not a pure
factorization proof. Unconditional joint flows NEVER receive ground-truth
presence masks as attention inputs; padded slots must also be generated.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from models.occasion_flow import IntensityFlow, _mlp, sample_flow_t
from models.occasion_utils import grid_to_occasions, uniform_occasion_subset
from models.hierarchical_rectified_flow_final import ValueFlow


def cap_occasion_panel(panel, valid, max_events):
    """Live (occasion, feature) cells after the event cap, as a mask.

    Over the cap: thin occasions uniformly in time (whole panels kept), the same
    rule as OccasionFlow._to_sparse_set / grid_to_set, not first-N; then the
    residual trim to exactly max_events events."""
    live = panel.bool() & valid.bool().unsqueeze(-1)
    keep_occ = uniform_occasion_subset(live.sum(-1), valid, max_events=int(max_events))
    live = live & keep_occ.unsqueeze(-1)
    ranks = live.flatten(1).long().cumsum(1).reshape_as(live)
    return live & (ranks <= int(max_events))


def occasions_to_sparse(tau, panel, valid, seq_length, max_events, values=None):
    """Return values/types/standardized times AND an explicit event validity mask."""
    batch, slots = tau.shape
    live = cap_occasion_panel(panel, valid, max_events)
    bi, mi, fi = live.nonzero(as_tuple=True)
    counts = live.sum((1, 2))
    width = max(1, min(int(max_events), int(counts.max())))
    offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    local = torch.arange(len(bi), device=tau.device) - offsets[bi]
    keep = local < width          # only trims a residual few events after the thinning
    bi, mi, fi, local = bi[keep], mi[keep], fi[keep], local[keep]
    out = tau.new_zeros(batch, width, 3)
    event_mask = torch.zeros(batch, width, device=tau.device, dtype=torch.bool)
    grid = torch.arange(seq_length, device=tau.device, dtype=tau.dtype)
    t_idx = (tau[bi, mi] * (seq_length - 1)).round().clamp(0, seq_length - 1)
    out[bi, local, 1] = fi.to(tau.dtype)
    out[bi, local, 2] = (t_idx - grid.mean()) / grid.std()
    if values is not None:
        out[bi, local, 0] = values[bi, mi, fi]
    event_mask[bi, local] = True
    return out, event_mask


class OccasionJointFlow(nn.Module):
    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 factorization="joint_all", d_model=128, n_heads=4, n_layer=6,
                 sampling_timesteps=100, **kwargs):
        super().__init__()
        if factorization not in {"joint_all", "pattern_value", "intensity_pattern_value",
                                  "value_first"}:
            raise ValueError(factorization)
        self.seq_length, self.feature_size = int(seq_length), int(feature_size)
        self.max_events, self.max_occasions = int(max_events), int(max_occasions)
        self.factorization = factorization
        self.sampling_timesteps = int(sampling_timesteps)
        self.joint_values = factorization == "joint_all"
        self.value_first = factorization == "value_first"
        self.condition_intensity = factorization in {"intensity_pattern_value", "value_first"}
        self.dim = 2 + self.feature_size * (2 if self.joint_values else 1)
        self.input = nn.Linear(self.dim, d_model)
        self.slots = nn.Embedding(self.max_occasions, d_model)
        self.flow_time = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model, dropout=0,
            batch_first=True, norm_first=True), num_layers=n_layer)
        self.output = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.dim))
        if self.condition_intensity:
            self.intensity_flow = IntensityFlow(feature_size, max_occasions,
                                                d_hidden=kwargs.get("intensity_hidden", 256))
            self.condition = _mlp(1 + feature_size, d_model, d_model)
        if self.value_first:
            # Dense (occasion, feature) value-prior flow -- its own encoder, run to
            # completion BEFORE the pattern (time+panel) flow above, whose velocity()
            # then reads its output as per-slot context via value_slot_cond.
            self.value_prior_input = nn.Linear(feature_size, d_model)
            self.value_prior_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                d_model, n_heads, dim_feedforward=4 * d_model, dropout=0,
                batch_first=True, norm_first=True), num_layers=n_layer)
            self.value_prior_output = nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, feature_size))
            self.value_slot_cond = _mlp(feature_size, d_model, d_model)
        if not self.joint_values and not self.value_first:
            self.value_flow = ValueFlow(
                seq_length=seq_length, feature_size=feature_size, d_model=d_model,
                n_heads=n_heads, n_layer_enc=kwargs.get("value_n_layer_enc", 3),
                n_layer_dec=kwargs.get("value_n_layer_dec", 1),
                sampling_timesteps=sampling_timesteps,
                value_backbone=kwargs.get("value_backbone", "register_transformer"),
                value_n_registers=kwargs.get("value_n_registers", 8),
                use_time_aug=kwargs.get("use_time_aug", True),
                time_aug_sigma=kwargs.get("time_aug_sigma", .005))

    def velocity(self, z, t, cond=None, valid=None, value_cond=None):
        h = self.input(z) + self.slots.weight[None, :z.shape[1]] + self.flow_time(t[:, None])[:, None]
        if cond is not None:
            h = h + self.condition(cond)[:, None]
        if value_cond is not None:
            h = h + value_cond  # per-slot, not broadcast: each occasion reads its own value prior
        h = self.encoder(h, src_key_padding_mask=None if valid is None else ~valid)
        return self.output(h)

    def value_prior_velocity(self, z, t, cond, valid):
        h = (self.value_prior_input(z) + self.slots.weight[None, :z.shape[1]]
             + self.flow_time(t[:, None])[:, None] + self.condition(cond)[:, None])
        h = self.value_prior_encoder(h, src_key_padding_mask=~valid)
        return self.value_prior_output(h)

    def _encode(self, x, obs_mask):
        tau, panel, valid, _, r = grid_to_occasions(obs_mask, self.max_occasions)
        missing = self.max_occasions - tau.shape[1]
        tau = F.pad(tau, (0, missing))
        panel = F.pad(panel, (0, 0, 0, missing))
        valid = F.pad(valid, (0, missing))
        index = (tau * (self.seq_length - 1)).round().long()
        values = x.gather(1, index[..., None].expand(-1, -1, self.feature_size)).masked_fill(~panel, 0)  # not `* panel`: NaN * 0 = NaN
        state = [2 * valid[..., None].float() - 1, 2 * tau[..., None] - 1,
                 2 * panel.float() - 1]
        if self.joint_values:
            state.append(values)
        return torch.cat(state, -1), tau, panel, valid, r, values

    def forward(self, x, obs_mask=None, **kwargs):
        if obs_mask is None:
            raise ValueError("OccasionJointFlow requires true obs_mask")
        target, tau, panel, valid, r, values = self._encode(x, obs_mask)
        if not valid.any(1).all():
            raise ValueError("Empty samples are outside the OccasionFlow training protocol")
        cond = self.intensity_flow.encode(valid.sum(1), r) if self.condition_intensity else None
        losses = {}
        value_cond = None
        if self.value_first:
            # Ground-truth values as the pattern flow's condition (teacher forcing);
            # sample() substitutes the value-prior flow's own generated grid instead.
            value_cond = self.value_slot_cond(values)
            vnoise = torch.randn_like(values)
            vt = sample_flow_t((len(x),), x.device)
            vz = (1 - vt[:, None, None]) * vnoise + vt[:, None, None] * values
            vpred = self.value_prior_velocity(vz, vt, cond, valid)
            losses["value_prior"] = F.mse_loss(vpred, values - vnoise)
        noise = torch.randn_like(target)
        t = sample_flow_t((len(x),), x.device)
        z = (1 - t[:, None, None]) * noise + t[:, None, None] * target
        prediction = self.velocity(z, t, cond, valid if self.condition_intensity else None,
                                    value_cond=value_cond)
        losses["joint"] = F.mse_loss(prediction, target - noise)
        if self.condition_intensity:
            losses["intensity"] = self.intensity_flow._train_loss(valid.sum(1), r)
        if not self.joint_values and not self.value_first:
            sparse, event_mask = occasions_to_sparse(tau, panel, valid, self.seq_length, self.max_events, values)
            # explicit mask: an observed value that is exactly 0 is still an event
            losses["value"] = self.value_flow._train_loss(sparse, event_mask=event_mask)
        self.last_losses = {key: float(value.detach()) for key, value in losses.items()}
        return sum(losses.values())

    @torch.no_grad()
    def sample(self, batch_size, sampling_steps=None, return_details=False):
        self.eval()
        steps = int(sampling_steps or self.sampling_timesteps)
        device = next(self.parameters()).device
        cond = valid = value_cond = dense_values = None
        if self.condition_intensity:
            M, r = self.intensity_flow.sample(batch_size, steps)
            cond = self.intensity_flow.encode(M, r)
            valid = torch.arange(self.max_occasions, device=device)[None] < M[:, None]
        if self.value_first:
            vz = torch.randn(batch_size, self.max_occasions, self.feature_size, device=device)
            for step in range(steps):
                t = vz.new_full((batch_size,), step / steps)
                vz = vz + self.value_prior_velocity(vz, t, cond, valid) / steps
            dense_values = vz * valid[..., None].float()  # zero at padding, matches training target
            value_cond = self.value_slot_cond(dense_values)
        z = torch.randn(batch_size, self.max_occasions, self.dim, device=device)
        for step in range(steps):
            t = z.new_full((batch_size,), step / steps)
            z = z + self.velocity(z, t, cond, valid, value_cond=value_cond) / steps
        if valid is None:
            valid = z[..., 0] > 0
            empty = ~valid.any(1)
            valid[empty, z[empty, :, 0].argmax(1)] = True
        tau = ((z[..., 1] + 1) / 2).clamp(0, 1)
        raw_panel = z[..., 2:2 + self.feature_size]
        panel = raw_panel > 0
        empty = valid & ~panel.any(-1)
        if empty.any():
            bi, mi = empty.nonzero(as_tuple=True)
            panel[bi, mi, raw_panel[bi, mi].argmax(-1)] = True
        panel &= valid[..., None]
        if self.joint_values:
            values = z[..., 2 + self.feature_size:]
        elif self.value_first:
            values = dense_values
        else:
            values = None
        order = tau.masked_fill(~valid, 2).argsort(dim=1, stable=True)
        tau, valid = tau.gather(1, order), valid.gather(1, order)
        panel = panel.gather(1, order[..., None].expand_as(panel))
        if values is not None:
            values = values.gather(1, order[..., None].expand_as(values))
        sparse, event_mask = occasions_to_sparse(tau, panel, valid, self.seq_length, self.max_events, values)
        if not self.joint_values and not self.value_first:
            generated = self.value_flow.sample(sparse[..., 2], sparse[..., 1].long(), event_mask, steps)
            sparse[..., 0] = generated.squeeze(-1) * event_mask
        if return_details:
            return {"events": sparse, "event_mask": event_mask, "tau": tau,
                    "panel": panel, "valid": valid}
        return sparse

    def generate_mts(self, batch_size=16, return_details=False, **kwargs):
        # the solver passes model_kwargs / cond_fn / condition; none apply here
        return self.sample(batch_size, return_details=return_details)
