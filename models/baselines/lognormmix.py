"""Marked zero-inflated LogNormal mixture with a learned EOS and optional TFM.

Custom EHR extension of the LogNormMix model family, not an official full-joint
baseline. The RNN models pattern history only. The TFM value adapter is trained
on real patterns and receives generated patterns during unconditional sampling.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

from models.baselines.irregular_vae import gather_occasions
from models.occasion_joint import occasions_to_sparse
from models.occasion_utils import grid_to_occasions


class MarkedLogNormMix(nn.Module):
    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 hidden_size=128, mixtures=8, with_tfm=False, **kwargs):
        super().__init__()
        self.seq_length, self.feature_size = int(seq_length), int(feature_size)
        self.max_events, self.max_occasions = int(max_events), int(max_occasions)
        self.mixtures = int(mixtures)
        self.feature_embedding = nn.Embedding(feature_size + 2, 32)
        self.rnn = nn.GRU(34, hidden_size, batch_first=True)
        self.feature_head = nn.Linear(hidden_size, feature_size + 1)
        self.gap_head = nn.Sequential(nn.Linear(hidden_size + 32, hidden_size), nn.Tanh(),
                                      nn.Linear(hidden_size, 1 + 3 * mixtures))
        self.with_tfm = bool(with_tfm)
        if self.with_tfm:
            from models.baselines.tfm_irregular import TFMValue
            self.tfm = TFMValue(seq_length, feature_size, max_events, max_occasions, **kwargs)

    def _gap_parameters(self, hidden, feature):
        params = self.gap_head(torch.cat([hidden, self.feature_embedding(feature)], -1))
        zero = params[..., 0]
        weight, mean, logstd = params[..., 1:].chunk(3, -1)
        return zero, weight.log_softmax(-1), mean, logstd.clamp(-5, 3)

    def forward(self, x, obs_mask=None, **kwargs):
        if obs_mask is None:
            raise ValueError("MarkedLogNormMix requires true obs_mask")
        values, tau, panel, valid = gather_occasions(
            x, obs_mask, self.max_occasions, max_events=self.max_events)
        events, mask = occasions_to_sparse(tau, panel, valid, self.seq_length, self.max_events)
        grid = torch.arange(self.seq_length, device=x.device, dtype=x.dtype)
        time = (events[..., 2] * grid.std() + grid.mean()).round().clamp(0, self.seq_length - 1)
        gaps = (time - F.pad(time[:, :-1], (1, 0))).clamp_min(0)
        previous_f = F.pad(events[..., 1].long(), (1, 0), value=self.feature_size + 1)
        inp = torch.cat([self.feature_embedding(previous_f),
                         F.pad(gaps.log1p(), (1, 0))[..., None],
                         F.pad(time / (self.seq_length - 1), (1, 0))[..., None]], -1)
        hidden, _ = self.rnn(inp)
        targets = F.pad(events[..., 1].long(), (0, 1))
        length = mask.sum(1)
        targets[torch.arange(len(x), device=x.device), length] = self.feature_size
        use = torch.arange(targets.shape[1], device=x.device)[None] <= length[:, None]
        feature_loss = F.cross_entropy(self.feature_head(hidden).flatten(0, 1), targets.flatten(), reduction="none").reshape_as(targets)
        feature_loss = (feature_loss * use).sum() / use.sum()
        zero, weight, mean, logstd = self._gap_parameters(hidden[:, :-1], events[..., 1].long())
        gap_loss = F.binary_cross_entropy_with_logits(zero, (gaps == 0).float(), reduction="none")
        loggap = gaps.clamp_min(1).log()[..., None]
        density = -.5 * ((loggap - mean) * (-logstd).exp()) ** 2 - logstd - .5 * math.log(2 * math.pi)
        nll_positive = -torch.logsumexp(weight + density, -1) + loggap.squeeze(-1)
        gap_loss = ((gap_loss + nll_positive * (gaps > 0)) * mask).sum() / mask.sum().clamp_min(1)
        self.last_losses = {"feature_eos": float(feature_loss.detach()), "gap_nll": float(gap_loss.detach())}
        loss = feature_loss + gap_loss
        if self.with_tfm:
            if self.tfm.implementation == "fast":
                loss = loss + self.tfm.loss_from_occasions(values, tau, panel, valid)
            else:
                loss = loss + self.tfm(x, obs_mask)
        return loss

    @torch.no_grad()
    def sample_pattern(self, batch_size):
        device = next(self.parameters()).device
        time = torch.zeros(batch_size, device=device)
        gap = torch.zeros_like(time)
        previous = torch.full((batch_size,), self.feature_size + 1, device=device, dtype=torch.long)
        alive = torch.ones(batch_size, device=device, dtype=torch.bool)
        grid_mask = torch.zeros(batch_size, self.seq_length, self.feature_size, device=device, dtype=torch.bool)
        hidden = None
        for _ in range(self.max_events):
            inp = torch.cat([self.feature_embedding(previous), gap.log1p()[:, None],
                             (time / (self.seq_length - 1))[:, None]], -1)[:, None]
            context, hidden = self.rnn(inp, hidden)
            context = context[:, 0]
            feature = torch.multinomial(self.feature_head(context).softmax(-1), 1)[:, 0]
            alive &= feature != self.feature_size
            if not alive.any():
                break
            zero, weight, mean, logstd = self._gap_parameters(context, feature)
            component = torch.multinomial(weight.exp(), 1)
            loggap = mean.gather(1, component)[:, 0] + logstd.gather(1, component)[:, 0].exp() * torch.randn_like(time)
            gap = loggap.clamp(max=math.log(self.seq_length) + 1).exp().round().clamp_min(1)
            gap = torch.where(torch.rand_like(time) < zero.sigmoid(), 0., gap)
            time += gap
            alive &= time < self.seq_length
            rows = alive.nonzero(as_tuple=True)[0]
            grid_mask[rows, time[rows].long(), feature[rows]] = True
            previous = feature
        tau, panel, valid, _, _ = grid_to_occasions(grid_mask, self.max_occasions)
        return tau, panel, valid

    @torch.no_grad()
    def sample_values(self, tau, panel, valid, **kwargs):
        if not self.with_tfm:
            raise ValueError("Pattern-only LogNormMix has no values")
        return self.tfm.sample_values(tau, panel, valid, **kwargs)

    @torch.no_grad()
    def sample(self, batch_size, sampling_steps=None, return_details=False):
        self.eval()
        tau, panel, valid = self.sample_pattern(batch_size)
        values = self.tfm.sample_values(tau, panel, valid) if self.with_tfm else None
        events, event_mask = occasions_to_sparse(tau, panel, valid, self.seq_length, self.max_events, values)
        if return_details:
            return {"events": events, "event_mask": event_mask, "tau": tau,
                    "panel": panel, "valid": valid, "has_values": self.with_tfm}
        if not self.with_tfm:
            raise ValueError("Pattern-only LogNormMix has no values; use sample_pattern or return_details")
        return events


class MarkedLogNormMixFast(MarkedLogNormMix):
    """Reuse the canonical observations and TFM time encoding, with the same loss."""
    def __init__(self, *args, **kwargs):
        kwargs['implementation'] = 'fast'
        super().__init__(*args, **kwargs)
