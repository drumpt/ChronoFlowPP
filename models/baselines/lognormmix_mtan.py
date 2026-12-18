"""Custom full-joint composition of the existing LogNormMix and mTAN adapters.

Both components learn from the same real observations. At generation time only
the generated pattern reaches the mTAN prior sampler; no value encoder is used.
This composition is not an official upstream full-joint mTAN model.
"""

import torch

from models.baselines.irregular_vae import MTANValue
from models.baselines.lognormmix import MarkedLogNormMix
from models.occasion_joint import occasions_to_sparse


class MarkedLogNormMixMTAN(MarkedLogNormMix):
    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 hidden_size=128, mixtures=8, value_params=None):
        super().__init__(seq_length, feature_size, max_events, max_occasions,
                         hidden_size=hidden_size, mixtures=mixtures, with_tfm=False)
        self.mtan = MTANValue(seq_length, feature_size, max_events, max_occasions,
                              **(value_params or {}))

    def forward(self, x, obs_mask=None, kl_coef=1., **kwargs):
        pattern_loss = super().forward(x, obs_mask=obs_mask)
        pattern_diagnostics = dict(self.last_losses)
        value_loss = self.mtan(x, obs_mask=obs_mask, kl_coef=kl_coef)
        self.last_losses = {
            **pattern_diagnostics,
            **{f"value_{key}": value for key, value in self.mtan.last_losses.items()},
        }
        return pattern_loss + value_loss

    @torch.no_grad()
    def sample_values(self, tau, panel, valid, **kwargs):
        return self.mtan.sample_values(tau, panel, valid, **kwargs)

    @torch.no_grad()
    def sample(self, batch_size, sampling_steps=None, return_details=False):
        self.eval()
        tau, panel, valid = self.sample_pattern(batch_size)
        values = self.sample_values(tau, panel, valid)
        events, event_mask = occasions_to_sparse(
            tau, panel, valid, self.seq_length, self.max_events, values)
        if return_details:
            return {"events": events, "event_mask": event_mask, "tau": tau,
                    "panel": panel, "valid": valid, "has_values": True}
        return events
