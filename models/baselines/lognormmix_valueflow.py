"""LogNormMix observation patterns paired with ChronoFlow's ValueFlow
(rebuttal: isolates the pattern stage from the value stage).

The pattern part is the MarkedLogNormMix sampler, loaded with the pattern
weights of a trained LogNormMix composition. The values come from the
ValueFlow of a trained ChronoFlow (OccasionFlow) checkpoint, which reads only
the generated pattern (event times and features), exactly as it reads the
PatternFlow output in ChronoFlow. Neither part is retrained. This composition
is not an upstream model.
"""
import torch

from models.baselines.lognormmix import MarkedLogNormMix
from models.hierarchical_rectified_flow_final import ValueFlow
from models.occasion_joint import occasions_to_sparse


class MarkedLogNormMixValueFlow(MarkedLogNormMix):
    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 hidden_size=128, mixtures=8, sampling_timesteps=100, value_params=None):
        super().__init__(seq_length, feature_size, max_events, max_occasions,
                         hidden_size=hidden_size, mixtures=mixtures, with_tfm=False)
        self.sampling_timesteps = int(sampling_timesteps)
        self.value_flow = ValueFlow(seq_length=seq_length, feature_size=feature_size,
                                    sampling_timesteps=sampling_timesteps, **(value_params or {}))

    @torch.no_grad()
    def sample(self, batch_size, sampling_steps=None, return_details=False):
        self.eval()
        steps = int(sampling_steps or self.sampling_timesteps)
        tau, panel, valid = self.sample_pattern(batch_size)
        events, event_mask = occasions_to_sparse(
            tau, panel, valid, self.seq_length, self.max_events)
        values = self.value_flow.sample(pattern_time=events[..., 2], pattern_type=events[..., 1].long(),
                                        event_mask=event_mask.float(), steps=steps)
        events[..., 0] = values.squeeze(-1) * event_mask
        if return_details:
            return {"events": events, "event_mask": event_mask, "tau": tau,
                    "panel": panel, "valid": valid, "has_values": True}
        return events
