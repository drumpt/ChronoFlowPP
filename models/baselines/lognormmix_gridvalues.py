"""LogNormMix observation patterns paired with values from a separately trained
regular-grid generator (rebuttal: KoVAE on the hourly cache).

The pattern part is the MarkedLogNormMix sampler, loaded with the pattern
weights of a trained LogNormMix composition. The values are pre-generated
regular sequences already mapped into the model's training space
(values_file, [sequences, steps, features]). The i-th generated pattern takes
the i-th sequence, and an event at time index t reads that sequence at step
t // minutes_per_step. The two parts are independent: the grid generator never
sees the pattern. This composition is not an upstream model.
"""
import numpy as np
import torch

from models.baselines.lognormmix import MarkedLogNormMix
from models.occasion_joint import occasions_to_sparse


class MarkedLogNormMixGridValues(MarkedLogNormMix):
    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 hidden_size=128, mixtures=8, values_file=None, minutes_per_step=60):
        super().__init__(seq_length, feature_size, max_events, max_occasions,
                         hidden_size=hidden_size, mixtures=mixtures, with_tfm=False)
        if values_file is None:
            raise ValueError("values_file is required")
        self.values_file, self.minutes_per_step = values_file, int(minutes_per_step)
        self._grid, self._next = None, 0

    def _take(self, count, device):
        if self._grid is None:
            self._grid = torch.from_numpy(np.load(self.values_file)).float()
            steps = -(-self.seq_length // self.minutes_per_step)
            if tuple(self._grid.shape[1:]) != (steps, self.feature_size):
                raise ValueError(f"{self.values_file}: shape {tuple(self._grid.shape)}, "
                                 f"expected [N, {steps}, {self.feature_size}]")
        if self._next + count > len(self._grid):
            raise ValueError(f"{self.values_file} holds {len(self._grid)} sequences, "
                             f"{self._next + count} needed")
        grid = self._grid[self._next:self._next + count].to(device)
        self._next += count
        return grid

    @torch.no_grad()
    def sample_values(self, tau, panel, valid, **kwargs):
        grid = self._take(len(tau), tau.device)
        minute = (tau * (self.seq_length - 1)).round().clamp(0, self.seq_length - 1).long()
        step = (minute // self.minutes_per_step).clamp_max(grid.shape[1] - 1)
        values = grid[torch.arange(len(tau), device=tau.device)[:, None], step]
        return values * panel * valid[..., None]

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
