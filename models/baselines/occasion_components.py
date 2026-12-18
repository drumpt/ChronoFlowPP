"""Small explicit component controls; none is a full EHR generator."""
import numpy as np
import torch


class IndependentNegativeBinomial:
    """Feature-independent moment-fitted NB; Poisson limit if variance <= mean."""
    def fit(self, counts):
        counts = np.asarray(counts, dtype=np.float64)
        self.mean = counts.mean(0)
        self.var = counts.var(0)
        self.overdispersed = self.var > self.mean + 1e-8
        self.shape = self.mean ** 2 / np.maximum(self.var - self.mean, 1e-8)
        return self

    def sample(self, n, seed=12345):
        rng = np.random.default_rng(seed)
        out = np.zeros((n, len(self.mean)), dtype=np.int64)
        for f, mean in enumerate(self.mean):
            if mean == 0:
                continue
            if self.overdispersed[f]:
                r = self.shape[f]
                out[:, f] = rng.negative_binomial(r, r / (r + mean), n)
            else:
                out[:, f] = rng.poisson(mean, n)
        return out


def sample_sorted_uniform_times(M):
    valid = torch.arange(int(M.max()), device=M.device)[None] < M[:, None]
    tau = torch.rand(valid.shape, device=M.device).masked_fill(~valid, 2).sort(1).values
    return tau.masked_fill(~valid, 0), valid


def sample_independent_panels(tau, valid, r):
    """p(B|r) independent Bernoulli, with the same nonempty convention as AR."""
    panel = torch.rand(*tau.shape, r.shape[-1], device=tau.device) < r[:, None]
    empty = valid & ~panel.any(-1)
    bi, mi = empty.nonzero(as_tuple=True)
    panel[bi, mi, r[bi].argmax(-1)] = True
    return panel & valid[..., None]
