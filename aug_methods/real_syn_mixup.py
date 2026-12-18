"""Same-class value-space mixup of real positives with synthetic positives.

Adds ``n_mix`` virtual positives interpolated in value space; structure
(times / types / mask) is taken from the real partner.
"""
import numpy as np

from aug_methods._helpers import concat_set_dicts


def build(real_set, real_labels, fake_set, fake_labels, rng,
          n_mix: int = 512, beta_alpha: float = 0.4):
    real_pos = np.where(real_labels == 1)[0]
    syn_pos = np.where(fake_labels == 1)[0]
    if len(real_pos) == 0 or len(syn_pos) == 0:
        return real_set, real_labels

    real_picks = rng.choice(real_pos, size=n_mix, replace=True)
    syn_picks = rng.choice(syn_pos, size=n_mix, replace=True)
    alphas = rng.beta(beta_alpha, beta_alpha, size=n_mix).astype(np.float32)

    rv = real_set["values"][real_picks]
    sv = fake_set["values"][syn_picks]
    R, S = rv.shape[1], sv.shape[1]
    if S < R:
        sv = np.concatenate([sv, np.zeros((sv.shape[0], R - S), dtype=sv.dtype)], axis=1)
    elif S > R:
        sv = sv[:, :R]

    mixed_set = {
        "values": (alphas[:, None] * rv + (1.0 - alphas[:, None]) * sv).astype(rv.dtype),
        "times": real_set["times"][real_picks].copy(),
        "types": real_set["types"][real_picks].copy(),
        "mask": real_set["mask"][real_picks].copy(),
    }
    mixed_labels = np.ones(n_mix, dtype=real_labels.dtype)
    combined_set = concat_set_dicts(real_set, mixed_set)
    combined_labels = np.concatenate([real_labels, mixed_labels], axis=0)
    return combined_set, combined_labels
