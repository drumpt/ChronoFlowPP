"""Per-feature z-score scaler fitted on observed cells only.

With sparse grids (quantize='none') the unobserved cells are 0 and make up
~99% of the array, so a scaler fitted over every cell sees a std dominated by
those zeros. Dividing by it blows the real values up: on eICU the observed std
is 0.53 while the all-cell std is 0.046, which pushed normalised values to
+-120 and put 31% of observations outside the +-20 range the evaluator clips
to. Fitting on the mask keeps observed values at unit scale.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_observed_scaler(arrays, masks, n_features: int) -> StandardScaler:
    """arrays/masks: sequences of (N, T, F); masks are 1 where observed."""
    count = np.zeros(n_features, dtype=np.float64)
    total = np.zeros(n_features, dtype=np.float64)
    sq = np.zeros(n_features, dtype=np.float64)
    for arr, m in zip(arrays, masks):
        if arr is None or arr.size == 0:
            continue
        a = np.asarray(arr, dtype=np.float64)
        if m is None:
            w = np.ones_like(a, dtype=np.float64)
        else:
            w = (np.asarray(m) > 0.5).astype(np.float64)
        count += w.sum(axis=(0, 1))
        total += (a * w).sum(axis=(0, 1))
        sq += (np.square(a) * w).sum(axis=(0, 1))

    seen = np.maximum(count, 1.0)
    mean = total / seen
    var = np.maximum(sq / seen - np.square(mean), 0.0)
    scale = np.sqrt(var)
    # A feature never observed, or constant, must not scale anything.
    scale[(scale == 0.0) | (count == 0)] = 1.0
    mean[count == 0] = 0.0

    scaler = StandardScaler()
    scaler.mean_ = mean
    scaler.var_ = var
    scaler.scale_ = scale
    scaler.n_features_in_ = int(n_features)
    scaler.n_samples_seen_ = int(count.max())
    return scaler
