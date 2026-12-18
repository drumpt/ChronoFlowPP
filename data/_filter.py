"""Row filters applied by every dataset loader after the grid + mask are built.

Two kinds of patient are dropped:

* No observation at all. A (T, F) grid whose mask is all-zero has no events,
  but still reaches the models as a "patient": grid_to_occasions clamps its
  occasion count to 1 and yields r = 0 with an empty panel, so IntensityFlow
  is trained toward a (M=1, r=0) target no real patient has. On the
  re-preprocessed caches: 86 patients on MIMIC-III, 21 on MIMIC-IV.

* Continuous monitor streams: more occasions than half the window, i.e. a
  measurement at least every other minute for the whole stay. On MIMIC-III
  the occasion counts run ... 195, 209 and then jump to 2400-2868 (19
  patients, 0.15%, holding 3.5% of all events at ~8.7k each vs a mean of
  450). Truncating those to max_occasions keeps only their first few hours,
  which is a different patient than the one in the data; dropping them is
  the honest choice. No other dataset comes near the cutoff (eICU max 138 /
  720, MIMIC-IV 743 / 1440, PhysioNet-12 202 / 1440, Activity 50 / 114).
  The rule is stated in minutes, so it only applies to minute-resolution
  grids (``monitor_stream_cap``); on an hourly cache (T = 24 / 48) "more
  than half the window" would drop every ordinary patient.
"""
from __future__ import annotations

import numpy as np


def monitor_stream_cap(window):
    """max_occasions for filter_patients: half the window on minute grids, off otherwise."""
    return window // 2 if window >= 1440 else None


def filter_patients(rawdata, obs_mask, labels, name: str = "dataset", max_occasions=None):
    """Return (rawdata, obs_mask, labels) with unobserved and over-dense rows removed.

    No-op (returns the inputs unchanged) when ``obs_mask`` is None.
    ``max_occasions``: drop rows whose number of observed timesteps exceeds it.
    """
    if obs_mask is None:
        return rawdata, obs_mask, labels
    mask = np.asarray(obs_mask)
    n_occ = mask.reshape(mask.shape[0], mask.shape[1], -1).any(axis=2).sum(axis=1)
    keep = n_occ > 0
    n_empty = int((~keep).sum())
    n_dense = 0
    if max_occasions is not None:
        dense = n_occ > int(max_occasions)
        n_dense = int((dense & keep).sum())
        keep &= ~dense
    if n_empty == 0 and n_dense == 0:
        return rawdata, obs_mask, labels
    parts = []
    if n_empty:
        parts.append(f"{n_empty} with zero observations")
    if n_dense:
        parts.append(f"{n_dense} with > {int(max_occasions)} observed timesteps "
                     f"(continuous monitor streams, max {int(n_occ.max())})")
    print(f"[{name}] dropping {' and '.join(parts)} "
          f"({(~keep).sum() / len(keep) * 100:.2f}% of {len(keep)} patients)")
    return rawdata[keep], obs_mask[keep], np.asarray(labels)[keep]
