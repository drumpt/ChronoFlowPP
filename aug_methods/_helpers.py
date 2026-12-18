"""Shared helpers for aug_methods strategies."""
import numpy as np


def concat_set_dicts(a: dict, b: dict) -> dict:
    """Concatenate two set-dict samples along the batch dim, padding to common N."""
    target_n = max(a["values"].shape[1], b["values"].shape[1])
    a_pad = pad_set_dict(a, target_n)
    b_pad = pad_set_dict(b, target_n)
    return {k: np.concatenate([a_pad[k], b_pad[k]], axis=0) for k in a_pad}


def pad_set_dict(d: dict, target_n: int) -> dict:
    """Right-pad each (B, N, ...) tensor in d to (B, target_n, ...)."""
    out = {}
    for k, v in d.items():
        cur_n = v.shape[1]
        if cur_n >= target_n:
            out[k] = v[:, :target_n]
        else:
            pad_shape = (v.shape[0], target_n - cur_n) + v.shape[2:]
            pad = np.zeros(pad_shape, dtype=v.dtype)
            out[k] = np.concatenate([v, pad], axis=1)
    return out


def index_set_dict(d: dict, idx: np.ndarray) -> dict:
    """Slice each tensor in d along the batch dim."""
    return {k: v[idx] for k, v in d.items()}
