from collections import Counter
from functools import wraps
from inspect import signature
from typing import Optional

import os

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn


EVALUATION_REVISION = "evaluation-audit-20260922-v2"


def comparable_metric_score(details):
    """A missing required reference feature/pair is not a low discrepancy."""
    value = details.get("score")
    if not details.get("valid_for_comparison", True):
        return None
    return float(value) if value is not None and np.isfinite(value) else None


def calculate_fid(act1: np.ndarray, act2: np.ndarray) -> float:
    if act1.shape[0] < 2 or act2.shape[0] < 2:
        return float("nan")
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(fid)


def maybe_downsample_pair(
    real_data: np.ndarray,
    fake_data: np.ndarray,
    max_samples: Optional[int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_samples is None:
        return real_data, fake_data

    rng = np.random.default_rng(seed)
    n_real = len(real_data)
    n_fake = len(fake_data)
    n_keep = min(max_samples, n_real, n_fake)
    if n_keep <= 0:
        raise ValueError("No samples available for set-metric evaluation.")
    if n_keep == n_real and n_keep == n_fake:
        return real_data, fake_data

    real_idx = rng.choice(n_real, size=n_keep, replace=False)
    fake_idx = rng.choice(n_fake, size=n_keep, replace=False)
    return real_data[real_idx], fake_data[fake_idx]


def maybe_downsample_pair_with_indices(
    real_data: np.ndarray,
    fake_data: np.ndarray,
    max_samples: Optional[int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    real_data = np.asarray(real_data)
    fake_data = np.asarray(fake_data)
    n_real = len(real_data)
    n_fake = len(fake_data)
    if max_samples is None:
        real_idx = np.arange(n_real, dtype=np.int64)
        fake_idx = np.arange(n_fake, dtype=np.int64)
        return real_data, fake_data, real_idx, fake_idx

    rng = np.random.default_rng(seed)
    n_keep = min(max_samples, n_real, n_fake)
    if n_keep <= 0:
        raise ValueError("No samples available for set-metric evaluation.")

    real_idx = (
        np.arange(n_real, dtype=np.int64)
        if n_keep == n_real
        else rng.choice(n_real, size=n_keep, replace=False).astype(np.int64)
    )
    fake_idx = (
        np.arange(n_fake, dtype=np.int64)
        if n_keep == n_fake
        else rng.choice(n_fake, size=n_keep, replace=False).astype(np.int64)
    )
    return real_data[real_idx], fake_data[fake_idx], real_idx, fake_idx


def maybe_downsample_single(
    data: np.ndarray,
    max_samples: Optional[int],
    seed: int,
) -> np.ndarray:
    if max_samples is None or len(data) <= max_samples:
        return data
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data), size=max_samples, replace=False)
    return data[idx]


def maybe_downsample_single_with_indices(
    data: np.ndarray,
    max_samples: Optional[int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """maybe_downsample_single, returning the kept indices so a parallel array
    (the observation mask) can be sliced the same way."""
    if max_samples is None or len(data) <= max_samples:
        return data, np.arange(len(data))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data), size=max_samples, replace=False)
    return data[idx], idx


def index_event_set(event_set: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    """Slice event-set arrays along the sample axis and preserve metadata keys."""
    n = len(event_set["values"])
    out = {}
    for key, value in event_set.items():
        arr = np.asarray(value)
        out[key] = arr[indices] if arr.shape[:1] == (n,) else arr
    if "counts" not in out and "mask" in out:
        out["counts"] = np.asarray(out["mask"], dtype=bool).sum(axis=1).astype(np.int64)
    return out


def _event_times_for_bucketing(event_set: dict[str, np.ndarray]) -> np.ndarray:
    if "time_index" in event_set:
        return np.asarray(event_set["time_index"], dtype=np.int64)
    return np.rint(np.asarray(event_set["times"])).astype(np.int64)


def quantize_event_set(
    event_set: dict[str, np.ndarray],
    time_bin_size: int,
) -> dict[str, np.ndarray]:
    """Coarsen event times with last-value-wins per (sample, feature, bucket)."""
    if time_bin_size <= 0:
        raise ValueError(f"time_bin_size must be positive, got {time_bin_size}")

    values = np.asarray(event_set["values"])
    types = np.asarray(event_set["types"], dtype=np.int64)
    mask = np.asarray(event_set["mask"], dtype=bool)
    raw_times = _event_times_for_bucketing(event_set)

    emitted: list[list[tuple[float, int, int]]] = []
    max_events = 0
    for sample_idx in range(values.shape[0]):
        by_group: dict[tuple[int, int], tuple[int, float]] = {}
        valid_idx = np.flatnonzero(mask[sample_idx])
        for event_idx in valid_idx:
            feat = int(types[sample_idx, event_idx])
            t_raw = int(raw_times[sample_idx, event_idx])
            bucket = t_raw // int(time_bin_size)
            key = (feat, bucket)
            value = float(values[sample_idx, event_idx])
            if key not in by_group or t_raw > by_group[key][0]:
                by_group[key] = (t_raw, value)

        rows = [
            (value, feat, bucket)
            for (feat, bucket), (_, value) in by_group.items()
        ]
        rows.sort(key=lambda row: (row[2], row[1]))
        emitted.append(rows)
        max_events = max(max_events, len(rows))

    max_events = max(max_events, 1)
    q_values = np.zeros((values.shape[0], max_events), dtype=np.float32)
    q_times = np.zeros((values.shape[0], max_events), dtype=np.float32)
    q_time_index = np.zeros((values.shape[0], max_events), dtype=np.int64)
    q_types = np.zeros((values.shape[0], max_events), dtype=np.int64)
    q_mask = np.zeros((values.shape[0], max_events), dtype=bool)

    for sample_idx, rows in enumerate(emitted):
        for event_idx, (value, feat, bucket) in enumerate(rows):
            q_values[sample_idx, event_idx] = value
            q_times[sample_idx, event_idx] = float(bucket)
            q_time_index[sample_idx, event_idx] = int(bucket)
            q_types[sample_idx, event_idx] = int(feat)
            q_mask[sample_idx, event_idx] = True

    out = {
        "values": q_values,
        "times": q_times,
        "time_index": q_time_index,
        "types": q_types,
        "mask": q_mask,
    }
    if "counts" in event_set:
        out["counts"] = q_mask.sum(axis=1).astype(np.int64)
    return out


def derive_change_thresholds(
    train_grid: np.ndarray,
    change_quantile: float = 0.10,
    change_eps: float = 1e-6,
) -> np.ndarray:
    if train_grid.ndim != 3:
        raise ValueError(f"Expected train_grid with shape (N, T, F), got {train_grid.shape}")

    _, T, F = train_grid.shape
    if T <= 1:
        return np.full(F, float(change_eps), dtype=np.float32)

    diffs = np.abs(train_grid[:, 1:, :] - train_grid[:, :-1, :])
    thresholds = np.full(F, float(change_eps), dtype=np.float32)

    if change_quantile is None or change_quantile <= 0.0:
        return thresholds

    for feat_idx in range(F):
        feat_diff = diffs[:, :, feat_idx].reshape(-1)
        feat_diff = feat_diff[feat_diff > change_eps]
        if feat_diff.size == 0:
            continue
        q = float(np.clip(change_quantile, 0.0, 1.0))
        thresholds[feat_idx] = max(float(np.quantile(feat_diff, q)), float(change_eps))

    return thresholds


def build_canonical_obs_mask(
    grid: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    if grid.ndim != 3:
        raise ValueError(f"Expected grid with shape (N, T, F), got {grid.shape}")
    if thresholds.ndim != 1 or thresholds.shape[0] != grid.shape[-1]:
        raise ValueError(
            f"Expected thresholds with shape ({grid.shape[-1]},), got {thresholds.shape}"
        )

    N, T, F = grid.shape
    obs = np.zeros((N, T, F), dtype=bool)
    obs[:, 0, :] = True
    if T > 1:
        diffs = np.abs(grid[:, 1:, :] - grid[:, :-1, :])
        obs[:, 1:, :] = diffs > thresholds.reshape(1, 1, F)
    obs &= (grid != 0)
    return obs


def subsample_event_rows(num_rows: int, target_rows: int) -> np.ndarray:
    if target_rows >= num_rows:
        return np.arange(num_rows, dtype=np.int64)
    keep = np.linspace(0, num_rows - 1, num=target_rows, dtype=np.int64)
    keep = np.unique(keep)
    if keep.size == target_rows:
        return keep
    missing = target_rows - keep.size
    extra = np.setdiff1d(np.arange(num_rows, dtype=np.int64), keep, assume_unique=True)
    return np.sort(np.concatenate([keep, extra[:missing]]))


def dense_grid_change_mask(x: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Change-detected observation mask for a dense grid.

    The single place in this repo that infers observations from values. It is
    correct only for grids that have no mask to begin with — the dense output
    of TimeGAN / TimeVAE / TimeVQVAE and similar. On real data it marks every
    feature observed at t=0, misses re-measurements that repeat a value, and
    (with the usual `& (x != 0)`) drops values that are exactly 0; real splits
    ship obs_mask, so use eventize_dataset there.
    """
    x = np.asarray(x)
    obs = np.zeros(x.shape, dtype=bool)
    obs[:, 0, :] = True
    if eps > 0:
        obs[:, 1:, :] = np.abs(x[:, 1:, :] - x[:, :-1, :]) > eps
    else:
        obs[:, 1:, :] = x[:, 1:, :] != x[:, :-1, :]
    return obs


def eventize_dense_grid_by_change(
    grid: np.ndarray,
    thresholds: np.ndarray,
    max_events: Optional[int] = 512,
) -> dict[str, np.ndarray]:
    """Recover events from a dense grid by detecting value changes.

    ONLY for model output that is a dense grid and therefore has no
    observation mask (TimeGAN / TimeVAE / TimeVQVAE and friends emit a value
    in every cell). Never use this on real data or on a model that emits an
    event set: it marks every feature observed at t=0, misses re-measurements
    that repeat a value, and drops values that are exactly 0. Real splits
    carry obs_mask — use eventize_dataset / eventize_grid_with_mask.
    """
    obs = build_canonical_obs_mask(grid, thresholds)
    N, T, _ = grid.shape
    counts = obs.sum(axis=(1, 2)).astype(np.int64)
    max_count = int(counts.max()) if counts.size > 0 else 0
    if max_count <= 0:
        max_count = 1
    if max_events is not None:
        max_count = min(max_count, int(max_events))

    values = np.zeros((N, max_count), dtype=np.float32)
    times = np.zeros((N, max_count), dtype=np.float32)
    time_index = np.zeros((N, max_count), dtype=np.int64)
    types = np.zeros((N, max_count), dtype=np.int64)
    mask = np.zeros((N, max_count), dtype=bool)

    denom = float(max(T - 1, 1))
    for sample_idx in range(N):
        event_rows = np.argwhere(obs[sample_idx])
        if event_rows.shape[0] == 0:
            continue
        if event_rows.shape[0] > max_count:
            keep = subsample_event_rows(event_rows.shape[0], max_count)
            event_rows = event_rows[keep]
        num_events = event_rows.shape[0]
        t_idx = event_rows[:, 0]
        f_idx = event_rows[:, 1]

        values[sample_idx, :num_events] = grid[sample_idx, t_idx, f_idx]
        times[sample_idx, :num_events] = t_idx.astype(np.float32) / denom
        time_index[sample_idx, :num_events] = t_idx
        types[sample_idx, :num_events] = f_idx
        mask[sample_idx, :num_events] = True

    return {
        "values": values,
        "times": times,
        "time_index": time_index,
        "types": types,
        "mask": mask,
        "counts": counts,
        "obs_mask": obs,
    }


def eventize_grid_with_mask(
    grid: np.ndarray,
    obs_mask: np.ndarray,
    max_events: Optional[int] = 512,
) -> dict[str, np.ndarray]:
    """Event set for a grid, using the observation mask that goes with it.

    This is the path for real data and for any model that emits an event set.
    eventize_dense_grid_by_change is only for dense-grid baselines, which have
    no mask at all.
    """
    obs = np.asarray(obs_mask, dtype=bool)
    grid = np.asarray(grid, dtype=np.float32)
    if obs.shape != grid.shape:
        raise ValueError(f"obs_mask {obs.shape} does not match grid {grid.shape}")

    N, T, _ = grid.shape
    counts = obs.sum(axis=(1, 2)).astype(np.int64)
    max_count = int(counts.max()) if counts.size > 0 else 0
    max_count = max(max_count, 1)
    if max_events is not None:
        max_count = min(max_count, int(max_events))

    values = np.zeros((N, max_count), dtype=np.float32)
    times = np.zeros((N, max_count), dtype=np.float32)
    time_index = np.zeros((N, max_count), dtype=np.int64)
    types = np.zeros((N, max_count), dtype=np.int64)
    mask = np.zeros((N, max_count), dtype=bool)

    denom = float(max(T - 1, 1))
    for sample_idx in range(N):
        event_rows = np.argwhere(obs[sample_idx])
        if event_rows.shape[0] == 0:
            continue
        if event_rows.shape[0] > max_count:
            keep = subsample_event_rows(event_rows.shape[0], max_count)
            event_rows = event_rows[keep]
        n = event_rows.shape[0]
        t_idx, f_idx = event_rows[:, 0], event_rows[:, 1]
        values[sample_idx, :n] = grid[sample_idx, t_idx, f_idx]
        times[sample_idx, :n] = t_idx.astype(np.float32) / denom
        time_index[sample_idx, :n] = t_idx
        types[sample_idx, :n] = f_idx
        mask[sample_idx, :n] = True

    return {
        "values": values, "times": times, "time_index": time_index,
        "types": types, "mask": mask, "counts": counts, "obs_mask": obs,
    }


def eventize_dataset(
    dataset,
    grid: Optional[np.ndarray] = None,
    max_events: Optional[int] = 512,
    keys: Optional[tuple] = None,
) -> dict[str, np.ndarray]:
    """Event set for a dataset split, using the observation mask it carries.

    ``grid`` defaults to ``dataset.samples``; pass it when the caller has
    already renormalised the values (the mask is unaffected by that).
    """
    mask = getattr(dataset, "obs_mask", None)
    if mask is None:
        raise ValueError(
            f"{type(dataset).__name__} has no obs_mask. Observations cannot be "
            "recovered from value changes without losing every re-measurement "
            "that repeats a value; rebuild the split so it ships a mask."
        )
    if grid is None:
        grid = np.asarray(dataset.samples)
    grid = np.asarray(grid, dtype=np.float32)
    mask = np.asarray(mask)
    if mask.shape[-1] != grid.shape[-1]:
        mask = mask[..., : grid.shape[-1]]
    out = eventize_grid_with_mask(grid, mask, max_events=max_events)
    if keys is not None:
        out = {k: v for k, v in out.items() if k in keys}
    return out


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.unsqueeze(-1).to(dtype=x.dtype)
    denom = weight.sum(dim=1).clamp(min=1.0)
    return (x * weight).sum(dim=1) / denom


def slice_set_batch(
    set_data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # The stored arrays are padded to the GLOBAL max event count (~672 on eICU)
    # while a record has ~135 events on average; trim the batch to its own
    # longest record. Padded positions are fully masked downstream (token
    # masked_fill, key_padding_mask, masked_mean), so this is exactly the same
    # computation at a fraction of the attention cost.
    mask_np = set_data["mask"][indices]
    live = np.flatnonzero(mask_np.any(axis=0))
    length = int(live.max()) + 1 if live.size else 1
    values = torch.from_numpy(set_data["values"][indices][:, :length]).to(device=device, dtype=torch.float32)
    times = torch.from_numpy(set_data["times"][indices][:, :length]).to(device=device, dtype=torch.float32)
    types = torch.from_numpy(set_data["types"][indices][:, :length]).to(device=device, dtype=torch.long)
    mask = torch.from_numpy(mask_np[:, :length]).to(device=device, dtype=torch.bool)
    return values, times, types, mask


def pad_event_axis(
    tensor: torch.Tensor,
    target_len: int,
    pad_value: float | int | bool = 0,
) -> torch.Tensor:
    current_len = tensor.shape[1]
    if current_len >= target_len:
        return tensor
    pad_shape = list(tensor.shape)
    pad_shape[1] = target_len - current_len
    pad_tensor = torch.full(
        pad_shape,
        fill_value=pad_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor, pad_tensor], dim=1)


def align_pair_batches(
    real_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    fake_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    target_len = max(real_batch[0].shape[1], fake_batch[0].shape[1])
    real_values, real_times, real_types, real_mask = real_batch
    fake_values, fake_times, fake_types, fake_mask = fake_batch
    real_batch = (
        pad_event_axis(real_values, target_len, 0.0),
        pad_event_axis(real_times, target_len, 0.0),
        pad_event_axis(real_types, target_len, 0),
        pad_event_axis(real_mask, target_len, False),
    )
    fake_batch = (
        pad_event_axis(fake_values, target_len, 0.0),
        pad_event_axis(fake_times, target_len, 0.0),
        pad_event_axis(fake_types, target_len, 0),
        pad_event_axis(fake_mask, target_len, False),
    )
    return real_batch, fake_batch


def split_indices(
    num_samples: int,
    seed: int,
    test_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    if num_samples < 2:
        idx = np.arange(num_samples, dtype=np.int64)
        return idx, idx
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_samples)
    test_size = max(1, int(round(num_samples * test_ratio)))
    test_size = min(test_size, num_samples - 1)
    test_idx = perm[:test_size]
    train_idx = perm[test_size:]
    return train_idx.astype(np.int64), test_idx.astype(np.int64)


class ScalarEmbedding(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SetMetricEncoder(nn.Module):
    def __init__(
        self,
        num_types: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_value: bool = True,
    ):
        super().__init__()
        self.use_value = use_value
        self.time_emb = ScalarEmbedding(d_model)
        self.type_emb = nn.Embedding(num_types, d_model)
        self.value_emb = ScalarEmbedding(d_model) if use_value else None
        self.value_mask_token = nn.Parameter(torch.zeros(d_model)) if use_value else None
        # Counterpart of value_mask_token for the type channel. Only the
        # contrastive (set-FID) encoder uses it; see run_set_fid_metric.
        self.type_mask_token = nn.Parameter(torch.zeros(d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def build_tokens(
        self,
        values: torch.Tensor,
        times: torch.Tensor,
        types: torch.Tensor,
        value_observed_mask: torch.Tensor | None = None,
        type_observed_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        type_tok = self.type_emb(types)
        if type_observed_mask is not None:
            type_tok = torch.where(
                type_observed_mask.unsqueeze(-1),
                type_tok,
                self.type_mask_token.view(1, 1, -1),
            )
        tok = self.time_emb(times.unsqueeze(-1)) + type_tok
        if self.value_emb is not None:
            value_tok = self.value_emb(values.unsqueeze(-1))
            if value_observed_mask is None:
                tok = tok + value_tok
            else:
                mask_tok = self.value_mask_token.view(1, 1, -1)
                tok = tok + torch.where(
                    value_observed_mask.unsqueeze(-1),
                    value_tok,
                    mask_tok,
                )
        return tok

    def forward(
        self,
        values: torch.Tensor,
        times: torch.Tensor,
        types: torch.Tensor,
        mask: torch.Tensor,
        value_observed_mask: torch.Tensor | None = None,
        type_observed_mask: torch.Tensor | None = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        key_padding_mask = ~mask
        tok = self.build_tokens(
            values, times, types,
            value_observed_mask=value_observed_mask,
            type_observed_mask=type_observed_mask,
        )
        tok = tok.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        enc = self.encoder(tok, src_key_padding_mask=key_padding_mask)
        enc = self.norm(enc)
        enc = enc.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        if return_sequence:
            return enc
        return masked_mean(enc, mask)


class SetBinaryClassifier(nn.Module):
    def __init__(self, num_types: int, use_value: bool = True, **encoder_kwargs):
        super().__init__()
        self.encoder = SetMetricEncoder(num_types=num_types, use_value=use_value, **encoder_kwargs)
        self.head = nn.Linear(encoder_kwargs.get("d_model", 128), 1)

    def forward(
        self,
        values: torch.Tensor,
        times: torch.Tensor,
        types: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        pooled = self.encoder(values, times, types, mask)
        return self.head(pooled).squeeze(-1)


class SetValueImputer(nn.Module):
    def __init__(self, num_types: int, **encoder_kwargs):
        super().__init__()
        self.encoder = SetMetricEncoder(num_types=num_types, use_value=True, **encoder_kwargs)
        self.head = nn.Linear(encoder_kwargs.get("d_model", 128), 1)

    def forward(
        self,
        values: torch.Tensor,
        times: torch.Tensor,
        types: torch.Tensor,
        mask: torch.Tensor,
        value_observed_mask: torch.Tensor,
    ) -> torch.Tensor:
        enc = self.encoder(
            values,
            times,
            types,
            mask,
            value_observed_mask=value_observed_mask,
            return_sequence=True,
        )
        return self.head(enc).squeeze(-1)


class SetContrastiveModel(nn.Module):
    def __init__(self, num_types: int, proj_dim: int = 128, **encoder_kwargs):
        super().__init__()
        d_model = encoder_kwargs.get("d_model", 128)
        self.encoder = SetMetricEncoder(num_types=num_types, use_value=True, **encoder_kwargs)
        self.projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward(
        self,
        values: torch.Tensor,
        times: torch.Tensor,
        types: torch.Tensor,
        mask: torch.Tensor,
        value_observed_mask: torch.Tensor | None = None,
        type_observed_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(values, times, types, mask,
                         value_observed_mask=value_observed_mask,
                         type_observed_mask=type_observed_mask)
        z = F.normalize(self.projector(h), dim=-1)
        return z, h


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    eye = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    labels = torch.arange(batch_size, device=z.device)
    labels = torch.cat([labels + batch_size, labels], dim=0)
    return F.cross_entropy(sim, labels)


def random_choice(
    rng: np.random.Generator,
    source: np.ndarray,
    size: int,
) -> np.ndarray:
    if source.size == 0:
        raise ValueError("Cannot sample from an empty source.")
    replace = source.size < size
    return rng.choice(source, size=size, replace=replace)


def predict_binary_classifier(
    model: SetBinaryClassifier,
    set_data: dict[str, np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    probs = []
    model.eval()
    # smaller inference batches under SETDISCR_MICROBATCH (no gradients: the predictions do not depend on the batching)
    batch_size = max(1, batch_size // max(1, int(os.environ.get("SETDISCR_MICROBATCH", "1"))))
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            values, times, types, mask = slice_set_batch(set_data, batch_idx, device)
            logits = model(values, times, types, mask)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    if not probs:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(probs, axis=0)


def independent_metric_rng(fn):
    """Isolate model initialization/dropout RNG using the metric's own seed."""
    sig = signature(fn)
    @wraps(fn)
    def seeded(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        device = torch.device(bound.arguments["device"])
        seed = int(bound.arguments["seed"])
        devices = ([device.index if device.index is not None else torch.cuda.current_device()]
                   if device.type == "cuda" else [])
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            return fn(*args, **kwargs)
    return seeded


def classifier_prediction_diagnostics(real_prob, fake_prob):
    """Expose degeneracy without replacing the official 0.5-threshold score.

    A one-class prediction flags review; it does not prove poor optimization
    when real and fake genuinely have the same distribution. Nonfinite output
    is an invalid computation and must never become score 0 via comparison.
    """
    real_prob = np.asarray(real_prob, dtype=np.float64)
    fake_prob = np.asarray(fake_prob, dtype=np.float64)
    if not len(real_prob) or not len(fake_prob):
        raise ValueError("Classifier test predictions must contain both classes")
    probs = np.concatenate([real_prob, fake_prob])
    if not np.isfinite(probs).all():
        raise FloatingPointError("Nonfinite classifier probabilities invalidate the metric")
    if np.any((probs < 0) | (probs > 1)):
        raise ValueError("Classifier probabilities must be within [0, 1]")
    pred = probs > .5
    eps = np.finfo(np.float64).eps
    return {
        "threshold": .5,
        "real_test_samples": int(len(real_prob)), "fake_test_samples": int(len(fake_prob)),
        "predicted_positive_rate": float(pred.mean()),
        "one_class_predictions": bool(pred.all() or not pred.any()),
        "real_positive_rate": float((real_prob > .5).mean()),
        "fake_positive_rate": float((fake_prob > .5).mean()),
        "probability_std": float(probs.std()),
        "real_probability_quantiles": np.quantile(real_prob, [0, .25, .5, .75, 1]).tolist(),
        "fake_probability_quantiles": np.quantile(fake_prob, [0, .25, .5, .75, 1]).tolist(),
        "test_bce": float((-np.log(np.clip(real_prob, eps, 1-eps)).sum()
                          -np.log(np.clip(1-fake_prob, eps, 1-eps)).sum()) / len(probs)),
        "review_required": bool(pred.all() or not pred.any()),
    }


@independent_metric_rng
def run_binary_set_metric(
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    num_types: int,
    device: torch.device,
    seed: int,
    use_value: bool,
    steps: int,
    batch_size: int,
    encoder_dim: int,
    n_heads: int,
    n_layers: int,
    dropout: float,
    epochs: Optional[int] = None,
    checkpoint_selection: str = "last",
    classifier_lr: float = 1e-3,
) -> dict[str, object]:
    """Evaluate a binary set classifier with optional validation selection.

    ``checkpoint_selection="validation"`` holds out 10% of each outer training
    split and selects the minimum-BCE checkpoint, checked every five epochs
    and at the final epoch. The outer test split is used only after selection.
    This runs the full epoch budget; it is not patience-based early stopping.
    ``last`` retains the original checkpoint-selection policy. RNG is isolated
    per metric seed in both modes. ``classifier_lr`` defaults to 1e-3.
    """
    if checkpoint_selection not in {"last", "validation"}:
        raise ValueError("checkpoint_selection must be last or validation")
    if not np.isfinite(classifier_lr) or classifier_lr <= 0:
        raise ValueError("classifier_lr must be positive and finite")
    if checkpoint_selection == "validation" and (epochs is None or epochs < 1):
        raise ValueError("Validation checkpoint selection requires a positive epoch budget")
    if min(len(real_set["values"]), len(fake_set["values"])) < 2:
        raise ValueError("Classifier needs at least two samples per class for disjoint train/test")
    real_train, real_test = split_indices(len(real_set["values"]), seed=seed)
    fake_train, fake_test = split_indices(len(fake_set["values"]), seed=seed + 1)
    real_validation = fake_validation = np.array([], dtype=np.int64)
    if checkpoint_selection == "validation":
        if min(len(real_train), len(fake_train)) < 2:
            raise ValueError("Nested validation requires at least two outer training samples per class")
        # The outer 20% test split never enters fitting or checkpoint selection.
        rfit, rval = split_indices(len(real_train), seed=seed + 101, test_ratio=.1)
        ffit, fval = split_indices(len(fake_train), seed=seed + 102, test_ratio=.1)
        real_train, real_validation = real_train[rfit], real_train[rval]
        fake_train, fake_validation = fake_train[ffit], fake_train[fval]

    model = SetBinaryClassifier(
        num_types=num_types,
        use_value=use_value,
        d_model=encoder_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=classifier_lr)
    criterion = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed + 17)

    per_class = max(1, batch_size // 2)
    # SETDISCR_MICROBATCH=k (> 1) splits each training batch into k pieces with gradient accumulation, for GPUs that
    # cannot hold a full batch of long records; unset (or 1) is the single pass, unchanged.
    micro = int(os.environ.get("SETDISCR_MICROBATCH", "1"))
    if epochs is not None:
        # Epoch mode: every training record of both classes is visited once per
        # epoch (the shorter class is re-permuted and cycled), instead of
        # `steps` random draws that may never cover the training split.
        iters_per_epoch = int(np.ceil(max(len(real_train), len(fake_train)) / per_class))
        def _epoch_batches():
            r = rng.permutation(real_train)
            f = rng.permutation(fake_train)
            for i in range(iters_per_epoch):
                ri = np.take(r, np.arange(i * per_class, (i + 1) * per_class) % len(r))
                fi = np.take(f, np.arange(i * per_class, (i + 1) * per_class) % len(f))
                yield ri, fi
        batches = (b for _ in range(int(epochs)) for b in _epoch_batches())
    else:
        batches = ((random_choice(rng, real_train, per_class),
                    random_choice(rng, fake_train, per_class)) for _ in range(steps))
    training_losses = []
    validation_history = []
    best_state, best_bce, selected_epoch = None, float("inf"), None
    for update, (real_idx, fake_idx) in enumerate(batches, start=1):
        (rv, rt, rf, rm), (fv, ft, ff, fm) = align_pair_batches(
            slice_set_batch(real_set, real_idx, device),
            slice_set_batch(fake_set, fake_idx, device),
        )
        values = torch.cat([rv, fv], dim=0)
        times = torch.cat([rt, ft], dim=0)
        types = torch.cat([rf, ff], dim=0)
        mask = torch.cat([rm, fm], dim=0)
        labels = torch.cat(
            [
                torch.ones(len(real_idx), device=device),
                torch.zeros(len(fake_idx), device=device),
            ],
            dim=0,
        )

        if micro <= 1:
            logits = model(values, times, types, mask)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite classifier training loss invalidates the metric")
            training_losses.append(float(loss.detach()))
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            # The same update in `micro` pieces of the batch (gradient accumulation): each piece's mean BCE is
            # weighted by its share of the batch, so the summed gradient is the full batch's. Only the dropout
            # draws and the floating-point summation order differ from one pass.
            opt.zero_grad()
            total = 0.0
            for chunk in torch.arange(len(labels), device=device).chunk(micro):
                part = criterion(model(values[chunk], times[chunk], types[chunk], mask[chunk]), labels[chunk])
                if not torch.isfinite(part):
                    raise FloatingPointError("Nonfinite classifier training loss invalidates the metric")
                part = part * (len(chunk) / len(labels))
                part.backward()
                total += float(part.detach())
            training_losses.append(total)
            opt.step()
        if checkpoint_selection == "validation" and update % iters_per_epoch == 0:
            epoch = update // iters_per_epoch
            if epoch % 5 == 0 or epoch == int(epochs):
                # Evaluation has dropout disabled and restores training mode.
                # No outer-test predictions are computed until final selection.
                was_training = model.training
                try:
                    rp = predict_binary_classifier(model, real_set, real_validation, batch_size, device)
                    fp = predict_binary_classifier(model, fake_set, fake_validation, batch_size, device)
                    validation_bce = classifier_prediction_diagnostics(rp, fp)["test_bce"]
                finally:
                    model.train(was_training)
                validation_history.append({"epoch": epoch, "bce": validation_bce})
                if validation_bce < best_bce:
                    best_bce, selected_epoch = validation_bce, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if checkpoint_selection == "validation":
        if best_state is None:
            raise RuntimeError("Validation selection completed without a valid checkpoint")
        model.load_state_dict(best_state)

    real_prob = predict_binary_classifier(model, real_set, real_test, batch_size, device)
    fake_prob = predict_binary_classifier(model, fake_set, fake_test, batch_size, device)
    health = classifier_prediction_diagnostics(real_prob, fake_prob)
    y_score = np.concatenate([real_prob, fake_prob], axis=0)
    y_true = np.concatenate(
        [np.ones_like(real_prob, dtype=np.int64), np.zeros_like(fake_prob, dtype=np.int64)],
        axis=0,
    )
    y_pred = (y_score > 0.5).astype(np.int64)

    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc = float("nan")

    return {
        "score": float(abs(0.5 - acc)),
        "accuracy": float(acc),
        "auc": float(auc),
        "health": health,
        "training": {"steps": len(training_losses), "lr": float(classifier_lr),
                     "checkpoint_selection": checkpoint_selection,
                     "selected_epoch": selected_epoch if checkpoint_selection == "validation" else epochs,
                     "validation_interval_epochs": 5 if checkpoint_selection == "validation" else None,
                     "validation_fraction_of_outer_train": .1 if checkpoint_selection == "validation" else 0.,
                     "validation_history": validation_history,
                     "split_indices": {"real_train": real_train.tolist(), "fake_train": fake_train.tolist(),
                                       "real_validation": real_validation.tolist(), "fake_validation": fake_validation.tolist(),
                                       "real_test": real_test.tolist(), "fake_test": fake_test.tolist()},
                     "loss_first": training_losses[0] if training_losses else None,
                     "loss_last": training_losses[-1] if training_losses else None,
                     "loss_min": min(training_losses) if training_losses else None,
                     "metric_seed": int(seed), "rng_policy": "independent_per_metric"},
    }


def sample_value_mask(
    valid_mask: np.ndarray,
    rng: np.random.Generator,
    mask_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    target_mask = np.zeros_like(valid_mask, dtype=bool)
    visible_mask = valid_mask.copy()

    for sample_idx in range(valid_mask.shape[0]):
        valid_idx = np.flatnonzero(valid_mask[sample_idx])
        if valid_idx.size <= 1:
            continue
        num_mask = max(1, int(round(valid_idx.size * mask_ratio)))
        num_mask = min(num_mask, valid_idx.size - 1)
        chosen = rng.choice(valid_idx, size=num_mask, replace=False)
        target_mask[sample_idx, chosen] = True
        visible_mask[sample_idx, chosen] = False

    return target_mask, visible_mask


def evaluate_imputer_mae(
    model: SetValueImputer,
    set_data: dict[str, np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    seed: int,
    mask_ratio: float,
) -> float:
    rng = np.random.default_rng(seed)
    total_err = 0.0
    total_count = 0

    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            values, times, types, mask = slice_set_batch(set_data, batch_idx, device)
            target_np, visible_np = sample_value_mask(
                set_data["mask"][batch_idx][:, :mask.shape[1]],
                rng,
                mask_ratio=mask_ratio,
            )
            target_mask = torch.from_numpy(target_np).to(device=device, dtype=torch.bool)
            visible_mask = torch.from_numpy(visible_np).to(device=device, dtype=torch.bool)
            if int(target_mask.sum().item()) == 0:
                continue
            pred = model(values, times, types, mask, value_observed_mask=visible_mask)
            err = torch.abs(pred[target_mask] - values[target_mask]).sum().item()
            total_err += err
            total_count += int(target_mask.sum().item())

    if total_count == 0:
        return float("nan")
    return float(total_err / total_count)


@independent_metric_rng
def run_conditional_predictive_metric(
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    num_types: int,
    device: torch.device,
    seed: int,
    steps: int,
    batch_size: int,
    mask_ratio: float,
    encoder_dim: int,
    n_heads: int,
    n_layers: int,
    dropout: float,
    epochs: Optional[int] = None,
) -> dict[str, object]:
    model = SetValueImputer(
        num_types=num_types,
        d_model=encoder_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed + 29)
    train_idx = np.arange(len(fake_set["values"]), dtype=np.int64)
    _, real_test = split_indices(len(real_set["values"]), seed=seed + 2)

    bs = max(1, min(batch_size, len(train_idx)))
    if epochs is not None:
        # epoch mode: every fake training record is visited once per epoch
        iters_per_epoch = int(np.ceil(len(train_idx) / bs))
        batches = (np.take(p, np.arange(i * bs, (i + 1) * bs) % len(p))
                   for _ in range(int(epochs)) for p in [rng.permutation(train_idx)]
                   for i in range(iters_per_epoch))
    else:
        batches = (random_choice(rng, train_idx, bs) for _ in range(steps))
    training_losses = []
    for batch_idx in batches:
        values, times, types, mask = slice_set_batch(fake_set, batch_idx, device)
        target_np, visible_np = sample_value_mask(fake_set["mask"][batch_idx][:, :mask.shape[1]], rng, mask_ratio)
        target_mask = torch.from_numpy(target_np).to(device=device, dtype=torch.bool)
        visible_mask = torch.from_numpy(visible_np).to(device=device, dtype=torch.bool)
        if int(target_mask.sum().item()) == 0:
            continue
        pred = model(values, times, types, mask, value_observed_mask=visible_mask)
        loss = torch.abs(pred[target_mask] - values[target_mask]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite imputer training loss invalidates the metric")
        training_losses.append(float(loss.detach()))
        opt.zero_grad()
        loss.backward()
        opt.step()

    mae = evaluate_imputer_mae(
        model,
        real_set,
        real_test,
        batch_size=batch_size,
        device=device,
        seed=seed + 101,
        mask_ratio=mask_ratio,
    )
    if not np.isfinite(mae):
        raise FloatingPointError("Nonfinite imputation MAE invalidates the metric")
    return {"score": float(mae), "metric_seed": int(seed),
            "rng_policy": "independent_per_metric",
            "real_records_used": int(len(real_test)),
            "fake_training_records": int(len(train_idx)),
            "training": {"steps": len(training_losses), "lr": 1e-3,
                         "loss_first": training_losses[0] if training_losses else None,
                         "loss_last": training_losses[-1] if training_losses else None,
                         "loss_min": min(training_losses) if training_losses else None}}


def compute_kernel_event_correlations(
    event_set: dict[str, np.ndarray],
    num_types: int,
    min_support: int,
    kernel_bandwidth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate feature-pair value correlations directly on irregular event sets.

    For each feature pair (i, j), all within-sample event pairs are softly
    matched by a Gaussian time kernel instead of requiring exact grid
    co-observation:

        w_ab = exp(-0.5 * ((t_a - t_b) / h)^2)

    The returned support is the total kernel weight for each feature pair.
    """
    if kernel_bandwidth <= 0.0:
        raise ValueError(f"kernel_bandwidth must be positive, got {kernel_bandwidth}")

    values = np.asarray(event_set["values"], dtype=np.float64)
    times = np.asarray(event_set["times"], dtype=np.float64)
    types = np.asarray(event_set["types"], dtype=np.int64)
    mask = np.asarray(event_set["mask"], dtype=bool)

    corr = np.full((num_types, num_types), np.nan, dtype=np.float64)
    support = np.zeros((num_types, num_types), dtype=np.float64)

    for left_type in range(num_types):
        for right_type in range(left_type + 1, num_types):
            sw = sx = sy = sxx = syy = sxy = 0.0

            for sample_idx in range(values.shape[0]):
                valid = mask[sample_idx]
                left_idx = np.flatnonzero(valid & (types[sample_idx] == left_type))
                right_idx = np.flatnonzero(valid & (types[sample_idx] == right_type))
                if left_idx.size == 0 or right_idx.size == 0:
                    continue

                left_values = values[sample_idx, left_idx]
                right_values = values[sample_idx, right_idx]
                left_times = times[sample_idx, left_idx]
                right_times = times[sample_idx, right_idx]

                dt = left_times[:, None] - right_times[None, :]
                weights = np.exp(-0.5 * (dt / float(kernel_bandwidth)) ** 2)
                weights = np.where(np.isfinite(weights), weights, 0.0)
                weight_sum = float(weights.sum())
                if weight_sum <= 0.0:
                    continue

                x = left_values[:, None]
                y = right_values[None, :]
                sw += weight_sum
                sx += float((weights * x).sum())
                sy += float((weights * y).sum())
                sxx += float((weights * x * x).sum())
                syy += float((weights * y * y).sum())
                sxy += float((weights * x * y).sum())

            support[left_type, right_type] = support[right_type, left_type] = sw
            if sw < float(min_support):
                continue

            mean_x = sx / sw
            mean_y = sy / sw
            var_x = max(sxx / sw - mean_x * mean_x, 0.0)
            var_y = max(syy / sw - mean_y * mean_y, 0.0)
            if var_x < 1e-12 or var_y < 1e-12:
                continue

            cov_xy = sxy / sw - mean_x * mean_y
            c = float(cov_xy / np.sqrt(var_x * var_y))
            corr[left_type, right_type] = corr[right_type, left_type] = c

    return corr, support


def run_set_correlation_metric(
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    num_types: int,
    min_support: int,
    kernel_bandwidth: float = 0.05,
) -> dict[str, float]:
    real_corr, real_support = compute_kernel_event_correlations(
        real_set,
        num_types=num_types,
        min_support=min_support,
        kernel_bandwidth=kernel_bandwidth,
    )
    fake_corr, fake_support = compute_kernel_event_correlations(
        fake_set,
        num_types=num_types,
        min_support=min_support,
        kernel_bandwidth=kernel_bandwidth,
    )
    # Eligibility is anchored to the common reference, never the generator.
    # Keep the legacy finite intersection score below for traceability; the
    # paper wrapper refuses it as a comparison score if required pairs vanish.
    required = np.triu(np.isfinite(real_corr), k=1)
    missing = required & ~np.isfinite(fake_corr)
    valid = required & np.isfinite(fake_corr)
    coverage = {
        "required_pair_count": int(required.sum()),
        "required_pairs": np.argwhere(required).tolist(),
        "missing_fake_pairs": np.argwhere(missing).tolist(),
        "valid_for_comparison": bool(required.any() and not missing.any()),
    }

    if not valid.any():
        return {
            "score": float("nan"),
            **coverage,
            "num_pairs": 0.0,
            "mean_pair_support": float("nan"),
            "kernel_bandwidth": float(kernel_bandwidth),
        }

    score = float(np.mean(np.abs(real_corr[valid] - fake_corr[valid])))
    num_pairs = float(valid.sum())
    mean_support = float(np.mean(np.minimum(real_support[valid], fake_support[valid])))
    return {
        "score": score,
        **coverage,
        "num_pairs": num_pairs,
        "mean_pair_support": mean_support,
        "kernel_bandwidth": float(kernel_bandwidth),
    }


def _coob_matrix(
    event_set: dict[str, np.ndarray],
    num_types: int,
) -> tuple[np.ndarray, int, np.ndarray, "Counter[tuple[int, ...]]", int]:
    types = np.asarray(event_set["types"], dtype=np.int64)
    mask = np.asarray(event_set["mask"], dtype=bool)
    times = _event_times_for_bucketing(event_set)
    counts = np.zeros((num_types, num_types), dtype=np.float64)
    total_bins = 0
    size_hist = np.zeros(num_types + 1, dtype=np.float64)
    patterns: Counter[tuple[int, ...]] = Counter()

    for sample_idx in range(types.shape[0]):
        buckets: dict[int, set[int]] = {}
        valid_idx = np.flatnonzero(mask[sample_idx])
        for event_idx in valid_idx:
            feat = int(types[sample_idx, event_idx])
            if feat < 0 or feat >= num_types:
                continue
            bucket = int(times[sample_idx, event_idx])
            buckets.setdefault(bucket, set()).add(feat)

        for features in buckets.values():
            if not features:
                continue
            total_bins += 1
            feature_list = sorted(features)
            size_hist[len(feature_list)] += 1.0
            patterns[tuple(feature_list)] += 1
            for left_pos, i in enumerate(feature_list):
                for j in feature_list[left_pos + 1:]:
                    counts[i, j] += 1.0
                    counts[j, i] += 1.0

    if total_bins > 0:
        counts /= float(total_bins)
    return counts, total_bins, size_hist, patterns, int(types.shape[0])


def _format_coob_top_pairs(top_pairs: list[tuple[int, int, float, float, float]]) -> str:
    return "; ".join(
        f"({i},{j}):real={real:.6g},fake={fake:.6g},abs={delta:.6g}"
        for i, j, real, fake, delta in top_pairs
    )


def run_coob_metric(
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    num_types: int,
    time_bin_size: int = 1,
    top_k: int = 5,
    panel_top_k: int = 20,
) -> dict[str, object]:
    real_q = quantize_event_set(real_set, time_bin_size=time_bin_size)
    fake_q = quantize_event_set(fake_set, time_bin_size=time_bin_size)

    real_mat, total_bins_real, real_sizes, real_patterns, n_real = _coob_matrix(
        real_q, num_types=num_types
    )
    fake_mat, total_bins_fake, fake_sizes, fake_patterns, n_fake = _coob_matrix(
        fake_q, num_types=num_types
    )
    if total_bins_real == 0 or total_bins_fake == 0:
        return {
            "score": float("nan"),
            "top_pairs": [],
            "total_bins_real": float(total_bins_real),
            "total_bins_fake": float(total_bins_fake),
            "occasions_per_sample_real": float("nan"),
            "occasions_per_sample_fake": float("nan"),
            "occasion_size_real": float("nan"),
            "occasion_size_fake": float("nan"),
            "occasion_size_tv": float("nan"),
            "occasion_singleton_real": float("nan"),
            "occasion_singleton_fake": float("nan"),
            "panel_topk_corr": float("nan"),
        }

    occ_real = total_bins_real / max(n_real, 1)
    occ_fake = total_bins_fake / max(n_fake, 1)
    size_p = real_sizes / real_sizes.sum()
    size_q = fake_sizes / fake_sizes.sum()
    size_tv = 0.5 * float(np.abs(size_p - size_q).sum())
    sizes = np.arange(num_types + 1, dtype=np.float64)
    mean_size_real = float((size_p * sizes).sum())
    mean_size_fake = float((size_q * sizes).sum())
    singleton_real = float(size_p[1]) if num_types >= 1 else float("nan")
    singleton_fake = float(size_q[1]) if num_types >= 1 else float("nan")

    top_patterns = [pat for pat, _ in real_patterns.most_common(panel_top_k)]
    if len(top_patterns) >= 2:
        pr = np.array([real_patterns[p] / total_bins_real for p in top_patterns])
        pf = np.array([fake_patterns.get(p, 0) / total_bins_fake for p in top_patterns])
        panel_corr = (
            float(np.corrcoef(pr, pf)[0, 1]) if pf.std() > 0 and pr.std() > 0 else 0.0
        )
    else:
        panel_corr = float("nan")

    diff = real_mat - fake_mat
    # The matrix is symmetric: count each unordered feature pair once (upper
    # triangle) instead of twice, which inflated the norm by sqrt(2).
    upper = np.triu(np.ones((num_types, num_types), dtype=bool), k=1)
    score = float(np.sqrt(np.sum(diff[upper] ** 2)))

    pair_rows: list[tuple[int, int, float, float, float]] = []
    for i in range(num_types):
        for j in range(i + 1, num_types):
            delta = float(abs(diff[i, j]))
            pair_rows.append((i, j, float(real_mat[i, j]), float(fake_mat[i, j]), delta))
    pair_rows.sort(key=lambda row: row[4], reverse=True)

    return {
        "score": score,
        "top_pairs": pair_rows[:top_k],
        "total_bins_real": float(total_bins_real),
        "total_bins_fake": float(total_bins_fake),
        "occasions_per_sample_real": float(occ_real),
        "occasions_per_sample_fake": float(occ_fake),
        "occasion_size_real": mean_size_real,
        "occasion_size_fake": mean_size_fake,
        "occasion_size_tv": size_tv,
        "occasion_singleton_real": singleton_real,
        "occasion_singleton_fake": singleton_fake,
        "panel_topk_corr": panel_corr,
    }


def _mean_abs_distance_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Mean pairwise absolute distance E|X - Y| for 1D samples."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size == 0 or y.size == 0:
        return float("nan")

    y_sorted = np.sort(y)
    prefix = np.concatenate([[0.0], np.cumsum(y_sorted)])
    pos = np.searchsorted(y_sorted, x, side="left")
    left = x * pos - prefix[pos]
    right = (prefix[-1] - prefix[pos]) - x * (y_sorted.size - pos)
    return float((left + right).sum() / (x.size * y_sorted.size))


def _energy_distance_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Energy distance for one-dimensional empirical distributions."""
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    cross = _mean_abs_distance_1d(x, y)
    within_x = _mean_abs_distance_1d(x, x)
    within_y = _mean_abs_distance_1d(y, y)
    squared = max(2.0 * cross - within_x - within_y, 0.0)
    return float(np.sqrt(squared))


def _feature_time_gaps(
    event_set: dict[str, np.ndarray],
    num_types: int,
) -> list[np.ndarray]:
    types = np.asarray(event_set["types"], dtype=np.int64)
    mask = np.asarray(event_set["mask"], dtype=bool)
    times = _event_times_for_bucketing(event_set).astype(np.float64)
    gaps: list[list[float]] = [[] for _ in range(num_types)]

    for sample_idx in range(types.shape[0]):
        valid_idx = np.flatnonzero(mask[sample_idx])
        if valid_idx.size < 2:
            continue
        for feat in range(num_types):
            feat_idx = valid_idx[types[sample_idx, valid_idx] == feat]
            if feat_idx.size < 2:
                continue
            feat_times = np.sort(times[sample_idx, feat_idx], kind="mergesort")
            dt = np.diff(feat_times)
            dt = dt[dt > 0]
            if dt.size:
                gaps[feat].extend(np.log1p(dt).tolist())

    return [np.asarray(feature_gaps, dtype=np.float64) for feature_gaps in gaps]


def run_time_gap_metric(
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    num_types: int,
    min_gaps: int = 32,
) -> dict[str, float]:
    """Compare per-feature event gap distributions. Lower is better."""
    real_gaps = _feature_time_gaps(real_set, num_types=num_types)
    fake_gaps = _feature_time_gaps(fake_set, num_types=num_types)
    required = [f for f in range(num_types) if real_gaps[f].size >= min_gaps]
    missing = [f for f in required if fake_gaps[f].size < min_gaps]
    coverage = {
        "required_features": required, "missing_fake_features": missing,
        "real_gap_counts": [int(v.size) for v in real_gaps],
        "fake_gap_counts": [int(v.size) for v in fake_gaps],
        "valid_for_comparison": bool(required and not missing),
    }

    scores = []
    for feat in range(num_types):
        if real_gaps[feat].size < min_gaps or fake_gaps[feat].size < min_gaps:
            continue
        scores.append(_energy_distance_1d(real_gaps[feat], fake_gaps[feat]))

    if not scores:
        return {"score": float("nan"), **coverage}
    return {"score": float(np.mean(scores)), **coverage}


def _temporal_neighbor_counts(
    event_set: dict[str, np.ndarray],
    radii: tuple[int, ...],
) -> list[np.ndarray]:
    mask = np.asarray(event_set["mask"], dtype=bool)
    times = _event_times_for_bucketing(event_set).astype(np.float64)
    counts: list[list[float]] = [[] for _ in radii]

    for sample_idx in range(times.shape[0]):
        valid_idx = np.flatnonzero(mask[sample_idx])
        if valid_idx.size == 0:
            continue
        sample_times = np.sort(times[sample_idx, valid_idx], kind="mergesort")
        for radius_idx, radius in enumerate(radii):
            left = np.searchsorted(sample_times, sample_times - radius, side="left")
            right = np.searchsorted(sample_times, sample_times + radius, side="right")
            local_counts = right - left - 1
            counts[radius_idx].extend(np.log1p(local_counts).astype(np.float64).tolist())

    return [np.asarray(radius_counts, dtype=np.float64) for radius_counts in counts]


def run_temporal_neighborhood_metric(
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    radii: tuple[int, ...] = (1, 5, 15, 60),
    min_events: int = 32,
) -> dict[str, float]:
    """Compare local temporal event-density distributions. Lower is better."""
    real_counts = _temporal_neighbor_counts(real_set, radii=radii)
    fake_counts = _temporal_neighbor_counts(fake_set, radii=radii)

    scores = []
    for real_radius_counts, fake_radius_counts in zip(real_counts, fake_counts):
        if real_radius_counts.size < min_events or fake_radius_counts.size < min_events:
            continue
        scores.append(_energy_distance_1d(real_radius_counts, fake_radius_counts))

    if not scores:
        return {"score": float("nan")}
    return {"score": float(np.mean(scores))}


def _feature_slopes(
    event_set: dict[str, np.ndarray],
    num_types: int,
    absolute: bool = True,
) -> list[np.ndarray]:
    values = np.asarray(event_set["values"], dtype=np.float64)
    types = np.asarray(event_set["types"], dtype=np.int64)
    mask = np.asarray(event_set["mask"], dtype=bool)
    times = _event_times_for_bucketing(event_set).astype(np.float64)
    slopes: list[list[float]] = [[] for _ in range(num_types)]

    for sample_idx in range(values.shape[0]):
        valid_idx = np.flatnonzero(mask[sample_idx])
        if valid_idx.size < 2:
            continue
        for feat in range(num_types):
            feat_idx = valid_idx[types[sample_idx, valid_idx] == feat]
            if feat_idx.size < 2:
                continue
            order = np.argsort(times[sample_idx, feat_idx], kind="mergesort")
            feat_idx = feat_idx[order]
            feat_times = times[sample_idx, feat_idx]
            feat_values = values[sample_idx, feat_idx]
            dt = np.diff(feat_times)
            valid_dt = dt > 0
            if not valid_dt.any():
                continue
            dv = np.diff(feat_values)[valid_dt]
            if absolute:
                dv = np.abs(dv)
            slopes[feat].extend((dv / dt[valid_dt]).tolist())

    return [np.asarray(feature_slopes, dtype=np.float64) for feature_slopes in slopes]


def run_feature_persistence_metric(
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    num_types: int,
    min_transitions: int = 32,
) -> dict[str, float]:
    """Compare per-feature value-change-rate distributions. Lower is better."""
    real_slopes = _feature_slopes(real_set, num_types=num_types)
    fake_slopes = _feature_slopes(fake_set, num_types=num_types)

    required = [f for f in range(num_types) if real_slopes[f].size >= min_transitions]
    missing = [f for f in required if fake_slopes[f].size < min_transitions]
    coverage = {
        "required_features": required,
        "missing_fake_features": missing,
        "valid_for_comparison": bool(required and not missing),
        "real_transition_counts": [int(v.size) for v in real_slopes],
        "fake_transition_counts": [int(v.size) for v in fake_slopes],
    }
    scores = []
    for feat in range(num_types):
        if real_slopes[feat].size < min_transitions or fake_slopes[feat].size < min_transitions:
            continue
        scores.append(_energy_distance_1d(real_slopes[feat], fake_slopes[feat]))

    if not scores:
        return {"score": float("nan"), **coverage}
    return {"score": float(np.mean(scores)), **coverage}


def run_value_local_metric(
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    num_types: int,
    min_transitions: int = 32,
) -> dict[str, float]:
    """Compare signed local value-rate distributions. Lower is better."""
    real_slopes = _feature_slopes(real_set, num_types=num_types, absolute=False)
    fake_slopes = _feature_slopes(fake_set, num_types=num_types, absolute=False)

    required = [f for f in range(num_types) if real_slopes[f].size >= min_transitions]
    missing = [f for f in required if fake_slopes[f].size < min_transitions]
    coverage = {
        "required_features": required,
        "missing_fake_features": missing,
        "valid_for_comparison": bool(required and not missing),
        "real_transition_counts": [int(v.size) for v in real_slopes],
        "fake_transition_counts": [int(v.size) for v in fake_slopes],
    }
    scores = []
    for feat in range(num_types):
        if real_slopes[feat].size < min_transitions or fake_slopes[feat].size < min_transitions:
            continue
        scores.append(_energy_distance_1d(real_slopes[feat], fake_slopes[feat]))

    if not scores:
        return {"score": float("nan"), **coverage}
    return {"score": float(np.mean(scores)), **coverage}


def apply_event_dropout(
    mask: np.ndarray,
    rng: np.random.Generator,
    drop_prob: float,
) -> np.ndarray:
    dropped = mask.copy()
    for sample_idx in range(mask.shape[0]):
        valid_idx = np.flatnonzero(mask[sample_idx])
        if valid_idx.size <= 1:
            continue
        drop_flags = rng.random(valid_idx.size) < drop_prob
        if drop_flags.all():
            drop_flags[rng.integers(valid_idx.size)] = False
        dropped[sample_idx, valid_idx[drop_flags]] = False
    return dropped


def encode_set_embeddings(
    encoder: SetMetricEncoder,
    set_data: dict[str, np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    all_embeddings = []
    encoder.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            values, times, types, mask = slice_set_batch(set_data, batch_idx, device)
            emb = encoder(values, times, types, mask)
            all_embeddings.append(emb.cpu().numpy())
    if not all_embeddings:
        return np.zeros((0, encoder.norm.normalized_shape[0]), dtype=np.float32)
    return np.concatenate(all_embeddings, axis=0)


def run_set_fid_metric(
    train_set: dict[str, np.ndarray],
    real_set: dict[str, np.ndarray],
    fake_set: dict[str, np.ndarray],
    num_types: int,
    device: torch.device,
    seed: int,
    steps: int,
    batch_size: int,
    encoder_dim: int,
    n_heads: int,
    n_layers: int,
    dropout: float,
    drop_prob: float,
    type_drop_prob: float = 0.3,
    value_drop_prob: float = 0.3,
    epochs: Optional[int] = None,
) -> dict[str, float]:
    model = SetContrastiveModel(
        num_types=num_types,
        d_model=encoder_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed + 41)
    train_idx = np.arange(len(train_set["values"]), dtype=np.int64)

    bs = max(2, min(batch_size, len(train_idx)))
    if epochs is not None:
        # epoch mode: every training record is visited once per epoch
        iters_per_epoch = int(np.ceil(len(train_idx) / bs))
        batches = (np.take(p, np.arange(i * bs, (i + 1) * bs) % len(p))
                   for _ in range(int(epochs)) for p in [rng.permutation(train_idx)]
                   for i in range(iters_per_epoch))
    else:
        batches = (random_choice(rng, train_idx, bs) for _ in range(steps))
    for batch_idx in batches:
        values, times, types, mask = slice_set_batch(train_set, batch_idx, device)
        view1_np = apply_event_dropout(train_set["mask"][batch_idx], rng, drop_prob=drop_prob)
        view2_np = apply_event_dropout(train_set["mask"][batch_idx], rng, drop_prob=drop_prob)
        view1 = torch.from_numpy(view1_np).to(device=device, dtype=torch.bool)
        view2 = torch.from_numpy(view2_np).to(device=device, dtype=torch.bool)
        # Event dropout alone leaves the per-sample feature-type composition
        # intact, and that composition alone separates samples — so the encoder
        # took it as a shortcut and stopped reading the other two channels.
        # Ablating types moved the score 90-92%, ablating times only 3-7%, so
        # "Set-FID" was really a feature-composition metric. Masking types and
        # values in each view removes the shortcut; after this all three
        # channels move the score (types 50-83%, times 39-78%, values 16-19%).
        tmask1 = torch.rand(types.shape, device=device) >= type_drop_prob
        tmask2 = torch.rand(types.shape, device=device) >= type_drop_prob
        vmask1 = torch.rand(values.shape, device=device) >= value_drop_prob
        vmask2 = torch.rand(values.shape, device=device) >= value_drop_prob
        # Two full-batch views of up-to-672-event sets keep two activation
        # graphs alive at once; recompute them in backward (activation
        # checkpointing, RNG state preserved so dropout is identical) instead of
        # holding both -- the only way batch 256 fits a 24 GB card.
        from torch.utils.checkpoint import checkpoint as _ckpt
        z1, _ = _ckpt(model, values, times, types, view1,
                      value_observed_mask=vmask1, type_observed_mask=tmask1,
                      use_reentrant=False, preserve_rng_state=True)
        z2, _ = _ckpt(model, values, times, types, view2,
                      value_observed_mask=vmask2, type_observed_mask=tmask2,
                      use_reentrant=False, preserve_rng_state=True)
        loss = nt_xent_loss(z1, z2)
        opt.zero_grad()
        loss.backward()
        opt.step()

    real_idx = np.arange(len(real_set["values"]), dtype=np.int64)
    fake_idx = np.arange(len(fake_set["values"]), dtype=np.int64)
    real_emb = encode_set_embeddings(model.encoder, real_set, real_idx, batch_size, device)
    fake_emb = encode_set_embeddings(model.encoder, fake_set, fake_idx, batch_size, device)
    score = calculate_fid(real_emb, fake_emb)
    return {"score": float(score)}


def evaluate_set_metrics(
    train_grid: np.ndarray,
    real_grid: np.ndarray,
    fake_grid: np.ndarray,
    device: torch.device,
    seed: int = 12345,
    max_eval_samples: Optional[int] = 2000,
    change_quantile: float = 0.10,
    change_eps: float = 1e-6,
    max_events: int = 512,
    min_support: int = 32,
    encoder_dim: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    dropout: float = 0.1,
    batch_size: int = 64,
    classifier_steps: int = 300,
    classifier_epochs: Optional[int] = None,
    metric_epochs: Optional[int] = None,
    predictor_steps: int = 300,
    contrastive_steps: int = 300,
    cps_mask_ratio: float = 0.2,
    sfid_drop_prob: float = 0.3,
    sfid_type_drop_prob: float = 0.3,
    sfid_value_drop_prob: float = 0.3,
    max_train_samples: int = 4096,
    set_corr_kernel_bandwidth: float = 0.05,
    coob_time_bin_size: int = 1,
    coob_top_k: int = 5,
    real_event_set: Optional[dict[str, np.ndarray]] = None,
    fake_event_set: Optional[dict[str, np.ndarray]] = None,
    train_obs_mask: Optional[np.ndarray] = None,
    include_set_fid: bool = False,
) -> dict[str, object]:
    """Evaluate the set suite; Set-FID is excluded unless explicitly requested.

    The opt-in is retained only for reproduction of historical evaluations.
    Existing contrastive/sfid options have no effect with the default.
    """
    train_grid = np.asarray(train_grid, dtype=np.float32)
    real_grid = np.asarray(real_grid, dtype=np.float32)
    fake_grid = np.asarray(fake_grid, dtype=np.float32)

    real_grid, fake_grid, real_idx, fake_idx = maybe_downsample_pair_with_indices(
        real_grid,
        fake_grid,
        max_samples=max_eval_samples,
        seed=seed,
    )
    if train_obs_mask is None:
        raise ValueError(
            "evaluate_set_metrics needs train_obs_mask; see the message below "
            "about real_event_set/fake_event_set."
        )
    train_grid, train_keep = maybe_downsample_single_with_indices(
        train_grid, max_train_samples, seed=seed + 7
    )
    train_set = eventize_grid_with_mask(
        train_grid, np.asarray(train_obs_mask)[train_keep], max_events=max_events
    )
    if real_event_set is None or fake_event_set is None:
        raise ValueError(
            "evaluate_set_metrics needs real_event_set and fake_event_set. "
            "Deriving them from value changes measures the two sides with "
            "different definitions of 'observed': the real side loses every "
            "re-measurement that repeats a value (10% of eICU observations), "
            "while the fake side comes from the model's own event list. "
            "Pass the dataset's obs_mask through eventize_grid_with_mask."
        )
    real_set = index_event_set(real_event_set, real_idx)
    fake_set = index_event_set(fake_event_set, fake_idx)

    num_types = int(train_grid.shape[-1])

    sds = run_binary_set_metric(
        real_set,
        fake_set,
        num_types=num_types,
        device=device,
        seed=seed,
        use_value=True,
        steps=classifier_steps,
        epochs=classifier_epochs or metric_epochs,
        batch_size=batch_size,
        encoder_dim=encoder_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    )
    pfs = run_binary_set_metric(
        real_set,
        fake_set,
        num_types=num_types,
        device=device,
        seed=seed + 3,
        use_value=False,
        steps=classifier_steps,
        epochs=classifier_epochs or metric_epochs,
        batch_size=batch_size,
        encoder_dim=encoder_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    )
    cps = run_conditional_predictive_metric(
        real_set,
        fake_set,
        num_types=num_types,
        device=device,
        seed=seed + 5,
        steps=predictor_steps,
        epochs=metric_epochs,
        batch_size=batch_size,
        mask_ratio=cps_mask_ratio,
        encoder_dim=encoder_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    )
    scs = run_set_correlation_metric(
        real_set,
        fake_set,
        num_types=num_types,
        min_support=min_support,
        kernel_bandwidth=set_corr_kernel_bandwidth,
    )
    coob = run_coob_metric(
        real_set,
        fake_set,
        num_types=num_types,
        time_bin_size=coob_time_bin_size,
        top_k=coob_top_k,
    )
    feature_persistence = run_feature_persistence_metric(
        real_set,
        fake_set,
        num_types=num_types,
        min_transitions=min_support,
    )
    time_gap = run_time_gap_metric(
        real_set,
        fake_set,
        num_types=num_types,
        min_gaps=min_support,
    )
    temporal_neighborhood = run_temporal_neighborhood_metric(
        real_set,
        fake_set,
        min_events=min_support,
    )
    value_local = run_value_local_metric(
        real_set,
        fake_set,
        num_types=num_types,
        min_transitions=min_support,
    )
    sfid = None
    if include_set_fid:
        sfid = run_set_fid_metric(
            train_set,
            real_set,
            fake_set,
            num_types=num_types,
            device=device,
            seed=seed + 11,
            steps=contrastive_steps,
            epochs=metric_epochs,
            batch_size=batch_size,
            encoder_dim=encoder_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            drop_prob=sfid_drop_prob,
            type_drop_prob=sfid_type_drop_prob,
            value_drop_prob=sfid_value_drop_prob,
        )

    return {
        "Evaluation-Revision": EVALUATION_REVISION,
        "Direct-Metric-Diagnostics": {
            "Set-Correlational": scs, "Feature-Persistence": feature_persistence,
            "Value-Local": value_local, "Time-Gap": time_gap,
            "legacy_scores_are_diagnostic_only": True,
        },
        "Learned-Metric-Diagnostics": {
            "set_discriminative": sds, "pattern_fidelity": pfs,
            "conditional_predictive": cps,
        },
        "Set-Discriminative": float(sds["score"]),
        "Set-Discriminative-Acc": float(sds["accuracy"]),
        "Set-Discriminative-AUC": float(sds["auc"]),
        "Pattern-Fidelity": float(pfs["score"]),
        "Pattern-Fidelity-Acc": float(pfs["accuracy"]),
        "Pattern-Fidelity-AUC": float(pfs["auc"]),
        "Conditional-Predictive": float(cps["score"]),
        "Set-Correlational": comparable_metric_score(scs),
        "Set-Correlational-NumPairs": float(scs["num_pairs"]),
        "Set-Correlational-MeanSupport": float(scs.get("mean_pair_support", float("nan"))),
        "Set-Correlational-KernelBandwidth": float(scs.get("kernel_bandwidth", float("nan"))),
        "CoOb": float(coob["score"]),
        "CoOb-TopPairs": _format_coob_top_pairs(coob["top_pairs"]),
        "CoOb-TotalBinsReal": float(coob["total_bins_real"]),
        "CoOb-TotalBinsFake": float(coob["total_bins_fake"]),
        "CoOb-TimeBinSize": float(coob_time_bin_size),
        "Occasions-Per-Sample-Real": float(coob["occasions_per_sample_real"]),
        "Occasions-Per-Sample-Fake": float(coob["occasions_per_sample_fake"]),
        "Occasion-Size-Real": float(coob["occasion_size_real"]),
        "Occasion-Size-Fake": float(coob["occasion_size_fake"]),
        "Occasion-Size-TV": float(coob["occasion_size_tv"]),
        "Occasion-Singleton-Real": float(coob["occasion_singleton_real"]),
        "Occasion-Singleton-Fake": float(coob["occasion_singleton_fake"]),
        "Panel-TopK-Corr": float(coob["panel_topk_corr"]),
        "Feature-Persistence": comparable_metric_score(feature_persistence),
        "Time-Gap": comparable_metric_score(time_gap),
        "Temporal-Neighborhood": comparable_metric_score(temporal_neighborhood),
        "Value-Local": comparable_metric_score(value_local),
        **({"Set-FID": float(sfid["score"])} if sfid is not None else {}),
        "Canonical-MeanEvents-Train": float(train_set["counts"].mean()),
        "Canonical-MeanEvents-Real": float(real_set["counts"].mean()),
        "Canonical-MeanEvents-Fake": float(fake_set["counts"].mean()),
        # counts, not mask.shape[1]: the second axis is the padded array width,
        # which for the real side is just the max_events cap and for the fake
        # side is whatever the sampler happened to emit.
        "Canonical-MaxEvents-Real": float(real_set["counts"].max()),
        "Canonical-MaxEvents-Fake": float(fake_set["counts"].max()),
    }
