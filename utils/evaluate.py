import json
import os
import argparse
import logging

import numpy as np
import pandas as pd
import torch

from utils.io_utils import load_yaml_config, instantiate_from_config, seed_everything
from utils.mlflow_utils import (
    MLFLOW_AVAILABLE,
    infer_eval_metrics_log_step,
    log_artifact_safe,
    log_metrics_safe,
    set_tags_safe,
    setup_or_resume_mlflow,
)
from utils.discriminative_metric import discriminative_score_metrics
from utils.predictive_metric import predictive_score_metrics
from utils.context_fid import Context_FID
from utils.cross_correlation import CrossCorrelLoss
from utils.set_metrics import evaluate_set_metrics, eventize_grid_with_mask
from utils.visualize import visualize_time_series_sample, visualize_dataset_sample


DATASET_COLUMNS = ["Sines", "Stocks", "ETTh", "MuJoCo", "Energy", "fMRI"]
DATASET_NAME_MAP = {name.lower(): name for name in DATASET_COLUMNS}
# Custom set-style (sparse-event) datasets follow the eicu evaluation path
# (single-row Table-1 dataframe, no fixed DATASET_COLUMNS slot). Without
# this, normalize_dataset_name() raises on activity / mimic3 / mimic4 / p12.
SET_STYLE_DATASETS = {"eicu", "activity", "mimic3", "mimic4", "p12"}
EICU_METRIC_COLUMNS = [
    ("Discriminative", "Discriminative ↓"),
    ("Predictive", "Predictive ↓"),
    ("Context-FID", "Context-FID ↓"),
    ("Correlational", "Correlational ↓")
]


def normalize_dataset_name(name: str) -> str:
    key = name.strip().lower()
    if key not in DATASET_NAME_MAP:
        raise ValueError(
            f"Unknown dataset_name '{name}'. Choose from: {', '.join(DATASET_COLUMNS)}"
        )
    return DATASET_NAME_MAP[key]


def _mlflow_metric_key(metric_name: str) -> str:
    cleaned = metric_name.strip().lower().replace(" ", "_").replace("-", "_")
    cleaned = cleaned.replace("/", "_")
    return f"eval/{cleaned}"


def maybe_downsample(real_data: np.ndarray, fake_data: np.ndarray, max_samples: int, seed: int = 42):
    if max_samples is None or len(real_data) <= max_samples:
        return real_data, fake_data
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(real_data), size=max_samples, replace=False)
    return real_data[idx], fake_data[idx]


def to_hourly(grid: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """(N, T, F) minute grid -> (N, T//60, F): mean of the observed cells in each
    60-min block, 0 where the block has none (same rule as solver._1hour and
    scripts/build_hourly_cache.py). ``mask`` None: nonzero = observed (the
    0-sentinel convention of generated grids). Grids with T not a multiple of
    60 (Activity ticks, already-hourly baselines) are returned unchanged."""
    N, T, F = grid.shape
    if T < 60 or T % 60:
        return grid
    m = (grid != 0) if mask is None else (np.asarray(mask) > 0)
    blk = grid.reshape(N, T // 60, 60, F); mblk = m.reshape(N, T // 60, 60, F)
    cnt = mblk.sum(axis=2)
    return np.where(cnt > 0, (blk * mblk).sum(axis=2) / np.maximum(cnt, 1), 0.0).astype(grid.dtype)


def _load_sample_perf(fake_data_path: str) -> dict[str, float]:
    """Inference cost written by Trainer.sample beside the generated samples."""
    sample_dir = os.path.dirname(fake_data_path)
    base = os.path.basename(fake_data_path)
    for suffix in ("_1min.npy", "_1hour.npy"):
        if base.endswith(suffix):
            path = os.path.join(sample_dir, base[: -len(suffix)] + "_perf.json")
            if os.path.exists(path):
                with open(path) as fh:
                    return json.load(fh)
    return {}


def _resolve_sibling_set_path(fake_data_path: str) -> str | None:
    sample_dir = os.path.dirname(fake_data_path)
    base = os.path.basename(fake_data_path)
    for suffix in ("_1min.npy", "_1hour.npy"):
        if base.endswith(suffix):
            candidate = os.path.join(sample_dir, base[: -len(suffix)] + "_set_norm.npy")
            return candidate if os.path.exists(candidate) else None
    return None


def _set_array_to_metric_dict(set_arr: np.ndarray, var_num: int, window: int,
                              event_mask: np.ndarray | None = None,
                              time_convention: str = "standardized_index_ddof1") -> dict[str, np.ndarray]:
    """Decode explicit saved-set coordinates without inferring units or masks.

    Main's ``_set_norm.npy`` uses sample-standardized grid indices. External
    unit-interval arrays must opt in explicitly. Both conventions are decoded
    onto the same grid used by real observations; padded coordinates are ignored.
    """
    set_arr = np.asarray(set_arr)
    if set_arr.ndim != 3 or set_arr.shape[-1] != 3:
        raise ValueError(f"Expected set array with shape (B,N,3), got {set_arr.shape}")
    if int(window) < 2 or int(var_num) < 1:
        raise ValueError("Set coordinates require window >= 2 and at least one feature")
    if event_mask is None:
        raise ValueError("Set metrics require an explicit event mask; zero-valued observations are valid")
    mask = np.asarray(event_mask, dtype=bool)
    if mask.shape != set_arr.shape[:2]:
        raise ValueError(f"event_mask {mask.shape} does not match set {set_arr.shape[:2]}")
    live = np.asarray(set_arr[mask], dtype=np.float64)
    if not np.isfinite(live).all():
        raise ValueError("Observed set coordinates must be finite")
    feature = np.rint(live[:, 1])
    if (np.any(feature < 0) or np.any(feature >= var_num)
            or not np.allclose(feature, live[:, 1], rtol=0, atol=1e-5)):
        raise ValueError("Observed feature identifiers must be integers within the configured support")
    if time_convention == "standardized_index_ddof1":
        ticks = np.arange(int(window), dtype=np.float64)
        index = np.rint(live[:, 2] * ticks.std(ddof=1) + ticks.mean())
    elif time_convention == "unit_interval":
        if np.any((live[:, 2] < -1e-6) | (live[:, 2] > 1 + 1e-6)):
            raise ValueError("Unit-interval event times must lie in [0, 1]")
        index = np.rint(live[:, 2] * (int(window) - 1))
    else:
        raise ValueError(f"Unsupported explicit time convention: {time_convention}")
    index = np.clip(index, 0, int(window) - 1).astype(np.int64)
    values = np.zeros(mask.shape, dtype=np.float32)
    types = np.zeros(mask.shape, dtype=np.int64)
    time_index = np.zeros(mask.shape, dtype=np.int64)
    values[mask], types[mask], time_index[mask] = live[:, 0], feature.astype(np.int64), index
    return {
        "values": values,
        "times": (time_index / float(int(window) - 1)).astype(np.float32),
        "time_index": time_index, "types": types,
        "mask": mask, "counts": mask.sum(axis=1).astype(np.int64),
    }


def _cross_correl_mean(x: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """cacf_torch(x, max_lag=1).mean(0)[0], computed in sample chunks.

    Numerically identical to the CrossCorrelLoss path: the (0, 1) normalisation
    is done once over the whole tensor, then only the (b, T, P) product is
    materialised per chunk. mimic3 (N=5000, T=2880, F=32) needs ~30GB in one
    shot and gets the process killed.
    """
    num_features = x.shape[2]
    ind = torch.tril_indices(num_features, num_features)
    x = (x - x.mean((0, 1), keepdim=True)) / x.std((0, 1), keepdim=True)

    acc = torch.zeros(ind.shape[1], dtype=torch.float64)
    for start in range(0, x.shape[0], chunk):
        block = x[start:start + chunk]
        prod = block[..., ind[0]] * block[..., ind[1]]
        acc += prod.mean(1).sum(0).double()
    return (acc / x.shape[0]).float()


def compute_correlational_score(real_data: np.ndarray, fake_data: np.ndarray, device: torch.device) -> float:
    # CrossCorrelLoss expands to (N, T, F*(F+1)/2) and OOMs on large datasets; run
    # the same computation on CPU in chunks.
    real_tensor = torch.tensor(real_data, dtype=torch.float32, device="cpu")
    fake_tensor = torch.tensor(fake_data, dtype=torch.float32, device="cpu")

    real_cc = _cross_correl_mean(real_tensor)
    fake_cc = _cross_correl_mean(fake_tensor)
    score = ((fake_cc - real_cc).abs().sum() / 10.0).item()
    return float(score)


def evaluate(
    config,
    fake_data_path,
    save_dir,
    dataset_name='eicu',
    max_eval_samples=5000,
    visualize=False,
    num_vis_samples=3,
    gpu=0,
    seed=None,
    set_metrics=True,
    set_metric_options=None,
    metric_epochs=100,
    mlflow_log_step=None,
    csv_tag="",
):
    """
    Evaluate generated samples against real data.
    
    Args:
        config: Configuration dictionary
        fake_data_path: Path to generated npy file
        save_dir: Directory to save evaluation results
        dataset_name: Name of the dataset (default: 'eicu')
        max_eval_samples: Maximum number of samples to use per metric
        visualize: Whether to generate visualizations
        num_vis_samples: Number of samples to visualize
        gpu: GPU device ID
        mlflow_log_step: Step for eval/* MLflow metrics (None: infer from env, checkpoint, default)

    Returns:
        dict: Dictionary containing evaluation results
    """
    # MLflow login disabled.
    # if MLFLOW_AVAILABLE:
    #     setup_or_resume_mlflow(
    #         tags={
    #             "evaluation_dataset": dataset_name,
    #             "fake_data_path": os.path.abspath(fake_data_path),
    #         }
    #     )

    # Run post-hoc metrics on GPU (determinism should still hold as much as possible).
    if gpu is not None and torch.cuda.is_available():
        torch.cuda.set_device(gpu)
        device = torch.device(f"cuda:{gpu}")
    else:
        device = torch.device("cpu")

    dataset_name = dataset_name.strip()
    is_eicu = dataset_name.lower() == 'eicu'
    is_set_style = dataset_name.lower() in SET_STYLE_DATASETS
    dataset_column = None if is_set_style else normalize_dataset_name(dataset_name)

    # Train dataset: used to get the same scaler as in training/sampling (fake was unnormalized with train scaler)
    train_cfg = config["dataloader"]["train_dataset"].copy()
    train_cfg.setdefault("params", {})
    train_cfg["params"] = {**train_cfg["params"], "output_dir": save_dir}
    train_dataset = instantiate_from_config(train_cfg)

    # Real data: use test_dataset; we will convert it to train z-space for fair comparison
    test_cfg = config["dataloader"]["test_dataset"].copy()
    test_cfg.setdefault("params", {})
    test_cfg["params"] = {**test_cfg["params"], "output_dir": save_dir}
    test_dataset = instantiate_from_config(test_cfg)
    real_data = np.asarray(test_dataset.samples)

    print(f"Loading fake data from {fake_data_path}")
    fake_data = np.load(fake_data_path)
    print(f"Loaded fake data (train-raw scale) - Mean: {fake_data.mean():.4f}, Std: {fake_data.std():.4f}, Min: {fake_data.min():.4f}, Max: {fake_data.max():.4f}")

    T_real, T_fake = real_data.shape[1], fake_data.shape[1]
    print(f"T_real: {T_real=}, T_fake: {T_fake=}")

    F_fake = fake_data.shape[-1]
    F_real = test_dataset.var_num
    if set_metrics:
        if F_fake != F_real:
            raise ValueError(f"Set evaluation requires identical feature support, got fake {F_fake} and real {F_real}")
        observed = getattr(test_dataset, "obs_mask", None)
        if observed is None or np.asarray(observed).shape != real_data.shape:
            raise ValueError("Set evaluation requires the real dataset's explicit observation mask with matching shape")
        if getattr(train_dataset, "obs_mask", None) is None:
            raise ValueError("Set evaluation requires the training dataset's explicit observation mask")
        native_path = _resolve_sibling_set_path(fake_data_path)
        if native_path is None:
            raise ValueError("Set evaluation requires saved native events alongside the generated grid")
        native_mask_path = native_path[: -len("_set_norm.npy")] + "_set_mask.npy"
        if not os.path.exists(native_mask_path):
            raise ValueError("Set evaluation requires the generated events' explicit _set_mask.npy")
    if F_fake != F_real:
        print(f"Aligned feature dim: will slice real to {F_fake} features (fake has {F_fake}, test_dataset has {F_real})")

    # Put both real and fake in the same space: train z-space (scaler used at training/sampling)
    # Real: test z-space -> test raw (inverse) -> train z-space (transform with train scaler)
    real_flat = real_data.reshape(-1, F_real)
    real_raw = test_dataset.scaler.inverse_transform(real_flat)
    real_data = train_dataset.scaler.transform(real_raw).reshape(real_data.shape)
    # The scaler round-trip does not preserve the missing sentinel: an
    # unobserved cell (0 in test z-space) inverse-transforms to test_mean and
    # re-transforms to (test_mean - train_mean)/train_scale, up to ~0.02 on
    # eICU. Fake grids go through train_dataset.normalize() and keep missing
    # cells at exactly 0, so without this the dense-grid metrics compare
    # "real with a per-feature constant background" against "fake with 0"
    # in 99% of cells. Set-native metrics read only masked cells and are
    # unaffected.
    _missing = getattr(test_dataset, "obs_mask", None)
    if _missing is not None and np.asarray(_missing).shape == real_data.shape:
        real_data = np.where(np.asarray(_missing) > 0, real_data, 0.0)
    else:
        real_data = np.where(real_flat.reshape(real_data.shape) == 0, 0.0, real_data)
    if F_fake != F_real:
        real_data = real_data[:, :, :F_fake]
    # Native metrics compare unmodified train-z observations on both sides.
    # Retain the historical symmetric clipping only for the dense-grid metrics.
    real_event_values = real_data
    if set_metrics and not np.isfinite(real_event_values[np.asarray(observed, dtype=bool)]).all():
        raise ValueError("Observed real values must be finite")
    real_data = np.clip(real_data, -20.0, 20.0).astype(np.float32)
    print(f"Real data (train z-space) - Mean: {real_data.mean():.4f}, Std: {real_data.std():.4f}, Min: {real_data.min():.4f}, Max: {real_data.max():.4f}")

    # The native set uses the explicit observation mask and unclipped values.
    real_event_set = None
    _real_mask = getattr(test_dataset, "obs_mask", None)
    if _real_mask is not None:
        _real_mask = np.asarray(_real_mask)
        if F_fake != F_real:
            _real_mask = _real_mask[:, :, :F_fake]
        if _real_mask.shape == real_data.shape:
            real_event_set = eventize_grid_with_mask(
                real_event_values, _real_mask,
                max_events=(set_metric_options or {}).get("max_events", 512),
            )
            print(f"Real set from dataset mask - avg events/sample="
                  f"{real_event_set['counts'].mean():.1f}")
        else:
            print(f"obs_mask {_real_mask.shape} does not match real_data "
                  f"{real_data.shape}; falling back to change detection")

    # Fake: saved in train raw scale (solver unnormalized with train dataset) -> train z-space
    if fake_data.shape[1] == train_dataset.window and F_fake == train_dataset.var_num:
        fake_data = train_dataset.normalize(fake_data)
    else:
        orig_shape = fake_data.shape
        flat = fake_data.reshape(-1, F_fake)
        mean = train_dataset.scaler.mean_[:F_fake]
        scale = train_dataset.scaler.scale_[:F_fake]
        fake_flat = (flat - mean) / (scale + 1e-12)
        # keep the 0 = unobserved sentinel, as normalize() does on the other branch
        _grid_mask_path = fake_data_path[: -len("_1min.npy")] + "_1min_mask.npy" if fake_data_path.endswith("_1min.npy") else None
        if _grid_mask_path and os.path.exists(_grid_mask_path):
            # explicit dense observation mask written by the sampler: an observed 0 stays observed
            fake_flat = np.where(np.load(_grid_mask_path).reshape(flat.shape), fake_flat, 0.0)
        else:
            fake_flat = np.where(flat == 0, 0.0, fake_flat)
        fake_data = fake_flat.reshape(orig_shape)
    fake_data = np.clip(fake_data, -20.0, 20.0).astype(np.float32)
    print(f"Fake data (train z-space) - Mean: {fake_data.mean():.4f}, Std: {fake_data.std():.4f}, Min: {fake_data.min():.4f}, Max: {fake_data.max():.4f}")

    fake_event_set = None
    fake_set_path = _resolve_sibling_set_path(fake_data_path) if set_metrics else None
    if fake_set_path is not None:
        print(f"Loading set-native fake samples for set metrics from {fake_set_path}")
        fake_set_arr = np.load(fake_set_path).astype(np.float32)
        fake_set_mask_path = fake_set_path[: -len("_set_norm.npy")] + "_set_mask.npy"
        fake_set_mask = np.load(fake_set_mask_path)
        if len(fake_set_arr) != len(fake_data):
            raise ValueError("Generated native event and grid files contain different sample counts")
        fake_event_set = _set_array_to_metric_dict(
            fake_set_arr,
            var_num=F_fake,
            window=train_dataset.window,
            event_mask=fake_set_mask,
        )
        print(
            "Fake set-native samples - "
            f"avg events/sample={fake_event_set['counts'].mean():.1f}"
        )
    
    print(f"{len(real_data)=}")
    print(f"{len(fake_data)=}")
    
    # Ensure shapes match (don't cut real_data, only cut fake_data if needed)
    if len(fake_data) > len(real_data):
        fake_data = fake_data[:len(real_data)]
    # real_data, fake_data = maybe_downsample(real_data, fake_data, max_eval_samples)
    
    print(f"Data shape: {real_data.shape}")
    
    # Debug: Check statistics before passing to metrics
    print(f"\nBefore passing to metrics:")
    print(f"Real data - Mean: {real_data.mean():.4f}, Std: {real_data.std():.4f}, Min: {real_data.min():.4f}, Max: {real_data.max():.4f}")
    print(f"Fake data - Mean: {fake_data.mean():.4f}, Std: {fake_data.std():.4f}, Min: {fake_data.min():.4f}, Max: {fake_data.max():.4f}")
    
    # Visualization
    if visualize:
        print("\nVisualizing samples...")
        vis_dir = os.path.join(save_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        
        num_samples = min(num_vis_samples, len(real_data), len(fake_data))
        for i in range(num_samples):
            # Visualize real sample
            real_save_path = os.path.join(vis_dir, f'real_sample_{i}.png')
            visualize_time_series_sample(
                real_data[i],
                overlay=True,
                figsize=(12, 5),
                title=f'Real Sample #{i}',
                save_path=real_save_path
            )
            
            # Visualize fake sample
            fake_save_path = os.path.join(vis_dir, f'fake_sample_{i}.png')
            visualize_time_series_sample(
                fake_data[i],
                overlay=True,
                figsize=(12, 5),
                title=f'Fake Sample #{i}',
                save_path=fake_save_path
            )
        
        print(f"Visualizations saved to {vis_dir}")

    results = {}

    if set_metrics:
        print("Calculating Set Metrics...")
        if seed is not None:
            seed_everything(seed)
        set_metric_results = evaluate_set_metrics(
            train_grid=np.asarray(train_dataset.samples),
            real_grid=real_data,
            fake_grid=fake_data,
            device=device,
            seed=seed if seed is not None else 12345,
            max_eval_samples=max_eval_samples,
            real_event_set=real_event_set,
            fake_event_set=fake_event_set,
            train_obs_mask=getattr(train_dataset, "obs_mask", None),
            metric_epochs=metric_epochs,
            **(set_metric_options or {}),
        )
        results.update(set_metric_results)
        for metric_name, metric_value in set_metric_results.items():
            print(f"{metric_name}: {metric_value}")

        seed_tag = f"_seed{int(seed)}" if seed is not None else ""
        set_summary_path = os.path.join(save_dir, 'logs', f'set_metrics_summary{csv_tag}{seed_tag}.csv')
        pd.DataFrame([set_metric_results]).to_csv(set_summary_path, index=False)
        print(f"Set-metric summary saved to {set_summary_path}")

    # Dense-grid metrics (Discriminative / Predictive / Context-FID /
    # Correlational) are computed on an hourly grid for BOTH sides: a minute
    # grid that is 99% missing sentinel is not what these sequence metrics were
    # designed for, and the hourly-trained baselines already produce T=24/48.
    # Real side aggregates with the dataset mask, fake side with its 0-sentinel;
    # mean over observed cells per 60-min block, 0 for empty blocks. Set metrics
    # above keep the minute-level event sets.
    _mask_for_hourly = _real_mask if (_real_mask is not None and _real_mask.shape == real_data.shape) else None
    real_dense = to_hourly(real_data, _mask_for_hourly)
    fake_dense = to_hourly(fake_data, None)
    if real_dense.shape[1] != real_data.shape[1]:
        print(f"Dense-grid metrics on hourly grids: real {real_data.shape} -> {real_dense.shape}, fake {fake_data.shape} -> {fake_dense.shape}")
    else:
        print(f"Dense-grid metrics on the native grid (T={real_data.shape[1]})")

    # 1. Discriminative Score
    print("Calculating Discriminative Score...")
    # Use train scaler; both real and fake are now in train z-space
    dataset_scaler = train_dataset.scaler
    if seed is not None:
        seed_everything(seed)
    disc_score, *_ = discriminative_score_metrics(real_dense, fake_dense, scaler=dataset_scaler, device=device,
                                                  epochs=metric_epochs, batch_size=256)
    results['Discriminative'] = float(disc_score)
    print(f"Discriminative Score: {disc_score}")
    
    # 2. Predictive Score
    print("Calculating Predictive Score...")
    if seed is not None:
        seed_everything(seed)
    pred_score = predictive_score_metrics(real_dense, fake_dense, device=device, seed=seed,
                                          epochs=metric_epochs, batch_size=256)
    results['Predictive'] = float(pred_score)
    print(f"Predictive Score: {pred_score}")
    
    # Context-FID (TS2Vec on the dense grid) is dropped from the suite: it
    # dominated evaluation time and reads the 99%-empty grid rather than the
    # event set. Kept as NaN so downstream tables keep their column layout.
    results['Context-FID'] = float('nan')
    print("Context-FID: skipped")

    print("Calculating Correlational Score...")
    if seed is not None:
        seed_everything(seed)
    corr_score = compute_correlational_score(real_dense, fake_dense, device=device)
    results['Correlational'] = float(corr_score)
    print(f"Correlational Score: {corr_score}")

    # Inference cost of the run that produced these samples
    results.update(_load_sample_perf(fake_data_path))

    # Save condensed summary for the evaluated dataset
    summary_df = pd.DataFrame([results])
    summary_suffix = dataset_name.lower().replace(" ", "_")
    seed_tag = f"_seed{int(seed)}" if seed is not None else ""
    summary_path = os.path.join(save_dir, 'logs', f'{summary_suffix}_metrics_summary{csv_tag}{seed_tag}.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"Per-metric summary saved to {summary_path}")

    # Build Table 1 style dataframe
    if is_set_style:
        row = {
            label: results.get(key, np.nan)
            for key, label in EICU_METRIC_COLUMNS
        }
        table_df = pd.DataFrame([row])
    else:
        table_df = pd.DataFrame(index=['Discriminative', 'Predictive', 'Context-FID', 'Correlational'],
                                columns=DATASET_COLUMNS, dtype=float)
        table_df.loc[:, :] = np.nan
        for metric, value in results.items():
            table_df.loc[metric, dataset_column] = value

    table_csv_path = os.path.join(save_dir, 'logs', f'evaluation_results{csv_tag}{seed_tag}.csv')
    table_df.to_csv(table_csv_path)
    print(f"Table 1 formatted results saved to {table_csv_path}")
    print("\nAll metrics (including set metrics):")
    results_table = (
        pd.Series(results, name="value")
        .sort_index()
        .to_frame()
    )
    print(results_table.T.to_markdown())

    if MLFLOW_AVAILABLE:
        _mlflow_step = infer_eval_metrics_log_step(save_dir, mlflow_log_step)
        log_metrics_safe(
            {_mlflow_metric_key(k): v for k, v in results.items()},
            step=_mlflow_step,
        )
        log_artifact_safe(summary_path, artifact_path="evaluation")
        log_artifact_safe(table_csv_path, artifact_path="evaluation")
        if set_metrics:
            log_artifact_safe(set_summary_path, artifact_path="evaluation")
    
    return results
