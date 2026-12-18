#!/usr/bin/env python
"""
Visual compare real dense irregular time series and generated set samples.

The generated ChronoFlow/FlowMatching set format is expected to be
    (B, N, 3) = [value, feature_id, standardized_time].

For real dense arrays, this script reconstructs event locations with the same
forward-fill convention used by the model: the first timestep is observed and
later timesteps are observed when the value changes from the previous timestep.
"""

from __future__ import annotations

import argparse
import html
import os
from pathlib import Path
from typing import Iterable

import numpy as np
from utils.set_metrics import dense_grid_change_mask

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

try:
    import yaml
except Exception as exc:  # pragma: no cover
    yaml = None
    _YAML_IMPORT_ERROR = exc
else:
    _YAML_IMPORT_ERROR = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, required=True, help="YAML config used for the run.")
    p.add_argument("--fake_set", type=str, required=True, help="Generated *_set_norm.npy file.")
    p.add_argument("--fake_labels", type=str, default=None, help="Optional generated labels .npy.")
    p.add_argument("--out_dir", type=str, required=True, help="Directory for png/html outputs.")
    p.add_argument("--data_root", type=str, default=None, help="Override train data_root from the YAML config.")
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p.add_argument("--class_filter", type=str, default="all", help="'all', '0', or '1'.")
    p.add_argument("--n_samples", type=int, default=256, help="Samples per source for distribution plots.")
    p.add_argument("--n_raster", type=int, default=6, help="Real/fake sample pairs in raster grid.")
    p.add_argument("--time_bins", type=int, default=48, help="Time bins for occupancy heatmaps.")
    p.add_argument("--time_view", type=str, default="observed", choices=["observed", "full"], help="Use full window or zoom to the observed event range.")
    p.add_argument("--time_min", type=int, default=None, help="Optional left time index for plots.")
    p.add_argument("--time_max", type=int, default=None, help="Optional right time index for plots.")
    p.add_argument("--max_events", type=int, default=None, help="Override max events for real set conversion.")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--value_clip_percentile", type=float, default=99.5)
    p.add_argument("--feature_names", type=str, default=None, help="Optional text file with one feature name per line.")
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument("--save_pdf", action="store_true", default=True, help="Also save publication-ready PDF figures.")
    return p.parse_args()


REAL_COLOR = "#0072B2"
SYN_COLOR = "#D55E00"
REAL_LIGHT = "#9ecae1"
SYN_LIGHT = "#fdae6b"
TEXT_COLOR = "#1f2933"
GRID_COLOR = "#d9dde3"


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.edgecolor": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.linewidth": 0.65,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "figure.titlesize": 9,
            "figure.dpi": 150,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "lines.solid_capstyle": "round",
        }
    )


def save_figure(fig: plt.Figure, out: Path, dpi: int, save_pdf: bool) -> None:
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    if save_pdf:
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, width=0.65, pad=2)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color=TEXT_COLOR,
    )


def hist_density(values: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, edges = np.histogram(values, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) * 0.5
    return centers, h


def plot_density_pair(
    ax: plt.Axes,
    real_values: np.ndarray,
    fake_values: np.ndarray,
    bins: np.ndarray,
    *,
    xlabel: str,
    title: str | None = None,
    legend: bool = False,
) -> None:
    xr, yr = hist_density(real_values, bins)
    xf, yf = hist_density(fake_values, bins)
    ax.fill_between(xr, yr, color=REAL_LIGHT, alpha=0.28, linewidth=0)
    ax.plot(xr, yr, color=REAL_COLOR, lw=1.15, label="Real")
    ax.fill_between(xf, yf, color=SYN_LIGHT, alpha=0.28, linewidth=0)
    ax.plot(xf, yf, color=SYN_COLOR, lw=1.15, label="Synthetic")
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, pad=3)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.35, alpha=0.7)
    clean_axis(ax)
    if legend:
        ax.legend(frameon=False, handlelength=1.4, borderpad=0.1, labelspacing=0.25)


def load_yaml(path: str) -> dict:
    if yaml is None:
        raise RuntimeError(f"PyYAML is required to read config files: {_YAML_IMPORT_ERROR}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dataset_params(cfg: dict, data_root_override: str | None = None) -> tuple[str, int, int, int | None]:
    train = cfg.get("dataloader", {}).get("train_dataset", {}).get("params", {})
    model_params = cfg.get("model", {}).get("params", {})
    data_root = data_root_override or train.get("data_root")
    window = int(train.get("window", model_params.get("seq_length")))
    feature_size = int(model_params.get("feature_size", 0))
    max_events = model_params.get("max_events")
    if feature_size <= 0:
        feature_size = int(train.get("var_num", 0))
    if data_root is None or window <= 0 or feature_size <= 0:
        raise ValueError("Could not infer data_root/window/feature_size from config.")
    return str(data_root), window, feature_size, None if max_events is None else int(max_events)


def class_paths(data_root: str, split: str) -> tuple[Path, Path]:
    root = Path(data_root)
    candidates = [
        (root / f"eicu_{split}_data_0.npy", root / f"eicu_{split}_data_1.npy"),
        (root / "data_0.npy", root / "data_1.npy"),
        (root / "class0.npy", root / "class1.npy"),
        (root / "eicu_0.npy", root / "eicu_1.npy"),
    ]
    for p0, p1 in candidates:
        if p0.exists() and p1.exists():
            return p0, p1
    raise FileNotFoundError(f"Could not find class data files under {data_root}")


def chunked_mean_std(paths: Iterable[Path], chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    total = 0
    sum_ = None
    sq_sum = None
    for path in paths:
        arr = np.load(path, mmap_mode="r")
        for start in range(0, arr.shape[0], chunk):
            x = np.asarray(arr[start : start + chunk], dtype=np.float64)
            if sum_ is None:
                sum_ = np.zeros(x.shape[-1], dtype=np.float64)
                sq_sum = np.zeros(x.shape[-1], dtype=np.float64)
            sum_ += x.sum(axis=(0, 1))
            sq_sum += np.square(x).sum(axis=(0, 1))
            total += x.shape[0] * x.shape[1]
    mean = sum_ / max(total, 1)
    var = np.maximum(sq_sum / max(total, 1) - np.square(mean), 0.0)
    scale = np.sqrt(var)
    scale[scale == 0.0] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def sample_real_dense(
    p0: Path,
    p1: Path,
    n: int,
    class_filter: str,
    seed: int,
    mean: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    arr0 = np.load(p0, mmap_mode="r")
    arr1 = np.load(p1, mmap_mode="r")
    if class_filter == "0":
        choices = [(arr0, 0, n)]
    elif class_filter == "1":
        choices = [(arr1, 1, n)]
    else:
        n1 = min(arr1.shape[0], max(1, n // 2))
        n0 = min(arr0.shape[0], max(1, n - n1))
        choices = [(arr0, 0, n0), (arr1, 1, n1)]

    xs, ys = [], []
    for arr, label, count in choices:
        idx = rng.choice(arr.shape[0], size=min(count, arr.shape[0]), replace=False)
        x = np.asarray(arr[idx], dtype=np.float32)
        xs.append((x - mean) / scale)
        ys.append(np.full(x.shape[0], label, dtype=np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def standardized_time_to_index(times: np.ndarray, window: int) -> np.ndarray:
    t_range = np.arange(window, dtype=np.float64)
    return np.clip(np.round(times * (t_range.std() + 1e-8) + t_range.mean()), 0, window - 1).astype(np.int64)


def index_to_standardized_time(idx: np.ndarray, window: int) -> np.ndarray:
    t_range = np.arange(window, dtype=np.float64)
    return ((idx.astype(np.float64) - t_range.mean()) / (t_range.std() + 1e-8)).astype(np.float32)


def valid_mask_set(s: np.ndarray, feature_size: int) -> np.ndarray:
    mask = np.any(s != 0, axis=-1)
    mask &= np.isfinite(s).all(axis=-1)
    mask &= (np.round(s[..., 1]) >= 0) & (np.round(s[..., 1]) < feature_size)
    return mask


def dense_to_set_events(x: np.ndarray, max_events: int, eps: float = 0.0) -> np.ndarray:
    b, t, f = x.shape
    obs = dense_grid_change_mask(x, eps)
    out = np.zeros((b, max_events, 3), dtype=np.float32)
    for i in range(b):
        ti, fi = np.nonzero(obs[i])
        if ti.size == 0:
            continue
        keep = min(max_events, ti.size)
        ti = ti[:keep]
        fi = fi[:keep]
        out[i, :keep, 0] = x[i, ti, fi]
        out[i, :keep, 1] = fi.astype(np.float32)
        out[i, :keep, 2] = index_to_standardized_time(ti, t)
    return out


def filter_by_label(arr: np.ndarray, labels: np.ndarray | None, class_filter: str) -> tuple[np.ndarray, np.ndarray | None]:
    if class_filter == "all" or labels is None:
        return arr, labels
    target = int(class_filter)
    keep = np.asarray(labels) == target
    return arr[keep], labels[keep]


def subsample(arr: np.ndarray, n: int, seed: int) -> np.ndarray:
    if arr.shape[0] <= n:
        return arr
    rng = np.random.default_rng(seed)
    idx = rng.choice(arr.shape[0], size=n, replace=False)
    return arr[idx]


def flatten_events(s: np.ndarray, window: int, feature_size: int) -> dict[str, np.ndarray]:
    mask = valid_mask_set(s, feature_size)
    vals = s[..., 0][mask].astype(np.float32)
    feat = np.clip(np.round(s[..., 1][mask]).astype(np.int64), 0, feature_size - 1)
    times = standardized_time_to_index(s[..., 2][mask], window)
    sample_idx = np.broadcast_to(np.arange(s.shape[0])[:, None], mask.shape)[mask]
    return {"value": vals, "feature": feat, "time": times, "sample": sample_idx, "mask": mask}


def event_counts(s: np.ndarray, feature_size: int) -> np.ndarray:
    return valid_mask_set(s, feature_size).sum(axis=1)


def feature_names_from_file(path: str | None, feature_size: int) -> list[str]:
    if path is None:
        return [f"f{i}" for i in range(feature_size)]
    names = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(names) < feature_size:
        names += [f"f{i}" for i in range(len(names), feature_size)]
    return names[:feature_size]


def choose_time_range(
    real_ev: dict[str, np.ndarray],
    fake_ev: dict[str, np.ndarray],
    window: int,
    mode: str,
    time_min: int | None,
    time_max: int | None,
) -> tuple[int, int]:
    if time_min is not None or time_max is not None:
        lo = 0 if time_min is None else int(time_min)
        hi = window - 1 if time_max is None else int(time_max)
        return max(0, lo), min(window - 1, max(lo + 1, hi))
    if mode == "full":
        return 0, window - 1
    times = np.concatenate([real_ev["time"], fake_ev["time"]])
    if times.size == 0:
        return 0, window - 1
    lo, hi = np.nanpercentile(times, [0.5, 99.5])
    pad = max(2, int(round((hi - lo + 1) * 0.08)))
    lo = max(0, int(np.floor(lo)) - pad)
    hi = min(window - 1, int(np.ceil(hi)) + pad)
    return lo, max(lo + 1, hi)


def save_sample_raster(
    real: np.ndarray,
    fake: np.ndarray,
    window: int,
    feature_size: int,
    out: Path,
    n: int,
    seed: int,
    dpi: int,
    time_range: tuple[int, int],
    save_pdf: bool,
) -> None:
    rng = np.random.default_rng(seed)
    nr = min(n, real.shape[0], fake.shape[0])
    real_idx = rng.choice(real.shape[0], size=nr, replace=False)
    fake_idx = rng.choice(fake.shape[0], size=nr, replace=False)

    all_vals = []
    for arr, idxs in [(real, real_idx), (fake, fake_idx)]:
        ev = flatten_events(arr[idxs], window, feature_size)
        all_vals.append(ev["value"])
    v = np.concatenate(all_vals) if all_vals else np.array([0.0])
    lim = np.nanpercentile(np.abs(v), 99.0) if v.size else 1.0
    lim = max(float(lim), 1e-6)

    fig, axes = plt.subplots(
        nr,
        2,
        figsize=(7.0, max(1.0 * nr, 3.0)),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    if nr == 1:
        axes = np.asarray([axes])
    for row in range(nr):
        for col, (label, arr, idx) in enumerate([("Real", real, real_idx[row]), ("Synthetic", fake, fake_idx[row])]):
            ax = axes[row, col]
            ev = flatten_events(arr[idx : idx + 1], window, feature_size)
            sc = ax.scatter(
                ev["time"],
                ev["feature"],
                c=ev["value"],
                s=7,
                cmap="RdBu_r",
                vmin=-lim,
                vmax=lim,
                alpha=0.78,
                linewidths=0,
            )
            ax.set_title(f"{label} #{idx}  n={ev['value'].size}", pad=3)
            ax.set_xlim(time_range[0] - 1, time_range[1] + 1)
            ax.set_ylim(-0.5, feature_size - 0.5)
            ax.grid(color=GRID_COLOR, alpha=0.45, linewidth=0.3)
            clean_axis(ax)
            if col == 0:
                ax.set_ylabel("feature")
    axes[-1, 0].set_xlabel("time index")
    axes[-1, 1].set_xlabel("time index")
    cb = fig.colorbar(sc, ax=axes.ravel().tolist(), label="normalized value", shrink=0.92, pad=0.012)
    cb.outline.set_linewidth(0.6)
    save_figure(fig, out, dpi, save_pdf)


def occupancy_matrix(
    ev: dict[str, np.ndarray],
    n_samples: int,
    feature_size: int,
    bins: int,
    time_range: tuple[int, int],
) -> np.ndarray:
    lo, hi = time_range
    span = max(hi - lo + 1, 1)
    in_range = (ev["time"] >= lo) & (ev["time"] <= hi)
    tb = np.clip(((ev["time"][in_range].astype(np.float64) - lo) / span * bins).astype(np.int64), 0, bins - 1)
    mat = np.zeros((feature_size, bins), dtype=np.float64)
    np.add.at(mat, (ev["feature"][in_range], tb), 1.0)
    return mat / max(n_samples, 1)


def save_occupancy(
    real_ev: dict[str, np.ndarray],
    fake_ev: dict[str, np.ndarray],
    real_n: int,
    fake_n: int,
    feature_size: int,
    bins: int,
    out: Path,
    dpi: int,
    time_range: tuple[int, int],
    save_pdf: bool,
) -> None:
    r = occupancy_matrix(real_ev, real_n, feature_size, bins, time_range)
    f = occupancy_matrix(fake_ev, fake_n, feature_size, bins, time_range)
    diff = f - r
    vmax = max(float(np.nanpercentile(np.abs(np.concatenate([r.ravel(), f.ravel()])), 99.0)), 1e-6)
    dmax = max(float(np.nanpercentile(np.abs(diff), 99.0)), 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    for ax, mat, title, cmap, vmin, vmax_i in [
        (axes[0], r, "Real occupancy", "YlGnBu", 0.0, vmax),
        (axes[1], f, "Synthetic occupancy", "YlGnBu", 0.0, vmax),
        (axes[2], diff, "Difference", "RdBu_r", -dmax, dmax),
    ]:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax_i) if vmin < 0 else None
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap=cmap, vmin=None if norm else vmin, vmax=None if norm else vmax_i, norm=norm)
        ax.set_title(title)
        ax.set_xlabel(f"time bin")
        ax.set_ylabel("feature")
        cb = fig.colorbar(im, ax=ax, shrink=0.76, pad=0.018)
        cb.outline.set_linewidth(0.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
    save_figure(fig, out, dpi, save_pdf)


def save_feature_values(
    real_ev: dict[str, np.ndarray],
    fake_ev: dict[str, np.ndarray],
    names: list[str],
    out: Path,
    clip_pct: float,
    dpi: int,
    save_pdf: bool,
) -> None:
    feature_size = len(names)
    cols = min(4, feature_size)
    rows = int(np.ceil(feature_size / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.05 * cols, 1.36 * rows), squeeze=False)
    for f in range(feature_size):
        ax = axes[f // cols, f % cols]
        rv = real_ev["value"][real_ev["feature"] == f]
        fv = fake_ev["value"][fake_ev["feature"] == f]
        both = np.concatenate([rv, fv]) if rv.size and fv.size else (rv if rv.size else fv)
        if both.size == 0:
            ax.axis("off")
            continue
        lo, hi = np.nanpercentile(both, [100 - clip_pct, clip_pct])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            lo, hi = float(np.nanmin(both)), float(np.nanmax(both) + 1e-6)
        bins = np.linspace(lo, hi, 36)
        plot_density_pair(ax, rv, fv, bins, xlabel="", title=f"{names[f]}", legend=(f == 0))
        ax.set_title(f"{names[f]}", pad=2)
        ax.set_ylabel("")
    for k in range(feature_size, rows * cols):
        axes[k // cols, k % cols].axis("off")
    fig.tight_layout()
    save_figure(fig, out, dpi, save_pdf)


def time_gaps_by_sample(s: np.ndarray, window: int, feature_size: int) -> np.ndarray:
    out = []
    for i in range(s.shape[0]):
        ev = flatten_events(s[i : i + 1], window, feature_size)
        t = np.sort(ev["time"])
        if t.size >= 2:
            out.append(np.diff(t))
    if not out:
        return np.array([], dtype=np.float32)
    return np.concatenate(out).astype(np.float32)


def local_counts(s: np.ndarray, window: int, feature_size: int, radii: tuple[int, ...] = (1, 5, 15, 60)) -> dict[int, np.ndarray]:
    vals = {r: [] for r in radii}
    for i in range(s.shape[0]):
        ev = flatten_events(s[i : i + 1], window, feature_size)
        t = np.sort(ev["time"])
        if t.size == 0:
            continue
        for r in radii:
            right = np.searchsorted(t, t + r, side="right")
            left = np.searchsorted(t, t - r, side="left")
            vals[r].append((right - left - 1).astype(np.float32))
    return {r: np.concatenate(v) if v else np.array([], dtype=np.float32) for r, v in vals.items()}


def save_temporal_patterns(
    real: np.ndarray,
    fake: np.ndarray,
    window: int,
    feature_size: int,
    out: Path,
    dpi: int,
    save_pdf: bool,
) -> None:
    rg = time_gaps_by_sample(real, window, feature_size)
    fg = time_gaps_by_sample(fake, window, feature_size)
    rl = local_counts(real, window, feature_size)
    fl = local_counts(fake, window, feature_size)
    real_time = flatten_events(real, window, feature_size)["time"]
    fake_time = flatten_events(fake, window, feature_size)["time"]

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.05), constrained_layout=True)
    max_gap = max(np.nanpercentile(rg, 99) if rg.size else 1, np.nanpercentile(fg, 99) if fg.size else 1, 1)
    plot_density_pair(
        axes[0, 0],
        rg,
        fg,
        np.linspace(0, max_gap, 50),
        xlabel="time-index gap",
        title="Inter-event gap",
        legend=True,
    )

    rc = event_counts(real, feature_size)
    fc = event_counts(fake, feature_size)
    max_count = max(np.nanpercentile(rc, 99) if rc.size else 1, np.nanpercentile(fc, 99) if fc.size else 1, 1)
    plot_density_pair(
        axes[0, 1],
        rc,
        fc,
        np.linspace(0, max_count, 40),
        xlabel="event count",
        title="Events per sample",
    )

    max_time = max(
        np.nanpercentile(real_time, 99) if real_time.size else 1,
        np.nanpercentile(fake_time, 99) if fake_time.size else 1,
        1,
    )
    time_bins = np.linspace(0, max_time, 50)
    plot_density_pair(axes[0, 2], real_time, fake_time, time_bins, xlabel="time index", title="Event time")

    for ax, radius in zip(axes[1], (1, 15, 60)):
        rv = rl[radius]
        fv = fl[radius]
        max_v = max(np.nanpercentile(rv, 99) if rv.size else 1, np.nanpercentile(fv, 99) if fv.size else 1, 1)
        bins = np.linspace(0, max_v, 40)
        plot_density_pair(
            ax,
            rv,
            fv,
            bins,
            xlabel="# nearby events",
            title=f"Local neighbors, r={radius}",
        )
    save_figure(fig, out, dpi, save_pdf)


def save_paper_overview(
    real: np.ndarray,
    fake: np.ndarray,
    real_ev: dict[str, np.ndarray],
    fake_ev: dict[str, np.ndarray],
    window: int,
    feature_size: int,
    bins: int,
    out: Path,
    dpi: int,
    time_range: tuple[int, int],
    save_pdf: bool,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    real_idx = int(rng.integers(0, real.shape[0]))
    fake_idx = int(rng.integers(0, fake.shape[0]))
    real_one = flatten_events(real[real_idx : real_idx + 1], window, feature_size)
    fake_one = flatten_events(fake[fake_idx : fake_idx + 1], window, feature_size)
    all_values = np.concatenate([real_ev["value"], fake_ev["value"]])
    lim = max(float(np.nanpercentile(np.abs(all_values), 99.0)), 1e-6) if all_values.size else 1.0

    real_occ = occupancy_matrix(real_ev, real.shape[0], feature_size, bins, time_range)
    fake_occ = occupancy_matrix(fake_ev, fake.shape[0], feature_size, bins, time_range)
    diff = fake_occ - real_occ
    dmax = max(float(np.nanpercentile(np.abs(diff), 99.0)), 1e-6)

    real_time = real_ev["time"]
    fake_time = fake_ev["time"]
    max_time = max(
        np.nanpercentile(real_time, 99) if real_time.size else 1,
        np.nanpercentile(fake_time, 99) if fake_time.size else 1,
        1,
    )
    time_bins = np.linspace(0, max_time, 64)
    rg = time_gaps_by_sample(real, window, feature_size)
    fg = time_gaps_by_sample(fake, window, feature_size)
    max_gap = max(np.nanpercentile(rg, 99) if rg.size else 1, np.nanpercentile(fg, 99) if fg.size else 1, 1)

    fig = plt.figure(figsize=(7.2, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=(1.05, 1.0), width_ratios=(1.08, 1.0, 1.0))
    ax_raster = fig.add_subplot(gs[0, 0])
    ax_occ = fig.add_subplot(gs[0, 1:])
    ax_time = fig.add_subplot(gs[1, 0])
    ax_gap = fig.add_subplot(gs[1, 1])
    ax_count = fig.add_subplot(gs[1, 2])

    ax_raster.scatter(
        real_one["time"],
        real_one["feature"] - 0.13,
        c=real_one["value"],
        s=8,
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
        alpha=0.74,
        linewidths=0,
        marker="o",
        label="Real",
    )
    ax_raster.scatter(
        fake_one["time"],
        fake_one["feature"] + 0.13,
        c=fake_one["value"],
        s=8,
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
        alpha=0.74,
        linewidths=0,
        marker="s",
        label="Synthetic",
    )
    ax_raster.set_xlim(time_range[0] - 1, time_range[1] + 1)
    ax_raster.set_ylim(-0.7, feature_size - 0.3)
    ax_raster.set_xlabel("time index")
    ax_raster.set_ylabel("feature")
    ax_raster.set_title("Paired event raster", pad=3)
    ax_raster.grid(color=GRID_COLOR, alpha=0.45, linewidth=0.3)
    ax_raster.legend(frameon=False, handletextpad=0.25, borderpad=0.1)
    clean_axis(ax_raster)
    panel_label(ax_raster, "a")

    im = ax_occ.imshow(
        diff,
        aspect="auto",
        origin="lower",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-dmax, vcenter=0.0, vmax=dmax),
    )
    ax_occ.set_title("Event occupancy difference (Synthetic - Real)", pad=3)
    ax_occ.set_xlabel(f"time bin ({time_range[0]}-{time_range[1]})")
    ax_occ.set_ylabel("feature")
    cb = fig.colorbar(im, ax=ax_occ, shrink=0.82, pad=0.012)
    cb.outline.set_linewidth(0.5)
    for spine in ax_occ.spines.values():
        spine.set_linewidth(0.6)
    panel_label(ax_occ, "b")

    plot_density_pair(ax_time, real_time, fake_time, time_bins, xlabel="time index", title="Event-time density", legend=True)
    panel_label(ax_time, "c")
    plot_density_pair(ax_gap, rg, fg, np.linspace(0, max_gap, 52), xlabel="time-index gap", title="Inter-event gap")
    panel_label(ax_gap, "d")

    rc = event_counts(real, feature_size)
    fc = event_counts(fake, feature_size)
    max_count = max(np.nanpercentile(rc, 99) if rc.size else 1, np.nanpercentile(fc, 99) if fc.size else 1, 1)
    plot_density_pair(ax_count, rc, fc, np.linspace(0, max_count, 44), xlabel="event count", title="Set cardinality")
    panel_label(ax_count, "e")

    save_figure(fig, out, dpi, save_pdf)


def write_index(out_dir: Path, figures: list[str], meta: dict[str, object]) -> None:
    rows = "\n".join(f"<li><a href='{html.escape(f)}'>{html.escape(f)}</a></li>" for f in figures)
    meta_rows = "\n".join(
        f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in meta.items()
    )
    body = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Real vs Synthetic Visualization</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; margin: 32px; color: #202124; }}
    table {{ border-collapse: collapse; margin-bottom: 24px; }}
    th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
    img {{ max-width: 100%; display: block; margin: 18px 0 36px; border: 1px solid #ddd; }}
  </style>
</head>
<body>
  <h1>Real vs Synthetic Visualization</h1>
  <table>{meta_rows}</table>
  <ul>{rows}</ul>
  {"".join(f"<h2>{html.escape(f)}</h2><img src='{html.escape(f)}'>" for f in figures)}
</body>
</html>
"""
    (out_dir / "index.html").write_text(body, encoding="utf-8")


def main() -> None:
    args = parse_args()
    apply_paper_style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml(args.config)
    data_root, window, feature_size, cfg_max_events = dataset_params(cfg, args.data_root)
    max_events = args.max_events or cfg_max_events

    fake = np.load(args.fake_set).astype(np.float32)
    fake_labels = np.load(args.fake_labels) if args.fake_labels else None
    fake, fake_labels = filter_by_label(fake, fake_labels, args.class_filter)
    if fake.shape[0] == 0:
        raise ValueError("No fake samples after class_filter.")
    if max_events is None:
        max_events = fake.shape[1]
    max_events = min(int(max_events), int(fake.shape[1]))
    fake = fake[:, :max_events]
    fake = subsample(fake, args.n_samples, args.seed + 1)

    p0, p1 = class_paths(data_root, args.split)
    mean, scale = chunked_mean_std((p0, p1))
    real_dense, real_labels = sample_real_dense(
        p0, p1, args.n_samples, args.class_filter, args.seed, mean, scale
    )
    real = dense_to_set_events(real_dense, max_events=max_events)

    names = feature_names_from_file(args.feature_names, feature_size)
    real_ev = flatten_events(real, window, feature_size)
    fake_ev = flatten_events(fake, window, feature_size)
    time_range = choose_time_range(real_ev, fake_ev, window, args.time_view, args.time_min, args.time_max)

    figures = [
        "paper_overview.png",
        "sample_raster_grid.png",
        "occupancy_heatmap_real_fake_diff.png",
        "feature_value_distributions.png",
        "time_gap_and_local_density.png",
    ]
    save_paper_overview(
        real,
        fake,
        real_ev,
        fake_ev,
        window,
        feature_size,
        args.time_bins,
        out_dir / figures[0],
        args.dpi,
        time_range,
        args.save_pdf,
        args.seed,
    )
    save_sample_raster(real, fake, window, feature_size, out_dir / figures[1], args.n_raster, args.seed, args.dpi, time_range, args.save_pdf)
    save_occupancy(real_ev, fake_ev, real.shape[0], fake.shape[0], feature_size, args.time_bins, out_dir / figures[2], args.dpi, time_range, args.save_pdf)
    save_feature_values(real_ev, fake_ev, names, out_dir / figures[3], args.value_clip_percentile, args.dpi, args.save_pdf)
    save_temporal_patterns(real, fake, window, feature_size, out_dir / figures[4], args.dpi, args.save_pdf)

    meta = {
        "config": args.config,
        "data_root": data_root,
        "split": args.split,
        "fake_set": args.fake_set,
        "fake_labels": args.fake_labels or "",
        "class_filter": args.class_filter,
        "window": window,
        "feature_size": feature_size,
        "max_events_used": max_events,
        "real_samples": real.shape[0],
        "fake_samples": fake.shape[0],
        "real_event_count_mean": f"{event_counts(real, feature_size).mean():.3f}",
        "fake_event_count_mean": f"{event_counts(fake, feature_size).mean():.3f}",
        "time_view": args.time_view,
        "time_range_plotted": f"{time_range[0]}-{time_range[1]}",
    }
    write_index(out_dir, figures, meta)
    print(f"[visualize] wrote {out_dir / 'index.html'}")
    for f in figures:
        print(f"[visualize] wrote {out_dir / f}")


if __name__ == "__main__":
    main()
