"""Render the final direct-metric validation figure with the paper palette."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / 'docs/paper/metric_validation_summary.csv'
OUT = ROOT / 'output/metric_validation/figures'
FONT_DIR = None
DATASETS = ["activity", "eicu", "p12", "mimic3", "mimic4"]
LEVELS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0])

# Muted palette shared with the paper's model-size and latency figures.
COLORS = {
    "Set-Discriminative": "#B47F88",
    "CoOb": "#B9965C",
    "Pattern-MMD": "#7C9B88",
    "Transition-MMD": "#5E83A2",
    "Feature-Value-W1": "#8E82A5",
    "Set-Correlational": "#9B9588",
}
LABELS = {
    "Set-Discriminative": "Set-Discr.",
    "CoOb": "CoOb",
    "Pattern-MMD": r"Pattern-MMD$^2$",
    "Transition-MMD": r"Trans-MMD$^2$",
    "Feature-Value-W1": "Value-W1",
    "Set-Correlational": "Set-Corr.",
}
TARGETS = {
    "Pattern-MMD": "count_dropout",
    "CoOb": "coob_shift",
    "Transition-MMD": "time_jitter",
    "Feature-Value-W1": "value_noise",
    "Set-Correlational": "cross_feature_shuffle",
}
CORRUPTION_LABELS = {
    "count_dropout": "Count\nDropout",
    "coob_shift": "CoOb\nShift",
    "time_jitter": "Time\nJitter",
    "value_noise": "Value\nNoise",
    "cross_feature_shuffle": "Feature\nShuffle",
}
METRICS = ["Pattern-MMD", "CoOb", "Transition-MMD", "Feature-Value-W1", "Set-Correlational"]
CORRUPTIONS = list(CORRUPTION_LABELS)


def configure_font() -> None:
    for path in (FONT_DIR.glob("*.TTF") if FONT_DIR else []):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 30,
            "axes.titlesize": 41,
            "axes.labelsize": 36,
            "xtick.labelsize": 31,
            "ytick.labelsize": 31,
            "legend.fontsize": 27,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )


def read_rows() -> list[dict]:
    with SUMMARY.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows


def metric_grid(rows: list[dict], metric: str, kind: str, dataset: str) -> np.ndarray:
    values = []
    for level in LEVELS:
        matches = [
            row
            for row in rows
            if row["dataset"] == dataset
            and row["metric"] == metric
            and row["kind"] == kind
            and abs(float(row["level"]) - float(level)) < 1e-9
        ]
        # Some metric/corruption pairs are undefined for sparse datasets.
        # Preserve them as NaN so they are excluded from aggregation rather
        # than silently treated as a zero response.
        if not matches or not matches[0]["mean"]:
            values.append(np.nan)
        else:
            try:
                values.append(float(matches[0]["mean"]))
            except (TypeError, ValueError):
                values.append(np.nan)
    return np.asarray(values, dtype=float)


def target_curves(rows: list[dict], metric: str) -> tuple[np.ndarray, np.ndarray]:
    curves = []
    for dataset in DATASETS:
        raw = metric_grid(rows, metric, TARGETS[metric], dataset)
        if not np.isfinite(raw[0]) or not np.isfinite(raw[-1]):
            continue
        denom = raw[-1] - raw[0]
        if abs(denom) < 1e-15:
            continue
        curves.append((raw - raw[0]) / denom)
    values = np.asarray(curves, dtype=float)
    return np.nanmean(values, axis=0), np.nanstd(values, axis=0, ddof=1)


def specificity(rows: list[dict]) -> np.ndarray:
    # Within each dataset and metric, compare positive endpoint increases
    # against the largest response over the predefined corruption set.  The
    # target cell is not used as a denominator and is therefore not forced to
    # one.  Negative changes are not counted as valid sensitivity.
    matrix = np.zeros((len(METRICS), len(CORRUPTIONS)), dtype=float)
    for i, metric in enumerate(METRICS):
        normalized_changes = []
        for dataset in DATASETS:
            changes = []
            for corruption in CORRUPTIONS:
                raw = metric_grid(rows, metric, corruption, dataset)
                changes.append(raw[-1] - raw[0])
            changes = np.asarray(changes, dtype=float)
            positive = np.maximum(changes, 0.0)
            scale = np.nanmax(positive)
            normalized_changes.append(positive / scale if scale > 1e-15 else np.zeros_like(positive))
        matrix[i] = np.nanmean(np.asarray(normalized_changes, dtype=float), axis=0)
    return matrix


def render() -> dict:
    configure_font()
    rows = read_rows()
    OUT.mkdir(parents=True, exist_ok=True)

    # Equal panel widths and a nearly closed inter-panel gutter.  Both main
    # plotting areas are physically square; the colorbar is attached to the
    # heatmap and does not change its box aspect.
    fig = plt.figure(figsize=(26.0, 12.8), constrained_layout=False)
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.0, 1.0),
        left=0.055,
        right=0.975,
        bottom=0.17,
        top=0.88,
        wspace=0.045,
    )
    ax_curve = fig.add_subplot(grid[0, 0])
    ax_heat = fig.add_subplot(grid[0, 1])

    for metric in METRICS:
        mean, std = target_curves(rows, metric)
        if not np.isfinite(mean).any():
            continue
        color = COLORS[metric]
        ax_curve.plot(
            LEVELS,
            mean,
            "o-",
            color=color,
            lw=3.2,
            ms=17.0,
            label=LABELS[metric],
            zorder=3,
        )
        ax_curve.fill_between(LEVELS, mean - std, mean + std, color=color, alpha=0.13, linewidth=0, zorder=1)

    # Keep the single-row legend clear of both the y-axis and the endpoint at
    # response 1.0.  The extra headroom is intentional; ticks still stop at
    # 1.0 while the axis extends slightly above it.
    ax_curve.set_title("Target Sensitivity", y=1.18, pad=0)
    ax_curve.set_box_aspect(1)
    ax_curve.set_xlabel("Corruption Severity")
    ax_curve.set_ylabel("Normalized Metric Response")
    ax_curve.set_xlim(-0.03, 1.03)
    ax_curve.set_ylim(-0.08, 1.10)
    ax_curve.set_xticks(LEVELS, ["0", "0.25", "0.50", "0.75", "1.0"])
    ax_curve.set_yticks(np.arange(0, 1.01, 0.2))
    ax_curve.grid(axis="y", color="#D9D9D9", lw=0.8, alpha=0.75)
    ax_curve.set_axisbelow(True)

    matrix = specificity(rows)
    image = ax_heat.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues", aspect="equal")
    ax_heat.set_box_aspect(1)
    ax_heat.set_title("Cross-Metric Response", y=1.18, pad=0)
    ax_heat.set_xticks(range(len(CORRUPTIONS)), [CORRUPTION_LABELS[k] for k in CORRUPTIONS])
    ax_heat.set_yticks(range(len(METRICS)), [LABELS[m] for m in METRICS])
    ax_heat.tick_params(axis="x", pad=8)
    ax_heat.tick_params(axis="y", pad=5)
    for i, metric in enumerate(METRICS):
        for j in range(len(CORRUPTIONS)):
            value = matrix[i, j]
            text_color = "white" if value >= 0.55 else "#263238"
            label = f"{value:.2f}" if np.isfinite(value) else "—"
            ax_heat.text(j, i, label, ha="center", va="center", color=text_color, fontsize=30)
        target_col = CORRUPTIONS.index(TARGETS[metric])
        ax_heat.add_patch(plt.Rectangle((target_col - 0.49, i - 0.49), 0.98, 0.98, fill=False, lw=2.5, edgecolor="#B33A3A"))
    ax_heat.set_xlabel("Applied Corruption")
    ax_heat.grid(False)
    colorbar = fig.colorbar(image, ax=ax_heat, fraction=0.042, pad=0.022)
    colorbar.set_label("Within-Metric Relative Response", labelpad=13, fontsize=31)
    colorbar.ax.tick_params(labelsize=27)

    handles, labels = ax_curve.get_legend_handles_labels()
    ax_curve.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.075),
        ncol=5,
        frameon=False,
        borderpad=0.0,
        columnspacing=0.55,
        handlelength=1.15,
        handletextpad=0.25,
        fontsize=27,
    )

    stem = "metric_validation_final_paper"
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=260, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "metrics": METRICS,
        "target_corruptions": TARGETS,
        "datasets": DATASETS,
        "sensitivity_normalization": "(M(s)-M(0))/(M(1)-M(0)); endpoint is one by definition",
        "specificity_normalization": "mean_d positive_delta_d,m,c / max_c positive_delta_d,m,c over the predefined corruption set; target cells are not forced to one",
        "font": "Times New Roman",
        "palette": COLORS,
        "outputs": {
            "pdf": str(OUT / f"{stem}.pdf"),
            "png": str(OUT / f"{stem}.png"),
        },
    }
    (OUT / "metric_validation_final_paper.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, default=SUMMARY)
    parser.add_argument('--out-dir', type=Path, default=OUT)
    parser.add_argument('--font-dir', type=Path)
    args = parser.parse_args()
    SUMMARY, OUT, FONT_DIR = args.summary, args.out_dir, args.font_dir
    print(json.dumps(render(), indent=2))
