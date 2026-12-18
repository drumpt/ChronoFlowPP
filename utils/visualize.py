import numpy as np
import matplotlib.pyplot as plt
from math import ceil, sqrt


def visualize_time_series_sample(sample, feature_names=None, overlay=True, figsize=(10, 6), title=None, save_path=None):
    """
    Visualize a time series sample with multiple features.

    Args:
        sample: np.ndarray with shape (time_steps, num_features)
        feature_names: optional list[str] with length == num_features
        overlay: if True, draw all features on one axis; else grid of subplots
        figsize: tuple for figure size
        title: optional figure title
        save_path: optional path to save the figure
    """
    sample = np.asarray(sample)
    assert sample.ndim == 2, f"Expected (T, F), got {sample.shape}"
    T, F = sample.shape
    time = np.arange(T)

    if feature_names is None:
        feature_names = [f"f{i}" for i in range(F)]

    if overlay:
        plt.figure(figsize=figsize)
        for f in range(F):
            plt.plot(time, sample[:, f], label=feature_names[f], alpha=0.8)
        plt.xlabel('Time')
        plt.ylabel('Value')
        if title is not None:
            plt.title(title)
        if F <= 12:
            plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path, dpi=150)
        plt.show()
    else:
        rows = int(ceil(sqrt(F)))
        cols = int(ceil(F / rows))
        fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
        idx = 0
        for r in range(rows):
            for c in range(cols):
                ax = axes[r][c]
                if idx < F:
                    ax.plot(time, sample[:, idx], color='C0')
                    ax.set_title(feature_names[idx], fontsize=9)
                    ax.grid(True, alpha=0.2)
                else:
                    ax.axis('off')
                idx += 1
        for ax in axes[-1]:
            ax.set_xlabel('Time')
        for r in range(rows):
            axes[r][0].set_ylabel('Value')
        if title is not None:
            fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        if save_path is not None:
            fig.savefig(save_path, dpi=150)
        plt.show()


def visualize_dataset_sample(data, idx=0, feature_names=None, overlay=True, figsize=(10, 6), title_prefix='Sample', save_path=None):
    """
    Visualize a sample from a dataset by index.

    Args:
        data: np.ndarray with shape (N, window, num_features) or list/array of samples
        idx: index of the sample to visualize
        feature_names: optional list[str] with length == num_features
        overlay: if True, draw all features on one axis; else grid of subplots
        figsize: tuple for figure size
        title_prefix: prefix for the figure title
        save_path: optional path to save the figure
    """
    sample = np.asarray(data)[idx]
    title = f"{title_prefix} #{idx}" if title_prefix is not None else None
    visualize_time_series_sample(sample, feature_names=feature_names, overlay=overlay, figsize=figsize, title=title, save_path=save_path)
