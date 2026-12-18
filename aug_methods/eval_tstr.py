"""Paper-faithful TSTR evaluator for TarDiff.

Train a fresh TimesNet on synthetic grids, evaluate on the real test set,
write AUROC/AUPRC to a CSV.
"""

from __future__ import annotations

import csv
import datetime as _dt
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from aug_methods.tardiff.timesnet import _TimesNet


def _auroc_binary(scores: np.ndarray, y: np.ndarray) -> float:
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(-scores)
    ranks = np.arange(1, len(y) + 1)
    pos_rank_sum = ranks[y[order] == 1].sum()
    u = pos_rank_sum - pos * (pos + 1) / 2
    return float(u / (pos * neg))


def _auprc_binary(scores: np.ndarray, y: np.ndarray) -> float:
    """Simple trapezoidal AUPRC without sklearn."""
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-scores)
    y_sorted = y[order]
    cum_tp = np.cumsum(y_sorted)
    precision = cum_tp / np.arange(1, len(y_sorted) + 1)
    recall = cum_tp / y.sum()
    # prepend (0, 1) precision and (0, 0) recall for trapezoid area
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    # np.trapezoid is NumPy 2.0+; np.trapz works on 1.x (deprecated in 2.0 but still functional)
    _trap = getattr(np, 'trapezoid', np.trapz)
    return float(_trap(precision, recall))


def aug_evaluate_tstr(
    fake_grid: np.ndarray,
    fake_labels: np.ndarray,
    train_ds,
    test_ds,
    output_csv: str,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    timesnet_kwargs: dict | None = None,
    device: str = "cuda",
) -> dict:
    """Train a fresh TimesNet on ``fake_grid`` and evaluate on ``test_ds``.

    ``train_ds`` is only used to access its normalizer (so we can re-normalize
    the fake grid with the same scaler that was used for the real training set);
    the fresh TimesNet does not see any real training examples.
    """
    torch_device = torch.device(device)
    # Normalize fake via train_ds scaler if available
    fake_norm = train_ds.normalize(fake_grid) if hasattr(train_ds, "normalize") else fake_grid

    x_tr = torch.from_numpy(fake_norm.astype(np.float32))
    y_tr = torch.from_numpy(fake_labels.astype(np.int64))

    # Pull test real data
    test_xs, test_ys = [], []
    for i in range(len(test_ds)):
        xi, yi = test_ds[i]
        test_xs.append(xi)
        test_ys.append(int(yi))
    x_te = torch.stack(test_xs).float()
    y_te = torch.tensor(test_ys, dtype=torch.long)

    T = x_tr.shape[1]
    Fdim = x_tr.shape[2]

    kwargs = dict(n_blocks=6, d_model=64, d_ff=64, top_k=5)
    if timesnet_kwargs:
        kwargs.update(timesnet_kwargs)
    model = _TimesNet(seq_length=T, feature_size=Fdim, num_classes=2, **kwargs).to(torch_device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)

    for _ep in range(epochs):
        model.train()
        for _batch in train_loader:
            xb, yb = _batch[0], _batch[1]
            xb = xb.to(torch_device)
            yb = yb.to(torch_device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(x_te.to(torch_device)).cpu()
    scores = torch.softmax(logits, dim=-1)[:, 1].numpy()
    y_np = y_te.numpy()
    auroc = _auroc_binary(scores, y_np)
    auprc = _auprc_binary(scores, y_np)

    row = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "method": "tstr",
        "train_size": int(x_tr.shape[0]),
        "test_size": int(x_te.shape[0]),
        "auroc": auroc,
        "auprc": auprc,
    }
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    write_header = not Path(output_csv).exists()
    with open(output_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    return row
