"""PhysioNet 2012 Challenge dataset loader.

Adapted from /home/andy/hdd/SPAM/dataloader/physionet12.py into the same
shape-and-interface contract as ``EICUDataset``: class-stratified
``data_0`` / ``data_1`` arrays of shape ``(B, T, F)``, a per-feature
``StandardScaler``, and ``__getitem__`` returning normalized tensors.

Source data
-----------
Reads SPAM-format processed records from
``set-a_{quantization}.pt`` (and optionally ``set-b_{quantization}.pt``)
under ``data_root`` or ``pt_source_dir``. Each .pt is a pickled list of
``(record_id, tt, vals, mask, label)`` tuples — 41 features per record,
mortality (in-hospital death) as the scalar label, ``tt`` in hours.

Default ``data_root`` is ``./data/datasets/physionet12``, which holds the
SPAM-format ``set-a_*.pt`` / ``set-b_*.pt`` checkpoints copied from
``/home/andy/hdd/datasets/TSDG_data/physionet/PhysioNet/processed``.

After loading the records, observations are bucketed onto a fixed
``window`` -length hourly grid (averaging within bin), stratified by the
mortality label, and cached as
``physionet12_{split}_{tag}_data_{0,1}.npy`` under ``data_root``.

Quantization variants
---------------------
  * ``quantize='hourly'`` (default) — every (sample, hour, feature) cell
    carries a value: observed cells take the bin mean, missing cells are
    forward-filled along the time axis (zero-fill leading-missing prefix).
  * ``quantize='none'`` — observed cells only; missing cells stay zero.
"""

import os

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from data._scaler import fit_observed_scaler
from data._filter import filter_patients, monitor_stream_cap
from torch.utils.data import Dataset


# 41 PhysioNet 2012 variables (5 demographics + 36 lab/vital). Order preserved
# from the SPAM/latent-ODE reference so cached .pt files load correctly.
PARAMS = [
    "Age", "Gender", "Height", "ICUType", "Weight",
    "Albumin", "ALP", "ALT", "AST", "Bilirubin",
    "BUN", "Cholesterol", "Creatinine", "DiasABP", "FiO2",
    "GCS", "Glucose", "HCO3", "HCT", "HR",
    "K", "Lactate", "Mg", "MAP", "MechVent",
    "Na", "NIDiasABP", "NIMAP", "NISysABP", "PaCO2",
    "PaO2", "pH", "Platelets", "RespRate", "SaO2",
    "SysABP", "Temp", "TroponinI", "TroponinT", "Urine",
    "WBC",
]
N_FEATURES = len(PARAMS)

DEFAULT_PT_SOURCE_DIR = "./data/datasets/physionet12"


def _find_pt_source(filename, data_root, pt_source_dir):
    """Look for ``filename`` under ``data_root`` then ``pt_source_dir``."""
    for d in (data_root, pt_source_dir, DEFAULT_PT_SOURCE_DIR):
        if d is None:
            continue
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None


def _bin_records_to_grid(records, T, n_features, bin_size_hours=1.0):
    """Bin SPAM-style ``(record_id, tt, vals, mask, label)`` tuples onto a fixed
    grid of length ``T``.

    Each observation at time ``t`` (in hours) is assigned to bin
    ``min(int(t / bin_size_hours), T-1)``. Multiple obs in the same bin are
    averaged. Defaults to ``bin_size_hours=1.0`` (hourly grid). Returns:

        xs    : (B, T, F) float32 — bin means (zero where no obs)
        masks : (B, T, F) float32 — 1 if any obs in bin, else 0
        labels: (B,)      int64   — mortality label (0/1), -1 if missing
    """
    B = len(records)
    xs = np.zeros((B, T, n_features), dtype=np.float64)
    counts = np.zeros((B, T, n_features), dtype=np.int64)
    labels = np.full((B,), -1, dtype=np.int64)

    for b, (_, tt, vals, mask, label) in enumerate(records):
        tt_np = tt.cpu().numpy() if torch.is_tensor(tt) else np.asarray(tt)
        vals_np = vals.cpu().numpy() if torch.is_tensor(vals) else np.asarray(vals)
        mask_np = mask.cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
        bin_idx = np.clip(np.floor(tt_np / bin_size_hours).astype(np.int64), 0, T - 1)
        for t_step, bi in enumerate(bin_idx):
            obs_f = mask_np[t_step] > 0.5
            xs[b, bi, obs_f] += vals_np[t_step, obs_f]
            counts[b, bi, obs_f] += 1
        if label is not None:
            labels[b] = int(label.item() if torch.is_tensor(label) else label)

    masks = (counts > 0).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        xs = np.where(counts > 0, xs / np.maximum(counts, 1), 0.0)
    return xs.astype(np.float32), masks, labels


def _forward_fill_3d(xs, masks):
    """Forward-fill ``xs`` along the time axis using ``masks``.

    ``masks`` is 1=observed / 0=missing. Cells with no prior observation stay 0.
    """
    B, T, F = xs.shape
    obs = (masks > 0.5)
    t_idx = np.arange(T, dtype=np.int64)[None, :, None]
    last_obs = np.where(obs, t_idx, -1).astype(np.int64)
    last_obs = np.maximum.accumulate(last_obs, axis=1)
    gather_idx = np.where(last_obs >= 0, last_obs, 0)
    b_grid = np.arange(B, dtype=np.int64)[:, None, None]
    f_grid = np.arange(F, dtype=np.int64)[None, None, :]
    xs_clean = np.nan_to_num(xs, nan=0.0).astype(np.float32, copy=False)
    filled = xs_clean[b_grid, gather_idx, f_grid]
    filled = np.where(last_obs >= 0, filled, 0.0).astype(np.float32)
    return filled


class PhysioNet12Dataset(Dataset):
    """PhysioNet 2012 Challenge mortality dataset.

    Parameters
    ----------
    data_root : str
        Directory used both for ``.npy`` cache and (optionally) the source
        ``set-a_<q>.pt`` / ``set-b_<q>.pt`` files. If the .pt files are not
        in ``data_root``, the loader falls back to ``pt_source_dir`` then to
        the default SPAM cache path.
    window : int
        Time-axis length in hours. PhysioNet 2012 stays cap at 48h.
    save2npy : bool
        Cache the per-class binned arrays under ``data_root``.
    neg_one_to_one : bool
        Carried for parity with EICUDataset / Mimic3Dataset.
    period : {'train', 'val', 'test'}
        Determines whether ``__getitem__`` returns labels.
    output_dir : str
        Where the diffusion ``samples/`` subdir gets created.
    split : {'train', 'val', 'test'}
        Which underlying split to load. We carve train/val/test from set-a
        deterministically using ``val_seed``.
    return_labels : bool
        Force-include label in ``__getitem__`` even when ``period='train'``.
    quantize : {'hourly', 'none'}
        ``'hourly'``: forward-fill missing cells per (sample, feature). Dense.
        ``'none'``: missing cells stay 0. Sparse.
    quantization : float
        Time-bucket size used by the SPAM-format .pt source (in hours). Must
        match the suffix in ``set-a_<q>.pt`` / ``set-b_<q>.pt`` to find the
        file. Common values: 0.016 (1 min), 0.1 (6 min), 1.0 (1 h).
    pt_source_dir : str or None
        Optional override directory holding the SPAM ``set-a_<q>.pt`` cache.
    val_frac, test_frac : float
        Fractions of set-a reserved for val / test (deterministic split).
    val_seed : int
        Seed for the train/val/test carve-out shuffle.
    """

    def __init__(
        self,
        data_root="./data/datasets/physionet12",
        window=48,
        save2npy=True,
        neg_one_to_one=True,
        period="train",
        output_dir="./output",
        split="train",
        return_labels=False,
        return_mask=True,
        quantize="hourly",
        quantization=0.1,
        bin_size_hours=1.0,
        pt_source_dir=None,
        val_frac=0.1,
        test_frac=0.2,
        val_seed=42,
    ):
        super().__init__()
        assert period in ("train", "val", "test"), "period must be train/val/test."
        assert split in ("train", "val", "test"), "split must be train/val/test."
        assert quantize in ("hourly", "none", "ffill"), "quantize must be 'hourly', 'none', or 'ffill'."

        self.auto_norm = neg_one_to_one
        self.save2npy = bool(save2npy)
        self.period = period
        self.split = split
        self.return_labels = bool(return_labels)
        self.return_mask = bool(return_mask)
        self.quantize = quantize
        self.window = int(window)
        self.quantization = float(quantization)
        self.bin_size_hours = float(bin_size_hours)
        self.pt_source_dir = pt_source_dir
        self.val_frac = float(val_frac)
        self.test_frac = float(test_frac)
        self.val_seed = int(val_seed)

        if not os.path.isdir(data_root):
            os.makedirs(data_root, exist_ok=True)

        # Bin size encoded in minutes with fixed precision so that
        # bin_size_hours = 1/60 (≈0.01666... in float) and
        # bin_size_hours = 0.01666666666666667 produce the same cache filename.
        bin_min = round(self.bin_size_hours * 60.0, 6)
        tag = (
            f"q{self.quantize}_w{self.window}_qz{self.quantization}"
            f"_bm{bin_min:.6f}"
        )
        npy_0 = os.path.join(
            data_root, f"physionet12_{self.split}_{tag}_data_0.npy"
        )
        npy_1 = os.path.join(
            data_root, f"physionet12_{self.split}_{tag}_data_1.npy"
        )
        mask_0 = os.path.join(
            data_root, f"physionet12_{self.split}_{tag}_mask_0.npy"
        )
        mask_1 = os.path.join(
            data_root, f"physionet12_{self.split}_{tag}_mask_1.npy"
        )

        if (
            os.path.exists(npy_0)
            and os.path.exists(npy_1)
            and os.path.exists(mask_0)
            and os.path.exists(mask_1)
        ):
            self.data_0 = np.load(npy_0).astype(np.float32)
            self.data_1 = np.load(npy_1).astype(np.float32)
            self.mask_0 = np.load(mask_0).astype(np.uint8)
            self.mask_1 = np.load(mask_1).astype(np.uint8)
        else:
            pt_filename = f"set-a_{self.quantization}.pt"
            pt_path = _find_pt_source(pt_filename, data_root, self.pt_source_dir)
            if pt_path is None:
                raise FileNotFoundError(
                    f"PhysioNet 2012 source file {pt_filename!r} not found in "
                    f"{data_root!r}, {self.pt_source_dir!r}, or "
                    f"{DEFAULT_PT_SOURCE_DIR!r}. Drop the SPAM-format .pt file "
                    f"into one of those directories."
                )
            records = torch.load(pt_path, map_location="cpu", weights_only=False)
            records = [r for r in records if r[4] is not None]

            xs, masks, labels = _bin_records_to_grid(
                records,
                T=self.window,
                n_features=N_FEATURES,
                bin_size_hours=self.bin_size_hours,
            )

            if self.quantize in ("hourly", "ffill"):
                xs = _forward_fill_3d(xs, masks)
            else:  # none
                xs = np.where(masks > 0.5, xs, 0.0).astype(np.float32)
                xs = np.nan_to_num(xs, nan=0.0)

            # Deterministic train/val/test carve-out from set-a.
            rng = np.random.default_rng(self.val_seed)
            n = xs.shape[0]
            perm = rng.permutation(n)
            n_test = int(round(n * self.test_frac))
            n_val = int(round(n * self.val_frac))
            test_idx = perm[:n_test]
            val_idx = perm[n_test:n_test + n_val]
            train_idx = perm[n_test + n_val:]
            keep = {"train": train_idx, "val": val_idx, "test": test_idx}[self.split]

            xs = xs[keep]
            masks = masks[keep]
            split_labels = labels[keep]

            self.data_0 = xs[split_labels == 0]
            self.data_1 = xs[split_labels == 1]
            self.mask_0 = (masks[split_labels == 0] > 0.5).astype(np.uint8)
            self.mask_1 = (masks[split_labels == 1] > 0.5).astype(np.uint8)
            if self.data_0.shape[0] == 0 or self.data_1.shape[0] == 0:
                raise ValueError(
                    f"After {self.split} split, one class has zero samples "
                    f"(class 0: {self.data_0.shape[0]}, class 1: {self.data_1.shape[0]}). "
                    "Reduce val_frac/test_frac or check the source data."
                )
            if self.save2npy:
                np.save(npy_0, self.data_0.astype(np.float32))
                np.save(npy_1, self.data_1.astype(np.float32))
                np.save(mask_0, self.mask_0)
                np.save(mask_1, self.mask_1)

        self.scaler = fit_observed_scaler(
            [self.data_0, self.data_1], [self.mask_0, self.mask_1], self.data_0.shape[-1]
        )

        self.rawdata = np.vstack([self.data_0, self.data_1])
        # Observation mask kept aligned with rawdata/samples. Every loader in
        # this repo used to compute this and throw it away, forcing the model
        # to re-derive it with change detection on forward-filled values.
        self.obs_mask = np.vstack([self.mask_0, self.mask_1])
        self.labels = np.zeros(self.rawdata.shape[0], dtype=np.int64)
        self.labels[self.data_0.shape[0]:] = 1
        self.rawdata, self.obs_mask, self.labels = filter_patients(
            self.rawdata, self.obs_mask, self.labels, name=f"physionet12/{self.split}",
            max_occasions=monitor_stream_cap(self.window),
        )

        self.dir = os.path.join(output_dir, "samples")
        os.makedirs(self.dir, exist_ok=True)

        self.len = self.rawdata.shape[0]
        self.var_num = self.rawdata.shape[-1]
        self.samples = self.normalize(self.rawdata)
        self.sample_num = self.samples.shape[0]

    def __getitem__(self, ind):
        x = torch.from_numpy(self.samples[ind, :, :]).float()
        out = [x]
        if self.period in ("val", "test") or self.return_labels:
            out.append(torch.tensor(int(self.labels[ind]), dtype=torch.long))
        if self.return_mask and getattr(self, "obs_mask", None) is not None:
            out.append(torch.from_numpy(self.obs_mask[ind]).bool())
        return out[0] if len(out) == 1 else tuple(out)

    def __len__(self):
        return self.sample_num

    def normalize(self, sq):
        sq_arr = np.asarray(sq)
        norm = (sq_arr - self.scaler.mean_) / self.scaler.scale_
        # Keep unobserved cells at exactly 0 (stored as 0; would otherwise land
        # at -mean/scale and read as a measurement). Decide "unobserved" from
        # the mask when it describes this array: a stored 0 can be a real
        # reading, and the old `sq_arr == 0` test silently zeroed those.
        # Generated grids passed in from utils/evaluate.py have no mask and
        # use 0 as their missing sentinel, hence the size check and fallback.
        obs_mask = getattr(self, "obs_mask", None)
        if obs_mask is not None and obs_mask.size == sq_arr.size:
            norm = np.where(obs_mask.reshape(sq_arr.shape) > 0, norm, 0.0)
        else:
            norm = np.where(sq_arr == 0, 0.0, norm)
        return norm.reshape(-1, self.window, self.var_num)

    def unnormalize(self, sq):
        data = self.scaler.inverse_transform(sq.reshape(-1, self.var_num))
        return data.reshape(-1, self.window, self.var_num)
