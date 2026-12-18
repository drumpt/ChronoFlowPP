"""MIMIC-IV dataset loader (training-time interface).

Reads the per-patient ``time_series.csv`` files produced by
``data/mimic4_v1.py`` (or the equivalent v3.1 ``data/mimic4.py`` notebook
port) and returns class-stratified ``(B, T, F)`` arrays compatible with
``Mimic3Dataset`` / ``EICUDataset``.

Source layout
-------------
::

    {data_root}/
        admissions_processed.csv         # has hadm_id, hospital_expire_flag
        label_dict.csv                   # label → label_code mapping
        {hadm_id}/time_series.csv        # per-patient wide format
                                         #   columns: hadm_id, time_stamp,
                                         #            Value_label_0, ...

``time_stamp`` is a datetime rebased onto ``2000-01-01 00:00:00`` so that
``time_stamp - 2000-01-01`` gives the elapsed time from each patient's first
charted event.

Window/binning
--------------
* ``window`` (default 2880) and ``bin_size_min`` (default 1) define the
  fixed grid: T bins of width ``bin_size_min`` minutes. 2880 × 1-min covers
  48 hours — matching ``Mimic3Dataset``'s default.
* ``quantize='hourly'`` → 1-hour bins (window=48, bin_size_min=60) with
  per-(sample, feature) forward-fill along the time axis.
* ``quantize='min'`` → 1-minute bins (window=2880, bin_size_min=1) with
  per-(sample, feature) forward-fill along the time axis.
* ``quantize='none'`` → observed cells only; missing cells stay 0.

Feature selection
-----------------
By default, restricts to the 30 ``IMPORTANT_FEATURE_NAMES`` from the
preprocess pipeline. Set ``feature_set='all'`` to keep every feature in
``label_dict.csv``.

Cache
-----
First call builds and writes ``mimic4_{split}_<tag>_data_{0,1}.npy`` under
``data_root``. Subsequent calls load the cache directly.
"""

import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from data._scaler import fit_observed_scaler
from data._filter import filter_patients, monitor_stream_cap
from torch.utils.data import Dataset


# 30 paper-important features (mirrors data/mimic4_v1.IMPORTANT_FEATURE_NAMES).
IMPORTANT_FEATURE_NAMES = [
    "Dextrose 5%", "Sterile Water", "Fentanyl", "Heparin Sodium", "Solution",
    "Propofol", "Phenylephrine", "Foley", "Norepinephrine", "Midazolam (Versed)",
    "pH", "Base Excess", "Calculated Total CO2", "pCO2", "pO2", "Glucose",
    "Sodium", "Bicarbonate", "Chloride", "Urea Nitrogen", "Creatinine",
    "Potassium", "Vasopressin", "Anion Gap", "Magnesium", "Calcium, Total",
    "Phosphate", "Gastric Meds", "Insulin - Regular", "Piggyback",
]


def _forward_fill_3d(xs: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Per (sample, feature) forward-fill along the time axis.

    ``masks`` is 1=observed, 0=missing. Cells with no prior observation stay 0.

    Forward-fill is independent per sample, so this runs in batch chunks: the
    ``(B, T, F)`` index arrays below are several times the size of the float32
    data (~12GB each at mimic4 scale as int64), which OOM-kills the process if
    built for the whole batch at once.
    """
    B, T, F = xs.shape
    t_idx = np.arange(T, dtype=np.int32)[None, :, None]
    out = np.zeros_like(xs, dtype=np.float32)
    chunk = max(1, min(B, 512))
    f_grid = np.arange(F, dtype=np.int32)[None, None, :]
    for start in range(0, B, chunk):
        stop = min(start + chunk, B)
        obs = masks[start:stop] > 0.5
        last_obs = np.where(obs, t_idx, -1).astype(np.int32)
        np.maximum.accumulate(last_obs, axis=1, out=last_obs)
        gather_idx = np.where(last_obs >= 0, last_obs, 0)
        b_grid = np.arange(stop - start, dtype=np.int32)[:, None, None]
        block = np.nan_to_num(xs[start:stop], nan=0.0).astype(np.float32, copy=False)
        filled = block[b_grid, gather_idx, f_grid]
        out[start:stop] = np.where(last_obs >= 0, filled, 0.0)
    return out


def _resolve_feature_columns(
    label_dict_csv: str, feature_set: str
) -> tuple[list[str], list[str]]:
    """Return (column_names_in_csv, feature_label_names) for the kept features.

    The wide CSV columns are ``Value_label_<int>`` where the int comes from
    label_dict.csv. ``feature_set='important'`` keeps only the 30 paper-canonical
    features; ``'all'`` keeps every label in label_dict.
    """
    label_df = pd.read_csv(label_dict_csv)
    name_to_code = dict(zip(label_df["label"], label_df["label_code"]))
    if feature_set == "important":
        kept = [n for n in IMPORTANT_FEATURE_NAMES if n in name_to_code]
    elif feature_set == "all":
        kept = list(label_df["label"])
    else:
        raise ValueError(f"feature_set must be 'important' or 'all'; got {feature_set!r}")
    cols = [f"Value_label_{name_to_code[n]}" for n in kept]
    return cols, kept


def _load_admission_labels(admissions_csv: str) -> dict[int, int]:
    """hadm_id → mortality (hospital_expire_flag) mapping."""
    df = pd.read_csv(admissions_csv)
    if "hospital_expire_flag" not in df.columns:
        # v1.0 lowercases at read time; v3.1 already lowercase. Both should match.
        raise KeyError(
            f"hospital_expire_flag column missing from {admissions_csv}; "
            f"available: {df.columns.tolist()}"
        )
    return dict(zip(df["hadm_id"].astype(int), df["hospital_expire_flag"].astype(int)))


def _bin_patient_csv(
    csv_path: str,
    feature_cols: list[str],
    T: int,
    bin_size_min: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin a single patient's wide time_series.csv onto a fixed (T, F) grid.

    Returns (vals, mask) of shape (T, F).
    """
    df = pd.read_csv(csv_path)
    if "time_stamp" not in df.columns:
        raise ValueError(f"time_stamp column missing from {csv_path}")

    # time_stamp was rebased onto 2000-01-01 in the preprocess step. Compute
    # minutes elapsed since that anchor.
    base = pd.Timestamp("2000-01-01 00:00:00")
    ts = pd.to_datetime(df["time_stamp"], format="%Y-%m-%d %H:%M:%S")
    minutes = ((ts - base).dt.total_seconds() / 60.0).to_numpy(dtype=np.float64)
    bin_idx = np.floor(minutes / bin_size_min).astype(np.int64)
    in_range = (bin_idx >= 0) & (bin_idx < T)
    bin_idx = bin_idx[in_range]
    df = df.loc[in_range].reset_index(drop=True)

    F = len(feature_cols)
    vals = np.zeros((T, F), dtype=np.float64)
    counts = np.zeros((T, F), dtype=np.int64)

    if len(bin_idx) == 0:
        return vals.astype(np.float32), counts.astype(np.float32)

    # Vectorize per feature column. Each column may have NaNs (missing
    # observations for that label at that timestamp).
    for fi, col in enumerate(feature_cols):
        if col not in df.columns:
            continue
        v = df[col].to_numpy(dtype=np.float64)
        observed = np.isfinite(v)
        if not observed.any():
            continue
        bi = bin_idx[observed]
        vv = v[observed]
        # Aggregate sums and counts via bincount.
        sums = np.bincount(bi, weights=vv, minlength=T)
        cts = np.bincount(bi, minlength=T)
        vals[:, fi] += sums
        counts[:, fi] += cts

    masks = (counts > 0).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = np.where(counts > 0, vals / np.maximum(counts, 1), 0.0)
    return vals.astype(np.float32), masks


class Mimic4Dataset(Dataset):
    """MIMIC-IV mortality dataset (training-time interface).

    Parameters
    ----------
    data_root : str
        Directory holding the per-patient ``{hadm_id}/time_series.csv`` files
        plus ``admissions_processed.csv`` and ``label_dict.csv``. This is the
        ``raw_out`` of ``data/mimic4_v1.py``.
    window : int
        Number of bins along the time axis (default 2880).
    bin_size_min : int
        Bin width in minutes (default 1). ``window * bin_size_min = 2880 min
        = 48 h`` by default.
    save2npy : bool
        Cache binned per-class arrays under ``data_root``.
    neg_one_to_one : bool
        Carried for parity with EICUDataset / Mimic3Dataset.
    period : {'train', 'val', 'test'}
        Determines whether ``__getitem__`` returns labels.
    output_dir : str
        Where the diffusion ``samples/`` subdir gets created.
    split : {'train', 'val', 'test'}
        Which underlying split to load.
    return_labels : bool
        Force-include label in ``__getitem__`` even when ``period='train'``.
    quantize : {'hourly', 'min', 'none'}
        ``'hourly'`` → 1-hour bins (window=48, bin_size_min=60) with forward-fill.
        ``'min'`` → 1-minute bins (window=2880, bin_size_min=1) with forward-fill.
        ``'none'`` → leave missing cells as 0.
    feature_set : {'important', 'all'}
        ``'important'`` → 30 paper-canonical features (default).
        ``'all'`` → every label in label_dict.csv.
    val_frac, test_frac : float
        Fractions reserved for val / test (deterministic random split).
    val_seed : int
        Seed for the train/val/test carve-out shuffle.
    """

    def __init__(
        self,
        data_root: str,
        window: int = 2880,
        bin_size_min: int = 1,
        save2npy: bool = True,
        neg_one_to_one: bool = True,
        period: str = "train",
        output_dir: str = "./output",
        split: str = "train",
        return_labels: bool = False,
        return_mask: bool = True,
        quantize: str = "hourly",
        feature_set: str = "important",
        val_frac: float = 0.1,
        test_frac: float = 0.2,
        val_seed: int = 42,
    ):
        super().__init__()
        assert period in ("train", "val", "test"), "period must be train/val/test."
        assert split in ("train", "val", "test"), "split must be train/val/test."
        assert quantize in ("hourly", "min", "none"), "quantize must be 'hourly', 'min', or 'none'."
        assert feature_set in ("important", "all"), "feature_set must be 'important' or 'all'."

        if not os.path.isdir(data_root):
            raise ValueError(f"data_root must be a directory; got {data_root!r}")

        self.auto_norm = neg_one_to_one
        self.save2npy = bool(save2npy)
        self.period = period
        self.split = split
        self.return_labels = bool(return_labels)
        self.return_mask = bool(return_mask)
        self.quantize = quantize
        self.window = int(window)
        self.bin_size_min = int(bin_size_min)
        self.feature_set = feature_set
        self.val_frac = float(val_frac)
        self.test_frac = float(test_frac)
        self.val_seed = int(val_seed)

        tag = (
            f"q{self.quantize}_w{self.window}_bm{self.bin_size_min:.6f}"
            f"_{self.feature_set}"
        )
        npy_0 = os.path.join(data_root, f"mimic4_{self.split}_{tag}_data_0.npy")
        npy_1 = os.path.join(data_root, f"mimic4_{self.split}_{tag}_data_1.npy")
        mask_0 = os.path.join(data_root, f"mimic4_{self.split}_{tag}_mask_0.npy")
        mask_1 = os.path.join(data_root, f"mimic4_{self.split}_{tag}_mask_1.npy")

        if all(os.path.exists(p) for p in (npy_0, npy_1, mask_0, mask_1)):
            self.data_0 = np.load(npy_0).astype(np.float32)
            self.data_1 = np.load(npy_1).astype(np.float32)
            self.mask_0 = np.load(mask_0).astype(np.uint8)
            self.mask_1 = np.load(mask_1).astype(np.uint8)
        else:
            (self.data_0, self.data_1,
             self.mask_0, self.mask_1) = self._build_arrays(data_root)
            if self.save2npy:
                np.save(npy_0, self.data_0.astype(np.float32))
                np.save(npy_1, self.data_1.astype(np.float32))
                np.save(mask_0, self.mask_0)
                np.save(mask_1, self.mask_1)

        self.scaler = fit_observed_scaler(
            [self.data_0, self.data_1], [self.mask_0, self.mask_1], self.data_0.shape[-1]
        )

        self.rawdata = np.vstack([self.data_0, self.data_1])
        # Observation mask kept aligned with rawdata/samples (see physionet12).
        self.obs_mask = np.vstack([self.mask_0, self.mask_1])
        self.labels = np.zeros(self.rawdata.shape[0], dtype=np.int64)
        self.labels[self.data_0.shape[0]:] = 1
        self.rawdata, self.obs_mask, self.labels = filter_patients(
            self.rawdata, self.obs_mask, self.labels, name=f"mimic4/{self.split}",
            max_occasions=monitor_stream_cap(self.window),
        )

        self.dir = os.path.join(output_dir, "samples")
        os.makedirs(self.dir, exist_ok=True)

        self.len = self.rawdata.shape[0]
        self.var_num = self.rawdata.shape[-1]
        self.samples = self.normalize(self.rawdata)
        self.sample_num = self.samples.shape[0]

    def _build_arrays(self, data_root: str) -> tuple[np.ndarray, np.ndarray]:
        """Walk per-patient CSVs, bin onto the fixed grid, stratify by mortality."""
        admissions_csv = os.path.join(data_root, "admissions_processed.csv")
        label_dict_csv = os.path.join(data_root, "label_dict.csv")
        if not os.path.exists(admissions_csv):
            raise FileNotFoundError(
                f"{admissions_csv} not found — run data/mimic4_v1.py first to "
                f"produce the per-patient layout under {data_root!r}."
            )
        if not os.path.exists(label_dict_csv):
            raise FileNotFoundError(f"{label_dict_csv} not found.")

        feature_cols, _kept_names = _resolve_feature_columns(
            label_dict_csv, self.feature_set
        )
        F = len(feature_cols)
        if F == 0:
            raise ValueError("No features resolved — check feature_set/label_dict.csv.")

        hadm_to_mort = _load_admission_labels(admissions_csv)

        # List per-patient csvs that match a known hadm_id.
        all_csvs = []
        for entry in sorted(os.listdir(data_root)):
            if not entry.isdigit():
                continue
            try:
                hadm_id = int(entry)
            except ValueError:
                continue
            if hadm_id not in hadm_to_mort:
                continue
            csv_path = os.path.join(data_root, entry, "time_series.csv")
            if not os.path.exists(csv_path):
                continue
            all_csvs.append((hadm_id, csv_path))

        if len(all_csvs) == 0:
            raise ValueError(
                f"No per-patient time_series.csv files found under {data_root!r}; "
                f"have you run data/mimic4_v1.py?"
            )

        # Bin each patient onto (T, F).
        try:
            from tqdm import tqdm  # local import — optional dep
            iterator = tqdm(all_csvs, desc=f"binning mimic4 {self.split}")
        except ImportError:
            iterator = all_csvs

        # Fill preallocated arrays instead of building per-patient lists and
        # np.stack-ing them: at mimic4 scale (18577, 2880, 29) each float32
        # copy is ~6GB, and list + stack keeps two of them alive at once,
        # which is enough to get the process OOM-killed on a busy machine.
        n_patients = len(all_csvs)
        xs = np.zeros((n_patients, self.window, len(feature_cols)), np.float32)
        masks = np.zeros((n_patients, self.window, len(feature_cols)), bool)
        labels = np.empty(n_patients, dtype=np.int64)
        for i, (hadm_id, csv_path) in enumerate(iterator):
            v, m = _bin_patient_csv(
                csv_path, feature_cols, self.window, self.bin_size_min
            )
            xs[i] = v
            masks[i] = m > 0.5
            labels[i] = hadm_to_mort[hadm_id]

        if self.quantize in ("hourly", "min"):
            xs = _forward_fill_3d(xs, masks)
        else:
            xs = np.where(masks > 0.5, xs, 0.0).astype(np.float32)
            xs = np.nan_to_num(xs, nan=0.0)

        # Deterministic train/val/test split.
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
        labels = labels[keep]

        data_0 = xs[labels == 0]
        data_1 = xs[labels == 1]
        mask_0 = (masks[labels == 0] > 0.5).astype(np.uint8)
        mask_1 = (masks[labels == 1] > 0.5).astype(np.uint8)
        if data_0.shape[0] == 0 or data_1.shape[0] == 0:
            raise ValueError(
                f"After {self.split} split, one class has zero samples "
                f"(class 0: {data_0.shape[0]}, class 1: {data_1.shape[0]}). "
                "Reduce val_frac/test_frac or check the source data."
            )
        return data_0, data_1, mask_0, mask_1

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
