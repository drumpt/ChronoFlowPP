"""MIMIC-III dataset loader compatible with the ChronoFlow data pipeline.

Same shape-and-interface contract as ``EICUDataset``: class-stratified
``data_0`` / ``data_1`` arrays, a per-feature ``StandardScaler``, and
``__getitem__`` returning normalized tensors.

Source data
-----------
Expects the preprocessed pickle files produced by the upstream MIMIC-III
preprocessing step:
    {data_root}/train_patient_vital_preprocessed_no_imputation.pkl
    {data_root}/test_patient_vital_preprocessed_no_imputation.pkl
Each is a list of ``(x, y, nan_map, mask)`` tuples where:
  - x: (F=32, T=48) float — 20 lab measurements + 8 vitals + 4 demographics
  - y: scalar mortality label (0/1)
  - nan_map: per-feature missing counts (unused here)
  - mask: (F=32, T=48) binary — 1 = observed, 0 = missing

After loading, we transpose to (B, T=48, F=32) and split into class-stratified
arrays so the rest of the pipeline (scaler, sampling, label-conditional
generation) treats it identically to ``EICUDataset``.

Quantization variants
---------------------
The upstream preprocessing already buckets events into 1-hour bins (T=48). We
offer two output formats parameterised by ``quantize``:

  * ``quantize='hourly'`` (default) — every (sample, hour, feature) cell carries
    a value: observed cells use the bin mean, missing cells are forward-filled
    from the most recent observation along that feature's time axis (then
    zero-filled for any leading missing prefix). Dense, ready for any
    fixed-resolution model. This is "quantization at the current unit".

  * ``quantize='none'`` — only observed (sample, hour, feature) cells carry
    their measured value; missing cells stay zero. Sparse / no imputation —
    matches the upstream ``preprocess(...)`` output and the eICU ``no_quant``
    family. Use this with mask-aware models or to study the no-imputation
    setting.

Cached per-class numpy files are namespaced by quantize variant:
``mimic3_{split}_q{hourly,none}_data_{0,1}.npy`` (and ``..._targets.npy`` for
the blood_pressure task), so switching ``quantize`` does not invalidate the
other cache.

If the original pickle files are absent but pre-converted cached arrays exist
under ``data_root``, those are loaded directly (mirrors the eICU fast path).
"""

import os
import pickle
import numpy as np
import torch

from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

from data._scaler import fit_observed_scaler
from data._filter import filter_patients, monitor_stream_cap


EPS = 1e-5

# Feature ordering matches the upstream preprocessing (lab first, then vital,
# then demographics). Documented here for downstream interpretability.
LAB_IDS = [
    "ANION GAP", "ALBUMIN", "BICARBONATE", "BILIRUBIN", "CREATININE",
    "CHLORIDE", "GLUCOSE", "HEMATOCRIT", "HEMOGLOBIN", "LACTATE",
    "MAGNESIUM", "PHOSPHATE", "PLATELET", "POTASSIUM", "PTT",
    "INR", "PT", "SODIUM", "BUN", "WBC",
]
VITAL_IDS = [
    "HeartRate", "SysBP", "DiasBP", "MeanBP",
    "RespRate", "SpO2", "Glucose", "Temp",
]
DEMOGRAPHIC_NAMES = ["gender", "age", "ethnicity", "first_icu_stay"]
FEATURE_NAMES = LAB_IDS + VITAL_IDS + DEMOGRAPHIC_NAMES   # 20 + 8 + 4 = 32

# Index of the "MeanBP" column inside the (B, T, F) tensor — used by the
# blood_pressure regression task to peel off the target column.
MEANBP_INDEX = LAB_IDS.__len__() + VITAL_IDS.index("MeanBP")  # = 23


class Mimic3Dataset(Dataset):
    """MIMIC-III mortality (and optional blood_pressure) dataset.

    Parameters
    ----------
    data_root : str
        Directory holding either the preprocessed pickle files or the
        pre-converted ``mimic3_{split}_data_{0,1}.npy`` arrays.
    window : int
        Time-axis length. MIMIC-III preprocessing fixes this at 48 hours.
    save2npy : bool
        If True, after loading the pickles, write out ``mimic3_{split}_data_0.npy``
        and ``mimic3_{split}_data_1.npy`` (and ``_label.npy``) for fast reload.
    neg_one_to_one : bool
        Carried for parity with EICUDataset; consumers may rely on it.
    period : {'train', 'val', 'test'}
        Determines what ``__getitem__`` returns (val/test always include label).
    output_dir : str
        Where the diffusion ``samples/`` subdir gets created.
    split : {'train', 'val', 'test'}
        Which underlying split to load. The upstream preprocessing only ships
        train/test; ``val`` is carved out of train using ``val_frac`` /
        ``val_seed`` (deterministic stratified split per class).
    return_labels : bool
        Always-include-label flag for ``__getitem__`` even when ``period='train'``.
    task : {'mortality', 'blood_pressure'}
        ``mortality`` is the standard binary classification (matches EICU).
        ``blood_pressure``: drop the MeanBP column from features and use it
        as a continuous regression target.
    quantize : {'hourly', 'none'}
        ``'hourly'`` (default): forward-fill missing cells per feature so all
        T=48 hour bins carry a value (dense). Matches the "quantization at the
        current unit (1 hour)" path.
        ``'none'``: no imputation — missing cells stay 0 (sparse). Matches the
        eICU ``no_quant`` family / the upstream ``preprocess(...)``.
    val_frac : float
        Fraction of the train split reserved for validation. Ignored when
        ``split != 'val'`` and ``period != 'train'``.
    val_seed : int
        Seed for the train/val carve-out shuffle.
    """

    def __init__(
        self,
        data_root,
        window=48,
        save2npy=True,
        neg_one_to_one=True,
        period='train',
        output_dir='./output',
        split='train',
        return_labels=False,
        return_mask=True,
        task='mortality',
        quantize='hourly',
        val_frac=0.2,
        val_seed=42,
    ):
        super().__init__()
        assert period in ('train', 'val', 'test'), "period must be train, val, or test."
        assert split in ('train', 'val', 'test'), "split must be train, val, or test."
        assert task in ('mortality', 'blood_pressure'), "task must be mortality or blood_pressure."
        assert quantize in ('hourly', 'none'), "quantize must be 'hourly' or 'none'."

        self.auto_norm = neg_one_to_one
        self.save2npy = bool(save2npy)
        self.period = period
        self.split = split
        self.return_labels = bool(return_labels)
        self.return_mask = bool(return_mask)
        self.task = task
        self.quantize = quantize
        self.window = int(window)
        self.val_frac = float(val_frac)
        self.val_seed = int(val_seed)

        (self.data_0, self.data_1, self.mask_0, self.mask_1,
         self.scaler, self.targets) = self._read_data(data_root)

        # Stratified concatenation: class 0 first, class 1 second (mirrors EICU).
        self.rawdata = np.vstack([self.data_0, self.data_1])
        # Observation mask kept aligned with rawdata/samples (see physionet12).
        self.obs_mask = np.vstack([self.mask_0, self.mask_1])
        if self.task == 'mortality':
            self.labels = np.zeros(self.rawdata.shape[0], dtype=np.int64)
            self.labels[self.data_0.shape[0]:] = 1
        else:
            # blood_pressure: scalar regression target (MeanBP) per (B, T) — but
            # stratified concat order matches the rawdata order so just stack.
            self.labels = self.targets.astype(np.float32)
        self.rawdata, self.obs_mask, self.labels = filter_patients(
            self.rawdata, self.obs_mask, self.labels, name=f"mimic3/{self.split}",
            max_occasions=monitor_stream_cap(self.window),
        )

        self.dir = os.path.join(output_dir, 'samples')
        os.makedirs(self.dir, exist_ok=True)

        self.len = self.rawdata.shape[0]
        self.var_num = self.rawdata.shape[-1]
        self.samples = self.normalize(self.rawdata)
        self.sample_num = self.samples.shape[0]

    # ------------------------------------------------------------------ data
    def _read_data(self, data_root):
        if not isinstance(data_root, str) or not os.path.isdir(data_root):
            raise ValueError(
                f"Mimic3Dataset expects data_root to be a directory; got {data_root!r}"
            )

        # Cache filenames are namespaced by quantize variant so that switching
        # between 'hourly' and 'none' does not invalidate the other's cache.
        tag = f'q{self.quantize}'
        npy_0 = os.path.join(data_root, f'mimic3_{self.split}_{tag}_data_0.npy')
        npy_1 = os.path.join(data_root, f'mimic3_{self.split}_{tag}_data_1.npy')
        npy_targets = os.path.join(data_root, f'mimic3_{self.split}_{tag}_targets.npy')
        msk_0 = os.path.join(data_root, f'mimic3_{self.split}_{tag}_mask_0.npy')
        msk_1 = os.path.join(data_root, f'mimic3_{self.split}_{tag}_mask_1.npy')

        if all(os.path.exists(q) for q in (npy_0, npy_1, msk_0, msk_1)):
            data_0 = np.load(npy_0).astype(np.float32)
            data_1 = np.load(npy_1).astype(np.float32)
            mask_0 = np.load(msk_0).astype(np.uint8)
            mask_1 = np.load(msk_1).astype(np.uint8)
            targets = (
                np.load(npy_targets).astype(np.float32)
                if os.path.exists(npy_targets)
                else None
            )
        else:
            data_0, data_1, mask_0, mask_1, targets = self._load_from_pickles(data_root)
            if self.save2npy:
                np.save(npy_0, data_0.astype(np.float32))
                np.save(npy_1, data_1.astype(np.float32))
                np.save(msk_0, mask_0)
                np.save(msk_1, mask_1)
                if targets is not None:
                    np.save(npy_targets, targets.astype(np.float32))

        # Drop the MeanBP column from features for the BP regression task — its
        # values are the supervision signal and should not also be inputs.
        if self.task == 'blood_pressure':
            keep = [i for i in range(data_0.shape[-1]) if i != MEANBP_INDEX]
            data_0 = data_0[:, :, keep]
            data_1 = data_1[:, :, keep]
            mask_0 = mask_0[:, :, keep]
            mask_1 = mask_1[:, :, keep]

        # Build a per-feature StandardScaler. Match EICUDataset's manual fit
        # (avoid materialising the stacked array twice). Mean/var computed
        # across the whole train split; var/test reuse the same scaler when
        # split=='val' or 'test' is loaded later.
        scaler = fit_observed_scaler(
            [data_0, data_1], [mask_0, mask_1], data_0.shape[-1]
        )

        return data_0, data_1, mask_0, mask_1, scaler, targets

    def _load_from_pickles(self, data_root):
        """Load preprocessed pickle files, build (B, T, F) arrays, split val if needed."""
        # The upstream preprocessing only ships train/test; carve val out of train.
        if self.split in ('train', 'val'):
            pkl_path = os.path.join(
                data_root, 'train_patient_vital_preprocessed_no_imputation.pkl'
            )
        else:
            pkl_path = os.path.join(
                data_root, 'test_patient_vital_preprocessed_no_imputation.pkl'
            )
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(
                f"Mimic3 preprocessed pickle not found: {pkl_path}\n"
                "Either run the preprocessing pipeline to produce these "
                "files, or drop pre-converted mimic3_{split}_q{hourly,none}_data_{0,1}.npy "
                "files directly into data_root."
            )
        with open(pkl_path, 'rb') as fp:
            samples = pickle.load(fp)

        # samples: list of tuples (x, y, nan_map, mask)
        # x: (F=32, T=48); transpose to (T, F)
        xs = np.stack([np.asarray(t[0], dtype=np.float32).T for t in samples], axis=0)
        ys = np.asarray([t[1] for t in samples], dtype=np.float32)
        # nan_count is per-feature (F,), unused here
        # mask layout in pkl: 1 = observed, 0 = missing (matches the
        # `1 - masks` step done at preprocessing time before pickling).
        masks = np.stack([np.asarray(t[3], dtype=np.float32).T for t in samples], axis=0)

        if self.quantize == 'hourly':
            # Forward-fill imputation per (sample, feature) along the time axis,
            # then zero-fill any leading-missing prefix. This makes every
            # (sample, hour, feature) cell carry a value, which is what the
            # "1-hour quantized" mode means.
            xs = _forward_fill_3d(xs, masks)
        else:
            # 'none': minimal / no imputation. Missing cells stay 0 — purely
            # sparse, only observed (sample, hour, feature) cells nonzero.
            xs = np.where(masks > 0.5, xs, 0.0).astype(np.float32)
            xs = np.nan_to_num(xs, nan=0.0)

        # Carve val out of train when requested, deterministic per seed.
        if self.split in ('train', 'val'):
            rng = np.random.default_rng(self.val_seed)
            n = xs.shape[0]
            n_val = int(round(n * self.val_frac))
            perm = rng.permutation(n)
            val_idx = perm[:n_val]
            train_idx = perm[n_val:]
            keep = train_idx if self.split == 'train' else val_idx
            xs = xs[keep]
            ys = ys[keep]
            masks = masks[keep]

        # Mortality: stratify by integer label.
        labels_int = ys.astype(np.int64)
        data_0 = xs[labels_int == 0]
        data_1 = xs[labels_int == 1]
        mask_0 = masks[labels_int == 0]
        mask_1 = masks[labels_int == 1]
        if data_0.shape[0] == 0 or data_1.shape[0] == 0:
            raise ValueError(
                f"After {self.split} split, one class has zero samples "
                f"(class 0: {data_0.shape[0]}, class 1: {data_1.shape[0]}). "
                "Reduce val_frac or check the source pickle."
            )

        # Blood-pressure task target: per-sample mean of MeanBP across observed
        # timesteps (single scalar per sample, robust to missingness via mask).
        targets = None
        if self.task == 'blood_pressure':
            mbp = xs[:, :, MEANBP_INDEX]
            mbp_mask = masks[:, :, MEANBP_INDEX]
            denom = mbp_mask.sum(axis=1) + EPS
            targets = (mbp * mbp_mask).sum(axis=1) / denom
            # Reorder to match the class-stratified concatenation order.
            ordered = np.concatenate(
                [targets[labels_int == 0], targets[labels_int == 1]], axis=0
            )
            targets = ordered

        return data_0, data_1, mask_0, mask_1, targets

    # -------------------------------------------------------------- protocol
    def __getitem__(self, ind):
        x = torch.from_numpy(self.samples[ind, :, :]).float()
        out = [x]
        if self.period in ('val', 'test') or self.return_labels:
            y = self.labels[ind]
            out.append(
                torch.tensor(int(y), dtype=torch.long)
                if self.task == 'mortality'
                else torch.tensor(float(y), dtype=torch.float32)
            )
        if self.return_mask and getattr(self, "obs_mask", None) is not None:
            out.append(torch.from_numpy(self.obs_mask[ind]).bool())
        return out[0] if len(out) == 1 else tuple(out)

    def __len__(self):
        return self.sample_num

    # -------------------------------------------------------------- helpers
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


def _forward_fill_3d(xs, masks):
    """Forward-fill ``xs`` along the time axis using ``masks``.

    Parameters
    ----------
    xs : (B, T, F) float32
        Values, with arbitrary content where ``mask == 0``.
    masks : (B, T, F) float32 / bool
        1 = observed, 0 = missing.

    Returns
    -------
    (B, T, F) float32 array where every cell carries either the observed
    value at that timestep or, if missing, the most recent observed value
    along the same (sample, feature) trajectory. Leading-missing prefixes
    (no observation yet) stay 0.

    Implementation: cumulative-max of "last observed time index" gives, for
    every (b, t, f), the most recent t' <= t with mask==1 (or -1 if none).
    A single fancy-index gather then materialises the imputed tensor.
    Pure-numpy, no per-sample Python loops.
    """
    B, T, F = xs.shape
    obs = (masks > 0.5)

    # idx_obs[b, t, f] = t if observed else -1, then cumulative-max along T.
    t_idx = np.arange(T, dtype=np.int64)[None, :, None]               # (1,T,1)
    last_obs = np.where(obs, t_idx, -1).astype(np.int64)              # (B,T,F)
    last_obs = np.maximum.accumulate(last_obs, axis=1)                # (B,T,F)

    # Where there has been no observation yet, fill with 0 (after gather).
    gather_idx = np.where(last_obs >= 0, last_obs, 0)                 # (B,T,F)
    b_grid = np.arange(B, dtype=np.int64)[:, None, None]              # (B,1,1)
    f_grid = np.arange(F, dtype=np.int64)[None, None, :]              # (1,1,F)

    xs_clean = np.nan_to_num(xs, nan=0.0).astype(np.float32, copy=False)
    filled = xs_clean[b_grid, gather_idx, f_grid]                     # (B,T,F)
    filled = np.where(last_obs >= 0, filled, 0.0).astype(np.float32)
    return filled
