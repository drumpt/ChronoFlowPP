"""UCI Person Activity (Localization) dataset loader.

Adapted from /home/andy/hdd/SPAM/dataloader/activity.py into the same
shape-and-interface contract used by physionet12.py / mimic3.py:
class-stratified ``(B, T, F)`` arrays, a per-feature ``StandardScaler``,
and ``__getitem__`` returning normalized tensors.

Source data
-----------
Reads the SPAM-style cache ``data.pt`` produced by
``PersonActivity.load_and_preprocess_data()``: a pickled list of
``(record_id, tt, vals, mask, labels)`` tuples where:
  - record_id : str — first letter is person id (A..)
  - tt        : (T_var,) tensor — quantized timestamps
  - vals      : (T_var, 12) tensor — 4 tags x 3 axes
  - mask      : (T_var, 12) tensor — 1 = observed, 0 = missing
  - labels    : (T_var, 7) tensor — one-hot per step over the 7 merged
    activity classes (see ``LABEL_DICT``).

Records are SPAM-format windows of ``max_seq_length=50`` with stride 25
(half-window overlap). Loader fallback locations for ``data.pt``:
  1. ``{data_root}/data.pt``
  2. ``{data_root}/PersonActivity/processed/data.pt``
  3. ``{pt_source_dir}/data.pt``
  4. ``DEFAULT_PT_SOURCE_DIR``

Quantize variants
-----------------
  * ``quantize='none'`` (default) — observed cells carry the SPAM-format
    value; missing cells stay 0. Sparse / no imputation. Matches the
    default SPAM behavior.
  * ``quantize='forward_fill'`` — missing cells take the most recent
    observed value along the same (sample, feature) trajectory. Leading
    missing prefixes stay 0.

Per-sample labels
-----------------
SPAM's labels are dense (per timestep, multi-class one-hot). We collapse
to a single label per window by majority vote: argmax of summed one-hot
labels across time. Windows whose label sums are all zero (no labeled
step) are dropped.

Class layout
------------
The 7 classes follow the SPAM merge:
  0 walking, 1 falling, 2 lying / lying down, 3 sitting / sitting down,
  4 standing up (from lying / sitting / sit-on-grnd),
  5 on all fours, 6 sitting on the ground.

Set ``binarize_to`` (e.g. ``{0: [0], 1: [1, 2, 3, 4, 5, 6]}``) to merge
into 2 classes; in that case ``data_0``/``data_1`` aliases are exposed
for compatibility with the binary-stratified contract used by
``EICUDataset`` etc.
"""

import os

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from data._scaler import fit_observed_scaler
from data._filter import filter_patients, monitor_stream_cap
from torch.utils.data import Dataset


# 4 tags x 3 axes = 12 sensor channels. Order preserved from SPAM/latent-ODE.
TAG_IDS = [
    "010-000-024-033",  # ANKLE_LEFT
    "010-000-030-096",  # ANKLE_RIGHT
    "020-000-033-111",  # CHEST
    "020-000-032-221",  # BELT
]
N_FEATURES = len(TAG_IDS) * 3  # 12

# SPAM merges the 11 raw activity names into 7 classes.
LABEL_DICT = {
    "walking": 0,
    "falling": 1,
    "lying": 2,
    "lying down": 2,
    "sitting": 3,
    "sitting down": 3,
    "standing up from lying": 4,
    "standing up from sitting": 4,
    "standing up from sit on grnd": 4,
    "on all fours": 5,
    "sitting on the ground": 6,
}
N_CLASSES = 7

DEFAULT_PT_SOURCE_DIR = "./data/datasets/activity/PersonActivity/processed"


def _find_pt_source(filename, data_root, pt_source_dir):
    """Look for ``filename`` under ``data_root``, ``pt_source_dir``, default."""
    candidates = []
    if data_root is not None:
        candidates.append(os.path.join(data_root, filename))
        candidates.append(os.path.join(data_root, "PersonActivity", "processed", filename))
    if pt_source_dir is not None:
        candidates.append(os.path.join(pt_source_dir, filename))
    candidates.append(os.path.join(DEFAULT_PT_SOURCE_DIR, filename))
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _person_id_from_record(record_id):
    """First character of record_id is the person id (A..)."""
    if isinstance(record_id, bytes):
        record_id = record_id.decode()
    return ord(str(record_id)[0]) - ord("A")


def _records_to_grid(records, T, n_features, n_classes):
    """Pad/truncate SPAM-format records to a fixed ``(B, T, F)`` grid.

    Each observation is placed at its own timestamp ``tt`` (rounded to the
    integer grid); timesteps with no observation stay zero with mask=0.

    Returns
    -------
    xs    : (B, T, F) float32 — observed values (0 where mask=0)
    masks : (B, T, F) float32 — 1 where observed, 0 where missing
    labels: (B,)      int64   — per-window majority class (-1 if undef)
    persons: (B,)     int64   — person id derived from record_id
    """
    B = len(records)
    xs = np.zeros((B, T, n_features), dtype=np.float32)
    masks = np.zeros((B, T, n_features), dtype=np.float32)
    label_sums = np.zeros((B, n_classes), dtype=np.int64)
    persons = np.full((B,), -1, dtype=np.int64)

    for b, rec in enumerate(records):
        record_id, tt, vals, mask, lbls = rec
        vals_np = vals.cpu().numpy() if torch.is_tensor(vals) else np.asarray(vals)
        mask_np = mask.cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
        lbls_np = lbls.cpu().numpy() if torch.is_tensor(lbls) else np.asarray(lbls)
        tt_np = tt.cpu().numpy() if torch.is_tensor(tt) else np.asarray(tt)

        # Place each observation at its own timestamp. Writing them at
        # positions 0..L-1 instead (which is what this used to do) throws the
        # timestamps away and turns an irregular series into a dense regular
        # one: every step observed, exactly one sensor per step.
        slot = np.rint(tt_np).astype(np.int64)
        keep = (slot >= 0) & (slot < T)
        n_obs = min(int(vals_np.shape[0]), int(mask_np.shape[0]), len(slot))
        keep = keep[:n_obs]
        slot = slot[:n_obs][keep]
        xs[b, slot] = vals_np[:n_obs][keep].astype(np.float32, copy=False)
        masks[b, slot] = mask_np[:n_obs][keep].astype(np.float32, copy=False)
        # SPAM stores labels as (T, 11) one-hot but only writes positions
        # 0..6 (per ``label_dict``). Slice to the first n_classes columns.
        lbls_slice = lbls_np[:n_obs][keep][:, :n_classes]
        label_sums[b] = lbls_slice.sum(axis=0).astype(np.int64, copy=False)

        try:
            persons[b] = _person_id_from_record(record_id)
        except (TypeError, ValueError, IndexError):
            persons[b] = -1

    # Per-window label: majority class. Drop windows with zero labeled steps.
    labels = np.full((B,), -1, dtype=np.int64)
    has_label = label_sums.sum(axis=1) > 0
    labels[has_label] = label_sums[has_label].argmax(axis=1)
    return xs, masks, labels, persons


def _forward_fill_3d(xs, masks):
    """Forward-fill ``xs`` along the time axis using ``masks`` (1=observed)."""
    B, T, F = xs.shape
    obs = masks > 0.5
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


def _apply_binarize(labels, binarize_to):
    """Map per-window labels to {0, 1} using ``{0: [src...], 1: [src...]}``.

    Windows whose label is in neither bucket get -1 (dropped by caller).
    """
    new = np.full_like(labels, -1)
    for tgt, srcs in binarize_to.items():
        for src in srcs:
            new[labels == int(src)] = int(tgt)
    return new


class ActivityDataset(Dataset):
    """UCI Person Activity dataset.

    Parameters
    ----------
    data_root : str
        Directory used both for ``.npy`` cache and (optionally) the source
        ``data.pt`` file. If ``data.pt`` is not in ``data_root``, the
        loader falls back to ``pt_source_dir`` then ``DEFAULT_PT_SOURCE_DIR``.
    window : int
        Time-axis length per window. SPAM defaults to 50.
    save2npy : bool
        Cache the per-class binned arrays under ``data_root``.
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
    quantize : {'none', 'forward_fill'}
        ``'none'``: missing cells stay 0 (sparse).
        ``'forward_fill'``: forward-fill along time, leading prefix stays 0.
    binarize_to : dict[int, list[int]] or None
        If set (e.g. ``{0: [0], 1: [1, 2, 3, 4, 5, 6]}``), merge labels into
        2 classes and expose ``data_0`` / ``data_1`` aliases.
    pt_source_dir : str or None
        Optional override directory holding the SPAM ``data.pt`` cache.
    val_frac, test_frac : float
        Fractions reserved for val / test (deterministic random split).
    val_seed : int
        Seed for the train/val/test carve-out shuffle.
    test_person : int or None
        If set, do leave-one-person-out: that person's windows form the
        test split, the rest split into train/val by ``val_frac``/``val_seed``.
        Overrides ``test_frac``.
    """

    def __init__(
        self,
        data_root="./data/datasets/activity",
        window=50,
        save2npy=True,
        neg_one_to_one=True,
        period="train",
        output_dir="./output",
        split="train",
        return_labels=False,
        return_mask=True,
        quantize="none",
        binarize_to=None,
        pt_source_dir=None,
        val_frac=0.1,
        test_frac=0.2,
        val_seed=42,
        test_person=None,
    ):
        super().__init__()
        assert period in ("train", "val", "test"), "period must be train/val/test."
        assert split in ("train", "val", "test"), "split must be train/val/test."
        assert quantize in ("none", "forward_fill"), "quantize must be 'none' or 'forward_fill'."

        self.auto_norm = neg_one_to_one
        self.save2npy = bool(save2npy)
        self.period = period
        self.split = split
        self.return_labels = bool(return_labels)
        self.return_mask = bool(return_mask)
        self.quantize = quantize
        self.window = int(window)
        self.binarize_to = binarize_to
        self.pt_source_dir = pt_source_dir
        self.val_frac = float(val_frac)
        self.test_frac = float(test_frac)
        self.val_seed = int(val_seed)
        self.test_person = test_person

        os.makedirs(data_root, exist_ok=True)

        bin_tag = "raw" if binarize_to is None else "bin" + "-".join(
            f"{k}_{'.'.join(str(s) for s in v)}" for k, v in sorted(binarize_to.items())
        )
        person_tag = "rand" if test_person is None else f"p{int(test_person)}"
        # The canonical cache (data/activity_preprocess.py: quantize none, 7 classes,
        # recording split) is stored as plain activity_{split}_class{c}.npy;
        # any other variant keeps the descriptive tag so it cannot be confused.
        canonical = self.quantize == "none" and binarize_to is None and test_person is None
        tag = "" if canonical else f"q{self.quantize}_w{self.window}_{bin_tag}_{person_tag}"

        cache_paths = self._cache_paths(data_root, tag)
        (self.data_per_class, self.mask_per_class,
         self.num_classes) = self._load_or_build(data_root, cache_paths, tag)

        # Stratified concat: class 0 first, ..., class K-1 last.
        ordered_arrays = [self.data_per_class[c] for c in range(self.num_classes)]
        sizes = [a.shape[0] for a in ordered_arrays]
        if sum(sizes) == 0:
            raise ValueError(
                f"ActivityDataset: split={self.split!r} produced zero windows."
            )
        self.rawdata = np.vstack(ordered_arrays).astype(np.float32)
        # Observation mask kept aligned with rawdata/samples (see physionet12).
        self.obs_mask = np.vstack(
            [self.mask_per_class[c] for c in range(self.num_classes)]
        )
        self.labels = np.concatenate(
            [np.full(s, c, dtype=np.int64) for c, s in enumerate(sizes)]
        )
        self.rawdata, self.obs_mask, self.labels = filter_patients(
            self.rawdata, self.obs_mask, self.labels, name=f"activity/{split}",
            max_occasions=monitor_stream_cap(self.window),
        )

        # Binary-mode aliases for callers that expect data_0 / data_1.
        if self.num_classes == 2:
            self.data_0 = self.data_per_class[0]
            self.data_1 = self.data_per_class[1]

        # Per-feature StandardScaler, fit without an extra stacked array.
        self.scaler = fit_observed_scaler(
            [self.rawdata], [self.obs_mask], self.rawdata.shape[-1]
        )

        self.dir = os.path.join(output_dir, "samples")
        os.makedirs(self.dir, exist_ok=True)

        self.len = self.rawdata.shape[0]
        self.var_num = self.rawdata.shape[-1]
        self.samples = self.normalize(self.rawdata)
        self.sample_num = self.samples.shape[0]

    # ------------------------------------------------------------------ data
    def _cache_paths(self, data_root, tag):
        """Return list of per-class .npy cache paths, deferred to known K."""
        stem = f"activity_{self.split}_{tag}_" if tag else f"activity_{self.split}_"
        return {
            "dir": data_root,
            "tag": tag,
            "fmt": os.path.join(data_root, stem + "class{c}.npy"),
            "mask_fmt": os.path.join(data_root, stem + "mask{c}.npy"),
        }

    def _load_or_build(self, data_root, cache_paths, tag):
        """Try cache first; otherwise rebuild from data.pt."""
        # Cache hit: enumerate present class files in order.
        cached = self._try_load_cache(cache_paths)
        if cached is not None:
            return cached

        pt_path = _find_pt_source("data.pt", data_root, self.pt_source_dir)
        if pt_path is None:
            raise FileNotFoundError(
                "Activity source 'data.pt' not found in "
                f"{data_root!r}, {self.pt_source_dir!r}, or "
                f"{DEFAULT_PT_SOURCE_DIR!r}. Run SPAM's PersonActivity loader "
                "once (it downloads the UCI dataset and writes data.pt), then "
                "drop the file into one of those directories."
            )
        records = torch.load(pt_path, map_location="cpu", weights_only=False)

        xs, masks, labels, persons = _records_to_grid(
            records, T=self.window, n_features=N_FEATURES, n_classes=N_CLASSES
        )

        if self.quantize == "forward_fill":
            xs = _forward_fill_3d(xs, masks)
        else:
            xs = np.where(masks > 0.5, xs, 0.0).astype(np.float32)
            xs = np.nan_to_num(xs, nan=0.0)

        # Drop windows without a usable label.
        keep_label = labels >= 0
        if self.binarize_to is not None:
            labels = _apply_binarize(labels, self.binarize_to)
            keep_label = keep_label & (labels >= 0)
        xs = xs[keep_label]
        masks = masks[keep_label]
        labels = labels[keep_label]
        persons = persons[keep_label]

        # Train/val/test split.
        if self.test_person is not None:
            idx_all = np.arange(xs.shape[0])
            test_idx = idx_all[persons == int(self.test_person)]
            trainval_idx = idx_all[persons != int(self.test_person)]
            rng = np.random.default_rng(self.val_seed)
            rng.shuffle(trainval_idx)
            n_val = int(round(trainval_idx.size * self.val_frac))
            val_idx = trainval_idx[:n_val]
            train_idx = trainval_idx[n_val:]
        else:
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

        num_classes = 2 if self.binarize_to is not None else N_CLASSES
        data_per_class = {
            c: xs[labels == c].astype(np.float32, copy=False)
            for c in range(num_classes)
        }
        mask_per_class = {
            c: (masks[labels == c] > 0.5).astype(np.uint8)
            for c in range(num_classes)
        }

        if self.save2npy:
            for c, arr in data_per_class.items():
                np.save(cache_paths["fmt"].format(c=c), arr)
            for c, arr in mask_per_class.items():
                np.save(cache_paths["mask_fmt"].format(c=c), arr)

        return data_per_class, mask_per_class, num_classes

    def _try_load_cache(self, cache_paths):
        """Return ``(data_per_class, num_classes)`` if all expected caches exist."""
        # Cache layout uses the binarize tag, so num_classes is implied.
        num_classes = 2 if self.binarize_to is not None else N_CLASSES
        per_class = {}
        mask_per_class = {}
        for c in range(num_classes):
            path = cache_paths["fmt"].format(c=c)
            mpath = cache_paths["mask_fmt"].format(c=c)
            if not os.path.exists(path) or not os.path.exists(mpath):
                return None
            per_class[c] = np.load(path).astype(np.float32)
            mask_per_class[c] = np.load(mpath).astype(np.uint8)
        return per_class, mask_per_class, num_classes

    # -------------------------------------------------------------- protocol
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
