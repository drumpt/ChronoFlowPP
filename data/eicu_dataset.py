import os
import torch
import numpy as np

from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from data._scaler import fit_observed_scaler
from data._filter import filter_patients, monitor_stream_cap

from models.model_utils import normalize_to_neg_one_to_one, unnormalize_to_zero_to_one


class EICUDataset(Dataset):
    def __init__(
        self,
        data_root,
        window=64,
        save2npy=True,
        neg_one_to_one=True,
        period='train',
        output_dir='./output',
        split='train',
        return_labels=False,
        return_mask=True,
        file_prefix='eicu'
    ):
        super(EICUDataset, self).__init__()
        assert period in ['train', 'val', 'test'], 'period must be train, val, or test.'

        self.auto_norm, self.save2npy = neg_one_to_one, save2npy
        self.split = split
        self.return_labels = bool(return_labels)
        self.return_mask = bool(return_mask)
        # Split files are named ``{file_prefix}_{split}_{data,mask,label}_{0,1}.npy``;
        # the same layout is used by data/eicu_preprocess.py and
        # data/mimic3_preprocess.py, so one loader serves both.
        self.file_prefix = str(file_prefix)
        self.data_0, self.data_1, self.scaler = self.read_data(data_root, window, split)
        self.labels = np.zeros(self.data_0.shape[0] + self.data_1.shape[0]).astype(np.int64)
        self.labels[self.data_0.shape[0]:] = 1
        self.rawdata = np.vstack([self.data_0, self.data_1])
        mp0, mp1 = getattr(self, '_mask_paths', (None, None))
        if mp0 is not None and mp1 is not None:
            self.obs_mask = np.vstack(
                [np.load(mp0).astype(np.uint8), np.load(mp1).astype(np.uint8)]
            )
        else:
            self.obs_mask = None
        self.rawdata, self.obs_mask, self.labels = filter_patients(
            self.rawdata, self.obs_mask, self.labels, name=f"{self.file_prefix}/{split}",
            max_occasions=monitor_stream_cap(window),
        )
        self.dir = os.path.join(output_dir, 'samples')
        os.makedirs(self.dir, exist_ok=True)

        self.window, self.period = window, period
        self.len, self.var_num = self.rawdata.shape[0], self.rawdata.shape[-1]

        self.samples = self.normalize(self.rawdata)
        self.sample_num = self.samples.shape[0]

    def read_data(self, filepath, length, split):
        def ensure_3d(arr):
            if arr.ndim == 2:
                if arr.shape[1] % length != 0:
                    raise ValueError('Provided array cannot be reshaped to (N, window, C).')
                num_features = arr.shape[1] // length
                return arr.reshape(-1, length, num_features)
            if arr.ndim == 3:
                if arr.shape[1] != length:
                    raise ValueError(f'Window length mismatch: expected {length}, got {arr.shape[1]}')
                return arr
            raise ValueError('Arrays must be 2D or 3D.')

        data_0 = None
        data_1 = None
        self._mask_paths = (None, None)

        if isinstance(filepath, (tuple, list)) and len(filepath) == 2:
            data_0 = np.load(filepath[0])
            data_1 = np.load(filepath[1])
        elif isinstance(filepath, str) and filepath.endswith('.npz'):
            npz = np.load(filepath)
            # Try common keys
            for k0 in ['data_0', 'class0', 'eicu_0']:
                if k0 in npz:
                    data_0 = npz[k0]
                    break
            for k1 in ['data_1', 'class1', 'eicu_1']:
                if k1 in npz:
                    data_1 = npz[k1]
                    break
            if data_0 is None or data_1 is None:
                raise KeyError(".npz file must contain 'data_0' and 'data_1' (or equivalent) arrays")
        elif isinstance(filepath, str) and os.path.isdir(filepath):
            pref = self.file_prefix
            preferred_0 = os.path.join(filepath, f'{pref}_{split}_data_0.npy')
            preferred_1 = os.path.join(filepath, f'{pref}_{split}_data_1.npy')
            candidates_0 = [
                preferred_0,
                os.path.join(filepath, 'data_0.npy'),
                os.path.join(filepath, 'class0.npy'),
                os.path.join(filepath, 'eicu_0.npy'),
            ]
            candidates_1 = [
                preferred_1,
                os.path.join(filepath, 'data_1.npy'),
                os.path.join(filepath, 'class1.npy'),
                os.path.join(filepath, 'eicu_1.npy'),
            ]
            found_0 = next((p for p in candidates_0 if os.path.exists(p)), None)
            found_1 = next((p for p in candidates_1 if os.path.exists(p)), None)
            if found_0 is None or found_1 is None:
                raise FileNotFoundError('Could not find class files in directory. Expected eICU split files like eicu_{split}_data_0.npy and eicu_{split}_data_1.npy, or generic data_0.npy/data_1.npy (and similar).')
            data_0 = np.load(found_0)
            data_1 = np.load(found_1)
            # min_true splits ship an explicit observation mask; use it instead
            # of re-deriving one with change detection downstream.
            mask_0 = os.path.join(filepath, f'{pref}_{split}_mask_0.npy')
            mask_1 = os.path.join(filepath, f'{pref}_{split}_mask_1.npy')
            if os.path.exists(mask_0) and os.path.exists(mask_1):
                self._mask_paths = (mask_0, mask_1)
        elif isinstance(filepath, str) and filepath.endswith('.npy'):
            raise ValueError('Single .npy provided. Pass a directory with class files, a .npz with data_0/data_1, or a tuple (path_0, path_1).')
        else:
            raise ValueError('Unsupported data_root format for EICU dataset.')

        data_0 = ensure_3d(np.array(data_0))
        data_1 = ensure_3d(np.array(data_1))

        # Fit the same per-feature z-score scaler without materializing an
        # additional (N*T, F) stacked array. The eICU train split is large
        # enough that the previous vstack+StandardScaler path became a
        # noticeable bottleneck whenever the dataset was instantiated.
        mp0, mp1 = getattr(self, '_mask_paths', (None, None))
        m0 = np.load(mp0) if mp0 else None
        m1 = np.load(mp1) if mp1 else None
        scaler = fit_observed_scaler([data_0, data_1], [m0, m1], data_0.shape[-1])

        return data_0, data_1, scaler

    def __getitem__(self, ind):
        x = torch.from_numpy(self.samples[ind, :, :]).float()
        out = [x]
        if self.period in ('val', 'test') or self.return_labels:
            out.append(torch.tensor(self.labels[ind]))
        if self.return_mask and self.obs_mask is not None:
            out.append(torch.from_numpy(self.obs_mask[ind]).bool())
        return out[0] if len(out) == 1 else tuple(out)

    def __len__(self):
        return self.sample_num

    def normalize(self, sq):
        sq_arr = np.asarray(sq)
        norm = (sq_arr - self.scaler.mean_) / self.scaler.scale_
        # Keep unobserved cells at exactly 0 (they are stored as 0 and would
        # otherwise land at -mean/scale and read as a measurement). Decide
        # "unobserved" from the mask when there is one: the stored values are
        # MinMax(-1,1)-scaled, so 0 is a legitimate mid-range reading -- on
        # eICU 18.6k observed cells (15% of feature 8) are exactly 0 and the
        # old `sq_arr == 0` test silently zeroed their normalised value.
        # The mask only describes this dataset's own grid; utils/evaluate.py and
        # aug_methods/eval_tstr.py also call this on *generated* grids, which
        # have no mask and use 0 as their missing sentinel.
        if self.obs_mask is not None and self.obs_mask.size == sq_arr.size:
            observed = self.obs_mask.reshape(sq_arr.shape) > 0
            norm = np.where(observed, norm, 0.0)
        else:
            norm = np.where(sq_arr == 0, 0.0, norm)
        return norm.reshape(-1, self.window, self.var_num)

    def unnormalize(self, sq):
        data = self.scaler.inverse_transform(sq.reshape(-1, self.var_num))
        return data.reshape(-1, self.window, self.var_num)
