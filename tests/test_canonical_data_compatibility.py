"""Imported models consume the unchanged main loaders and their true masks.

The fixtures use main's existing cache names and configured dimensions. Only
the data/output directories are relocated to a temporary directory; raw data
preprocessing is neither invoked nor replaced by a new Dataset implementation.
"""
import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from models.baselines.irregular_vae import gather_occasions
from models.baselines.tfm_irregular import TFMValue
from utils.io_utils import instantiate_from_config


ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    'eicu': 'config/eicu/occasion_binary_ar.yaml',
    'p12': 'config/p12/occasion_binary_ar.yaml',
    'mimic3': 'config/mimic3/occasion_binary_ar.yaml',
    'mimic4': 'config/mimic4/occasion_binary_ar.yaml',
    'activity': 'config/activity/final.yaml',
}


def _write_canonical_cache(directory, name, params, features):
    window = params['window']
    for cls in range(7 if name == 'activity' else 2):
        values = np.zeros((1, window, features), dtype=np.float32)
        mask = np.zeros_like(values, dtype=np.uint8)
        mask[:, [0, window // 2, window - 1]] = 1
        values[:, window // 2] = np.arange(features) + 1. + cls
        values[:, window - 1] = np.arange(features) + 3. + cls
        # First occasion has true observed zeros across all features.
        # Unified layout (2026-09-17): every clinical dataset is
        # {file_prefix}_{split}_{data,mask}_{cls}.npy under <dataset>/{min,hour};
        # Activity is activity_{split}_{class,mask}{cls}.npy.
        if name == 'activity':
            stem = f'activity_{params["split"]}'
            data_name, mask_name = f'{stem}_class{cls}.npy', f'{stem}_mask{cls}.npy'
        else:
            prefix = params.get('file_prefix', 'eicu')
            stem = f'{prefix}_{params["split"]}'
            data_name, mask_name = f'{stem}_data_{cls}.npy', f'{stem}_mask_{cls}.npy'
        np.save(directory / data_name, values)
        np.save(directory / mask_name, mask)


@pytest.mark.parametrize('name', REFERENCES)
def test_original_loader_cache_contract_and_local_tfm(name, tmp_path):
    reference = yaml.safe_load((ROOT / REFERENCES[name]).read_text())
    source = reference['dataloader']['train_dataset']
    spec = copy.deepcopy(source)
    data_root = tmp_path / 'canonical-cache'
    data_root.mkdir()
    spec['params']['data_root'] = str(data_root)
    spec['params']['output_dir'] = str(tmp_path / 'output')
    features = reference['model']['params']['feature_size']
    window = reference['model']['params']['seq_length']
    _write_canonical_cache(data_root, name, spec['params'], features)
    before = {p.name: p.read_bytes() for p in data_root.iterdir()}
    with patch('numpy.save', side_effect=AssertionError('Loader attempted cache regeneration')), \
         patch('torch.load', side_effect=AssertionError('Loader attempted raw source processing')):
        dataset = instantiate_from_config(spec)
    assert spec['target'] == source['target']
    assert {p.name: p.read_bytes() for p in data_root.iterdir()} == before
    assert dataset.var_num == features and dataset.window == window
    assert dataset.return_mask
    x, label, mask = dataset[0]
    assert x.shape == mask.shape == (window, features)
    assert mask.dtype == torch.bool
    assert torch.isfinite(x).all()
    assert torch.all(x[~mask] == 0)
    assert dataset.rawdata[0, 0, 0] == 0 and bool(mask[0, 0])
    assert float(x[0, 0]) != 0  # True zero is normalized as an observation.

    model = TFMValue(window, features, max_events=3 * features,
                     max_occasions=3, hidden_width=8, memory=1,
                     inner_steps=2, time_clip=.2)
    # Main's train contract includes a label; the unconditional TFM ignores it.
    loss = model(x[None], obs_mask=mask[None], condition=label[None], target=x[None])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    _, tau, panel, valid = gather_occasions(x[None], mask[None], 3, 3 * features)
    generated = model.sample_values(tau, panel, valid)
    assert generated.shape == panel.shape
    assert torch.isfinite(generated).all()
    assert int(panel.sum()) == int(mask.sum())
