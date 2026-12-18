"""Imported (irregular) configs must reuse the main dataloader/solver blocks verbatim."""
from pathlib import Path
import re

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    'eicu': 'config/eicu/occasion_binary_ar.yaml',
    'p12': 'config/p12/occasion_binary_ar.yaml',
    'mimic3': 'config/mimic3/occasion_binary_ar.yaml',
    'mimic4': 'config/mimic4/occasion_binary_ar.yaml',
    'activity': 'config/activity/final.yaml',
}




def dataloader_bytes(path):
    payload = path.read_bytes()
    match = re.search(rb'^dataloader:\r?\n.*?(?=^[A-Za-z_][^\r\n]*:|\Z)', payload,
                      flags=re.M | re.S)
    assert match is not None, path
    return match.group(0)


@pytest.mark.parametrize('dataset,reference', REFERENCES.items())
def test_imported_configs_reuse_main_dataloader_verbatim(dataset, reference):
    ref_path = ROOT / reference
    ref = yaml.safe_load(ref_path.read_bytes())
    canonical = {'flextpp', 'joint_all', 'latent_ode', 'latent_ode_poisson', 'lognormmix_tfm', 'mtan', 'pattern_value', 'tfm_irregular'}
    paths = sorted(p for p in (ROOT / 'config' / dataset).glob('*.yaml') if p.stem in canonical)
    assert len(paths) == 8
    for path in paths:
        config = yaml.safe_load(path.read_bytes())
        assert dataloader_bytes(path) == dataloader_bytes(ref_path), path
        assert config['dataloader'] == ref['dataloader'], path
        assert config['solver']['gradient_accumulate_every'] == ref['solver'].get('gradient_accumulate_every', 1)
        assert 'micro_batch_size' not in config['solver']
        for key in ('seq_length', 'feature_size', 'max_events'):
            assert config['model']['params'][key] == ref['model']['params'][key], (path, key)
        assert config['model']['params']['max_occasions'] == ref['model']['params'].get('max_occasions', ref['model']['params']['seq_length'])
        assert config['model']['type'] == 'irregular'
        if path.stem in ('pattern_value', 'joint_all'):
            assert config['solver'] == ref['solver'], path
            assert 'training_policy' not in config['solver']

