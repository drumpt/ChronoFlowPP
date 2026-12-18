"""Regression checks for the local TFM adapter on the upstream data contract."""
import math
from unittest.mock import patch

import pytest
import torch

from models.baselines.irregular_vae import gather_occasions
from models.baselines.lognormmix import MarkedLogNormMix
from models.baselines.tfm_irregular import TFMValue


def _batch():
    x = torch.arange(48, dtype=torch.float32).reshape(2, 8, 3) / 20
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, [0, 3, 7], 0] = True
    mask[:, [3, 7], 2] = True
    x[:, 0, 0] = 0  # A genuine measurement, not a missing value.
    return x, mask


def _tfm():
    return TFMValue(8, 3, 24, max_occasions=8, hidden_width=8,
                    memory=2, inner_steps=2, time_clip=.2)


def test_tfm_observed_zero_contributes_to_initial_prior():
    model = _tfm()
    with torch.no_grad():
        model.initial_mean.fill_(1.)
    x = torch.zeros(1, 8, 3)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[0, 0, 0] = True
    loss = model(x, obs_mask=mask)
    torch.testing.assert_close(loss, torch.tensor(.5 + .5 * math.log(2 * math.pi)))
    loss.backward()
    torch.testing.assert_close(model.initial_mean.grad, torch.tensor([1., 0., 0.]))


@pytest.mark.parametrize('modular', [False, True])
def test_true_mask_excludes_missing_values_and_preserves_finite_gradients(modular):
    model = (MarkedLogNormMix(8, 3, 24, max_occasions=8, hidden_size=8,
                             mixtures=2, with_tfm=True, hidden_width=8,
                             memory=2, inner_steps=2, time_clip=.2)
             if modular else _tfm())
    x, mask = _batch()
    missing_nan = x.masked_fill(~mask, float('nan'))
    torch.manual_seed(101)
    expected = model(x, obs_mask=mask)
    torch.manual_seed(101)
    actual = model(missing_nan, obs_mask=mask)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters()
               if p.grad is not None)


def test_tfm_requires_pattern_and_never_uses_future_values_for_carry():
    model = _tfm()
    x, mask = _batch()
    with pytest.raises(ValueError, match='obs_mask'):
        model(x)
    with pytest.raises(ValueError, match='pattern'):
        model.sample(batch_size=2)
    values = torch.tensor([[[0., 99.], [88., 4.], [2., 77.]]])
    panel = torch.tensor([[[True, False], [False, True], [True, False]]])
    carried = model.carry_forward(values, panel)
    torch.testing.assert_close(carried, torch.tensor([[[0., 0.], [0., 4.], [2., 4.]]]))


def test_tfm_combined_loss_preserves_disjoint_flow_and_noise_gradients():
    model = _tfm()
    x = torch.zeros(1, 8, 3)
    x[0, -1] = torch.tensor([1., 2., 3.])
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, [0, -1]] = True
    outputs = {}

    def capture(name, original):
        def wrapped(inp):
            result = original(inp)
            outputs[name] = result
            return result
        return wrapped

    def midpoint(*size, **kwargs):
        return torch.full(size, .5, **kwargs)

    with patch.object(model.flow, 'forward_train', capture('flow', model.flow.forward_train)), \
         patch.object(model.noise, 'forward_train', capture('noise', model.noise.forward_train)), \
         patch('torch.rand', side_effect=midpoint), \
         patch('torch.randn_like', side_effect=torch.ones_like):
        loss = model(x, obs_mask=mask)
    prediction, diffusion = outputs['flow'], outputs['noise']
    flow_grad, noise_grad = torch.autograd.grad(loss, (prediction, diffusion))
    residual = prediction[:, :3].detach() + .5 * diffusion.detach() - x[:, -1]
    expected_flow = torch.zeros_like(prediction)
    expected_flow[:, :3] = 2 * residual / 3
    expected_flow[:, -1] = 2 * (prediction[:, -1].detach() - .5)
    torch.testing.assert_close(flow_grad, expected_flow)
    torch.testing.assert_close(noise_grad, residual.mean(-1, keepdim=True))


def test_tfm_prior_values_follow_supplied_pattern_including_empty_record():
    model = _tfm()
    x, mask = _batch()
    mask[1] = False
    _, tau, panel, valid = gather_occasions(x, mask, max_occasions=8)
    original = tuple(t.clone() for t in (tau, panel, valid))
    generated = model.sample_values(tau, panel, valid)
    assert generated.shape == panel.shape
    assert torch.isfinite(generated).all()
    assert torch.equal(generated.masked_select(~panel), torch.zeros_like(generated.masked_select(~panel)))
    assert generated[1].count_nonzero() == 0
    for actual, before in zip((tau, panel, valid), original):
        torch.testing.assert_close(actual, before)


def test_modular_generator_samples_joint_events_with_explicit_validity():
    model = MarkedLogNormMix(8, 3, 12, max_occasions=8, hidden_size=8,
                            mixtures=2, with_tfm=True, hidden_width=8,
                            memory=2, inner_steps=2, time_clip=.2)
    result = model.sample(2, return_details=True)
    assert result['has_values']
    assert result['events'].shape[:2] == result['event_mask'].shape
    assert result['event_mask'].dtype == torch.bool
    assert result['events'].shape[1] <= 12
    assert torch.isfinite(result['events']).all()
    assert (result['events'][result['event_mask']][:, 1] < 3).all()


def test_tfm_substeps_do_not_mix_unobserved_drift_into_observed_values():
    """Final masking alone leaves feature 0 contaminated by feature 1's drift."""
    model = TFMValue(3, 2, 6, max_occasions=2, hidden_width=4,
                     memory=0, inner_steps=2, time_clip=1.)
    tau = torch.tensor([[0., 1.], [0., 1.], [0., 0.]])
    panel = torch.tensor([[[True, False], [True, False]],
                          [[True, True], [True, True]],
                          [[True, False], [False, False]]])
    valid = torch.tensor([[True, True], [True, True], [True, False]])

    def coupled_endpoint(inp):
        return torch.stack((inp[:, 1], torch.full_like(inp[:, 0], 10.),
                            torch.ones_like(inp[:, 0])), dim=-1)

    with patch.object(model.flow, 'forward_train', side_effect=coupled_endpoint), \
         patch.object(model.noise, 'forward_train', side_effect=lambda inp: inp.new_zeros(len(inp), 1)), \
         patch('torch.randn_like', side_effect=torch.zeros_like):
        actual = model.sample_values(tau, panel, valid)

    # A genuinely observed zero stays zero even though the unused output drifts.
    torch.testing.assert_close(actual[0], torch.zeros(2, 2), rtol=0, atol=0)
    # Fully observed Euler steps are unchanged: (0, 0) -> (0, 5) -> (2.5, 7.5).
    torch.testing.assert_close(actual[1, 1], torch.tensor([2.5, 7.5]), rtol=0, atol=0)
    torch.testing.assert_close(actual[2], torch.zeros(2, 2), rtol=0, atol=0)


@pytest.mark.parametrize('modular', [False, True])
def test_fast_tfm_preserves_loss_gradients_and_rng_with_capped_missing_data(modular):
    import copy
    model = (MarkedLogNormMix(8, 3, 5, max_occasions=3, hidden_size=8,
                             mixtures=2, with_tfm=True, hidden_width=8,
                             memory=2, inner_steps=2, time_clip=.2)
             if modular else _tfm())
    faster = copy.deepcopy(model)
    (faster.tfm if modular else faster).implementation = 'fast'
    x, mask = _batch()
    mask[1, 7] = False
    x = x.masked_fill(~mask, float('nan'))
    torch.manual_seed(12346)
    expected = model(x, obs_mask=mask)
    expected_rng = torch.get_rng_state()
    expected.backward()
    torch.manual_seed(12346)
    actual = faster(x, obs_mask=mask)
    actual.backward()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert model.state_dict().keys() == faster.state_dict().keys()
    for ref, fast in zip(model.parameters(), faster.parameters()):
        if ref.grad is None:
            assert fast.grad is None
        else:
            torch.testing.assert_close(fast.grad, ref.grad, rtol=1e-5, atol=1e-6)


def test_fast_tfm_rollout_preserves_generated_values_and_rng():
    import copy
    model = _tfm()
    faster = copy.deepcopy(model)
    faster.implementation = 'fast'
    x, mask = _batch()
    mask[1] = False
    _, tau, panel, valid = gather_occasions(x, mask, 8)
    torch.manual_seed(12347)
    expected = model.sample_values(tau, panel, valid)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(12347)
    actual = faster.sample_values(tau, panel, valid)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_native_trainer_checkpoint_and_value_sampling_never_read_test_values(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from torch.utils.data import DataLoader, Dataset
    from utils.irregular_trainer import IrregularTrainer, events_to_metric_set

    class TrainingDataset(Dataset):
        return_mask = True

        def __init__(self):
            self.x, self.mask = _batch()
            self.samples, self.obs_mask = self.x.numpy(), self.mask.numpy()

        def __len__(self):
            return len(self.x)

        def __getitem__(self, index):
            return self.x[index], self.mask[index]

    class TestMasksOnly:
        def __init__(self, mask):
            self.obs_mask = mask

        def __len__(self):
            return len(self.obs_mask)

        @property
        def samples(self):
            raise AssertionError('Conditional sampler accessed held-out values')

        def __getitem__(self, index):
            raise AssertionError('Conditional sampler loaded a held-out record')

    dataset = TrainingDataset()
    config = {
        'solver': {'max_steps': 1, 'gradient_accumulate_every': 1,
                   'checkpoint': {'interval_steps': 1},
                   'training_policy': {'optimizer': 'adam', 'lr': 1e-4,
                                       'betas': [.9, .999], 'schedule': 'constant',
                                       'weights': 'raw', 'clip_grad_norm': None}},
        'dataloader': {'batch_size': 2, 'sample_size': 2},
        'sampling': {'mode': 'value_given_pattern', 'n_samples_total': 2,
                     'sample_batch_size': 2},
    }
    args = SimpleNamespace(save_dir=str(tmp_path), name='tfm_test', seed=17)
    model = _tfm()
    trainer = IrregularTrainer(config, args, model,
                               {'dataset': dataset, 'dataloader': DataLoader(dataset, batch_size=2)})
    assert trainer.ema is None
    assert trainer.opt.param_groups[0]['betas'] == (.9, .999)
    trainer.train()
    saved = torch.load(tmp_path / 'checkpoints/checkpoint-last.pt', weights_only=True)
    assert saved['step'] == 1 and saved['ema'] is None
    assert saved['opt']['state']
    with torch.no_grad():
        model.initial_mean.add_(123.)
    with patch.object(trainer, '_test_dataset', return_value=TestMasksOnly(dataset.obs_mask)):
        output = trainer.sample('last')
    torch.testing.assert_close(model.initial_mean, saved['model']['initial_mean'])
    with np.load(output, allow_pickle=False) as archive:
        actual = events_to_metric_set(archive['events'], archive['event_mask'], 8)
        assert str(archive['mode']) == 'value_given_pattern'
        for row, patient in enumerate(archive['test_indices']):
            live = actual['mask'][row]
            actual_pairs = set(zip(actual['time_index'][row, live], actual['types'][row, live]))
            expected_pairs = set(zip(*np.nonzero(dataset.obs_mask[patient])))
            assert actual_pairs == expected_pairs
            assert (0, 0) in actual_pairs  # Observed true zero retained.
