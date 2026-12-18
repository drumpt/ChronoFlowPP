"""Poisson absence is evidence: preserve its compensator in full-joint training."""
import copy
import math
from unittest.mock import patch

import pytest
import torch

from models.baselines.irregular_vae import LatentODEGenerator
from models.baselines.latent_ode_poisson import poisson_log_likelihood


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_absent_features_keep_compensator_and_receive_rate_gradients():
    log_rate = torch.tensor([[math.log(2), math.log(3)],
                             [math.log(5), math.log(7)]],
                            dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[[1, 0], [0, 0], [1, 0]],
                         [[0, 0], [0, 1], [0, 0]]], dtype=torch.bool)
    log_lambda = log_rate[None, :, None, :].expand(3, -1, 3, -1)
    integral = log_rate.exp()[None].expand(3, -1, -1)
    count = torch.tensor([[2., 0.], [0., 1.]], dtype=torch.float64)

    full = poisson_log_likelihood(log_lambda, integral, mask, mode='full')
    legacy = poisson_log_likelihood(log_lambda, integral, mask, mode='legacy')
    expected = ((count * log_rate - log_rate.exp()).mean(-1)
                .unsqueeze(0).expand(3, -1))
    assert full.shape == (3, 2)
    torch.testing.assert_close(full, expected, atol=1e-12, rtol=1e-12)
    # Integrals still contribute where the observed-event sum is empty.
    correction = (log_rate.exp() * (count == 0)).mean(-1)
    torch.testing.assert_close(legacy - full, correction[None].expand(3, -1))

    full_gradient = torch.autograd.grad(full.mean(), log_rate, retain_graph=True)[0]
    legacy_gradient = torch.autograd.grad(legacy.mean(), log_rate)[0]
    torch.testing.assert_close(full_gradient, (count - log_rate.detach().exp()) / 4)
    assert torch.equal(legacy_gradient[count == 0], torch.zeros(2, dtype=torch.float64))
    assert bool((full_gradient[count == 0] < 0).all())
    torch.testing.assert_close(full_gradient[count > 0], legacy_gradient[count > 0])


@pytest.mark.parametrize('mode,optimum', [('full', .1), ('legacy', 1.)])
def test_constant_rate_optimum_includes_patients_with_zero_events(mode, optimum):
    # One event across ten unit observation windows: population rate is 0.1.
    # The legacy objective counts only the one nonempty window and prefers 1.
    mask = torch.zeros(10, 1, 1, dtype=torch.bool)
    mask[0, 0, 0] = True

    def derivative(rate):
        log_rate = torch.tensor(math.log(rate), dtype=torch.float64, requires_grad=True)
        result = poisson_log_likelihood(
            log_rate.expand(1, 10, 1, 1),
            log_rate.exp().expand(1, 10, 1), mask, mode=mode)
        return torch.autograd.grad(result.mean(), log_rate)[0].item()

    assert abs(derivative(optimum)) < 1e-12
    assert derivative(optimum / 2) > 0
    assert derivative(optimum * 2) < 0
    if mode == 'full':
        assert derivative(1.) == pytest.approx(-.9, abs=1e-12)


@pytest.mark.parametrize('expanded_mask', [False, True])
def test_full_and_legacy_match_if_every_patient_feature_has_an_observation(expanded_mask):
    generator = torch.Generator().manual_seed(442)
    log_lambda = torch.randn(3, 2, 4, 3, generator=generator,
                             dtype=torch.float64, requires_grad=True)
    integral = torch.rand(3, 2, 3, generator=generator,
                          dtype=torch.float64, requires_grad=True)
    mask = torch.rand(2, 4, 3, generator=generator) > .5
    mask[:, 0, :] = True
    if expanded_mask:
        mask = mask[None].expand(3, -1, -1, -1)
    full = poisson_log_likelihood(log_lambda, integral, mask, mode='full')
    legacy = poisson_log_likelihood(log_lambda, integral, mask, mode='legacy')
    torch.testing.assert_close(full, legacy, atol=0, rtol=0)
    actual = torch.autograd.grad(full.sum(), (log_lambda, integral), retain_graph=True)
    expected = torch.autograd.grad(legacy.sum(), (log_lambda, integral))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def _model(implementation='reference', mode='full'):
    return LatentODEGenerator(
        seq_length=17, feature_size=3, max_events=30, max_occasions=12,
        latents=4, units=16, rec_dims=8, poisson=True, iwae_samples=3,
        implementation=implementation, poisson_likelihood=mode)


def _irregular_rows():
    generator = torch.Generator().manual_seed(319)
    values = torch.randn(2, 17, 3, generator=generator)
    observed = torch.zeros_like(values, dtype=torch.bool)
    observed[0, [0, 1, 5, 16], 0] = True
    observed[0, [3, 8], 1] = True       # Patient 0 never observes feature 2.
    observed[1, [2, 7, 16], 2] = True
    observed[1, 4, 0] = True          # Patient 1 never observes feature 1.
    values[0, 0, 0] = 0.             # A real zero must remain an observation.
    values = values.masked_fill(~observed, float('nan'))
    return values, observed


def test_true_zero_observation_is_not_treated_as_an_absent_feature():
    torch.manual_seed(13)
    model = _model()
    values, observed = _irregular_rows()
    captured = {}
    original = model.net.compute_all_losses

    def record(batch, *args, **kwargs):
        captured.update({name: value.detach().clone() for name, value in batch.items()
                         if isinstance(value, torch.Tensor)})
        return original(batch, *args, **kwargs)

    with patch.object(model.net, 'compute_all_losses', side_effect=record):
        loss = model(values, obs_mask=observed, kl_coef=.5)
    assert bool(torch.isfinite(loss))
    zero_time = int((captured['observed_tp'] == 0).nonzero()[0])
    assert captured['observed_data'][0, zero_time, 0].item() == 0
    assert captured['observed_mask'][0, zero_time, 0].item() == 1
    assert captured['mask_predicted_data'][0, :, 2].sum().item() == 0
    assert captured['mask_predicted_data'][1, :, 1].sum().item() == 0
    assert captured['mask_predicted_data'].sum().item() == observed.sum().item()


@pytest.mark.parametrize('observed_outputs', [False, True])
def test_full_likelihood_reference_and_fast_match_loss_gradients_rng_and_ode_work(observed_outputs):
    torch.manual_seed(991)
    reference, fast = _model(), _model('fast')
    fast.load_state_dict(reference.state_dict(), strict=True)
    if observed_outputs:
        # Production's sparse heads may skip log-rate outputs, but never the
        # integrated rate for a feature whose observation count is zero.
        from models.baselines.latent_ode_fast import enable_observed_rows_outputs
        enable_observed_rows_outputs(fast.net)
    assert reference.state_dict().keys() == fast.state_dict().keys()
    values, observed = _irregular_rows()
    results = []
    for model in (reference, fast):
        calls = [0, 0]

        def count_encoder(module, inputs):
            calls[0] += 1

        def count_decoder(module, inputs):
            calls[1] += 1

        handles = [model.net.encoder_z0.z0_diffeq_solver.ode_func.register_forward_pre_hook(count_encoder),
                   model.net.diffeq_solver.ode_func.register_forward_pre_hook(count_decoder)]
        torch.manual_seed(178)
        loss = model(values, obs_mask=observed, kl_coef=.5)
        loss.backward()
        gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                     if parameter.grad is not None}
        results.append((loss.detach(), gradients, torch.get_rng_state(), tuple(calls),
                        copy.deepcopy(model.last_losses)))
        for handle in handles:
            handle.remove()

    a, b = results
    torch.testing.assert_close(a[0], b[0], rtol=2e-5, atol=2e-5)
    assert a[1].keys() == b[1].keys()
    for name in a[1]:
        assert bool(torch.isfinite(a[1][name]).all()), name
        assert bool(torch.isfinite(b[1][name]).all()), name
        torch.testing.assert_close(a[1][name], b[1][name], rtol=2e-4, atol=2e-5, msg=name)
    assert torch.equal(a[2], b[2]), 'The correction must not consume additional posterior draws.'
    assert a[3] == b[3], 'The correction must reuse the original ODE trajectory.'
    assert a[4]['pois_likelihood'] == pytest.approx(b[4]['pois_likelihood'], rel=2e-5, abs=2e-5)


@pytest.mark.parametrize('implementation', ['reference', 'fast'])
def test_all_observed_patient_features_keep_original_model_loss_and_sampling(implementation):
    torch.manual_seed(77)
    legacy, full = _model(implementation, 'legacy'), _model(implementation, 'full')
    full.load_state_dict(legacy.state_dict(), strict=True)
    values, observed = _irregular_rows()
    observed[0, 4, 2] = observed[1, 4, 1] = True
    values[0, 4, 2], values[1, 4, 1] = .2, -1.
    assert bool(observed.any(1).all())
    results = []
    for model in (legacy, full):
        torch.manual_seed(83)
        loss = model(values, obs_mask=observed, kl_coef=.5)
        loss.backward()
        gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                     if parameter.grad is not None}
        rng = torch.get_rng_state()
        torch.manual_seed(87)
        samples = model.sample(2, return_details=True)
        results.append((loss.detach(), gradients, rng, samples))
    a, b = results
    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
    assert a[1].keys() == b[1].keys()
    for name in a[1]:
        torch.testing.assert_close(a[1][name], b[1][name], rtol=2e-5, atol=2e-6, msg=name)
    assert torch.equal(a[2], b[2])
    for name in ('events', 'event_mask', 'tau', 'panel', 'valid'):
        torch.testing.assert_close(a[3][name], b[3][name], rtol=0, atol=0)


def test_historical_configs_default_to_legacy_likelihood():
    model = LatentODEGenerator(seq_length=8, feature_size=2, max_events=8,
                               latents=4, units=8, rec_dims=8, poisson=True)
    assert model.poisson_likelihood == 'legacy'
    assert model.net.poisson_likelihood == 'legacy'


def test_invalid_likelihood_mode_is_rejected():
    with pytest.raises(ValueError):
        _model(mode='invalid')
