"""Conditional forecasting protocols: problem construction, scoring, model plumbing."""
import numpy as np
import pytest
import torch

from models.baselines.irregular_vae import gather_occasions
from utils.forecast_metrics import (build_problems, carry_forward, forecaster_for,
                                    run_forecast, scored_cells)

SEQ, FEATURES, MAX_EVENTS, MAX_OCC = 24, 3, 40, 12


def example(patients=6, seed=0):
    rng = np.random.default_rng(seed)
    mask = rng.random((patients, SEQ, FEATURES)) < .25
    mask[:, [1, 20], 0] = True  # every patient has >= 2 occasions on both window halves
    values = rng.normal(size=mask.shape).astype(np.float32) * mask
    x, obs = torch.as_tensor(values), torch.as_tensor(mask)
    return gather_occasions(x, obs, MAX_OCC, MAX_EVENTS)


def test_problem_construction_and_scored_cells():
    values, tau, panel, valid = example()
    patients, known = build_problems(tau.numpy(), valid.numpy(), "one_step", targets_per_patient=0)
    counts = valid.sum(1).numpy()
    assert len(patients) == int((counts - 1).sum())
    assert np.all(known >= 1) and np.all(known < counts[patients])
    sub_p, sub_k = build_problems(tau.numpy(), valid.numpy(), "one_step", targets_per_patient=2, seed=1)
    assert len(sub_p) == 2 * len(counts)
    assert build_problems(tau.numpy(), valid.numpy(), "one_step", targets_per_patient=2, seed=1)[1].tolist() == sub_k.tolist()
    half_p, half_k = build_problems(tau.numpy(), valid.numpy(), "prefix_half")
    for p, m in zip(half_p, half_k):
        assert tau[p, m - 1] < .5 <= tau[p, m]
    m = torch.as_tensor(half_k)
    target = scored_cells(panel[half_p], valid[half_p], m, "prefix_half")
    assert torch.equal(target.any(2).sum(1), valid[half_p].sum(1) - m)
    single = scored_cells(panel[half_p], valid[half_p], m, "one_step")
    assert torch.equal(single.any(2).long().argmax(1), m)


def test_oracle_scores_zero_and_baselines_are_exact():
    values, tau, panel, valid = example()

    def oracle(tau, panel, valid, values, known_count, draws, **_):
        return values[None].repeat(draws, 1, 1, 1)

    for protocol in ("one_step", "prefix_half"):
        result = run_forecast(oracle, values, tau, panel, valid, protocol, draws=3, targets_per_patient=0)
        assert result["model"]["mse"] == pytest.approx(0., abs=1e-10)
        assert result["problems"] > 0 and result["scored_coordinates"] > 0
        assert all(v is None or v >= 0 for v in result["model"]["per_feature"])
    # Hand-checked carry-forward: feature 0 seen at occasions 0 and 1, predict occasion 2.
    v = torch.zeros(1, 3, 1); v[0, :, 0] = torch.tensor([1., 2., 5.])
    p = torch.ones(1, 3, 1, dtype=torch.bool); ok = torch.ones(1, 3, dtype=torch.bool)
    t = torch.tensor([[.1, .2, .9]])
    result = run_forecast(oracle, v, t, p, ok, "prefix_half", draws=1)
    assert result["carry_forward"]["mse"] == pytest.approx((5 - 2) ** 2)
    assert result["train_mean"]["mse"] == pytest.approx(25.)
    carried = carry_forward(v, p)
    assert carried[0, :, 0].tolist() == [1., 2., 5.]


def test_wrong_shape_is_rejected():
    values, tau, panel, valid = example()

    def bad(tau, panel, valid, values, known_count, draws, **_):
        return values[None]

    with pytest.raises(ValueError, match="expected"):
        run_forecast(bad, values, tau, panel, valid, "one_step", draws=2)


def _check(model, preserves_known, **kwargs):
    forecaster = forecaster_for(model)
    assert forecaster is not None
    values, tau, panel, valid = example()
    m = torch.full((len(tau),), 2, dtype=torch.long)
    with torch.no_grad():
        out = forecaster(tau=tau, panel=panel, valid=valid, values=values, known_count=m, draws=2,
                         steps=4, seq_length=SEQ, max_events=MAX_EVENTS, **kwargs)
    assert out.shape == (2, *values.shape)
    assert torch.isfinite(out).all()
    if preserves_known:
        known = panel & valid[..., None] & (torch.arange(tau.shape[1])[None] < 2)[..., None]
        assert torch.allclose(out[0][known], values[known], atol=1e-5)
        assert torch.allclose(out[1][known], values[known], atol=1e-5)
    result = run_forecast(forecaster, values, tau, panel, valid, "one_step", draws=2,
                          targets_per_patient=1, steps=4, seq_length=SEQ, max_events=MAX_EVENTS)
    assert result["model"]["mse"] is not None and np.isfinite(result["model"]["mse"])


def test_tfm_forecaster_preserves_real_prefix():
    from models.baselines.tfm_irregular import TFMValue
    torch.manual_seed(0)
    _check(TFMValue(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, hidden_width=16, inner_steps=2), True)


def test_tfm_forecast_substeps_preserve_missing_history_without_changing_dense_dynamics():
    from unittest.mock import patch
    from models.baselines.tfm_irregular import TFMValue

    model = TFMValue(3, 2, 6, max_occasions=2, hidden_width=4,
                     memory=0, inner_steps=2, time_clip=1.)
    tau = torch.tensor([[0., 1.], [0., 1.], [0., 0.]])
    panel = torch.tensor([[[True, False], [True, False]],
                          [[True, True], [True, True]],
                          [[True, False], [False, False]]])
    valid = torch.tensor([[True, True], [True, True], [True, False]])
    values = torch.zeros(3, 2, 2)
    values[:, 1] = 99.  # Held-out values must not affect the generated endpoint.

    def coupled_endpoint(inp):
        return torch.stack((inp[:, 1], torch.full_like(inp[:, 0], 10.),
                            torch.ones_like(inp[:, 0])), dim=-1)

    with patch.object(model.flow, 'forward_train', side_effect=coupled_endpoint), \
         patch.object(model.noise, 'forward_train', side_effect=lambda inp: inp.new_zeros(len(inp), 1)), \
         patch('torch.randn_like', side_effect=torch.zeros_like):
        actual = forecaster_for(model)(tau=tau, panel=panel, valid=valid, values=values,
                                       known_count=torch.ones(3, dtype=torch.long), draws=2)

    torch.testing.assert_close(actual[:, :, 0], torch.zeros(2, 3, 2), rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 0, 1], torch.zeros(2, 2), rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 1, 1], torch.tensor([[2.5, 7.5], [2.5, 7.5]]),
                               rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 2, 1], torch.zeros(2, 2), rtol=0, atol=0)


def test_lognormmix_with_tfm_delegates_and_without_is_unsupported():
    from models.baselines.lognormmix import MarkedLogNormMix
    torch.manual_seed(0)
    _check(MarkedLogNormMix(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, hidden_size=16, mixtures=2,
                            with_tfm=True, hidden_width=16, inner_steps=2), True)
    assert forecaster_for(MarkedLogNormMix(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, hidden_size=16)) is None


def test_mtan_forecaster_shape():
    from models.baselines.irregular_vae import MTANValue
    torch.manual_seed(0)
    _check(MTANValue(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, latent_dim=4, rec_hidden=8, gen_hidden=8,
                     num_ref_points=8), False)


def test_latent_ode_forecaster_shape():
    from models.baselines.irregular_vae import LatentODEGenerator
    torch.manual_seed(0)
    _check(LatentODEGenerator(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, latents=4, units=8, rec_dims=8), False)


def test_flextpp_forecaster_preserves_real_prefix():
    from models.baselines.flextpp import FlexTPPGenerator
    torch.manual_seed(0)
    _check(FlexTPPGenerator(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, d_model=16, n_heads=2, n_layer=1,
                            spline_bins=4), True)


def test_valueflow_inpainting_preserves_real_prefix():
    from models.occasion_joint import OccasionJointFlow
    torch.manual_seed(0)
    model = OccasionJointFlow(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, factorization="pattern_value",
                              d_model=16, n_heads=2, n_layer=1)
    _check(model, True)


def _one_step_prediction(forecaster, values, tau, panel, valid, scored):
    m = torch.full((len(tau),), 2, dtype=torch.long)
    target = scored_cells(panel, valid, m, "one_step")
    torch.manual_seed(7)
    out = forecaster(tau=tau, panel=panel, valid=valid, values=values, known_count=m, draws=1,
                     steps=4, seq_length=SEQ, max_events=MAX_EVENTS, scored=target if scored else None)
    return out[0][target]


def test_causal_models_score_identically_with_and_without_later_occasions():
    """Restricting causal rollouts to the scored occasion must not change its prediction."""
    from models.baselines.tfm_irregular import TFMValue
    from models.baselines.flextpp import FlexTPPGenerator
    values, tau, panel, valid = example()
    torch.manual_seed(0)
    for model in (TFMValue(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, hidden_width=16, inner_steps=2),
                  FlexTPPGenerator(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, d_model=16, n_heads=2,
                                   n_layer=1, spline_bins=4)):
        forecaster = forecaster_for(model)
        full = _one_step_prediction(forecaster, values, tau, panel, valid, scored=False)
        restricted = _one_step_prediction(forecaster, values, tau, panel, valid, scored=True)
        assert torch.allclose(full, restricted, atol=1e-6), type(model).__name__


def _flextpp_with_live_spline():
    """Upstream zero-initializes the spline parameter head, so an untrained
    FlexTPP ignores its context by construction; randomize it for the test."""
    from models.baselines.flextpp import FlexTPPGenerator
    model = FlexTPPGenerator(SEQ, FEATURES, MAX_EVENTS, MAX_OCC, d_model=16, n_heads=2, n_layer=1,
                             spline_bins=4)
    torch.nn.init.normal_(model.net.cont_parameter_net[-1].weight, std=.5)
    return model


def _predict(forecaster, values, tau, panel, valid, m, seed=3):
    target = scored_cells(panel, valid, m, "prefix_half")
    torch.manual_seed(seed)
    out = forecaster(tau=tau, panel=panel, valid=valid, values=values, known_count=m, draws=1,
                     steps=4, seq_length=SEQ, max_events=MAX_EVENTS, scored=target)
    return out[0][target]


@pytest.mark.parametrize("build", [
    lambda: __import__("models.baselines.tfm_irregular", fromlist=["TFMValue"]).TFMValue(
        SEQ, FEATURES, MAX_EVENTS, MAX_OCC, hidden_width=16, inner_steps=2),
    lambda: __import__("models.baselines.irregular_vae", fromlist=["MTANValue"]).MTANValue(
        SEQ, FEATURES, MAX_EVENTS, MAX_OCC, latent_dim=4, rec_hidden=8, gen_hidden=8, num_ref_points=8),
    lambda: __import__("models.baselines.irregular_vae", fromlist=["LatentODEGenerator"]).LatentODEGenerator(
        SEQ, FEATURES, MAX_EVENTS, MAX_OCC, latents=4, units=8, rec_dims=8),
    lambda: _flextpp_with_live_spline(),
    lambda: __import__("models.occasion_joint", fromlist=["OccasionJointFlow"]).OccasionJointFlow(
        SEQ, FEATURES, MAX_EVENTS, MAX_OCC, factorization="pattern_value", d_model=16, n_heads=2, n_layer=1),
])
def test_unknown_values_never_leak_and_known_values_matter(build):
    torch.manual_seed(0)
    model = build()
    forecaster = forecaster_for(model)
    values, tau, panel, valid = example()
    m = torch.full((len(tau),), 2, dtype=torch.long)
    known = panel & valid[..., None] & (torch.arange(tau.shape[1])[None] < 2)[..., None]
    unknown = panel & valid[..., None] & ~known
    base = _predict(forecaster, values, tau, panel, valid, m)
    # Corrupting the values the model must predict changes nothing.
    corrupted = values.clone(); corrupted[unknown] += 100.
    assert torch.allclose(base, _predict(forecaster, corrupted, tau, panel, valid, m), atol=1e-5), \
        f"{type(model).__name__} leaks scored values"
    # Corrupting the conditioning prefix changes the prediction.
    shifted = values.clone(); shifted[known] += 3.
    assert not torch.allclose(base, _predict(forecaster, shifted, tau, panel, valid, m), atol=1e-3), \
        f"{type(model).__name__} ignores the known prefix"
