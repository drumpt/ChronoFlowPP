"""Metric invariants and fixed-support safeguards independent of training."""
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts.evaluate_paper_metrics import resolve_seed_contract
from utils.paper_metrics import calibrate, energy_score, load_calibration, save_calibration, score


def example():
    rng = np.random.default_rng(6)
    values = rng.normal(size=(12, 9, 3)).astype(np.float32)
    mask = np.zeros_like(values, dtype=bool)
    mask[:, [0, 2, 5, 8], :] = True
    values[0, 0, 0] = 0.  # A genuine observed zero, not padding.
    return values, mask


def test_frozen_calibration_self_distance_and_json_roundtrip(tmp_path):
    values, mask = example()
    calibration = calibrate(values, mask, seed=12345, min_support=2)
    path = tmp_path / "calibration.json"
    save_calibration(calibration, path)
    restored = load_calibration(path)
    assert restored == calibration
    result = score(values, mask, values.copy(), mask.copy(), restored)
    assert set(result["metrics"]) == {
        "CoOb", "Time-Gap", "Set-Correlational", "Feature-Persistence",
        "Temporal-Neighborhood", "Value-Local",
        "Pattern-MMD", "Transition-MMD", "Feature-Value-W1"}
    for value in result["metrics"].values():
        assert value == pytest.approx(0, abs=1e-12)
    json.dumps(result, allow_nan=False)


def test_symmetry_and_value_corruption_does_not_change_pattern():
    values, mask = example()
    calibration = calibrate(values, mask, min_support=2)
    corrupted = values + 2.
    left = score(values, mask, corrupted, mask, calibration)["metrics"]
    right = score(corrupted, mask, values, mask, calibration)["metrics"]
    # Slope-based energy distances accumulate float32 rounding (~1e-11).
    assert left == pytest.approx(right, abs=1e-9)
    assert left["Pattern-MMD"] == pytest.approx(0, abs=1e-12)
    assert left["CoOb"] == pytest.approx(0)
    assert left["Time-Gap"] == pytest.approx(0)
    assert left["Transition-MMD"] > 0
    assert left["Feature-Value-W1"] == pytest.approx(2., abs=1e-6)
    mild = score(values, mask, values + .25, mask, calibration)["metrics"]
    assert mild["Feature-Value-W1"] < left["Feature-Value-W1"]
    assert mild["Transition-MMD"] < left["Transition-MMD"]


def test_missing_cells_can_be_nan_and_observed_zero_is_counted():
    values, mask = example()
    calibration = calibrate(values, mask, min_support=2)
    padded_nan = np.where(mask, values, np.nan)
    result = score(values, mask, padded_nan, mask, calibration)
    assert result["support"]["fake_value_counts"] == mask.sum((0, 1)).tolist()
    assert all(value == pytest.approx(0, abs=1e-12) for value in result["metrics"].values())
    padded_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Observed values"):
        score(values, mask, padded_nan, mask, calibration)


def test_missing_generated_feature_invalidates_macro_not_dropped():
    values, mask = example()
    calibration = calibrate(values, mask, min_support=2)
    fake_mask = mask.copy()
    fake_mask[..., 1] = False
    result = score(values, mask, values, fake_mask, calibration)
    assert result["metrics"]["Feature-Value-W1"] is None
    assert result["metrics"]["Transition-MMD"] is None
    assert result["metrics"]["Time-Gap"] is None
    assert result["support"]["missing_value_features"] == [1]
    assert result["support"]["missing_transition_features"] == [1]
    assert result["support"]["missing_time_gap_features"] == [1]
    assert result["metrics"]["Pattern-MMD"] > 0
    assert result["metrics"]["CoOb"] > 0


def test_classifier_seed_is_repeatable_and_restores_callers_rng():
    values, mask = example()
    calibration = calibrate(values, mask, min_support=2)
    torch.manual_seed(999)
    before = torch.get_rng_state().clone()

    def classifier(*args, **kwargs):
        return {"score": float(torch.rand(())), "accuracy": .5, "auc": .5}

    with patch("utils.paper_metrics.run_binary_set_metric", side_effect=classifier):
        a = score(values, mask, values, mask, calibration, include_discriminative=True, seed=12345)
        assert torch.equal(before, torch.get_rng_state())
        b = score(values, mask, values, mask, calibration, include_discriminative=True, seed=12345)
    assert a["metrics"] == b["metrics"]
    assert torch.equal(before, torch.get_rng_state())


def test_calibration_uses_fixed_support_and_never_mutates_during_score():
    values, mask = example()
    mask[..., 2] = False  # A train-ineligible feature remains explicitly absent.
    calibration = calibrate(values, mask, min_support=2)
    frozen = json.dumps(calibration, sort_keys=True)
    assert calibration["value_features"] == [0, 1]
    score(values, mask, values + 10, mask, calibration)
    assert json.dumps(calibration, sort_keys=True) == frozen
    assert calibration == calibrate(values, mask, min_support=2)


def test_energy_perfect_deterministic_and_scalar_two_point_analytic():
    truth = np.array([[0.], [3.]])
    mask = np.ones_like(truth, dtype=bool)
    perfect = energy_score(truth, mask, np.repeat(truth[None], 4, axis=0))
    assert perfect["metrics"]["Energy-Score"] == 0.
    # Target 0, draws 1 and 3: mean error 2, half pair distance 1 => ES 1.
    result = energy_score(np.array([[0.]]), np.array([[True]]), np.array([[[1.]], [[3.]]]))
    assert result["metrics"]["Energy-Score"] == pytest.approx(1.)
    assert result["observed_counts"] == [1]


def test_energy_spread_term_missing_nan_and_observed_zero():
    target = np.array([[0., np.nan]])
    observed = np.array([[True, False]])
    dispersed = np.array([[[-1., np.nan]], [[1., np.nan]]])
    collapsed = np.array([[[1., np.nan]], [[1., np.nan]]])
    broad = energy_score(target, observed, dispersed)
    narrow = energy_score(target, observed, collapsed)
    assert broad["mean_distance_to_target"] == narrow["mean_distance_to_target"] == [1.]
    assert broad["metrics"]["Energy-Score"] == 0.
    assert narrow["metrics"]["Energy-Score"] == 1.
    assert broad["observed_counts"] == [1]
    assert broad == energy_score(target, observed, dispersed.copy())
    with pytest.raises(ValueError, match="K>=2"):
        energy_score(target, observed, dispersed[:1])


def test_evaluation_seed_roles_are_explicit_and_sampling_tracks_training_seed():
    from types import SimpleNamespace

    seeds = resolve_seed_contract(SimpleNamespace(
        training_seed=12346, reference_seed=12345,
        sampling_seed=None, metric_seed=12345))
    assert seeds == {
        "training_seed": 12346,
        "reference_seed": 12345,
        "sampling_seed": 12346,
        "metric_seed": 12345,
    }
    overridden = resolve_seed_contract(SimpleNamespace(
        training_seed=12346, reference_seed=91,
        sampling_seed=92, metric_seed=93))
    assert overridden["sampling_seed"] == 92


def test_paper_suite_excludes_set_fid_even_with_legacy_training_arguments():
    values, mask = example()
    calibration = calibrate(values, mask, min_support=2)
    torch.manual_seed(999)
    before = torch.get_rng_state().clone()

    def classifier(*args, **kwargs):
        return {"score": float(torch.rand(())), "accuracy": .5, "auc": .5}

    with patch("utils.paper_metrics.run_binary_set_metric", side_effect=classifier) as binary, \
            patch("utils.paper_metrics.run_conditional_predictive_metric", side_effect=classifier) as conditional, \
            patch("utils.paper_metrics.run_set_fid_metric", create=True) as paper_fid, \
            patch("utils.set_metrics.run_set_fid_metric") as encoder_fid:
        without_train = score(values, mask, values, mask, calibration,
                              include_discriminative=True, seed=12345)
        with_train = score(values, mask, values, mask, calibration,
                           include_discriminative=True, seed=12345,
                           train_values=values, train_mask=mask)
        paper_fid.assert_not_called()
        encoder_fid.assert_not_called()
        assert binary.call_count == 4  # value and pattern classifiers for both calls
        assert conditional.call_count == 2
    assert with_train == without_train
    assert "Set-FID" not in with_train["metrics"]
    assert set(with_train["learned"]) == {
        "set_discriminative", "pattern_fidelity", "conditional_predictive"}
    assert with_train["protocol"]["excluded_metrics"] == ["Set-FID"]
    assert torch.equal(before, torch.get_rng_state())
    for name in ("Set-Discriminative", "Pattern-Fidelity", "Conditional-Predictive"):
        assert name in with_train["metrics"]


def test_generic_set_suite_skips_fid_by_default_without_changing_other_metrics():
    from utils.set_metrics import evaluate_set_metrics, eventize_grid_with_mask

    values, mask = example()
    events = eventize_grid_with_mask(values, mask, max_events=None)
    options = dict(train_grid=values, real_grid=values, fake_grid=values,
                   device=torch.device("cpu"), seed=12345, train_obs_mask=mask,
                   real_event_set=events, fake_event_set=events, min_support=2)

    def classifier(*args, **kwargs):
        return {"score": float(torch.rand(())), "accuracy": .5, "auc": .5}

    with patch("utils.set_metrics.run_binary_set_metric", side_effect=classifier), \
            patch("utils.set_metrics.run_conditional_predictive_metric", side_effect=classifier), \
            patch("utils.set_metrics.run_set_fid_metric", return_value={"score": 123.}) as fid:
        torch.manual_seed(99)
        default = evaluate_set_metrics(**options)
        fid.assert_not_called()
        assert "Set-FID" not in default
        torch.manual_seed(99)
        historical = evaluate_set_metrics(**options, include_set_fid=True)
        fid.assert_called_once()
    assert historical.pop("Set-FID") == 123.
    assert default.keys() == historical.keys()
    for name, value in default.items():
        if isinstance(value, float) and np.isnan(value):
            assert np.isnan(historical[name])
        else:
            assert value == historical[name]
