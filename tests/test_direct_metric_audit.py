"""Regression checks for direct-metric support and estimator reporting."""
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

from utils.paper_metrics import calibrate, mmd_squared, score
from utils.set_metrics import (
    comparable_metric_score, evaluate_set_metrics, eventize_grid_with_mask,
    run_temporal_neighborhood_metric, run_time_gap_metric,
)


def example():
    patient = np.arange(16)[:, None, None] / 16
    time = np.arange(4)[None, :, None]
    values = np.broadcast_to(patient + time, (16, 4, 3)).astype(np.float32).copy()
    return values, np.ones_like(values, dtype=bool)


def test_constant_generated_feature_cannot_disappear_from_correlation_score():
    values, observed = example()
    calibration = calibrate(values, observed, min_support=2)
    wrong = values.copy()
    wrong[..., 2] *= -10
    before = score(values, observed, wrong, observed, calibration)
    assert before["metrics"]["Set-Correlational"] > 1

    wrong[..., 2] = 0
    result = score(values, observed, wrong, observed, calibration)
    assert result["metrics"]["Set-Correlational"] is None
    health = result["direct_metric_health"]
    assert health["legacy_scores"]["Set-Correlational"] == 0
    assert health["Set-Correlational"]["required_pair_count"] == 3
    assert health["Set-Correlational"]["missing_fake_pairs"] == [[0, 2], [1, 2]]
    assert not health["Set-Correlational"]["valid_for_comparison"]


def test_missing_generated_feature_invalidates_comparison_but_preserves_legacy():
    values, observed = example()
    calibration = calibrate(values, observed, min_support=2)
    fake_mask = observed.copy()
    fake_mask[..., 2] = False
    result = score(values, observed, values, fake_mask, calibration)
    for metric in (
        "Set-Correlational", "Feature-Persistence", "Value-Local",
        "Feature-Value-W1", "Time-Gap", "Transition-MMD",
    ):
        assert result["metrics"][metric] is None
    health = result["direct_metric_health"]
    for metric in ("Feature-Persistence", "Value-Local"):
        assert health[metric]["missing_fake_features"] == [2]
        assert health["legacy_scores"][metric] == 0
    json.dumps(result, allow_nan=False)


def test_fully_supported_scores_preserve_analytic_distances():
    values, observed = example()
    calibration = calibrate(values, observed, min_support=2)
    faithful = score(values, observed, values, observed, calibration)
    assert all(value == pytest.approx(0, abs=1e-12)
               for value in faithful["metrics"].values())

    wrong = values.copy()
    wrong[..., 2] *= -10
    result = score(values, observed, wrong, observed, calibration)
    metrics = result["metrics"]
    # One of three features has changed. Slopes 1 -> -10 give signed
    # energy distance sqrt(2*11); absolute slopes 1 -> 10 give sqrt(2*9).
    assert metrics["Feature-Persistence"] == pytest.approx(np.sqrt(18) / 3)
    assert metrics["Value-Local"] == pytest.approx(np.sqrt(22) / 3)
    # Positive real values and negative fake values have disjoint support,
    # so their W1 is their mean separation, then macro-averaged over features.
    assert metrics["Feature-Value-W1"] == pytest.approx(11 * values[..., 2].mean() / 3)
    assert metrics["Set-Correlational"] == pytest.approx(4 / 3, abs=1e-8)
    for metric in ("CoOb", "Time-Gap", "Temporal-Neighborhood", "Pattern-MMD"):
        assert metrics[metric] == pytest.approx(0, abs=1e-12)
    assert metrics["Transition-MMD"] > 0
    assert all(result["direct_metric_health"][metric]["valid_for_comparison"]
               for metric in ("Set-Correlational", "Feature-Persistence", "Value-Local"))


def test_singleton_events_contribute_zero_neighbors():
    values = np.zeros((16, 3, 1), np.float32)
    observed = np.zeros_like(values, dtype=bool)
    observed[:, :2, :] = True
    fake_values = np.concatenate((values, values))
    fake_mask = np.concatenate((observed, np.zeros_like(observed)))
    fake_mask[16:, 0, 0] = True
    real = eventize_grid_with_mask(values, observed, max_events=None)
    fake = eventize_grid_with_mask(fake_values, fake_mask, max_events=None)
    result = run_temporal_neighborhood_metric(real, fake, min_events=2)
    # Real: all 32 events have one neighbor. Fake: those 32 plus 16
    # singleton events. Every default radius includes the one-tick gap.
    assert result["score"] == pytest.approx(np.sqrt(2 * np.log(2)) / 3)


def test_signed_u_is_retained_without_changing_nonnegative_reporting():
    values = np.array([[0.], [1.]])
    clipped, signed = mmd_squared(values, values, bandwidth=1, return_raw=True)
    assert clipped == mmd_squared(values, values, bandwidth=1) == 0
    assert signed == pytest.approx(np.exp(-0.5) - 1)
    assert mmd_squared(values[:1], values, 1, return_raw=True) == (None, None)


def test_unequal_sample_u_statistic_matches_direct_pair_enumeration():
    left = np.array([[0., 1.], [1., 2.], [2., -1.]])
    right = np.array([[3., 1.], [4., 2.], [5., 0.], [6., -1.]])
    bandwidth = 1.5

    def kernel(x, y):
        return np.exp(-np.square(x - y).sum() / (2 * bandwidth ** 2))

    within_left = np.mean([kernel(x, y) for i, x in enumerate(left)
                           for j, y in enumerate(left) if i != j])
    within_right = np.mean([kernel(x, y) for i, x in enumerate(right)
                            for j, y in enumerate(right) if i != j])
    cross = np.mean([kernel(x, y) for x in left for y in right])
    expected = within_left + within_right - 2 * cross
    forward = mmd_squared(left, right, bandwidth, block_size=2, return_raw=True)
    backward = mmd_squared(right, left, bandwidth, block_size=3, return_raw=True)
    assert forward == pytest.approx((max(0, expected), expected), abs=1e-14)
    assert backward == pytest.approx(forward, abs=1e-14)


def test_reference_constant_pairs_are_excluded_for_every_generator():
    values, observed = example()
    values[..., 2] = 0
    calibration = calibrate(values, observed, min_support=2)
    result = score(values, observed, values, observed, calibration)
    assert result["metrics"]["Set-Correlational"] == 0
    health = result["direct_metric_health"]["Set-Correlational"]
    assert health["required_pairs"] == [[0, 1]]
    assert health["valid_for_comparison"]


def test_all_undefined_correlations_are_json_safe():
    values, observed = example()
    values[:] = 0
    calibration = calibrate(values, observed, min_support=2)
    result = score(values, observed, values, observed, calibration)
    assert result["metrics"]["Set-Correlational"] is None
    assert result["direct_metric_health"]["Set-Correlational"]["required_pair_count"] == 0
    json.dumps(result, allow_nan=False)


def test_comparison_score_rejects_invalid_support_and_nonfinite_scores():
    assert comparable_metric_score({"score": .2}) == .2
    assert comparable_metric_score({"score": .2, "valid_for_comparison": True}) == .2
    assert comparable_metric_score({"score": 0, "valid_for_comparison": False}) is None
    for score_value in (None, float("nan"), float("inf")):
        assert comparable_metric_score({"score": score_value}) is None


def test_time_gap_reports_missing_reference_eligible_feature():
    values, observed = example()
    fake_mask = observed.copy()
    fake_mask[..., 2] = False
    fake_mask[:, 0, 2] = True  # Feature exists, but has no within-patient gaps.
    real = eventize_grid_with_mask(values, observed, max_events=None)
    fake = eventize_grid_with_mask(values, fake_mask, max_events=None)
    details = run_time_gap_metric(real, fake, num_types=3, min_gaps=32)
    assert details["score"] == 0  # The old intersection-only score is retained.
    assert details["required_features"] == [0, 1, 2]
    assert details["missing_fake_features"] == [2]
    assert details["real_gap_counts"] == [48, 48, 48]
    assert details["fake_gap_counts"] == [48, 48, 0]
    assert comparable_metric_score(details) is None


def test_legacy_set_suite_propagates_support_guards_without_learned_training():
    values, observed = example()
    fake_mask = observed.copy()
    fake_mask[..., 2] = False
    real = eventize_grid_with_mask(values, observed, max_events=None)
    fake = eventize_grid_with_mask(values, fake_mask, max_events=None)
    classifier = {"score": .1, "accuracy": .6, "auc": .65}
    with patch("utils.set_metrics.run_binary_set_metric", return_value=classifier), \
            patch("utils.set_metrics.run_conditional_predictive_metric", return_value={"score": .2}):
        result = evaluate_set_metrics(
            train_grid=values, real_grid=values, fake_grid=values,
            device=torch.device("cpu"), train_obs_mask=observed,
            real_event_set=real, fake_event_set=fake, min_support=2,
        )
    for metric in ("Set-Correlational", "Feature-Persistence", "Value-Local", "Time-Gap"):
        assert result[metric] is None
        diagnostic = result["Direct-Metric-Diagnostics"][metric]
        assert diagnostic["score"] == 0
        assert not diagnostic["valid_for_comparison"]
    assert result["Set-Discriminative"] == .1
