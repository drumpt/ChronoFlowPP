"""Legacy entrypoint must hand native metrics symmetric, explicit event data."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import utils.evaluate as ev


class MetricBoundaryReached(Exception):
    pass


@pytest.fixture
def legacy_case(tmp_path):
    values = np.zeros((2, 9, 1), dtype=np.float32)
    values[:, 4, 0] = 30.
    mask = np.zeros_like(values, dtype=bool)
    mask[:, 4, 0] = True
    scaler = SimpleNamespace(mean_=np.zeros(1), scale_=np.ones(1),
                             inverse_transform=lambda x: x.copy(),
                             transform=lambda x: x.copy())
    dataset = SimpleNamespace(samples=values, obs_mask=mask, var_num=1,
                              window=9, scaler=scaler, normalize=lambda x: x.copy())
    grid_path = tmp_path / "generated_example_1min.npy"
    set_path = tmp_path / "generated_example_set_norm.npy"
    mask_path = tmp_path / "generated_example_set_mask.npy"
    events = np.zeros((2, 1, 3), dtype=np.float32)
    events[:, :, 0] = 30.
    np.save(grid_path, values)
    np.save(set_path, events)
    np.save(mask_path, np.ones((2, 1), dtype=bool))
    config = {"dataloader": {"train_dataset": {}, "test_dataset": {}}}
    return SimpleNamespace(dataset=dataset, grid_path=grid_path, set_path=set_path,
                           mask_path=mask_path, output=tmp_path, config=config)


def run_to_metric_boundary(case):
    captured = {}
    def capture(**kwargs):
        captured.update(kwargs)
        raise MetricBoundaryReached
    with patch.object(ev, "instantiate_from_config", return_value=case.dataset), \
            patch.object(ev, "evaluate_set_metrics", side_effect=capture):
        with pytest.raises(MetricBoundaryReached):
            ev.evaluate(case.config, str(case.grid_path), str(case.output),
                        dataset_name="eicu", gpu=None,
                        set_metric_options={"max_events": None})
    return captured


def test_native_values_are_unclipped_and_standardized_midpoint_is_correct(legacy_case):
    boundary = run_to_metric_boundary(legacy_case)
    real, fake = boundary["real_event_set"], boundary["fake_event_set"]
    np.testing.assert_array_equal(real["values"], [[30.], [30.]])
    for key in ("values", "times", "time_index", "types", "mask", "counts"):
        np.testing.assert_array_equal(real[key], fake[key])
    np.testing.assert_array_equal(fake["times"], [[.5], [.5]])
    # Dense metrics keep their existing symmetric clipping policy.
    assert boundary["real_grid"].max() == boundary["fake_grid"].max() == 20.


def test_zero_observation_and_nan_padding_are_distinct():
    events = np.array([[[0., 0., 0.], [np.nan, np.nan, np.nan]]])
    converted = ev._set_array_to_metric_dict(events, 1, 9,
                                             event_mask=np.array([[True, False]]))
    assert converted["counts"].tolist() == [1]
    assert converted["values"].tolist() == [[0., 0.]]
    assert converted["times"].tolist() == [[.5, 0.]]
    assert np.isfinite(converted["values"]).all()
    with pytest.raises(ValueError, match="explicit event mask"):
        ev._set_array_to_metric_dict(events, 1, 9)


@pytest.mark.parametrize("feature", [-1., .2, 99., np.nan])
def test_invalid_live_feature_is_rejected(feature):
    with pytest.raises(ValueError, match="feature|finite"):
        ev._set_array_to_metric_dict(np.array([[[1., feature, 0.]]]), 1, 9,
                                     event_mask=np.ones((1, 1), dtype=bool))


def test_time_convention_is_explicit_not_inferred_from_sample_range():
    events = np.array([[[1., 0., .5]]])
    mask = np.ones((1, 1), dtype=bool)
    standardized = ev._set_array_to_metric_dict(events, 1, 9, event_mask=mask)
    unit = ev._set_array_to_metric_dict(events, 1, 9, event_mask=mask,
                                       time_convention="unit_interval")
    assert standardized["time_index"].item() == 5
    assert unit["time_index"].item() == 4


@pytest.mark.parametrize("missing", ["real_mask", "fake_mask", "native_set"])
def test_native_evaluation_rejects_missing_observation_contract_early(legacy_case, missing):
    if missing == "real_mask":
        legacy_case.dataset.obs_mask = None
    elif missing == "fake_mask":
        legacy_case.mask_path.unlink()
    else:
        legacy_case.set_path.unlink()
    with patch.object(ev, "instantiate_from_config", return_value=legacy_case.dataset), \
            patch.object(ev, "evaluate_set_metrics") as metric:
        with pytest.raises(ValueError, match="mask|native events"):
            ev.evaluate(legacy_case.config, str(legacy_case.grid_path), str(legacy_case.output),
                        dataset_name="eicu", gpu=None)
        metric.assert_not_called()


def test_feature_mismatch_is_not_silently_sliced(legacy_case):
    np.save(legacy_case.grid_path, np.zeros((2, 9, 2), dtype=np.float32))
    with patch.object(ev, "instantiate_from_config", return_value=legacy_case.dataset), \
            patch.object(ev, "evaluate_set_metrics") as metric:
        with pytest.raises(ValueError, match="identical feature support"):
            ev.evaluate(legacy_case.config, str(legacy_case.grid_path), str(legacy_case.output),
                        dataset_name="eicu", gpu=None)
        metric.assert_not_called()
