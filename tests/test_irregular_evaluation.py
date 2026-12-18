"""Symmetric observation projection and bounded, value-safe split access."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from utils.irregular_trainer import (
    IrregularTrainer, events_to_grid, events_to_metric_set,
    project_observations, read_pattern_masks,
    values_in_training_space,
)


def standardized_events(values, observed):
    window = values.shape[1]
    grid = np.arange(window, dtype=np.float64)
    width = int(observed.sum((1, 2)).max())
    events = np.zeros((len(values), width, 3), dtype=np.float32)
    mask = np.zeros(events.shape[:2], dtype=bool)
    for i in range(len(values)):
        time, feature = np.nonzero(observed[i])
        n = len(time)
        events[i, :n, 0] = values[i, time, feature]
        events[i, :n, 1] = feature
        events[i, :n, 2] = (time - grid.mean()) / grid.std(ddof=1)
        mask[i, :n] = True
    return events, mask


class SelectedRowsOnly:
    return_mask = True

    def __init__(self, size=1000000):
        self.size, self.read_indices = size, []

    def __len__(self):
        return self.size

    @property
    def samples(self):
        raise AssertionError("Do not materialize full values")

    @property
    def obs_mask(self):
        raise AssertionError("Do not materialize full masks")

    def __getitem__(self, index):
        assert 0 <= index < self.size
        self.read_indices.append(index)
        values = torch.full((9, 2), float(index))
        mask = torch.ones(9, 2, dtype=torch.bool)
        values[4, 0] = 0
        return values, torch.tensor(0), mask


def test_duplicate_events_average_and_observed_zero_is_not_padding():
    # The first three rows belong to the same observed cell; fourth is padding.
    events = np.array([[[0., 0., 0.], [3., 0., 0.], [-3., 0., 0.],
                        [np.nan, np.nan, np.nan]]], dtype=np.float32)
    grid, mask = events_to_grid(events, np.array([[1, 1, 1, 0]], bool), 9, 2)
    assert mask.sum() == 1 and mask[0, 4, 0]
    assert grid[0, 4, 0] == 0
    sparse, valid = project_observations(grid, mask, 3, 4)
    assert valid.tolist() == [[True]]
    assert np.all(sparse == 0)


def test_generated_and_real_observation_caps_are_identical():
    raw = np.arange(18, dtype=np.float32).reshape(1, 9, 2)
    observed = np.ones_like(raw, dtype=bool)
    real, real_mask = project_observations(raw, observed, 3, 4)
    # Simulate an AR generator producing every timestamp, exceeding the M cap.
    events, mask = standardized_events(raw, observed)
    fake_grid, fake_observed = events_to_grid(events, mask, 9, 2)
    fake, fake_mask = project_observations(fake_grid, fake_observed, 3, 4)
    np.testing.assert_array_equal(fake_mask, real_mask)
    np.testing.assert_allclose(fake, real, atol=0, rtol=0)
    assert fake_mask.sum() <= 4


@pytest.mark.parametrize("mode", ["full_joint", "value_given_pattern"])
def test_evaluate_loads_selected_rows_only_and_preserves_conditional_pairing(tmp_path, mode):
    train, test = SelectedRowsOnly(), SelectedRowsOnly(7)
    selected = np.array([5, 1], dtype=np.int64)
    if mode == "full_joint":
        selected = np.random.default_rng(17).choice(len(test), 2, replace=False)
    values = np.stack([test[int(i)][0].numpy() for i in selected])
    test.read_indices.clear()
    observed = np.ones_like(values, dtype=bool)
    events, mask = standardized_events(values, observed)
    path = tmp_path / "generated.npz"
    np.savez(path, events=events, event_mask=mask, window=9, feature_size=2,
             mode=mode, time_convention="standardized_index_ddof1",
             test_indices=selected if mode == "value_given_pattern" else np.array([], dtype=np.int64))
    trainer = object.__new__(IrregularTrainer)
    trainer.model = SimpleNamespace(seq_length=9, feature_size=2, max_occasions=3, max_events=4)
    trainer.dataset, trainer.device = train, torch.device("cpu")
    trainer.args = SimpleNamespace(
        fake_data_path=str(path), save_dir=str(tmp_path), seed=17,
        max_eval_samples=2, set_metric_max_train_samples=3,
        set_metric_batch_size=2, set_metric_encoder_dim=16,
        set_metric_classifier_steps=1, set_metric_predictor_steps=1,
        set_metric_classifier_epochs=7, set_metric_epochs=11,
        set_metric_contrastive_steps=1, set_metric_coob_time_bin_size=1,
    )
    with patch.object(trainer, "_test_dataset", return_value=test):
        with patch("utils.set_metrics.evaluate_set_metrics", return_value={"CoOb": 0.}) as metrics:
            trainer.evaluate()
    assert test.read_indices == selected.tolist()
    assert len(train.read_indices) == 3
    call = metrics.call_args.kwargs
    assert call["classifier_epochs"] == 7
    assert call["metric_epochs"] == 11
    assert call["train_grid"].shape == (3, 9, 2)
    assert call["train_obs_mask"].sum((1, 2)).max() <= 4
    for key in ("values", "mask", "types", "time_index"):
        np.testing.assert_array_equal(call["real_event_set"][key], call["fake_event_set"][key])


def test_mask_only_reader_prefers_bounded_accessor_and_never_reads_values():
    class MasksOnly:
        def get_masks(self, indices):
            assert list(indices) == [3, 1]
            return np.ones((2, 9, 2), dtype=bool)

        @property
        def obs_mask(self):
            raise AssertionError("Full mask materialization")

        def __getitem__(self, index):
            raise AssertionError("Held-out value access")

    assert read_pattern_masks(MasksOnly(), [3, 1]).shape == (2, 9, 2)


def test_full_joint_tfm_override_is_used_and_restored(tmp_path):
    class Modular(torch.nn.Module):
        seq_length, feature_size = 9, 2

        def __init__(self):
            super().__init__()
            self.tfm = SimpleNamespace(inner_steps=8)

        def sample(self, batch_size, **kwargs):
            assert self.tfm.inner_steps == 3
            return {"events": torch.zeros(batch_size, 1, 3),
                    "event_mask": torch.ones(batch_size, 1, dtype=torch.bool)}

    trainer = object.__new__(IrregularTrainer)
    trainer.model, trainer.ema = Modular(), None
    trainer.dataset, trainer.device, trainer.step = [0], torch.device("cpu"), 1
    trainer.config = {"dataloader": {"sample_size": 1},
                      "sampling": {"mode": "full_joint", "inner_steps": 3}}
    trainer.args = SimpleNamespace(save_dir=str(tmp_path), seed=17, name="modular")
    # Sample count always equals the held-out test size (one record here).
    with patch.object(trainer, "load"), patch.object(trainer, "_test_dataset", return_value=[0]):
        path = trainer.sample()
    assert trainer.model.tfm.inner_steps == 8
    with np.load(path) as saved:
        assert int(saved["tfm_inner_steps"]) == 3
        actual = events_to_metric_set(saved["events"], saved["event_mask"], 9)
        assert actual["counts"].tolist() == [1]


def test_heldout_values_use_train_scaler_without_changing_loaders():
    from sklearn.preprocessing import StandardScaler

    source = SimpleNamespace(scaler=StandardScaler().fit([[10., 20.], [14., 28.]]))
    train = SimpleNamespace(scaler=StandardScaler().fit([[0., 0.], [4., 8.]]))
    values = np.array([[[0., 0.], [1., -1.]]], dtype=np.float32)
    mask = np.array([[[True, False], [True, True]]])
    unchanged = values.copy()
    result = values_in_training_space(values, mask, source, train)
    expected = train.scaler.transform(source.scaler.inverse_transform(values.reshape(-1, 2))).reshape(values.shape)
    np.testing.assert_allclose(result, np.where(mask, expected, 0))
    np.testing.assert_array_equal(values, unchanged)
    assert result[0, 0, 0] != 0  # An observed test-space zero remains a measured value.
    assert result[0, 0, 1] == 0  # A missing cell stays missing after the scaler round-trip.


def test_test_dataset_retains_all_reference_loader_parameters(tmp_path):
    trainer = object.__new__(IrregularTrainer)
    params = {"data_root": "existing-main-path", "window": 9,
              "save2npy": True, "return_labels": True, "split": "test"}
    trainer.config = {"dataloader": {"test_dataset": {"target": "reference.Loader", "params": params.copy()}}}
    trainer.args = SimpleNamespace(save_dir=str(tmp_path))
    with patch("utils.irregular_trainer.instantiate_from_config") as instantiate:
        trainer._test_dataset()
    assert instantiate.call_args.args[0]["params"] == dict(params, output_dir=str(tmp_path))
    assert trainer.config["dataloader"]["test_dataset"]["params"] == params
