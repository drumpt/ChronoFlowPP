"""Contracts of the local model port against the canonical main pipeline."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from models.baselines.irregular_vae import gather_occasions
from models.occasion_joint import OccasionJointFlow, occasions_to_sparse
from models.occasion_flow import OccasionFlow
from models.occasion_utils import grid_to_occasions


def small_model(mode="pattern_value"):
    return OccasionJointFlow(
        seq_length=9, feature_size=3, max_events=9, max_occasions=4,
        factorization=mode, d_model=16, n_heads=2, n_layer=1,
        value_n_layer_enc=1, value_n_layer_dec=1, intensity_hidden=16,
        use_time_aug=False,
    )


@pytest.mark.parametrize("mode", ["joint_all", "pattern_value", "intensity_pattern_value"])
def test_factorization_variants_train_and_generate_with_true_masks(mode):
    torch.manual_seed(4)
    model = small_model(mode)
    x = torch.randn(2, 9, 3)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[0, [0, 4, 8], 0] = True
    mask[1, [1, 3, 7], 1:] = True
    x[0, 4, 0] = 0  # Valid sparse event [0, 0, 0].
    x[~mask] = float("nan")
    loss = model(x, obs_mask=mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    output = model.sample(2, sampling_steps=2, return_details=True)
    assert torch.isfinite(output["events"]).all()
    assert output["event_mask"].dtype == torch.bool
    assert output["event_mask"].any(1).all()


def test_joint_pattern_does_not_receive_target_validity_as_attention_mask():
    model = small_model()
    x = torch.zeros(2, 9, 3)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 4, 0] = True
    with patch.object(model, "velocity", wraps=model.velocity) as velocity:
        with patch.object(model.value_flow, "_train_loss", wraps=model.value_flow._train_loss) as value_loss:
            loss = model(x, obs_mask=mask)
    assert torch.isfinite(loss)
    assert velocity.call_args.args[3] is None
    assert value_loss.call_args.kwargs["event_mask"].tolist() == [[True], [True]]
    assert value_loss.call_args.args[0].eq(0).all()


def test_value_loss_uses_explicit_mask_for_observed_all_zero_event():
    model = small_model().value_flow
    sparse = torch.zeros(1, 2, 3)
    mask = torch.tensor([[True, False]])
    zero_noise = lambda x: torch.zeros_like(x)
    with patch("torch.randn_like", side_effect=zero_noise):
        with patch.object(model, "_run_value_model", return_value=torch.ones(1, 2, 1)) as prediction:
            loss = model._train_loss(sparse, event_mask=mask)
    torch.testing.assert_close(loss, torch.tensor(1.))
    assert torch.equal(prediction.call_args.args[2], mask)
    with pytest.raises(ValueError, match="event_mask"):
        model._train_loss(sparse, event_mask=torch.ones(1, 3, dtype=torch.bool))


def test_sparse_projection_matches_canonical_main_uniform_cap():
    observation = torch.zeros(2, 9, 3, dtype=torch.bool)
    observation[0, [0, 2, 4, 6, 8]] = True
    observation[1, [0, 4, 8], 0] = True
    tau, panel, valid, _, _ = grid_to_occasions(observation, 5)
    expected, indices = OccasionFlow._to_sparse_set(
        SimpleNamespace(seq_length=9, max_events=6), tau, panel, valid
    )
    actual, event_mask = occasions_to_sparse(tau, panel, valid, 9, 6)
    torch.testing.assert_close(actual, expected)
    expected_mask = torch.zeros_like(event_mask)
    expected_mask[indices[0], indices[1]] = True
    assert torch.equal(event_mask, expected_mask)
    # Uniform thinning retains the end of the stay, rather than a prefix.
    assert actual[0, event_mask[0], 2].max() == expected[0, :, 2].max()
    assert actual[0, event_mask[0], 2].max() > 0


def test_value_targets_share_sparse_event_caps_and_ignore_missing_nan():
    mask = torch.zeros(2, 9, 3, dtype=torch.bool)
    mask[0, [0, 2, 4, 6, 8]] = True
    mask[1, [0, 4, 8], 0] = True
    x = torch.arange(54).reshape(2, 9, 3).float().masked_fill(~mask, float("nan"))
    raw_tau, raw_panel, raw_valid, _, _ = grid_to_occasions(mask, 5)
    raw_values = x.gather(1, (raw_tau * 8).round().long()[..., None].expand_as(raw_panel)).masked_fill(~raw_panel, 0)
    expected, expected_mask = occasions_to_sparse(raw_tau, raw_panel, raw_valid, 9, 6, raw_values)
    values, tau, panel, valid = gather_occasions(x, mask, 5, max_events=6)
    assert torch.isfinite(values).all()
    assert (panel.sum((1, 2)) <= 6).all()
    actual, actual_mask = occasions_to_sparse(tau, panel, valid, 9, 6, values)
    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual_mask, expected_mask)
