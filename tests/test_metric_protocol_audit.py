"""Learned-metric reproducibility and invalid-computation safeguards."""
import numpy as np
import pytest
import torch

from utils import set_metrics as sm


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def options():
    rng = np.random.default_rng(22)
    def event_set():
        return dict(values=rng.normal(size=(12, 4)).astype(np.float32),
                    times=np.tile(np.linspace(0, 1, 4), (12, 1)).astype(np.float32),
                    types=np.tile(np.arange(4) % 2, (12, 1)).astype(np.int64),
                    mask=np.ones((12, 4), dtype=bool))
    return dict(real_set=event_set(), fake_set=event_set(), num_types=2,
                device=torch.device("cpu"), seed=12345, steps=3, batch_size=8,
                encoder_dim=8, n_heads=2, n_layers=1, dropout=.1)


@pytest.mark.parametrize("use_value", [True, False])
def test_classifier_seed_isolated_from_previous_random_work(options, use_value):
    torch.manual_seed(999)
    state = torch.get_rng_state().clone()
    first = sm.run_binary_set_metric(**options, use_value=use_value)
    assert torch.equal(state, torch.get_rng_state())
    torch.rand(31)
    other_state = torch.get_rng_state().clone()
    second = sm.run_binary_set_metric(**options, use_value=use_value)
    assert first == second
    assert torch.equal(other_state, torch.get_rng_state())


def test_sds_arithmetic_and_training_match_original_seeded_call(options, monkeypatch):
    # Compare final weights/probabilities, not just a possibly chance-level score.
    predict = sm.predict_binary_classifier
    states, probabilities = [], []
    def capture(model, *args, **kwargs):
        states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        probability = predict(model, *args, **kwargs)
        probabilities.append(probability.copy())
        return probability
    monkeypatch.setattr(sm, "predict_binary_classifier", capture)
    torch.manual_seed(options["seed"])
    original = sm.run_binary_set_metric.__wrapped__(**options, use_value=True)
    torch.manual_seed(700)
    isolated = sm.run_binary_set_metric(**options, use_value=True)
    assert isolated == original
    assert isolated["score"] == abs(.5 - isolated["accuracy"])
    assert len(states) == 4  # real/fake predictions for each execution.
    assert all(torch.equal(states[0][k], states[2][k]) for k in states[0])
    for first, second in zip(probabilities[:2], probabilities[2:]):
        np.testing.assert_array_equal(first, second)


def test_pfs_and_cps_do_not_depend_on_whether_sds_ran(options):
    pfs_options = dict(options, seed=12348, use_value=False)
    cps_options = dict(options, seed=12350, mask_ratio=.2)
    pfs = sm.run_binary_set_metric(**pfs_options)
    cps = sm.run_conditional_predictive_metric(**cps_options)
    sm.run_binary_set_metric(**options, use_value=True)
    assert pfs == sm.run_binary_set_metric(**pfs_options)
    assert cps == sm.run_conditional_predictive_metric(**cps_options)


def test_one_class_predictions_are_flagged_not_replaced_with_another_metric():
    real, fake = np.array([.49, .48, .47, .46]), np.array([.45, .44, .43, .42])
    health = sm.classifier_prediction_diagnostics(real, fake)
    # AUC is perfect but the official fixed-threshold accuracy is chance.
    assert sm.roc_auc_score(np.r_[np.ones(4), np.zeros(4)], np.r_[real, fake]) == 1
    assert health["one_class_predictions"] and health["review_required"]
    assert health["predicted_positive_rate"] == 0
    assert "score" not in health


def test_nonfinite_probabilities_cannot_become_a_perfect_zero_score():
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        sm.classifier_prediction_diagnostics([np.nan, .6], [.4, .3])


def test_nonfinite_cps_training_loss_fails_explicitly(options, monkeypatch):
    class InvalidImputer(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))
        def forward(self, values, *args, **kwargs):
            return values * self.weight * float("nan")
    monkeypatch.setattr(sm, "SetValueImputer", InvalidImputer)
    with pytest.raises(FloatingPointError, match="imputer training loss"):
        sm.run_conditional_predictive_metric(**options, mask_ratio=.2)


def test_cps_hidden_target_values_do_not_leak_into_predictions(options):
    model = sm.SetValueImputer(2, d_model=8, n_heads=2, n_layers=1, dropout=0.).eval()
    v, t, f, m = sm.slice_set_batch(options["real_set"], np.arange(3), torch.device("cpu"))
    visible = m.clone()
    visible[:, 1] = False
    changed = v.clone()
    changed[:, 1] = 99.
    with torch.no_grad():
        a = model(v, t, f, m, visible)
        b = model(changed, t, f, m, visible)
    assert torch.equal(a, b)


def test_validation_selector_keeps_test_disjoint_and_restores_best(options, monkeypatch):
    original_predict = sm.predict_binary_classifier
    validation_weights, final_test_weights, validation_calls = [], [], []
    def predict(model, set_data, indices, batch_size, device):
        first_weight = next(model.parameters()).detach().clone()
        if len(indices) == 1:  # Nested validation has one record per class.
            validation_calls.append(indices.tolist())
            validation_weights.append(first_weight)
            first_check = len(validation_calls) <= 2  # epoch5 beats epoch10.
            is_real = set_data is options["real_set"]
            return np.array([.9 if is_real == first_check else .1])
        final_test_weights.append(first_weight)
        return original_predict(model, set_data, indices, batch_size, device)
    monkeypatch.setattr(sm, "predict_binary_classifier", predict)
    result = sm.run_binary_set_metric(**options, use_value=True, epochs=10,
                                      checkpoint_selection="validation")
    training = result["training"]
    assert training["selected_epoch"] == 5
    assert [x["epoch"] for x in training["validation_history"]] == [5, 10]
    assert len(final_test_weights) == 2  # One real and one fake final-test call.
    assert all(torch.equal(v, validation_weights[0]) for v in final_test_weights)
    for cls, n, seed in [("real", 12, 12345), ("fake", 12, 12346)]:
        split = training["split_indices"]
        fit, val, test = [set(split[cls + "_" + k]) for k in ["train", "validation", "test"]]
        assert not (fit & val or fit & test or val & test)
        assert fit | val | test == set(range(n))
        assert test == set(sm.split_indices(n, seed)[1])
