import numpy as np
import pytest
from validation import Evaluator, KINDS, corrupt, invariants, pm, sm


def fixture():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(24, 28, 4)).astype(np.float32)
    m = np.zeros(x.shape, bool)
    for i in range(24):
        for f in range(4):
            m[i, rng.choice(28, 5 + i % 3, replace=False), f] = True
    x[~m] = 0
    # Observed zero must stay in the observation set.
    x[tuple(np.argwhere(m)[0])] = 0
    return x, m


@pytest.mark.parametrize('kind', KINDS)
def test_corruption_invariants_and_reproducibility(kind):
    x, m = fixture()
    for severity in [0., .25, .5, .75, 1.]:
        y, b = corrupt(x, m, kind, severity, 12345)
        y2, b2 = corrupt(x, m, kind, severity, 12345)
        assert np.array_equal(y, y2) and np.array_equal(b, b2)
        invariants(x, m, y, b, kind)
        if severity == 0:
            assert np.array_equal(x, y) and np.array_equal(m, b)
        if kind == 'time_jitter':
            for left, right in zip(m, b):
                assert sorted(map(tuple, left[left.any(1)])) == sorted(map(tuple, right[right.any(1)]))


def test_nested_count_dropout():
    x, m = fixture()
    previous = m
    for severity in [0., .25, .5, .75, 1.]:
        _, b = corrupt(x, m, 'count_dropout', severity, 12345)
        assert not (b & ~previous).any()
        previous = b



def test_cross_feature_preserves_ordered_value_pairs():
    x, m = fixture()
    y, b = corrupt(x, m, 'cross_feature_shuffle', 1., 12345)
    assert not np.array_equal(x, y)
    for f in range(4):
        def pairs(values):
            out = []
            for i in range(len(m)):
                v = values[i, m[i, :, f], f]
                out.extend(zip(v[:-1], v[1:]))
            return sorted(out)
        assert pairs(x) == pairs(y)


def test_direct_metrics_match_frozen_paper_functions():
    x, m = fixture()
    cal = pm.calibrate(x, m, transition_limit=128, min_support=2)
    y, b = corrupt(x, m, 'value_noise', .5, 12345)
    actual = Evaluator(x, m, cal).score(y, b)['metrics']
    expected = pm.score(x, m, y, b, cal)['metrics']
    for name, value in actual.items():
        assert value == pytest.approx(expected[name], abs=1e-12)


@pytest.mark.parametrize('kind', ['value_noise', 'transition_shuffle', 'cross_feature_shuffle'])
def test_pattern_metrics_cannot_respond_to_fixed_mask_values(kind):
    x, m = fixture()
    cal = pm.calibrate(x, m, transition_limit=128, min_support=2)
    ev = Evaluator(x, m, cal)
    baseline = ev.score(x, m)['metrics']
    y, b = corrupt(x, m, kind, 1., 12345)
    actual = ev.score(y, b)['metrics']
    for name in ['CoOb', 'Pattern-MMD']:
        assert actual[name] == baseline[name]
    if kind != 'value_noise':
        assert actual['Feature-Value-W1'] == baseline['Feature-Value-W1']
