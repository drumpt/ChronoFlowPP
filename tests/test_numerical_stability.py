import pytest
import torch

from utils.numerical_stability import clip_grad_norm_fp64_


def test_finite_large_gradients_do_not_overflow_global_norm():
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([3e20, 4e20])
    assert torch.isinf(p.grad.norm())
    norm = clip_grad_norm_fp64_([p], 1.)
    torch.testing.assert_close(norm, torch.tensor(5e20, dtype=torch.float64), rtol=1e-6, atol=0)
    torch.testing.assert_close(p.grad, torch.tensor([.6, .8]))


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_gradients_still_raise(value):
    p = torch.nn.Parameter(torch.zeros(1))
    p.grad = torch.tensor([value])
    with pytest.raises(RuntimeError, match='Nonfinite gradient'):
        clip_grad_norm_fp64_([p], 1.)


def test_global_clipping_matches_float64_reference():
    a = torch.nn.Parameter(torch.zeros(2))
    b = torch.nn.Parameter(torch.zeros(1))
    a.grad, b.grad = torch.tensor([3., 4.]), torch.tensor([12.])
    norm = clip_grad_norm_fp64_([a, b], 2.)
    torch.testing.assert_close(norm, torch.tensor(13., dtype=torch.float64))
    torch.testing.assert_close(torch.cat([a.grad, b.grad]), torch.tensor([3., 4., 12.]) * (2 / (13 + 1e-6)))
