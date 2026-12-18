import copy

import torch
from torch import nn

from models.baselines.latent_ode_fast import PrecisionRescueZ0Transform


def test_regular_projection_preserves_outputs_and_gradients_exactly():
    torch.manual_seed(47)
    native = nn.Sequential(nn.Linear(8, 10), nn.Tanh(), nn.Linear(10, 6))
    rescue = copy.deepcopy(native)
    rescue.__class__ = PrecisionRescueZ0Transform
    x = torch.randn(3, 8)
    a, b = native(x), rescue(x)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.square().sum().backward()
    b.square().sum().backward()
    for p, q in zip(native.parameters(), rescue.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    assert native.state_dict().keys() == rescue.state_dict().keys()


def test_cancellation_uses_original_expression_in_double_precision():
    native = nn.Sequential(nn.Linear(1, 3), nn.Tanh(), nn.Linear(3, 2))
    with torch.no_grad():
        native[0].weight.zero_()
        native[0].bias.fill_(torch.atanh(torch.tensor(.5)))
        native[2].weight.copy_(torch.tensor([[0., 0., 0.], [1e8, 1., -1e8]]))
        native[2].bias.copy_(torch.tensor([2., 0.]))
    rescue = copy.deepcopy(native)
    rescue.__class__ = PrecisionRescueZ0Transform
    precise = copy.deepcopy(native).double()
    x = torch.zeros(1, 1)
    assert native(x)[0, 1] == 0
    got, expected = rescue(x), precise(x.double()).float()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert got[0, 1] > 0 and rescue.precision_rescued_entries == 1
    got[:, 1].sum().backward()
    expected[:, 1].sum().backward()
    for p, q in zip(rescue.parameters(), precise.parameters()):
        torch.testing.assert_close(p.grad, q.grad.float(), rtol=0, atol=0)


def test_exact_zero_is_not_replaced_with_an_invented_floor():
    model = PrecisionRescueZ0Transform(nn.Linear(1, 3), nn.Tanh(), nn.Linear(3, 2))
    with torch.no_grad():
        model[2].weight.zero_()
        model[2].bias.zero_()
    assert torch.equal(model(torch.ones(1, 1)), torch.zeros(1, 2))
    assert model.precision_rescued_entries == 0
