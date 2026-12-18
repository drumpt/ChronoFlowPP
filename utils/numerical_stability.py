"""Numerically stable implementations of unchanged optimization operations."""
import math

import torch


@torch.no_grad()
def clip_grad_norm_fp64_(parameters, max_norm, norm_type=2.0,
                        error_if_nonfinite=True, foreach=None):
    """Clip the global L2 norm without squaring large gradients in float32."""
    if float(norm_type) != 2.0:
        raise ValueError('Stable clipping currently supports the L2 norm only')
    max_norm = float(max_norm)
    if max_norm < 0 or not math.isfinite(max_norm):
        raise ValueError('max_norm must be finite and nonnegative')
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0., dtype=torch.float64)
    device = grads[0].device
    norms = [torch.linalg.vector_norm(g, dtype=torch.float64).to(device) for g in grads]
    total = torch.linalg.vector_norm(torch.stack(norms))
    # Never allow a NaN/Inf gradient to reach the optimizer, even if a caller
    # accidentally disables the original nonfinite check.
    if not bool(torch.isfinite(total)):
        raise RuntimeError('Nonfinite gradient in stable global L2 clipping')
    coefficient = (max_norm / (total + 1e-6)).clamp(max=1.)
    for grad in grads:
        grad.mul_(coefficient.to(device=grad.device, dtype=grad.dtype))
    return total
