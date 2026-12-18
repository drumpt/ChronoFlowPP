"""Signal/nn helpers for the TimeVQVAE baseline.

Ported from ``timevqvae.utils.signal`` and ``timevqvae.utils.nn``.
"""

from typing import Union

import numpy as np
import torch
import torch.jit as jit
import torch.nn as nn
from einops import rearrange, repeat


# ---------------------------------------------------------------------------
# Signal utilities
# ---------------------------------------------------------------------------

def time_to_timefreq(x, n_fft: int, C: int, norm: bool = True):
    """Convert time-domain signal (B, C, L) to time-frequency representation."""
    x = rearrange(x, "b c l -> (b c) l")
    x = torch.stft(
        x,
        n_fft,
        normalized=norm,
        return_complex=True,
        window=torch.hann_window(window_length=n_fft, device=x.device),
    )
    x = torch.view_as_real(x)
    x = rearrange(x, "(b c) n t z -> b (c z) n t ", c=C)
    return x.float()


def timefreq_to_time(x, n_fft: int, C: int, norm: bool = True):
    """Convert time-frequency representation back to time-domain signal."""
    x = rearrange(x, "b (c z) n t -> (b c) n t z", c=C).contiguous()
    x = torch.view_as_complex(x)
    x = torch.istft(
        x,
        n_fft,
        normalized=norm,
        window=torch.hann_window(window_length=n_fft, device=x.device),
    )
    x = rearrange(x, "(b c) l -> b c l", c=C)
    return x.float()


def zero_pad_high_freq(xf, copy=False):
    """Keep LF component only in frequency-axis of (B, C, H, W)."""
    if not copy:
        xf_l = torch.zeros(xf.shape).to(xf.device)
        xf_l[:, :, 0, :] = xf[:, :, 0, :]
    else:
        xf_l = xf[:, :, [0], :]
        xf_l = repeat(xf_l, "b c 1 w -> b c h w", h=xf.shape[2]).float()
    return xf_l


def zero_pad_low_freq(xf, copy=False):
    """Keep HF components only in frequency-axis of (B, C, H, W)."""
    if not copy:
        xf_h = torch.zeros(xf.shape).to(xf.device)
        xf_h[:, :, 1:, :] = xf[:, :, 1:, :]
    else:
        xf_h = xf[:, :, 1:, :]
        xf_h = torch.cat((xf_h[:, :, [0], :], xf_h), dim=2).float()
    return xf_h


def compute_downsample_rate(input_length: int, n_fft: int, downsampled_width: int):
    if input_length < downsampled_width:
        return 1
    return round(input_length / (np.log2(n_fft) - 1) / downsampled_width)


# ---------------------------------------------------------------------------
# nn utilities
# ---------------------------------------------------------------------------

def freeze(model):
    for param in model.parameters():
        param.requires_grad = False


def unfreeze(model):
    for param in model.parameters():
        param.requires_grad = True


def quantize(z, vq_model, transpose_channel_length_axes=False, svq_temp: Union[float, None] = None):
    input_dim = len(z.shape) - 2
    if input_dim == 2:
        h, w = z.shape[2:]
        z = rearrange(z, "b c h w -> b (h w) c")
        z_q, indices, vq_loss, perplexity = vq_model(z, svq_temp)
        z_q = rearrange(z_q, "b (h w) c -> b c h w", h=h, w=w)
    elif input_dim == 1:
        if transpose_channel_length_axes:
            z = rearrange(z, "b c l -> b (l) c")
        z_q, indices, vq_loss, perplexity = vq_model(z, svq_temp)
        if transpose_channel_length_axes:
            z_q = rearrange(z_q, "b (l) c -> b c l")
    else:
        raise ValueError
    return z_q, indices, vq_loss, perplexity


class SnakeActivation(jit.ScriptModule):
    """Snake activation with channel-wise learnable frequencies."""

    def __init__(self, num_features: int, dim: int, a_base=0.2, learnable=True, a_max=0.5):
        super().__init__()
        assert dim in [1, 2], "`dim` supports 1D and 2D inputs."

        if learnable:
            if dim == 1:
                a = np.random.uniform(a_base, a_max, size=(1, num_features, 1))
                self.a = nn.Parameter(torch.tensor(a, dtype=torch.float32))
            elif dim == 2:
                a = np.random.uniform(a_base, a_max, size=(1, num_features, 1, 1))
                self.a = nn.Parameter(torch.tensor(a, dtype=torch.float32))
        else:
            self.register_buffer("a", torch.tensor(a_base, dtype=torch.float32))

    @jit.script_method
    def forward(self, x):
        return x + (1 / self.a) * torch.sin(self.a * x) ** 2
