"""Dual-branch VQ-VAE for low- and high-frequency time-series reconstruction.

Ported from ``timevqvae.vqvae``.
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines.timevqvae.encdec import VQVAEDecoder, VQVAEEncoder
from models.baselines.timevqvae.utils import (
    compute_downsample_rate,
    quantize,
    time_to_timefreq,
    timefreq_to_time,
    zero_pad_high_freq,
    zero_pad_low_freq,
)
from models.baselines.timevqvae.vector_quantize import VectorQuantize


@dataclass
class VQVAEOutput:
    x_recon: torch.Tensor
    recons_loss: dict
    vq_losses: dict
    perplexities: dict


class VQVAE(nn.Module):
    """Dual-branch VQ-VAE for low- and high-frequency time-series reconstruction."""

    def __init__(
        self,
        in_channels: int,
        input_length: int,
        n_fft: int = 4,
        init_dim: int = 4,
        hid_dim: int = 128,
        downsampled_width_l: int = 8,
        downsampled_width_h: int = 32,
        encoder_n_resnet_blocks: int = 2,
        decoder_n_resnet_blocks: int = 2,
        codebook_size_l: int = 1024,
        codebook_size_h: int = 1024,
        kmeans_init: bool = True,
        codebook_dim: int = 8,
    ):
        super().__init__()
        self.input_length = input_length
        self.n_fft = n_fft
        downsample_rate_l = compute_downsample_rate(input_length, self.n_fft, downsampled_width_l)
        downsample_rate_h = compute_downsample_rate(input_length, self.n_fft, downsampled_width_h)

        self.encoder_l = VQVAEEncoder(
            init_dim, hid_dim, 2 * in_channels, downsample_rate_l,
            encoder_n_resnet_blocks, "lf", self.n_fft, frequency_indepence=True,
        )
        self.encoder_h = VQVAEEncoder(
            init_dim, hid_dim, 2 * in_channels, downsample_rate_h,
            encoder_n_resnet_blocks, "hf", self.n_fft, frequency_indepence=False,
        )

        vq_kwargs = {"kmeans_init": kmeans_init, "codebook_dim": codebook_dim}
        self.vq_model_l = VectorQuantize(hid_dim, codebook_size_l, **vq_kwargs)
        self.vq_model_h = VectorQuantize(hid_dim, codebook_size_h, **vq_kwargs)

        self.decoder_l = VQVAEDecoder(
            init_dim, hid_dim, 2 * in_channels, downsample_rate_l,
            decoder_n_resnet_blocks, input_length, "lf", self.n_fft, in_channels,
            frequency_indepence=True,
        )
        self.decoder_h = VQVAEDecoder(
            init_dim, hid_dim, 2 * in_channels, downsample_rate_h,
            decoder_n_resnet_blocks, input_length, "hf", self.n_fft, in_channels,
            frequency_indepence=False,
        )

    def _compute_frequency_targets(self, x: torch.Tensor):
        in_channels = x.shape[1]
        xf = time_to_timefreq(x, self.n_fft, in_channels)
        u_l = zero_pad_high_freq(xf)
        x_l = F.interpolate(timefreq_to_time(u_l, self.n_fft, in_channels), self.input_length, mode="linear")
        u_h = zero_pad_low_freq(xf)
        x_h = F.interpolate(timefreq_to_time(u_h, self.n_fft, in_channels), self.input_length, mode="linear")
        return x_l, x_h

    def _process_lf_branch(self, x: torch.Tensor):
        z_l = self.encoder_l(x)
        z_q_l, _, vq_loss_l, perplexity_l = quantize(z_l, self.vq_model_l)
        xhat_l = self.decoder_l(z_q_l)
        return xhat_l, vq_loss_l, perplexity_l

    def _process_hf_branch(self, x: torch.Tensor):
        z_h = self.encoder_h(x)
        z_q_h, _, vq_loss_h, perplexity_h = quantize(z_h, self.vq_model_h)
        xhat_h = self.decoder_h(z_q_h)
        return xhat_h, vq_loss_h, perplexity_h

    def forward(self, x: torch.Tensor) -> VQVAEOutput:
        x_l, x_h = self._compute_frequency_targets(x)
        xhat_l, vq_loss_l, perplexity_l = self._process_lf_branch(x)
        xhat_h, vq_loss_h, perplexity_h = self._process_hf_branch(x)

        recons_loss = {"LF.time": F.mse_loss(x_l, xhat_l), "HF.time": F.l1_loss(x_h, xhat_h)}
        vq_losses = {"LF": vq_loss_l, "HF": vq_loss_h}
        perplexities = {"LF": perplexity_l, "HF": perplexity_h}
        x_recon = xhat_l + xhat_h
        return VQVAEOutput(
            x_recon=x_recon,
            recons_loss=recons_loss,
            vq_losses=vq_losses,
            perplexities=perplexities,
        )

    @torch.no_grad()
    def init_token_dims(self, dummy: torch.Tensor) -> None:
        """Run one encoder pass to populate ``num_tokens``/``H_prime``/``W_prime``."""
        self.encoder_l(dummy)
        self.encoder_h(dummy)
