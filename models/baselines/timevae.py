"""TimeVAE baseline."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from models.baselines.baseline_base import BaselineBase


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class _DeconvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class TimeVAE(BaselineBase):
    """Simple VAE over normalized grid time series."""

    def __init__(
        self,
        seq_length: int,
        feature_size: int,
        num_classes: int,
        latent_dim: int = 64,
        hidden_dim: int = 64,
        n_blocks: int = 3,
        lr: float = 1.0e-3,
        kl_weight: float = 1.0,
        weight_decay: float = 0.0,
        bounded_output: bool = False,
    ):
        super().__init__()
        self.seq_length = int(seq_length)
        self.feature_size = int(feature_size)
        self.num_classes = int(num_classes)
        self.latent_dim = int(latent_dim)
        self.lr = float(lr)
        self.kl_weight = float(kl_weight)
        self.weight_decay = float(weight_decay)
        self.bounded_output = bool(bounded_output)

        enc_channels = [self.feature_size] + [
            int(hidden_dim) * (2 ** i) for i in range(int(n_blocks))
        ]
        self.enc_blocks = nn.ModuleList(
            [_ConvBlock(enc_channels[i], enc_channels[i + 1]) for i in range(int(n_blocks))]
        )

        reduced_len = self.seq_length
        for _ in range(int(n_blocks)):
            reduced_len = (reduced_len + 1) // 2
        self.reduced_len = reduced_len
        self.enc_out_channels = enc_channels[-1]
        flat_dim = self.enc_out_channels * self.reduced_len

        self.to_mu = nn.Linear(flat_dim, self.latent_dim)
        self.to_logvar = nn.Linear(flat_dim, self.latent_dim)
        self.from_latent = nn.Linear(self.latent_dim, flat_dim)

        dec_channels = list(reversed(enc_channels))
        self.dec_blocks = nn.ModuleList(
            [_DeconvBlock(dec_channels[i], dec_channels[i + 1]) for i in range(int(n_blocks))]
        )
        self.out_proj = nn.Conv1d(self.feature_size, self.feature_size, kernel_size=1)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = x.transpose(1, 2)
        for block in self.enc_blocks:
            h = block(h)
        h = h.flatten(1)
        return self.to_mu(h), self.to_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = (0.5 * logvar).exp()
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z)
        h = h.view(z.shape[0], self.enc_out_channels, self.reduced_len)
        for block in self.dec_blocks:
            h = block(h)
        if h.shape[-1] > self.seq_length:
            h = h[..., : self.seq_length]
        elif h.shape[-1] < self.seq_length:
            h = F.pad(h, (0, self.seq_length - h.shape[-1]))
        out = self.out_proj(h).transpose(1, 2)
        if self.bounded_output:
            out = torch.tanh(out)
        return out

    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        return [torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)]

    def training_step(
        self,
        batch: torch.Tensor,
        labels: torch.Tensor,
        optimizers: List[torch.optim.Optimizer],
        global_step: int,
    ) -> Dict[str, float]:
        del labels
        del global_step
        opt = optimizers[0]
        mu, logvar = self.encode(batch)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        recon_loss = F.mse_loss(recon, batch)
        kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())
        loss = recon_loss + self.kl_weight * kl_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return {
            "loss": float(loss.item()),
            "recon": float(recon_loss.item()),
            "kl": float(kl_loss.item()),
        }

    @torch.no_grad()
    def sample(
        self,
        n_samples_per_class: Dict[int, int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        grids, labels = [], []
        for cls, n_samples in n_samples_per_class.items():
            if int(n_samples) <= 0:
                continue
            label = torch.full((int(n_samples),), int(cls), dtype=torch.long, device=device)
            z = torch.randn(int(n_samples), self.latent_dim, device=device)
            grids.append(self.decode(z))
            labels.append(label)
        if not grids:
            return (
                torch.empty(0, self.seq_length, self.feature_size, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        return torch.cat(grids, dim=0), torch.cat(labels, dim=0)
