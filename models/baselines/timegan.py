"""TimeGAN baseline."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from models.baselines.baseline_base import BaselineBase


class _GRUStack(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, n_layers: int):
        super().__init__()
        self.gru = nn.GRU(
            in_dim,
            hidden_dim,
            num_layers=max(1, int(n_layers)),
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.fc(h)


class TimeGAN(BaselineBase):
    """GRU TimeGAN baseline."""

    def __init__(
        self,
        seq_length: int,
        feature_size: int,
        num_classes: int,
        hidden_dim: int = 64,
        n_layers: int = 3,
        lr: float = 1.0e-3,
        ae_pretrain_steps: int = 2000,
        sup_pretrain_steps: int = 2000,
        gamma: float = 1.0,
    ):
        super().__init__()
        self.seq_length = int(seq_length)
        self.feature_size = int(feature_size)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.ae_pretrain_steps = int(ae_pretrain_steps)
        self.sup_pretrain_steps = int(sup_pretrain_steps)
        self.gamma = float(gamma)

        self.embedder = _GRUStack(self.feature_size, self.hidden_dim, self.hidden_dim, n_layers)
        self.recovery = _GRUStack(self.hidden_dim, self.feature_size, self.hidden_dim, n_layers)
        self.generator = _GRUStack(self.hidden_dim, self.hidden_dim, self.hidden_dim, n_layers)
        self.supervisor = _GRUStack(
            self.hidden_dim,
            self.hidden_dim,
            self.hidden_dim,
            max(1, int(n_layers) - 1),
        )
        self.discriminator = _GRUStack(self.hidden_dim, 1, self.hidden_dim, n_layers)

    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        ae_params = list(self.embedder.parameters()) + list(self.recovery.parameters())
        sup_params = list(self.supervisor.parameters())
        g_params = list(self.generator.parameters()) + list(self.supervisor.parameters())
        d_params = list(self.discriminator.parameters())
        return [
            torch.optim.Adam(ae_params, lr=self.lr),
            torch.optim.Adam(sup_params, lr=self.lr),
            torch.optim.Adam(g_params, lr=self.lr),
            torch.optim.Adam(d_params, lr=self.lr),
            torch.optim.Adam(ae_params, lr=self.lr),
        ]

    def training_step(
        self,
        batch: torch.Tensor,
        labels: torch.Tensor,
        optimizers: List[torch.optim.Optimizer],
        global_step: int,
    ) -> Dict[str, float]:
        del labels
        opt_ae, opt_sup, opt_g, opt_d, opt_ae_joint = optimizers

        if global_step < self.ae_pretrain_steps:
            h = self.embedder(batch)
            x_rec = self.recovery(h)
            loss = F.mse_loss(x_rec, batch)
            opt_ae.zero_grad(set_to_none=True)
            loss.backward()
            opt_ae.step()
            return {"ae_recon": float(loss.item())}

        if global_step < self.ae_pretrain_steps + self.sup_pretrain_steps:
            with torch.no_grad():
                h = self.embedder(batch)
            h_pred = self.supervisor(h[:, :-1])
            loss = F.mse_loss(h_pred, h[:, 1:])
            opt_sup.zero_grad(set_to_none=True)
            loss.backward()
            opt_sup.step()
            return {"sup_pretrain": float(loss.item())}

        batch_size, seq_length, _ = batch.shape
        z = torch.randn(batch_size, seq_length, self.hidden_dim, device=batch.device)

        h_real = self.embedder(batch).detach()
        e_hat = self.generator(z)
        h_hat = self.supervisor(e_hat)
        x_hat = self.recovery(h_hat)
        y_fake = self.discriminator(h_hat)
        y_fake_e = self.discriminator(e_hat)
        g_loss_u = F.binary_cross_entropy_with_logits(y_fake, torch.ones_like(y_fake))
        g_loss_u_e = F.binary_cross_entropy_with_logits(y_fake_e, torch.ones_like(y_fake_e))
        g_loss_s = F.mse_loss(self.supervisor(h_real[:, :-1]), h_real[:, 1:])
        g_loss_v = (
            torch.mean(torch.abs(x_hat.std(dim=1) - batch.std(dim=1)))
            + torch.mean(torch.abs(x_hat.mean(dim=1) - batch.mean(dim=1)))
        )
        g_loss = g_loss_u + self.gamma * g_loss_u_e + 100.0 * torch.sqrt(g_loss_s + 1e-8) + 100.0 * g_loss_v
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()

        h_real = self.embedder(batch)
        x_rec = self.recovery(h_real)
        ae_recon = F.mse_loss(x_rec, batch)
        ae_sup = F.mse_loss(self.supervisor(h_real[:, :-1]), h_real[:, 1:])
        ae_loss = 10.0 * torch.sqrt(ae_recon + 1e-8) + 0.1 * ae_sup
        opt_ae_joint.zero_grad(set_to_none=True)
        ae_loss.backward()
        opt_ae_joint.step()

        d_loss = torch.tensor(0.0, device=batch.device)
        if global_step % 5 == 0:
            with torch.no_grad():
                h_real = self.embedder(batch)
                e_hat = self.generator(z)
                h_hat = self.supervisor(e_hat)
            y_real = self.discriminator(h_real)
            y_fake = self.discriminator(h_hat)
            y_fake_e = self.discriminator(e_hat)
            d_loss_real = F.binary_cross_entropy_with_logits(y_real, torch.ones_like(y_real))
            d_loss_fake = F.binary_cross_entropy_with_logits(y_fake, torch.zeros_like(y_fake))
            d_loss_fake_e = F.binary_cross_entropy_with_logits(y_fake_e, torch.zeros_like(y_fake_e))
            d_loss = d_loss_real + d_loss_fake + self.gamma * d_loss_fake_e
            if d_loss.item() > 0.15:
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()

        return {
            "g_loss": float(g_loss.item()),
            "ae_recon": float(ae_recon.item()),
            "d_loss": float(d_loss.item()),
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
            z = torch.randn(int(n_samples), self.seq_length, self.hidden_dim, device=device)
            e_hat = self.generator(z)
            h_hat = self.supervisor(e_hat)
            grids.append(self.recovery(h_hat))
            labels.append(label)
        if not grids:
            return (
                torch.empty(0, self.seq_length, self.feature_size, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        return torch.cat(grids, dim=0), torch.cat(labels, dim=0)
