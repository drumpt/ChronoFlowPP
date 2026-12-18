"""Abstract interface every baseline model must implement.

Baselines live outside the existing ``utils.solver.Trainer`` flow because
their training paradigms (GAN, VAE, diffusion+guidance) don't fit the
single-loss-backward pattern. ``BaselineBase`` defines the minimal contract
the ``BaselineTrainer`` relies on.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn


class BaselineBase(nn.Module):
    """Minimal interface: build optimizers, run one training step, sample."""

    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        """Return one or more optimizers. BaselineTrainer calls this once
        and stores the list; ``training_step`` receives the same list.

        Simple models (VAE) return a one-element list. Multi-network models
        (GAN) return as many optimizers as they alternate between."""
        raise NotImplementedError

    def training_step(
        self,
        batch: torch.Tensor,
        labels: torch.Tensor,
        optimizers: List[torch.optim.Optimizer],
        global_step: int,
    ) -> Dict[str, float]:
        """Run one step of training. Must call ``.backward()`` and
        ``.step()`` on the appropriate optimizer(s) internally.

        Args:
            batch:    (B, T, F) normalized grid.
            labels:   (B,) long tensor of class labels.
            optimizers: list returned by ``configure_optimizers``.
            global_step: current training step (for alternating schedules).

        Returns:
            Dict of scalar losses for logging (e.g. ``{"g_loss": 0.5, "d_loss": 1.2}``).
        """
        raise NotImplementedError

    @torch.no_grad()
    def sample(
        self,
        n_samples_per_class: Dict[int, int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Class-conditional generation.

        Args:
            n_samples_per_class: e.g. ``{0: 3000, 1: 2000}``.
            device: target device.

        Returns:
            fake_grid: (B, T, F) normalized grid tensor.
            fake_labels: (B,) long tensor.
        """
        raise NotImplementedError
