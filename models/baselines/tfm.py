"""Trajectory Flow Matching baseline (Zhang et al., NeurIPS 2024).

Port of ``nZhangx/TrajectoryFlowMatching`` (``MLP_Cond_Memory_Module`` +
``MLP_conditional_liver_pe_memory``) to the ChronoFlow ``BaselineBase``
contract. The original never sees a grid: a patient is the list of its
measurement occasions ``[(x_k, t_k)]`` and time steps with no measurement do
not exist. We rebuild that list from the dataset's observation mask and drop
every unobserved grid slot.

Training (``create_pairs`` + ``training_step`` in the original):
  - Occasions are the grid slots where any feature was measured; ``t_k`` is
    the slot index normalised to [0, 1]. The datasets zero every unobserved
    cell, so ``x_k`` is forward-filled along the occasion axis: the latest
    observed value of each feature, 0 until its first measurement. That is
    the dense state vector the original's vitals give it for free.
  - Every consecutive pair ``(x_k, x_{k+1})`` is a training example; each
    step draws ``B`` of them uniformly from the batch's pairs.
  - History is the previous ``memory`` occasion values (zero-padded at the
    start of a stay; the original discards those pairs instead).
  - ``t ~ U(0, 1)``, ``x_t = (1-t) x_k + t x_{k+1} + sigma * eps``,
    ``t_model = t_k + t (t_{k+1} - t_k)``. The net predicts the endpoint
    ``x_{k+1}`` and the remaining time ``t_{k+1} - t_model`` (MSE, as in the
    original; the rollout below no longer needs the latter).

Additions for sparse panels, where an occasion measures ~4% of the features
and the original's dense-vitals assumptions break down. Each was checked on
mimic4 against the count/gap/value statistics of real stays:
  - The endpoint is residual, ``x1 = x_t + delta``, with a per-feature
    Gaussian NLL on the features measured at ``k+1`` and sampled at rollout.
    A plain MSE head nudges every feature a little at every occasion and the
    rollout random-walks out of range; the conditional mean alone also
    shrinks the value spread, which in turn stretched the generated gaps.
  - A mask head predicts which features are measured at ``k+1`` (BCE).
    Sampling draws it and copies the other features exactly; it also gives
    the generated grid a real observation mask.
  - A gap head models ``t_{k+1} - t_k`` as log-normal (NLL), queried at the
    pair start. The remaining-time head is trained on ``(1-t) dt`` with
    ``t ~ U(0,1)`` and cannot tell from ``x_t`` where it is inside the pair,
    so it under-predicts the gap at the start; sampling from a distribution
    also keeps the heavy tail of real inter-occasion gaps.
  - A stop head predicts that an occasion is the stay's last (BCE), so a
    rollout can end before the window does like 40% of real stays.
  - Two rate inputs: the previous gap, and the stay's mean gap, which is a
    fixed per-stay covariate drawn from the bank. Without it a stay with
    6-hour gaps drifts back to the dense regime; a running estimate of the
    rate instead feeds back on itself.

Sampling (``test_trajectory_ode/sde`` in the original, which starts from the
patient's real first observation and integrates over the real observation
times):
  - Start from a real first occasion ``(x_0, t_0)`` and its stay's mean gap,
    drawn from a per-class reservoir collected during training.
  - The original reads the next observation time from the data; here
    ``t_{k+1} = t_k + gap`` with the gap drawn from the gap head.
  - Integrate ``v = (x1_pred - x) / (t_{k+1} - t)`` over ``[t_k, t_{k+1}]``
    with ``inner_steps`` Euler steps (Euler-Maruyama with constant diffusion
    ``sde_noise`` when it is > 0). The original divides by the remaining-time
    head; with ``t_{k+1}`` fixed by the gap head the true remaining time is
    the consistent choice and the step can never overshoot the endpoint.
  - Add the value noise, draw the measured-feature mask, keep the new value
    (clamped to ``value_clip``) for those features and the previous value
    for the rest.
  - Stop on the stop head, once ``t > 1`` or at ``max_occasions``, and
    forward-fill the occasions onto the ``(T, F)`` grid the rest of the
    pipeline expects. ``sample`` also keeps the generated observation mask in
    ``last_sample_obs_mask`` so the trainer can eventize with it.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines.baseline_base import BaselineBase


# ---------------------------------------------------------------------------
# Positional encoding (TFM paper: NUM_FREQS=10, base=0.012)
# ---------------------------------------------------------------------------

_NUM_FREQS = 10
_PE_BASE = 0.012


def _positional_encoding(time_tensor: torch.Tensor, num_frequencies: int = _NUM_FREQS, base: float = _PE_BASE) -> torch.Tensor:
    """TFM's positional encoding. ``time_tensor`` shape (B,) → (B, 2*num_frequencies)."""
    t = time_tensor.clamp(0, 1).unsqueeze(-1).float()
    freqs = torch.pow(
        base,
        -torch.arange(0, num_frequencies, dtype=torch.float32, device=t.device) / num_frequencies,
    )
    angles = t * freqs
    sine = torch.sin(angles)
    cosine = torch.cos(angles)
    pe = torch.stack([sine, cosine], dim=-1).flatten(start_dim=-2)
    return (pe + 1) / 2


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class _TFMNet(nn.Module):
    """MLP backbone matching ``MLP_conditional_liver_pe[_memory]``.

    Input: ``[x_t, label_emb, history, pe(t_model), rate]``. Output heads:
    ``F`` endpoint residual, 1 remaining time ``t1 - t_model``, 2 log-normal
    gap parameters ``(mu, log_sigma)`` of ``t1 - t0``, ``F`` logits for the
    features measured at ``t1``, ``F`` log-sigma of the endpoint, 1 stop
    logit. Gap, mask and stop heads are only meaningful at the pair start.
    """

    def __init__(
        self,
        feature_size: int,
        label_embed_dim: int,
        w: int = 64,
        memory: int = 0,
        time_dim: int = _NUM_FREQS * 2,
    ):
        super().__init__()
        self.feature_size = feature_size
        self.label_embed_dim = label_embed_dim
        self.memory = int(memory)
        self.in_dim = feature_size + label_embed_dim + time_dim + feature_size * self.memory + 2
        self.out_dim = 3 * feature_size + 4
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, w),
            nn.SELU(),
            nn.Linear(w, w),
            nn.SELU(),
            nn.Linear(w, w),
            nn.SELU(),
            nn.Linear(w, self.out_dim),
        )

    def forward(
        self,
        x_t: torch.Tensor,           # (B, F)
        label_emb: torch.Tensor,     # (B, label_embed_dim)
        t_model: torch.Tensor,       # (B,) in [0, 1]
        history: Optional[torch.Tensor],  # (B, memory * F) when memory > 0
        rate: torch.Tensor,          # (B, 2) encoded [previous gap, stay mean gap]
    ) -> Dict[str, torch.Tensor]:
        pe = _positional_encoding(t_model)  # (B, 2*NUM_FREQS)
        parts = [x_t, label_emb]
        if self.memory > 0:
            if history is None:
                history = torch.zeros(x_t.shape[0], self.memory * self.feature_size, device=x_t.device, dtype=x_t.dtype)
            parts.append(history)
        parts += [pe, rate]
        out = self.net(torch.cat(parts, dim=-1))
        F_ = self.feature_size
        return {
            "x1": x_t + out[..., :F_],
            "ft": out[..., F_],
            "gap_mu": out[..., F_ + 1],
            "gap_log_sigma": out[..., F_ + 2].clamp(-5.0, 2.0),
            "mask_logits": out[..., F_ + 3 : 2 * F_ + 3],
            "x1_log_sigma": out[..., 2 * F_ + 3 : 3 * F_ + 3].clamp(-5.0, 2.0),
            "stop_logit": out[..., 3 * F_ + 3],
        }


# ---------------------------------------------------------------------------
# TFM
# ---------------------------------------------------------------------------

class TFM(BaselineBase):
    """Trajectory Flow Matching baseline.

    Inputs/outputs follow other baselines: data is ``(B, T, F)``, labels are
    long ``(B,)``; ``sample`` returns ``(B, T, F)`` plus class labels.
    """

    wants_obs_mask = True  # the occasion list is rebuilt from the mask

    def __init__(
        self,
        seq_length: int,
        feature_size: int,
        num_classes: int,
        label_embed_dim: int = 16,
        hidden_width: int = 256,
        memory: int = 0,
        sigma: float = 0.01,
        sde_noise: float = 0.0,
        inner_steps: int = 1,
        max_occasions: int = 512,
        x0_bank_size: int = 4096,
        value_clip: float = 20.0,
        lr: float = 1.0e-4,
        weight_decay: float = 0.0,
    ):
        super().__init__()
        self.seq_length = int(seq_length)
        self.feature_size = int(feature_size)
        self.num_classes = int(num_classes)
        self.label_embed_dim = int(label_embed_dim)
        self.memory = int(memory)
        self.sigma = float(sigma)
        self.sde_noise = float(sde_noise)
        self.inner_steps = max(1, int(inner_steps))
        self.max_occasions = int(max_occasions)
        self.x0_bank_size = int(x0_bank_size)
        self.value_clip = float(value_clip)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.denom = float(max(self.seq_length - 1, 1))

        self.label_emb = nn.Embedding(num_classes, label_embed_dim)
        self.net = _TFMNet(
            feature_size=feature_size,
            label_embed_dim=label_embed_dim,
            w=hidden_width,
            memory=memory,
        )

        # Per-class reservoir of real stays: first occasion (value, time) and
        # the stay's mean gap. Sampling starts from one of these, as the
        # original starts from a real x0.
        self.register_buffer("x0_bank", torch.zeros(num_classes, self.x0_bank_size, feature_size))
        self.register_buffer("t0_bank", torch.zeros(num_classes, self.x0_bank_size))
        self.register_buffer("r0_bank", torch.zeros(num_classes, self.x0_bank_size))
        self.register_buffer("x0_bank_count", torch.zeros(num_classes, dtype=torch.long))

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        return [torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)]

    # ------------------------------------------------------------------
    # Occasions
    # ------------------------------------------------------------------
    @staticmethod
    def _occasions(obs_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(B, T, F) mask -> grid slot of each occasion (B, M) in time order, plus validity (B, M)."""
        occupied = (obs_mask > 0).any(dim=-1)                     # (B, T)
        B, _ = occupied.shape
        M = max(int(occupied.sum(dim=1).max().item()), 1)
        rank = occupied.long().cumsum(dim=1) - 1
        b_idx, t_idx = occupied.nonzero(as_tuple=True)
        slot = rank[b_idx, t_idx]
        occ_idx = torch.zeros(B, M, dtype=torch.long, device=obs_mask.device)
        valid = torch.zeros(B, M, dtype=torch.bool, device=obs_mask.device)
        occ_idx[b_idx, slot] = t_idx
        valid[b_idx, slot] = True
        return occ_idx, valid

    @staticmethod
    def _occasion_values(batch: torch.Tensor, obs_mask: torch.Tensor, occ_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(B, M, F) state at each occasion (per-feature forward fill of the observed
        values) and the (B, M, F) bool mask of what was measured there."""
        F_ = batch.shape[-1]
        gather_idx = occ_idx.unsqueeze(-1).expand(-1, -1, F_)
        vals = batch.gather(1, gather_idx)
        seen = (obs_mask > 0).gather(1, gather_idx)                    # (B, M, F)
        M = occ_idx.shape[1]
        pos = torch.where(seen, torch.arange(M, device=batch.device).view(1, M, 1), torch.full_like(seen, -1, dtype=torch.long))
        last = torch.cummax(pos, dim=1).values
        return vals.gather(1, last.clamp(min=0)) * (last >= 0).to(vals.dtype), seen

    def _encode_gap(self, gap: torch.Tensor) -> torch.Tensor:
        """Gap in normalised time -> log-minutes scaled to [0, 1]; 0 marks 'no previous occasion'."""
        return torch.log1p(gap.clamp_min(0.0) * self.denom) / math.log(self.denom + 1.0)

    def _stay_rate(self, occ_idx: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """(B,) mean inter-occasion gap of each stay in normalised time; a stay with a
        single occasion gets the time left in the window (its gap is censored)."""
        counts = valid.sum(dim=1)
        last = occ_idx.gather(1, (counts - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
        span = (last - occ_idx[:, 0]).float() / self.denom
        return torch.where(counts > 1, span / (counts - 1).clamp(min=1).float(), 1.0 - occ_idx[:, 0].float() / self.denom)

    def _rate_input(self, occ_idx: torch.Tensor, valid: torch.Tensor, pb: torch.Tensor, pk: torch.Tensor) -> torch.Tensor:
        """(P, 2) encoded [previous gap (0 at k=0), stay mean gap] of occasion pk in row pb."""
        prev = (occ_idx[pb, pk] - occ_idx[pb, (pk - 1).clamp(min=0)]).float() / self.denom
        prev = torch.where(pk > 0, prev, torch.zeros_like(prev))
        return self._encode_gap(torch.stack([prev, self._stay_rate(occ_idx, valid)[pb]], dim=-1))

    def _history(self, occ_val: torch.Tensor, pb: torch.Tensor, pk: torch.Tensor) -> Optional[torch.Tensor]:
        """Previous ``memory`` occasion values of occasion (pb, pk), oldest first, zero before the stay starts."""
        if self.memory == 0:
            return None
        offs = torch.arange(self.memory, 0, -1, device=pb.device)     # memory, ..., 1
        hk = pk.unsqueeze(1) - offs.unsqueeze(0)                       # (P, memory)
        present = (hk >= 0).unsqueeze(-1)
        h = occ_val[pb.unsqueeze(1), hk.clamp(min=0)]                  # (P, memory, F)
        return (h * present).flatten(1)

    def _query(self, occ_val, occ_idx, valid, labels, pb, pk, noise: bool = True) -> Dict[str, torch.Tensor]:
        """Run the net at the start of occasion (pb, pk)."""
        x = occ_val[pb, pk]
        if noise:
            x = x + self.sigma * torch.randn_like(x)
        return self.net(
            x, self.label_emb(labels[pb].long()), occ_idx[pb, pk].float() / self.denom,
            self._history(occ_val, pb, pk), self._rate_input(occ_idx, valid, pb, pk),
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _update_x0_bank(
        self, occ_val: torch.Tensor, occ_idx: torch.Tensor, valid: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """Reservoir-sample each stay's first occasion and mean gap into its class bank."""
        has = valid[:, 0]
        if not bool(has.any()):
            return
        x = occ_val[has, 0]
        t = occ_idx[has, 0].float() / self.denom
        r = self._stay_rate(occ_idx, valid)[has]
        lab = labels[has]
        for c in lab.unique():
            m = lab == c
            xc, tc, rc = x[m], t[m], r[m]
            n = int(self.x0_bank_count[c].item())
            arrival = n + torch.arange(xc.shape[0], device=x.device)
            rand_slot = (torch.rand(xc.shape[0], device=x.device) * (arrival + 1).float()).floor().long()
            slot = torch.where(arrival < self.x0_bank_size, arrival, rand_slot)
            keep = slot < self.x0_bank_size
            self.x0_bank[c, slot[keep]] = xc[keep]
            self.t0_bank[c, slot[keep]] = tc[keep]
            self.r0_bank[c, slot[keep]] = rc[keep]
            self.x0_bank_count[c] = n + xc.shape[0]

    def training_step(
        self,
        batch: torch.Tensor,
        labels: torch.Tensor,
        optimizers: List[torch.optim.Optimizer],
        global_step: int,
        obs_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        if obs_mask is None:
            raise ValueError("TFM needs the dataset's obs_mask (return_mask=True) to rebuild measurement occasions.")
        opt = optimizers[0]
        B = batch.shape[0]
        device = batch.device

        occ_idx, valid = self._occasions(obs_mask)
        occ_val, occ_seen = self._occasion_values(batch, obs_mask, occ_idx)  # (B, M, F)
        self._update_x0_bank(occ_val, occ_idx, valid, labels)

        # B consecutive pairs (k, k+1), uniform over the batch's pairs.
        pb, pk = valid[:, 1:].nonzero(as_tuple=True)
        if pb.numel() == 0:
            raise ValueError("TFM needs at least one row with two measurement occasions per batch.")
        n_pairs = pb.numel()
        pick = torch.randint(0, n_pairs, (B,), device=device)
        pb, pk = pb[pick], pk[pick]
        x0, x1 = occ_val[pb, pk], occ_val[pb, pk + 1]
        t0, t1 = occ_idx[pb, pk].float() / self.denom, occ_idx[pb, pk + 1].float() / self.denom
        m1 = occ_seen[pb, pk + 1].to(x0.dtype)                         # measured at k+1
        history = self._history(occ_val, pb, pk)
        rate = self._rate_input(occ_idx, valid, pb, pk)
        label_emb = self.label_emb(labels[pb].long())

        # Flow matching along the pair.
        t = torch.rand(B, device=device)
        x_t = (1.0 - t).unsqueeze(-1) * x0 + t.unsqueeze(-1) * x1 + self.sigma * torch.randn_like(x0)
        dt = t1 - t0
        t_model = t * dt + t0
        flow = self.net(x_t, label_emb, t_model, history, rate)
        x1_pred = flow["x1"]
        if self.sde_noise > 0.0:
            variance = t * (1.0 - t) * (self.sde_noise ** 2)
            x1_pred = x1_pred + torch.randn_like(x1_pred) * variance.sqrt().unsqueeze(-1)
        nll_x = flow["x1_log_sigma"] + 0.5 * ((x1_pred - x1) / flow["x1_log_sigma"].exp()) ** 2
        loss_x = (m1 * nll_x).sum() / m1.sum().clamp_min(1.0)
        loss_t = F.mse_loss(flow["ft"], t1 - t_model)

        # Heads queried at the pair start.
        start = self._query(occ_val, occ_idx, valid, labels, pb, pk)
        log_gap = torch.log(dt)
        loss_gap = (start["gap_log_sigma"] + 0.5 * ((log_gap - start["gap_mu"]) / start["gap_log_sigma"].exp()) ** 2).mean()
        loss_mask = F.binary_cross_entropy_with_logits(start["mask_logits"], m1)

        # Stop head: pair starts have a next occasion (0); each stay's last
        # occasion has none (1), weighted down to its share among all
        # occasions so the head stays calibrated to the true stop rate.
        counts = valid.sum(dim=1)
        lb = (counts > 0).nonzero(as_tuple=True)[0]
        last = self._query(occ_val, occ_idx, valid, labels, lb, counts[lb] - 1)
        w_last = B / float(n_pairs)
        bce_pairs = F.binary_cross_entropy_with_logits(start["stop_logit"], torch.zeros(B, device=device), reduction="sum")
        bce_last = F.binary_cross_entropy_with_logits(last["stop_logit"], torch.ones(lb.shape[0], device=device), reduction="sum")
        loss_stop = (bce_pairs + w_last * bce_last) / (B + w_last * lb.shape[0])

        loss = loss_x + loss_t + loss_gap + loss_mask + loss_stop
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return {
            "loss": float(loss.item()),
            "loss_x": float(loss_x.item()),
            "loss_t": float(loss_t.item()),
            "loss_gap": float(loss_gap.item()),
            "loss_mask": float(loss_mask.item()),
            "loss_stop": float(loss_stop.item()),
        }

    # ------------------------------------------------------------------
    # Sampling — autoregressive roll-out over occasions per class
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _rollout_one_chunk(self, bs: int, cls: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns the forward-filled (bs, T, F) grid and its (bs, T, F) bool observation mask."""
        T = self.seq_length
        F_ = self.feature_size
        min_gap = 1.0 / self.denom  # one grid slot

        n_avail = min(int(self.x0_bank_count[cls].item()), self.x0_bank_size)
        if n_avail == 0:
            # No training updates for this class: Gaussian seed at t=0.
            x = torch.randn(bs, F_, device=device) * self.sigma
            t = torch.zeros(bs, device=device)
            r = torch.zeros(bs, device=device)
        else:
            pick = torch.randint(0, n_avail, (bs,), device=device)
            x = self.x0_bank[cls, pick].to(device)
            t = self.t0_bank[cls, pick].to(device)
            r = self.r0_bank[cls, pick].to(device)

        labels = torch.full((bs,), int(cls), dtype=torch.long, device=device)
        label_emb = self.label_emb(labels)
        history: Optional[torch.Tensor] = None
        if self.memory > 0:
            history = torch.zeros(bs, self.memory * F_, device=device, dtype=x.dtype)
        rate = self._encode_gap(torch.stack([torch.zeros(bs, device=device), r], dim=-1))

        grid = torch.zeros(bs, T, F_, device=device, dtype=x.dtype)
        obs = torch.zeros(bs, T, F_, dtype=torch.bool, device=device)
        rows = torch.arange(bs, device=device)
        active = torch.ones(bs, dtype=torch.bool, device=device)

        slot = (t * self.denom).round().long().clamp(0, T - 1)
        grid[rows, slot] = x
        obs[rows, slot] = x != 0  # the first real occasion measured exactly its non-zero features

        for _ in range(self.max_occasions):
            h = self.net(x, label_emb, t, history, rate)
            gap = torch.exp(h["gap_mu"] + h["gap_log_sigma"].exp() * torch.randn_like(h["gap_mu"])).clamp_min(min_gap)
            t_next = t + gap
            active &= t_next <= 1.0
            active &= torch.rand(bs, device=device) >= torch.sigmoid(h["stop_logit"])
            if not bool(active.any()):
                break

            # Integrate v = (x1_pred - x) / (t_next - tau) over [t, t_next].
            step = (gap / self.inner_steps).unsqueeze(-1)
            x_step, tau = x, t
            x1_pred, x1_log_sigma = h["x1"], h["x1_log_sigma"]
            for s in range(self.inner_steps):
                if s > 0:
                    hs = self.net(x_step, label_emb, tau, history, rate)
                    x1_pred, x1_log_sigma = hs["x1"], hs["x1_log_sigma"]
                x_step = x_step + (x1_pred - x_step) / (self.inner_steps - s)
                if self.sde_noise > 0.0:
                    x_step = x_step + self.sde_noise * step.sqrt() * torch.randn_like(x_step)
                tau = tau + step.squeeze(-1)
            x_step = x_step + x1_log_sigma.exp() * torch.randn_like(x_step)
            x_step = x_step.clamp(-self.value_clip, self.value_clip)

            # Measured features take the new value, the rest are copied.
            measured = torch.rand_like(h["mask_logits"]) < torch.sigmoid(h["mask_logits"])
            none = ~measured.any(dim=-1)
            measured[none, h["mask_logits"][none].argmax(dim=-1)] = True
            x_new = torch.where(measured, x_step, x)

            x = torch.where(active.unsqueeze(-1), x_new, x)
            t = torch.where(active, t_next, t)
            if self.memory > 0:
                history = torch.where(
                    active.unsqueeze(-1), torch.cat([history[:, F_:], x], dim=-1), history
                )
            rate = torch.where(active.unsqueeze(-1), self._encode_gap(torch.stack([gap, r], dim=-1)), rate)
            slot = (t * self.denom).round().long().clamp(0, T - 1)
            grid[rows[active], slot[active]] = x[active]
            obs[rows[active], slot[active]] |= measured[active]

        # Forward-fill occasions onto the grid; zero before the first one, as in the datasets.
        written = obs.any(dim=-1)
        pos = torch.where(
            written, torch.arange(T, device=device).unsqueeze(0), torch.full((bs, T), -1, dtype=torch.long, device=device)
        )
        last = torch.cummax(pos, dim=1).values
        out = grid.gather(1, last.clamp(min=0).unsqueeze(-1).expand(-1, -1, F_))
        return out * (last >= 0).unsqueeze(-1).to(out.dtype), obs

    @torch.no_grad()
    def sample(
        self,
        n_samples_per_class: Dict[int, int],
        device: torch.device,
        sample_batch_size: int = 64,
        partial_save_path: Optional[str] = None,
        log_every_steps: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        grids: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        labels_out: List[torch.Tensor] = []
        total_chunks = sum(
            math.ceil(n / sample_batch_size) for n in n_samples_per_class.values() if n > 0
        )
        chunk_idx = 0
        for cls, n in n_samples_per_class.items():
            if n <= 0:
                continue
            remaining = n
            while remaining > 0:
                chunk_idx += 1
                bs = min(sample_batch_size, remaining)
                chunk_start = time.time()
                print(
                    f"[tfm.sample] chunk {chunk_idx}/{total_chunks} cls={cls} bs={bs} start",
                    flush=True,
                )
                grid, obs = self._rollout_one_chunk(bs, int(cls), device)
                lab = torch.full((bs,), int(cls), dtype=torch.long, device=device)
                grids.append(grid.cpu())
                masks.append(obs.cpu())
                labels_out.append(lab.cpu())
                remaining -= bs

                if log_every_steps > 0 and chunk_idx % log_every_steps == 0:
                    print(
                        f"[tfm.sample] chunk {chunk_idx}/{total_chunks} done in "
                        f"{time.time()-chunk_start:.1f}s, remaining_in_cls={remaining}",
                        flush=True,
                    )
                if partial_save_path is not None:
                    tmp = partial_save_path + ".tmp"
                    torch.save(
                        {
                            "grids": torch.cat(grids, dim=0),
                            "labels": torch.cat(labels_out, dim=0),
                            "chunks_done": chunk_idx,
                            "total_chunks": total_chunks,
                        },
                        tmp,
                    )
                    import os as _os
                    _os.replace(tmp, partial_save_path)

        self.last_sample_obs_mask = torch.cat(masks, dim=0)
        return torch.cat(grids, dim=0), torch.cat(labels_out, dim=0)
