"""Occasion-based generator: Intensity -> Time -> Panel -> Value.

Motivation (docs/cooccurrence_architectures.md): the event-wise TimeFlow gives
every event its own timestamp, so two features can never land on exactly the
same minute and co-occurrence collapses (95% of generated timestamps carry one
feature, against 5-19% in the data). Here a *measurement occasion* is the unit:
one timestamp plus the set of features measured at it, so co-occurrence is
structural rather than something the model has to hit by coincidence.

    1a  IntensityFlow    (M, r)          M = #occasions, r_f = feature f's
                                          occupancy rate across this sample's
                                          occasions. r is observed, not latent,
                                          and is what reproduces the per-feature
                                          count overdispersion (31.8x on eICU).
    1b  OccasionTimeFlow tau_1<...<tau_M  1-D sorted set, conditioned on (M, r)
    2   PanelHead        b_m in {0,1}^F   run after the ODE finishes, so the
                                          timestamp is already fixed
    3   ValueFlow        unchanged
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

from models.occasion_utils import (
    build_panel_codebook,
    grid_to_occasions,
    nearest_code,
    uniform_occasion_subset,
)
from models.count_heads import COUNT_HEADS


def sample_flow_t(shape, device):
    return torch.sigmoid(torch.randn(*shape, device=device))


def _mlp(d_in, d_hidden, d_out, n_hidden=2):
    layers = [nn.Linear(d_in, d_hidden), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(d_hidden, d_hidden), nn.SiLU()]
    layers += [nn.Linear(d_hidden, d_out)]
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# 1a. IntensityFlow — (M, r)
# ---------------------------------------------------------------------------

class IntensityFlow(nn.Module):
    """Rectified flow on u = [M_norm, r_norm] in R^(1+F), all in [-1, 1]."""

    def __init__(self, feature_size, max_occasions, d_hidden=256, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.dim = 1 + self.F
        self.t_embed = _mlp(1, 64, d_hidden, n_hidden=1)
        self.net = _mlp(self.dim + d_hidden, d_hidden, self.dim, n_hidden=3)

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    def decode(self, u):
        m = ((u[:, 0] + 1.0) * 0.5 * self.max_occasions).round()
        M = m.clamp(1, self.max_occasions).long()
        r = ((u[:, 1:] + 1.0) * 0.5).clamp(0.0, 1.0)
        # r is n_f / M for an integer count n_f, so only multiples of 1/M exist
        # in the data and nothing lives in (0, 1/M). A deterministic ODE cannot
        # compress positive measure onto a point, so the r = 0 atom arrives as a
        # narrow blob straddling the clamp boundary and half of it decodes to a
        # spurious tiny r. Snapping to the lattice sends that half back to zero;
        # it is exact for real r, so encode/decode still round-trips.
        Mf = M.float().unsqueeze(-1)
        r = torch.round(r * Mf) / Mf
        return M, r

    def velocity(self, u, t):
        return self.net(torch.cat([u, self.t_embed(t.unsqueeze(-1))], dim=-1))

    def _train_loss(self, M, r):
        x1 = self.encode(M, r)
        t = sample_flow_t((x1.shape[0],), x1.device)
        z0 = torch.randn_like(x1)
        zt = (1 - t).unsqueeze(-1) * z0 + t.unsqueeze(-1) * x1
        return F_.mse_loss(self.velocity(zt, t), x1 - z0)

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = next(self.parameters()).device
        u = torch.randn(batch_size, self.dim, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            u = u + self.velocity(u, t) * dt
        return self.decode(u)


class IntensityFlowSpikeSlab(nn.Module):
    """Spike-and-slab factorisation of the same (M, r) target.

    IntensityFlow puts a single continuous flow on [M, r]. But r is
    spike-and-slab: on eICU feature 1 is exactly zero for 95% of patients and
    ~0.69 for the rest. A deterministic ODE cannot produce a point mass, so the
    spike comes out as a blob and, worse, the flow has to spend most of its mass
    budget on that blob and under-produces the slab (the high mode is 4x too
    light). Factorising removes both problems:

        M ~ flow(m)                 scalar, no atom
        z ~ Bernoulli(p(M))         which features are present at all
        r ~ flow(r | M, z)          trained only on the present coordinates

    ``encode`` matches IntensityFlow exactly, so every downstream stage sees the
    same conditioning vector and this stays a drop-in swap.
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.dim = 1 + self.F
        # M: 1-D flow
        self.m_t_embed = _mlp(1, 64, d_hidden, n_hidden=1)
        self.m_net = _mlp(1 + d_hidden, d_hidden, 1, n_hidden=2)
        # presence: p(z_f | M)
        self.presence = _mlp(1, d_hidden, self.F, n_hidden=2)
        # slab: flow on r, conditioned on (M, z)
        self.r_t_embed = _mlp(1, 64, d_hidden, n_hidden=1)
        self.r_net = _mlp(self.F + 1 + self.F + d_hidden, d_hidden, self.F, n_hidden=3)

    # -- shared coordinate convention with IntensityFlow ------------------
    def _m_norm(self, M):
        return (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0

    def encode(self, M, r):
        return torch.cat([self._m_norm(M).unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    def decode(self, u):
        m = ((u[:, 0] + 1.0) * 0.5 * self.max_occasions).round()
        M = m.clamp(1, self.max_occasions).long()
        r = ((u[:, 1:] + 1.0) * 0.5).clamp(0.0, 1.0)
        Mf = M.float().unsqueeze(-1)
        return M, torch.round(r * Mf) / Mf

    # -- velocities -------------------------------------------------------
    def m_velocity(self, m, t):
        return self.m_net(torch.cat([m, self.m_t_embed(t.unsqueeze(-1))], dim=-1))

    def r_velocity(self, v, t, m_norm, z):
        h = torch.cat([v, m_norm.unsqueeze(-1), z, self.r_t_embed(t.unsqueeze(-1))], dim=-1)
        return self.r_net(h)

    def _train_loss(self, M, r):
        m_norm = self._m_norm(M)
        z = (r > 0).float()

        # M flow
        x1 = m_norm.unsqueeze(-1)
        t = sample_flow_t((x1.shape[0],), x1.device)
        z0 = torch.randn_like(x1)
        mt = (1 - t).unsqueeze(-1) * z0 + t.unsqueeze(-1) * x1
        m_loss = F_.mse_loss(self.m_velocity(mt, t), x1 - z0)

        # presence
        p_loss = F_.binary_cross_entropy_with_logits(self.presence(m_norm.unsqueeze(-1)), z)

        # slab flow, supervised only where the feature is present
        v1 = 2.0 * r - 1.0
        t2 = sample_flow_t((r.shape[0],), r.device)
        v0 = torch.randn_like(v1)
        vt = (1 - t2).unsqueeze(-1) * v0 + t2.unsqueeze(-1) * v1
        pred = self.r_velocity(vt, t2, m_norm, z)
        r_loss = (((pred - (v1 - v0)) ** 2) * z).sum() / z.sum().clamp(min=1.0)

        return m_loss + p_loss + r_loss

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = next(self.parameters()).device
        dt = 1.0 / steps

        m = torch.randn(batch_size, 1, device=device)
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            m = m + self.m_velocity(m, t) * dt
        M = ((m[:, 0] + 1.0) * 0.5 * self.max_occasions).round().clamp(1, self.max_occasions).long()
        m_norm = self._m_norm(M)

        z = torch.bernoulli(torch.sigmoid(self.presence(m_norm.unsqueeze(-1))))

        v = torch.randn(batch_size, self.F, device=device)
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            v = v + self.r_velocity(v, t, m_norm, z) * dt
        r = ((v + 1.0) * 0.5).clamp(0.0, 1.0) * z
        Mf = M.float().unsqueeze(-1)
        r = torch.round(r * Mf) / Mf
        # a present feature must get at least one occasion, or z and r disagree
        r = torch.where((z > 0) & (r <= 0), 1.0 / Mf, r)
        return M, r


class IntensityFlowCountHead(nn.Module):
    """Same (M, r) factorisation as IntensityFlowSpikeSlab -- M ~ some count
    generator, z ~ Bernoulli(p(M)), r ~ flow(r | M, z) -- but M's generator is
    swapped for one of ``count_heads.COUNT_HEADS`` instead of the fixed 1-D
    continuous flow, so M's generation method can be ablated independently of
    the (r | M) presence+slab machinery (unchanged: that is what fixes the
    per-feature overdispersion, docs/cooccurrence_architectures.md §3).
    """

    def __init__(self, feature_size, max_occasions, count_head="categorical",
                 count_timesteps=50, count_hidden=None, d_hidden=256, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        if count_head not in COUNT_HEADS:
            raise ValueError(f"count_head must be one of {sorted(COUNT_HEADS)}; got {count_head}")
        self.count_head_name = count_head
        self.count_module = COUNT_HEADS[count_head](
            L_max=self.max_occasions,
            d_hidden=int(d_hidden if count_hidden is None else count_hidden),
            timesteps=int(count_timesteps),
        )
        self.count_steps = int(count_timesteps)

        # presence + slab, identical to IntensityFlowSpikeSlab
        self.presence = _mlp(1, d_hidden, self.F, n_hidden=2)
        self.r_t_embed = _mlp(1, 64, d_hidden, n_hidden=1)
        self.r_net = _mlp(self.F + 1 + self.F + d_hidden, d_hidden, self.F, n_hidden=3)

    def _m_norm(self, M):
        return (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0

    def encode(self, M, r):
        return torch.cat([self._m_norm(M).unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    def r_velocity(self, v, t, m_norm, z):
        h = torch.cat([v, m_norm.unsqueeze(-1), z, self.r_t_embed(t.unsqueeze(-1))], dim=-1)
        return self.r_net(h)

    def _train_loss(self, M, r):
        count_loss = self.count_module._train_loss(M)

        m_norm = self._m_norm(M)
        z = (r > 0).float()
        p_loss = F_.binary_cross_entropy_with_logits(self.presence(m_norm.unsqueeze(-1)), z)

        v1 = 2.0 * r - 1.0
        t2 = sample_flow_t((r.shape[0],), r.device)
        v0 = torch.randn_like(v1)
        vt = (1 - t2).unsqueeze(-1) * v0 + t2.unsqueeze(-1) * v1
        pred = self.r_velocity(vt, t2, m_norm, z)
        r_loss = (((pred - (v1 - v0)) ** 2) * z).sum() / z.sum().clamp(min=1.0)

        return count_loss + p_loss + r_loss

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = next(self.parameters()).device
        M = self.count_module.sample(batch_size, steps=self.count_steps).to(device)
        m_norm = self._m_norm(M)

        z = torch.bernoulli(torch.sigmoid(self.presence(m_norm.unsqueeze(-1))))

        v = torch.randn(batch_size, self.F, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            v = v + self.r_velocity(v, t, m_norm, z) * dt
        r = ((v + 1.0) * 0.5).clamp(0.0, 1.0) * z
        Mf = M.float().unsqueeze(-1)
        r = torch.round(r * Mf) / Mf
        r = torch.where((z > 0) & (r <= 0), 1.0 / Mf, r)
        return M, r


class IntensityThinFlow(nn.Module):
    """Flow matching for the global statistics along a thinning path, in
    counts: the record size M (occasions) and n_f = M * r_f, the number of
    occasions in which feature f is measured.

    The size is drawn first from its learned distribution p(M), a categorical
    fitted by likelihood. (On a thinning path M_t | M ~ Binomial(M, t)
    involves M alone, so the reverse chain of M has a closed-form posterior
    and its end point is exactly a draw from p(M).) Given M, the measurement
    counts follow measurement thinning: at time t every measurement is kept
    with probability t, n_f,t ~ Binomial(n_f, t), so n_0 = 0, n_1 = n, and
    every intermediate state satisfies n_f,t <= n_f <= M; noise means fewer
    measurements, not a Gaussian perturbation of an integer. Generation runs
    the thinning backwards as births with the exact bridge: over a step of
    length h each unborn measurement is born with probability h / (1 - t),
    dn_f ~ Binomial(U_f, h / (1 - t)), U_f = n_f - n_f,t. A birth changes one
    coordinate, so per-feature posteriors of U_f given the state suffice (as
    h -> 0 the chain has the path's marginals). Each is the exact thinning
    likelihood of n_f,t plus a learned term from a Transformer over
    (M, n_t, t) (cross-entropy), so the network models only the record-level
    prior and the dependence between features. The last step lands on the
    drawn counts. Draws with sum_f n_f < M (an occasion with no measurement,
    impossible in the data) are redrawn. A birth step is cheap (1 + F tokens),
    so thin_steps can set more steps than the other stages use: within a step
    the features are born independently, and finer steps keep more of their
    dependence. ``encode`` matches IntensityFlow
    exactly, so every downstream stage sees the same conditioning vector.
    """

    def __init__(self, feature_size, max_occasions, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, start_share=0.2, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.thin_steps = int(thin_steps) if thin_steps else None
        self.start_share = float(start_share)
        self.size_logits = nn.Parameter(torch.zeros(self.max_occasions + 1))
        self.count = nn.Embedding(self.max_occasions + 1, d_model)
        self.scalar = nn.Linear(2, d_model)
        self.pos = nn.Embedding(1 + self.F, d_model)
        self.t_embed = _mlp(1, 64, d_model, n_hidden=1)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.max_occasions + 1))
        self.register_buffer("support", torch.arange(self.max_occasions + 1), persistent=False)

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    def _size(self):
        """Log-probabilities of the record size M (M >= 1)."""
        return self.size_logits.masked_fill(self.support == 0, float("-inf")).log_softmax(-1)

    @staticmethod
    def _log_choose(a, b):
        return torch.lgamma(a + 1) - torch.lgamma(b + 1) - torch.lgamma(a - b + 1)

    def _logits(self, M, nt, t):
        """Logits of the unborn counts U_f (B, F, max_occasions + 1) given the size M (B,),
        the current counts nt (B, F) and time t: the exact Binomial(n_f, t) log-likelihood
        of n_f,t plus the network's term; U_f <= M - n_f,t."""
        x = torch.cat([M.unsqueeze(-1), nt], -1)
        level = torch.stack([x.float() / self.max_occasions, x.float() / M[:, None].float()], -1)
        h = (self.count(x) + self.scalar(level) + self.pos.weight[None]
             + self.t_embed(t.view(-1, 1)).unsqueeze(1))
        logits = self.head(self.encoder(h))[:, 1:]
        U = self.support.float()[None, None]
        n = nt.float().unsqueeze(-1)
        lik = self._log_choose(n + U, n) + U * torch.log1p(-t.clamp(max=1 - 1e-6)).view(-1, 1, 1)
        reachable = U <= (M[:, None] - nt).unsqueeze(-1)
        return (logits + lik).masked_fill(~reachable, float("-inf"))

    def _train_loss(self, M, r):
        M = M.long()
        n = torch.round(r * M.float().unsqueeze(-1)).long()
        # every draw starts from the empty record, so a fifth of the batch is put at t = 0:
        # a uniform t shows that state too rarely and left its prediction 4% low on eICU
        t = torch.rand(len(M), device=M.device)
        t = torch.where(torch.rand(len(M), device=M.device) < self.start_share, torch.zeros_like(t), t)
        nt = torch.distributions.Binomial(total_count=n.float(), probs=t[:, None].expand_as(n)).sample().long()
        loss_M = F_.nll_loss(self._size().expand(len(M), -1), M)
        loss_f = F_.cross_entropy(self._logits(M, nt, t).transpose(1, 2), n - nt)
        return loss_M + loss_f

    @torch.no_grad()
    def _draw(self, batch_size, steps, device):
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        n = torch.zeros(batch_size, self.F, dtype=torch.long, device=device)
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            probs = self._logits(M, n, t).softmax(-1)
            u = torch.multinomial(probs.flatten(0, 1), 1).view(batch_size, self.F)
            n = n + torch.distributions.Binomial(total_count=u.float(), probs=torch.full_like(
                u, 1.0 / (steps - i), dtype=torch.float)).sample().long()
        return torch.cat([M.unsqueeze(-1), n], -1)

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.pos.weight.device
        steps = self.thin_steps or int(steps)
        x = torch.zeros(batch_size, 1 + self.F, dtype=torch.long, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):
            idx = todo.nonzero(as_tuple=True)[0]
            draw = self._draw(len(idx), int(steps), device)
            ok = draw[:, 1:].sum(-1) >= draw[:, 0]
            x[idx[ok]] = draw[ok]
            todo[idx[ok]] = False
            if not todo.any():
                break
        else:
            raise RuntimeError("count draws kept leaving occasions without measurements")
        M = x[:, 0]
        return M, x[:, 1:].float() / M.unsqueeze(-1).float()


class IntensityPresenceFlow(nn.Module):
    """The global statistics split into the monitoring set and the monitoring
    intensity: M occasions, which features are measured at all
    (z_f = 1[n_f > 0]), and the rates r_f = n_f / M of the measured ones.

    The size M is drawn from its learned distribution (a categorical fitted by
    likelihood). The monitoring set is a categorical over the presence
    patterns seen in training (133 on eICU; set_patterns stores them), given
    M, so which features are absent together is modeled exactly and jointly.
    The rates of the measured features follow a rectified flow conditioned on
    (M, z), trained on the measured coordinates only, as in
    IntensityFlowSpikeSlab. A continuous flow cannot put mass on r_f = 0;
    here it never has to, since absence is decided by z and every measured
    feature gets n_f >= 1. Rates are snapped to the lattice of multiples of
    1/M, and draws with sum_f n_f < M (an occasion with no measurement,
    impossible in the data) get new rates. ``encode`` matches IntensityFlow
    exactly, so every downstream stage sees the same conditioning vector.
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, max_patterns=256, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.size_logits = nn.Parameter(torch.zeros(self.max_occasions + 1))
        self.register_buffer("patterns", torch.zeros(int(max_patterns), self.F))
        self.register_buffer("n_patterns", torch.zeros((), dtype=torch.long))
        self.presence = _mlp(1, d_hidden, int(max_patterns), n_hidden=2)
        self.r_t_embed = _mlp(1, 64, d_hidden, n_hidden=1)
        self.r_net = _mlp(self.F + 1 + self.F + d_hidden, d_hidden, self.F, n_hidden=3)
        self.register_buffer("support", torch.arange(self.max_occasions + 1), persistent=False)

    def set_patterns(self, z):
        """Store the distinct presence patterns of z (N, F) as the monitoring-set vocabulary."""
        unique = torch.unique(z.float(), dim=0)
        if len(unique) > len(self.patterns):
            raise ValueError(f"{len(unique)} presence patterns, room for {len(self.patterns)}")
        self.patterns.zero_()
        self.patterns[:len(unique)] = unique.to(self.patterns)
        self.n_patterns.fill_(len(unique))

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    def _m_norm(self, M):
        return (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0

    def _size(self):
        return self.size_logits.masked_fill(self.support == 0, float("-inf")).log_softmax(-1)

    def _pattern_logits(self, M):
        logits = self.presence(self._m_norm(M).unsqueeze(-1))
        unused = torch.arange(len(self.patterns), device=M.device) >= self.n_patterns
        return logits.masked_fill(unused, float("-inf"))

    def r_velocity(self, v, t, m_norm, z):
        return self.r_net(torch.cat([v, m_norm.unsqueeze(-1), z, self.r_t_embed(t.unsqueeze(-1))], dim=-1))

    def _train_loss(self, M, r):
        M = M.long()
        z = (r > 0).float()
        k = self.patterns[:int(self.n_patterns)]
        match = (z.unsqueeze(1) == k.unsqueeze(0)).all(-1)              # (B, K)
        known = match.any(-1)
        loss_M = F_.nll_loss(self._size().expand(len(M), -1), M)
        loss_z = F_.cross_entropy(self._pattern_logits(M)[known], match[known].float().argmax(-1)) \
            if known.any() else M.new_zeros((), dtype=torch.float)
        m_norm = self._m_norm(M)
        v1 = 2.0 * r - 1.0
        t = sample_flow_t((len(M),), M.device)
        v0 = torch.randn_like(v1)
        vt = (1 - t).unsqueeze(-1) * v0 + t.unsqueeze(-1) * v1
        pred = self.r_velocity(vt, t, m_norm, z)
        loss_r = (((pred - (v1 - v0)) ** 2) * z).sum() / z.sum().clamp(min=1.0)
        return loss_M + loss_z + loss_r

    @torch.no_grad()
    def _rates(self, M, z, steps):
        m_norm = self._m_norm(M)
        v = torch.randn(len(M), self.F, device=M.device)
        for i in range(steps):
            t = torch.full((len(M),), i / steps, device=M.device)
            v = v + self.r_velocity(v, t, m_norm, z) / steps
        Mf = M.float().unsqueeze(-1)
        n = (torch.round(((v + 1.0) * 0.5).clamp(0.0, 1.0) * Mf).clamp(min=1.0) * z).clamp(max=Mf)
        return n / Mf

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.size_logits.device
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        z = self.patterns[torch.multinomial(self._pattern_logits(M).softmax(-1), 1).squeeze(-1)]
        r = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):
            idx = todo.nonzero(as_tuple=True)[0]
            draw = self._rates(M[idx], z[idx], int(steps))
            ok = (draw * M[idx].float().unsqueeze(-1)).round().sum(-1) >= M[idx]
            r[idx] = draw
            todo[idx[ok]] = False
            if not todo.any():
                break
        return M, r


class IntensityMonitorFlow(nn.Module):
    """The global statistics as the monitoring set and the monitoring intensity,
    each generated by a flow: M occasions, which features are measured at all
    (z_f = 1[n_f > 0]), and the rates r_f = n_f / M of the measured ones.

    Size. On the thinning path of the record's occasions, M_t ~ Binomial(M, t)
    involves M alone, so the reverse chain of M has a closed-form posterior given
    the learned size distribution p(M) (a categorical over 1..max_occasions,
    fitted by likelihood), and its end point is a draw from p(M); M is drawn first.

    Monitoring set. Thinning path on the set: a monitored feature joins at a
    uniform time, z_f,t ~ Bernoulli(t) if z_f = 1 and 0 otherwise, so z_0 is the
    empty set and z_1 the data. Forward in time, a feature not yet joined joins
    in [t, t + h] with probability h / (1 - t) times its posterior probability of
    being monitored, whose logit is a Transformer's logit from (M, z_t, t) plus
    log(1 - t), the exact thinning likelihood of not having joined yet (binary
    cross-entropy on the features not yet joined). A join changes one feature,
    so per-feature posteriors suffice as h -> 0. Absence is decided here, so no
    continuous flow has to put mass on r_f = 0.

    Intensity. A rectified flow on the rates of the monitored features,
    conditioned on (M, z) and trained on those coordinates only, as in
    IntensityFlowSpikeSlab; monitored features get n_f >= 1, rates are snapped to
    multiples of 1/M, and draws with sum_f n_f < M (an occasion with no
    measurement, impossible in the data) get new rates. ``encode`` matches
    IntensityFlow exactly, so every downstream stage sees the same conditioning
    vector. The chains here are cheap (1 + F tokens), so thin_steps can give
    them more steps than the other stages use: features change one at a time
    only in the limit of small steps, and finer steps keep more of their
    dependence.
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.thin_steps = int(thin_steps) if thin_steps else None
        self.size_logits = nn.Parameter(torch.zeros(self.max_occasions + 1))
        self.count = nn.Embedding(self.max_occasions + 1, d_model)
        self.state = nn.Embedding(2, d_model)
        self.pos = nn.Embedding(1 + self.F, d_model)
        self.t_embed = _mlp(1, 64, d_model, n_hidden=1)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.r_t_embed = _mlp(1, 64, d_hidden, n_hidden=1)
        self.r_net = _mlp(self.F + 1 + self.F + d_hidden, d_hidden, self.F, n_hidden=3)
        self.register_buffer("support", torch.arange(self.max_occasions + 1), persistent=False)

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    def _m_norm(self, M):
        return (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0

    def _size(self):
        return self.size_logits.masked_fill(self.support == 0, float("-inf")).log_softmax(-1)

    def _monitor_logits(self, M, zt, t):
        """Posterior logits (B, F) that each feature not yet joined is monitored."""
        x = torch.cat([self.count(M.clamp(0, self.max_occasions)).unsqueeze(1), self.state(zt)], 1)
        h = self.encoder(x + self.pos.weight[None] + self.t_embed(t.view(-1, 1)).unsqueeze(1))
        return self.head(h[:, 1:]).squeeze(-1) + torch.log1p(-t.clamp(max=1 - 1e-6)).unsqueeze(-1)

    def r_velocity(self, v, t, m_norm, z):
        return self.r_net(torch.cat([v, m_norm.unsqueeze(-1), z, self.r_t_embed(t.unsqueeze(-1))], dim=-1))

    def _train_loss(self, M, r):
        M = M.long()
        z = (r > 0).float()
        loss_M = F_.nll_loss(self._size().expand(len(M), -1), M)
        t = torch.rand(len(M), device=M.device)
        joined = (torch.rand_like(z) < t.unsqueeze(-1)) & (z > 0)
        logits = self._monitor_logits(M, joined.long(), t)
        loss_z = F_.binary_cross_entropy_with_logits(logits[~joined], z[~joined])
        m_norm = self._m_norm(M)
        v1 = 2.0 * r - 1.0
        tr = sample_flow_t((len(M),), M.device)
        v0 = torch.randn_like(v1)
        vt = (1 - tr).unsqueeze(-1) * v0 + tr.unsqueeze(-1) * v1
        pred = self.r_velocity(vt, tr, m_norm, z)
        loss_r = (((pred - (v1 - v0)) ** 2) * z).sum() / z.sum().clamp(min=1.0)
        return loss_M + loss_z + loss_r

    @torch.no_grad()
    def _monitoring_set(self, M, steps):
        z = torch.zeros(len(M), self.F, dtype=torch.long, device=M.device)
        for i in range(steps):
            t = torch.full((len(M),), i / steps, device=M.device)
            q = torch.sigmoid(self._monitor_logits(M, z, t))
            z = z | ((z == 0) & (torch.rand_like(q) < q / (steps - i))).long()
        return z.float()

    @torch.no_grad()
    def _rates(self, M, z, steps):
        m_norm = self._m_norm(M)
        v = torch.randn(len(M), self.F, device=M.device)
        for i in range(steps):
            t = torch.full((len(M),), i / steps, device=M.device)
            v = v + self.r_velocity(v, t, m_norm, z) / steps
        Mf = M.float().unsqueeze(-1)
        n = (torch.round(((v + 1.0) * 0.5).clamp(0.0, 1.0) * Mf).clamp(min=1.0) * z).clamp(max=Mf)
        return n / Mf

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.size_logits.device
        steps = self.thin_steps or int(steps)
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        z = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):                       # a stay always measures something
            idx = todo.nonzero(as_tuple=True)[0]
            z[idx] = self._monitoring_set(M[idx], int(steps))
            todo[idx] = z[idx].sum(-1) == 0
            if not todo.any():
                break
        r = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):
            idx = todo.nonzero(as_tuple=True)[0]
            draw = self._rates(M[idx], z[idx], int(steps))
            r[idx] = draw
            todo[idx[(draw * M[idx].float().unsqueeze(-1)).round().sum(-1) >= M[idx]]] = False
            if not todo.any():
                break
        return M, r


class IntensityThinningCountFlow(IntensityMonitorFlow):
    """IntensityMonitorFlow with the intensity in counts as well: the whole
    first stage is the observation process thinned at three granularities,
    occasions, monitored features and measurements, each run backwards as births.

    Size and monitoring set are as in IntensityMonitorFlow. Measurements: a
    monitored feature has its first measurement and e_f = n_f - 1 more, and the
    extra ones are thinned, e_f,t ~ Binomial(e_f, t), so the path runs from the
    monitoring set itself to the data with n_f <= M throughout. Over a step of
    length h each unborn measurement is born with probability h / (1 - t), the
    exact bridge, given the unborn counts U_f = e_f - e_f,t. Their posterior is
    the exact Binomial thinning likelihood of e_f,t plus a Transformer's logit
    from (M, z, e_t, t) over U_f in {0..M - 1 - e_f,t} (cross-entropy on the
    monitored features); a birth changes one feature, so per-feature posteriors
    suffice as h -> 0. Draws with sum_f n_f < M (an occasion with no
    measurement, impossible in the data) get new measurement counts.
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model,
                         n_layer=n_layer, n_heads=n_heads, dropout=dropout, thin_steps=thin_steps)
        del self.r_t_embed, self.r_net
        self.extra = nn.Embedding(self.max_occasions + 1, d_model)
        self.count_scalar = nn.Linear(2, d_model)
        self.count_t = _mlp(1, 64, d_model, n_hidden=1)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.count_encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.count_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.max_occasions + 1))

    @staticmethod
    def _log_choose(a, b):
        return torch.lgamma(a + 1) - torch.lgamma(b + 1) - torch.lgamma(a - b + 1)

    def _count_logits(self, M, z, et, t):
        """Posterior logits of the unborn extra measurements U_f (B, F, max_occasions + 1)."""
        Mf = M.float().unsqueeze(-1)
        level = torch.stack([et.float() / self.max_occasions, et.float() / Mf], -1)
        x = torch.cat([self.count(M.clamp(0, self.max_occasions)).unsqueeze(1),
                       self.state(z.long()) + self.extra(et) + self.count_scalar(level)], 1)
        h = self.count_encoder(x + self.pos.weight[None] + self.count_t(t.view(-1, 1)).unsqueeze(1))
        U = self.support.float()[None, None]
        e = et.float().unsqueeze(-1)
        lik = self._log_choose(e + U, e) + U * torch.log1p(-t.clamp(max=1 - 1e-6)).view(-1, 1, 1)
        room = (M.unsqueeze(-1) - 1 - et) * z.long()                     # unmonitored: no measurement
        return (self.count_head(h[:, 1:]) + lik).masked_fill(U > room.unsqueeze(-1), float("-inf"))

    def _train_loss(self, M, r):
        M = M.long()
        n = torch.round(r * M.float().unsqueeze(-1)).long()
        z = (n > 0).float()
        loss_M = F_.nll_loss(self._size().expand(len(M), -1), M)
        t = torch.rand(len(M), device=M.device)
        joined = (torch.rand_like(z) < t.unsqueeze(-1)) & (z > 0)
        logits = self._monitor_logits(M, joined.long(), t)
        loss_z = F_.binary_cross_entropy_with_logits(logits[~joined], z[~joined])
        e = (n - 1).clamp(min=0)
        tc = torch.rand(len(M), device=M.device)
        et = torch.distributions.Binomial(total_count=e.float(), probs=tc[:, None].expand_as(e)).sample().long()
        ce = F_.cross_entropy(self._count_logits(M, z, et, tc).transpose(1, 2), e - et, reduction="none")
        loss_n = (ce * z).sum() / z.sum().clamp(min=1.0)
        return loss_M + loss_z + loss_n

    @torch.no_grad()
    def _counts(self, M, z, steps):
        e = torch.zeros(len(M), self.F, dtype=torch.long, device=M.device)
        for i in range(steps):
            t = torch.full((len(M),), i / steps, device=M.device)
            probs = self._count_logits(M, z, e, t).softmax(-1)
            u = torch.multinomial(probs.flatten(0, 1), 1).view(len(M), self.F)
            e = e + torch.distributions.Binomial(total_count=u.float(), probs=torch.full_like(
                u, 1.0 / (steps - i), dtype=torch.float)).sample().long()
        return (e + 1) * z.long()

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.size_logits.device
        steps = self.thin_steps or int(steps)
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        z = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):                       # a stay always measures something
            idx = todo.nonzero(as_tuple=True)[0]
            z[idx] = self._monitoring_set(M[idx], int(steps))
            todo[idx] = z[idx].sum(-1) == 0
            if not todo.any():
                break
        n = torch.zeros(batch_size, self.F, dtype=torch.long, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):
            idx = todo.nonzero(as_tuple=True)[0]
            n[idx] = self._counts(M[idx], z[idx], int(steps))
            todo[idx[n[idx].sum(-1) >= M[idx]]] = False
            if not todo.any():
                break
        return M, n.float() / M.float().unsqueeze(-1)

class IntensityThinningCountFlowBB(IntensityThinningCountFlow):
    """IntensityThinningCountFlow with a parametric count posterior. The network
    gives, per monitored feature, a mixture of n_mix beta-binomial distributions
    over its total extra measurements e_f in {0..M - 1}; the posterior of the
    unborn U_f is that distribution at e_f,t + U_f times the exact Binomial
    thinning likelihood, as before. 3 n_mix numbers per feature replace a free
    logit for every count, so the posterior cannot fit the training stays' exact
    counts and has to stay smooth in them.
    """

    n_mix = 3

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps)
        self.count_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 3 * self.n_mix))

    def _count_logits(self, M, z, et, t):
        Mf = M.float().unsqueeze(-1)
        level = torch.stack([et.float() / self.max_occasions, et.float() / Mf], -1)
        x = torch.cat([self.count(M.clamp(0, self.max_occasions)).unsqueeze(1),
                       self.state(z.long()) + self.extra(et) + self.count_scalar(level)], 1)
        h = self.count_encoder(x + self.pos.weight[None] + self.count_t(t.view(-1, 1)).unsqueeze(1))
        w, a, b = self.count_head(h[:, 1:]).view(*et.shape, 3, self.n_mix).unbind(-2)
        a, b = (F_.softplus(a) + 1e-3).unsqueeze(-2), (F_.softplus(b) + 1e-3).unsqueeze(-2)
        U = self.support.float()[None, None]
        e = et.float().unsqueeze(-1)
        k = (M.float() - 1).view(-1, 1, 1)
        tot = torch.minimum(e + U, k)
        lbeta = lambda x, y: torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)
        log_bb = (self._log_choose(k, tot).unsqueeze(-1) + lbeta(tot.unsqueeze(-1) + a, (k - tot).unsqueeze(-1) + b)
                  - lbeta(a, b))
        prior = torch.logsumexp(log_bb + F_.log_softmax(w, -1).unsqueeze(-2), -1)
        lik = self._log_choose(e + U, e) + U * torch.log1p(-t.clamp(max=1 - 1e-6)).view(-1, 1, 1)
        room = (M.unsqueeze(-1) - 1 - et) * z.long()
        return (prior + lik).masked_fill(U > room.unsqueeze(-1), float("-inf"))



class IntensityThinningCountFlowBBMix(IntensityThinningCountFlowBB):
    """IntensityThinningCountFlowBB whose count posterior is joint across features: a mixture of n_comp products.

    The BB chain draws every feature's unborn extras U_f from its own posterior within a step, so features that move
    together (MAP / SBP / DBP of an arterial line, the vitals of one panel) are tied only through the state the next
    step sees; with several births per step (P12, MIMIC: ~4 at 100 steps) part of that dependence is lost. Here the
    network gives, from the record token, n_comp mixture weights, and per monitored feature and component one
    beta-binomial over the total extras e_f. The prior of the extras is sum_k pi_k prod_f BB_kf(e_f); with the exact
    Binomial thinning likelihood of each e_f,t its posterior given the state is again a mixture of products, with the
    weights reweighted by each component's evidence prod_f Z_kf. A step draws one component from the posterior
    weights, then every feature's U_f from that component, and births Binomial(U_f, h / (1 - t)) as before: one
    network pass per step, the features' totals drawn jointly. Trained by the exact log-posterior of the true extras
    of the monitored features (unmonitored features have none and do not enter the evidence). The size and the
    monitoring set are as in the parent.
    """

    n_comp = 16

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps)
        self.n_comp = int(kwargs.get("count_components", self.n_comp))
        self.count_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2 * self.n_comp))
        self.mix_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.n_comp))

    def _mix_terms(self, M, z, et, t):
        """log mixture weights (B, K) and log [BB_kf(e_t + U) x thinning likelihood] (B, K, F, U); a monitored
        feature's terms are -inf beyond its room, an unmonitored feature's are 0 at U = 0 and -inf elsewhere."""
        Mf = M.float().unsqueeze(-1)
        level = torch.stack([et.float() / self.max_occasions, et.float() / Mf], -1)
        x = torch.cat([self.count(M.clamp(0, self.max_occasions)).unsqueeze(1),
                       self.state(z.long()) + self.extra(et) + self.count_scalar(level)], 1)
        h = self.count_encoder(x + self.pos.weight[None] + self.count_t(t.view(-1, 1)).unsqueeze(1))
        log_pi = F_.log_softmax(self.mix_head(h[:, 0]), -1)                                    # B x K
        a, b = self.count_head(h[:, 1:]).view(*et.shape, 2, self.n_comp).unbind(-2)            # B x F x K
        a, b = (F_.softplus(a) + 1e-3).permute(0, 2, 1)[..., None], (F_.softplus(b) + 1e-3).permute(0, 2, 1)[..., None]
        U = self.support.float()[None, None, None]                                              # 1 x 1 x 1 x U
        e = et.float()[:, None, :, None]                                                        # B x 1 x F x 1
        k = (M.float() - 1).view(-1, 1, 1, 1)
        tot = torch.minimum(e + U, k)
        lbeta = lambda x, y: torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)
        log_bb = self._log_choose(k, tot) + lbeta(tot + a, (k - tot) + b) - lbeta(a, b)
        lik = self._log_choose(e + U, e) + U * torch.log1p(-t.clamp(max=1 - 1e-6)).view(-1, 1, 1, 1)
        room = ((M.unsqueeze(-1) - 1 - et) * z.long())[:, None, :, None]
        terms = (log_bb + lik).masked_fill(U > room, float("-inf"))
        off = (z < 0.5)[:, None, :, None]
        terms = torch.where(off, torch.where(U == 0, torch.zeros_like(terms), torch.full_like(terms, float("-inf"))),
                            terms)
        return log_pi, terms

    def _train_loss(self, M, r):
        M = M.long()
        n = torch.round(r * M.float().unsqueeze(-1)).long()
        z = (n > 0).float()
        loss_M = F_.nll_loss(self._size().expand(len(M), -1), M)
        t = torch.rand(len(M), device=M.device)
        joined = (torch.rand_like(z) < t.unsqueeze(-1)) & (z > 0)
        logits = self._monitor_logits(M, joined.long(), t)
        loss_z = F_.binary_cross_entropy_with_logits(logits[~joined], z[~joined])
        e = (n - 1).clamp(min=0)
        tc = torch.rand(len(M), device=M.device)
        et = torch.distributions.Binomial(total_count=e.float(), probs=tc[:, None].expand_as(e)).sample().long()
        log_pi, terms = self._mix_terms(M, z, et, tc)
        log_z = torch.logsumexp(terms, -1)                                                     # B x K x F
        true = (e - et).clamp(min=0)[:, None, :, None].expand(-1, terms.shape[1], -1, 1)
        hit = terms.gather(-1, true).squeeze(-1)                                               # B x K x F
        log_post = torch.logsumexp(log_pi + hit.sum(-1), -1) - torch.logsumexp(log_pi + log_z.sum(-1), -1)
        loss_n = -log_post.sum() / z.sum().clamp(min=1.0)
        return loss_M + loss_z + loss_n

    @torch.no_grad()
    def _counts(self, M, z, steps):
        e = torch.zeros(len(M), self.F, dtype=torch.long, device=M.device)
        rows = torch.arange(len(M), device=M.device)
        for i in range(steps):
            t = torch.full((len(M),), i / steps, device=M.device)
            log_pi, terms = self._mix_terms(M, z, e, t)
            log_w = log_pi + torch.logsumexp(terms, -1).sum(-1)                                # posterior weights
            comp = torch.multinomial(log_w.softmax(-1), 1).squeeze(-1)
            probs = terms[rows, comp].softmax(-1)                                              # B x F x U
            u = torch.multinomial(probs.flatten(0, 1), 1).view(len(M), self.F)
            e = e + torch.distributions.Binomial(total_count=u.float(), probs=torch.full_like(
                u, 1.0 / (steps - i), dtype=torch.float)).sample().long()
        return (e + 1) * z.long()

class OccasionTokenTimeFlow(nn.Module):
    """Occasion tokens with continuous times: OccasionTokenFlow without the gap codebook.
    Each occasion's panel is generated whole, from a learned mixture of n_types panel
    types, revealed along the occasion-level thinning path as in OccasionTokenFlow; the
    occasion times follow the sorted straight path of OccasionTimeMaskFlow (noise and
    data both sorted, x_t = (1 - t) x_0 + t x_1) at the same t, one Transformer over the
    occasions seeing both. The condition is the observation regime, [M, 2r - 1, span,
    has_r, 2z - 1]: the monitoring set z is the panels' support, r an optional
    condition (the counts are the panels' sum), the span (last occasion's minute) a
    condition of the times; with use_span=False there is no span column, the times
    being generated together they need no end to aim for. Only what defines a record is imposed: a panel is
    non-empty (an exact draw given that, by redrawing), and occasions on the same
    minute are pushed apart as OccasionTimeMaskBudgetFlow decodes.
    """

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_layer=4, n_heads=4,
                 n_types=32, use_span=True, **kwargs):
        super().__init__()
        self.F, self.max_occasions, self.seq_length, self.K = (int(feature_size), int(max_occasions),
                                                               int(seq_length), int(n_types))
        self.use_span = bool(use_span)
        self.off = 1 if self.use_span else 0           # the span column, when there is one
        self.tau_proj = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.panel_proj = _mlp(self.F + 1, d_model, d_model, n_hidden=1)       # panel and revealed flag
        self.slot_embed = nn.Embedding(self.max_occasions, d_model)
        self.t_embed = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.cond_embed = _mlp(3 * self.F + 3 + self.off, d_model, d_model, n_hidden=2)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.v_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.kind_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.K))
        self.type_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.K * self.F))

    def _state(self, cond, panel, shown, valid):
        F, o = self.F, self.off
        M = valid.sum(1).float()
        has_r = cond[:, 1 + F + o:2 + F + o]
        n = torch.round((cond[:, 1:1 + F] + 1.0) * 0.5 * M.unsqueeze(-1))
        rem_occ = (valid & ~shown).sum(1).float()
        rem_f = (n - (panel & shown.unsqueeze(-1)).sum(1).float()) * has_r
        return torch.cat([cond[:, :1], cond[:, 1:1 + F] * has_r, rem_f / rem_occ.clamp(min=1).unsqueeze(-1),
                          (rem_occ / M.clamp(min=1)).unsqueeze(-1), cond[:, 1 + F:1 + F + o], has_r,
                          cond[:, 2 + F + o:2 + 2 * F + o]], -1)

    def _heads(self, tau_z, panel, shown, t, ext, valid):
        B, Mm = tau_z.shape
        slots = torch.arange(Mm, device=tau_z.device).unsqueeze(0).expand(B, -1)
        h = (self.tau_proj(tau_z.unsqueeze(-1)) + self.panel_proj(torch.cat([panel.float(), shown.float().unsqueeze(-1)], -1))
             + self.slot_embed(slots) + self.t_embed(t.view(B, 1, 1)).expand(-1, Mm, -1)
             + self.cond_embed(ext).unsqueeze(1))
        h = self.encoder(h, src_key_padding_mask=~valid)
        return self.v_head(h).squeeze(-1), self.kind_head(h), self.type_head(h).view(B, Mm, self.K, self.F)

    def _train_loss(self, tau, panel, valid, cond):
        B = tau.shape[0]
        x1 = 2.0 * tau - 1.0
        z0 = torch.randn_like(x1)
        z0 = z0.gather(1, (z0 + (~valid).float() * 1e6).argsort(dim=1))
        perm = (x1 + (~valid).float() * 1e6).argsort(dim=1)
        x1, v = x1.gather(1, perm), valid.gather(1, perm)
        P = panel.gather(1, perm.unsqueeze(-1).expand(-1, -1, self.F)) & v.unsqueeze(-1)
        t = sample_flow_t((B,), tau.device)
        shown = v & (torch.rand(v.shape, device=tau.device) < t.unsqueeze(-1))
        zt = (1 - t).unsqueeze(-1) * z0 + t.unsqueeze(-1) * x1
        vel, kinds, types = self._heads(zt, P & shown.unsqueeze(-1), shown, t, self._state(cond, P, shown, v), v)
        mse = ((vel - (x1 - z0)) ** 2 * v.float()).sum() / v.float().sum().clamp(min=1.0)
        hidden = v & ~shown
        if not hidden.any():
            return mse
        log_panel = -F_.binary_cross_entropy_with_logits(types, P.float().unsqueeze(2).expand_as(types),
                                                         reduction="none").sum(-1)
        return mse - torch.logsumexp(kinds.log_softmax(-1) + log_panel, -1)[hidden].mean()

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        tau_z = torch.randn(B, Mm, device=device)
        tau_z = tau_z.gather(1, (tau_z + (~valid).float() * 1e6).argsort(dim=1))
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        monitored = cond[:, 2 + self.F + self.off:2 + 2 * self.F + self.off] > 0
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            vel, kinds, types = self._heads(tau_z, panel, shown, t, self._state(cond, panel, shown, valid), valid)
            tau_z = tau_z + vel / steps
            hidden = valid & ~shown
            k = torch.distributions.Binomial(total_count=hidden.sum(1).float(),
                                             probs=torch.full((B,), 1.0 / (steps - i), device=device)).sample().long()
            rank = torch.rand(B, Mm, device=device).masked_fill(~hidden, -1.0).argsort(1, descending=True).argsort(1)
            chosen = hidden & (rank < k.unsqueeze(1))
            if not chosen.any():
                continue
            r, mm = chosen.nonzero(as_tuple=True)
            kind = torch.multinomial(kinds[r, mm].softmax(-1), 1).squeeze(-1)
            q = torch.sigmoid(types[r, mm, kind]) * monitored[r].float()
            b = torch.rand_like(q) < q
            for _ in range(100):                               # an exact draw given a non-empty panel
                empty = ~b.any(1)
                if not empty.any():
                    break
                b[empty] = torch.rand_like(q[empty]) < q[empty]
            empty = ~b.any(1)                                  # after 100 draws, practically never
            b[empty, q[empty].argmax(1)] = True
            panel[r, mm], shown[r, mm] = b, True
        tau = ((tau_z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, order = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        panel = panel.gather(1, order.unsqueeze(-1).expand(-1, -1, self.F)) & valid.unsqueeze(-1)
        return OccasionTimeMaskBudgetFlow._separate(self, tau, valid), panel, valid


class IntensityRegimeCounts(IntensityThinningCountFlowBB):
    """First stage with the counts drawn through a latent charting regime. M (the size
    prior) and the monitoring set z (thinned over features) are drawn as in
    IntensityThinningCountFlowBB; then a regime c ~ pi(M, z) out of n_regimes, and each
    monitored feature's extra measurements e_f ~ BetaBinomial(M - 1; a_fc, b_fc),
    independently given c. The regime carries what the features share (how often the
    stay is charted), the mixture is fitted by its exact likelihood and drawn
    ancestrally: no reverse chain, so nothing accumulates along one; this replaces
    the thinning chain over the extra measurements. sample() returns (M, r).
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, n_regimes=32, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps)
        self.n_regimes = int(n_regimes)
        self.regime_net = nn.Sequential(nn.Linear(1 + self.F, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_hidden),
                                        nn.SiLU(), nn.Linear(d_hidden, self.n_regimes * (1 + 2 * self.F)))

    def _regime_params(self, M, z):
        h = self.regime_net(torch.cat([(2.0 * M.float() / self.max_occasions - 1.0).unsqueeze(-1), 2.0 * z - 1.0], -1))
        K = self.n_regimes
        ab = F_.softplus(h[:, K:].view(-1, 2, K, self.F)) + 1e-3
        return h[:, :K].log_softmax(-1), ab[:, 0], ab[:, 1]

    def regime_nll(self, M, z, e):
        """Exact negative log-likelihood of the extra measurements e (B, F) given (M, z)."""
        log_pi, a, b = self._regime_params(M, z)
        k = (M.float() - 1).view(-1, 1, 1)
        x = e.float().unsqueeze(1)
        lbeta = lambda u, v: torch.lgamma(u) + torch.lgamma(v) - torch.lgamma(u + v)
        log_bb = (torch.lgamma(k + 1) - torch.lgamma(x + 1) - torch.lgamma(k - x + 1)
                  + lbeta(x + a, k - x + b) - lbeta(a, b))
        return -torch.logsumexp(log_pi + (log_bb * z.unsqueeze(1)).sum(-1), -1).mean()

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.size_logits.device
        steps = self.thin_steps or int(steps)
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        z = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):                       # a stay always measures something
            idx = todo.nonzero(as_tuple=True)[0]
            z[idx] = self._monitoring_set(M[idx], int(steps)).float()
            todo[idx] = z[idx].sum(-1) == 0
            if not todo.any():
                break
        log_pi, a, b = self._regime_params(M, z)
        rows = torch.arange(batch_size, device=device)
        c = torch.multinomial(log_pi.exp(), 1).squeeze(-1)
        q = torch.distributions.Beta(a[rows, c], b[rows, c]).sample()
        e = torch.distributions.Binomial(total_count=(M.float() - 1).unsqueeze(-1).expand_as(q), probs=q).sample()
        n = (e + 1) * z
        return M, n / M.float().unsqueeze(-1)


class IntensityRegimeFactorCounts(IntensityRegimeCounts):
    """IntensityRegimeCounts with a shared charting intensity. Given the regime c ~ pi(M, z),
    the stay draws one level s, uniform on the n_levels quantiles of N(0, 1)
    (s_j = Phi^-1((j - 1/2) / n_levels)), and each monitored feature's extra measurements are
    e_f ~ BetaBinomial(M - 1; kappa_fc m_fc(s), kappa_fc (1 - m_fc(s))) with
    logit m_fc(s) = mu_fc + lambda_fc s, independently given (c, s). The level is what the
    features share inside a regime (the whole record charted more or less often), so their
    counts move together through it instead of only through the choice of regime. s has
    finite support, so the likelihood is an exact sum over (c, s) and sampling is ancestral
    on the same support. sample() returns (M, r).
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, n_regimes=32, n_levels=64, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps, n_regimes=n_regimes)
        self.n_levels = int(n_levels)
        self.regime_net[-1] = nn.Linear(d_hidden, self.n_regimes * (1 + 3 * self.F))
        u = (torch.arange(self.n_levels, dtype=torch.float64) + 0.5) / self.n_levels
        self.register_buffer("levels", (2.0 ** 0.5 * torch.erfinv(2 * u - 1)).float(), persistent=False)

    def _factor_params(self, M, z):
        """log pi (B, K) and, per regime and level, the beta-binomial a, b (B, K, J, F)."""
        h = self.regime_net(torch.cat([(2.0 * M.float() / self.max_occasions - 1.0).unsqueeze(-1), 2.0 * z - 1.0], -1))
        K = self.n_regimes
        mu, lam, kap = h[:, K:].view(-1, 3, K, self.F).unbind(1)
        m = torch.sigmoid(mu.unsqueeze(2) + lam.unsqueeze(2) * self.levels.view(1, 1, -1, 1))
        kap = (F_.softplus(kap) + 1e-3).unsqueeze(2)
        return h[:, :K].log_softmax(-1), kap * m + 1e-6, kap * (1 - m) + 1e-6

    def regime_nll(self, M, z, e):
        """Exact negative log-likelihood of the extra measurements e (B, F) given (M, z)."""
        log_pi, a, b = self._factor_params(M, z)
        k = (M.float() - 1).view(-1, 1, 1, 1)
        x = e.float().view(len(e), 1, 1, -1)
        lbeta = lambda u, v: torch.lgamma(u) + torch.lgamma(v) - torch.lgamma(u + v)
        log_bb = (torch.lgamma(k + 1) - torch.lgamma(x + 1) - torch.lgamma(k - x + 1)
                  + lbeta(x + a, k - x + b) - lbeta(a, b))
        joint = (log_bb * z.view(len(z), 1, 1, -1)).sum(-1) - np.log(self.n_levels)       # (B, K, J)
        return -torch.logsumexp(log_pi + torch.logsumexp(joint, -1), -1).mean()

    @torch.no_grad()
    def counts_given(self, M, z):
        """Ancestral draw of the counts n (B, F) given (M, z)."""
        log_pi, a, b = self._factor_params(M, z)
        rows = torch.arange(len(M), device=M.device)
        c = torch.multinomial(log_pi.exp(), 1).squeeze(-1)
        j = torch.randint(0, self.n_levels, (len(M),), device=M.device)
        q = torch.distributions.Beta(a[rows, c, j], b[rows, c, j]).sample()
        e = torch.distributions.Binomial(total_count=(M.float() - 1).unsqueeze(-1).expand_as(q), probs=q).sample()
        return (e + 1) * z

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.size_logits.device
        steps = self.thin_steps or int(steps)
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        z = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):                       # a stay always measures something
            idx = todo.nonzero(as_tuple=True)[0]
            z[idx] = self._monitoring_set(M[idx], int(steps)).float()
            todo[idx] = z[idx].sum(-1) == 0
            if not todo.any():
                break
        n = torch.cat([self.counts_given(M[i:i + 4096], z[i:i + 4096]) for i in range(0, batch_size, 4096)])
        return M, n / M.float().unsqueeze(-1)


class IntensityPanelTypeCounts(IntensityRegimeCounts):
    """First stage with the counts as the sum of the record's panels. M (the size prior) and
    the monitoring set z are drawn as in IntensityThinningCountFlowBB. Then a charting regime
    c ~ pi(M, z) out of n_regimes, and each of the M occasions independently takes an
    occasion type u ~ rho_c(M, z) out of n_types and measures the monitored features
    b_f ~ Bernoulli(p_uf), f in z, conditioned on measuring something (an occasion holds at
    least one measurement). p_uf (n_types x F) is shared by all stays: the types are kinds of
    charting (say the routine vitals, or a full assessment with temperature and GCS), learned
    as parameters. The record is conditioned on every monitored feature being measured at
    least once (the event A that defines z), so
    p(panels | M, z) = sum_c pi_c prod_m p_c(b_m) / sum_c pi_c P_c(A), with P_c(A) by
    inclusion-exclusion over the subsets of z: the likelihood is exact. The counts are
    n_f = sum_m b_mf, so features charted together share their occasions and their counts
    agree within a stay. Drawn ancestrally (a nonempty panel exactly, through its first
    measured feature) with A by rejection; sample() returns (M, r).
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, n_regimes=32, n_types=32, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps, n_regimes=n_regimes)
        self.n_types = int(n_types)
        self.regime_net[-1] = nn.Linear(d_hidden, self.n_regimes * (1 + self.n_types))
        self.type_logits = nn.Parameter(2.0 * torch.randn(self.n_types, self.F))
        self._subset_cache = None        # the 2^F feature subsets, built on first use (_log_coverage only)

    def _subsets(self, device):
        """All 2^F subsets of the features (2^F, F) and their inclusion-exclusion signs, built once per device."""
        if self._subset_cache is None or self._subset_cache[0].device != device:
            S = ((torch.arange(2 ** self.F, device=device)[:, None] >> torch.arange(self.F, device=device)[None]) & 1)
            self._subset_cache = (S.double(), (-1.0) ** S.sum(-1).double())
        return self._subset_cache

    def _panel_params(self, M, z):
        h = self.regime_net(torch.cat([(2.0 * M.float() / self.max_occasions - 1.0).unsqueeze(-1), 2.0 * z - 1.0], -1))
        K = self.n_regimes
        return h[:, :K].log_softmax(-1), h[:, K:].view(-1, K, self.n_types).log_softmax(-1)

    def _log_coverage(self, log_rho, M, z):
        """log P_c(A) (B, K): every monitored feature measured in at least one of the M occasions."""
        subsets, subset_sign = self._subsets(z.device)
        l1p = F_.logsigmoid(-self.type_logits.double())                       # log(1 - p) (T, F)
        e = (z.double() @ l1p.T).exp()                                        # (B, T): nothing of z measured
        none_S = (subsets @ l1p.T).exp()                                      # (2^F, T): nothing of S measured
        inside = ((subsets @ (1 - z.double()).T) == 0).T                      # (B, 2^F): S within z
        q = ((none_S[None] - e[:, None]) / (1 - e[:, None]).clamp(min=1e-300)).clamp(0, 1)   # (B, 2^F, T)
        w = torch.einsum("bkt,bst->bks", log_rho.double().exp(), q).clamp(min=1e-300)
        sign = (subset_sign[None] * inside)[:, None]                         # (B, 1, 2^F)
        return ((M.double().view(-1, 1, 1) * w.log()).exp() * sign).sum(-1).clamp(min=1e-8).log().float()

    def panel_nll(self, M, z, panel, valid):
        """Exact negative log-likelihood of the panels (B, L, F) of the valid occasions given (M, z)."""
        log_pi, log_rho = self._panel_params(M, z)
        lp, l1p = F_.logsigmoid(self.type_logits), F_.logsigmoid(-self.type_logits)
        b = panel.float() * z.unsqueeze(1)
        ll = b @ lp.T + ((1 - panel.float()) * z.unsqueeze(1)) @ l1p.T        # (B, L, T)
        log_empty = z @ l1p.T                                                 # (B, T)
        ll = ll - torch.log(-torch.expm1(log_empty.clamp(max=-1e-6))).unsqueeze(1)
        occ = torch.logsumexp(log_rho.unsqueeze(2) + ll.unsqueeze(1), -1)     # (B, K, L)
        stay = (occ * valid.float().unsqueeze(1)).sum(-1)                     # (B, K)
        num = torch.logsumexp(log_pi + stay, -1)
        den = torch.logsumexp(log_pi + self._log_coverage(log_rho, M, z), -1)
        return -(num - den).mean()

    def _nonempty(self, pu):
        """Exact draw of Bernoulli(pu) (..., F) conditioned on not all zero, through the first measured feature."""
        pu = pu.double()
        before = torch.cumprod(torch.cat([torch.ones_like(pu[..., :1]), 1 - pu[..., :-1]], -1), -1)
        w = (pu * before).reshape(-1, self.F)
        w = w + 1e-300 * (w.sum(-1, keepdim=True) == 0) * (pu.reshape(-1, self.F) > 0)
        k = torch.multinomial(w, 1).view(*pu.shape[:-1], 1)
        idx = torch.arange(self.F, device=pu.device)
        return torch.where(idx < k, 0.0, torch.where(idx == k, 1.0, (torch.rand_like(pu) < pu).double())).float()

    @torch.no_grad()
    def counts_given(self, M, z, max_tries=1000):
        """Ancestral draw of the counts n (B, F) given (M, z); self.uncovered counts the stays never meeting A."""
        log_pi, log_rho = self._panel_params(M, z)
        p = torch.sigmoid(self.type_logits)
        L = int(M.max())
        valid = (torch.arange(L, device=M.device)[None] < M[:, None]).float().unsqueeze(-1)
        n = torch.zeros(len(M), self.F, device=M.device)
        todo = torch.arange(len(M), device=M.device)
        for _ in range(max_tries):
            c = torch.multinomial(log_pi[todo].exp(), 1).squeeze(-1)
            u = torch.multinomial(log_rho[todo, c].exp(), L, replacement=True)   # (b, L)
            cnt = (self._nonempty(p[u] * z[todo].unsqueeze(1)) * valid[todo]).sum(1)
            ok = ((cnt > 0) | (z[todo] == 0)).all(-1)
            n[todo[ok]] = cnt[ok]
            todo, cnt = todo[~ok], cnt[~ok]
            if len(todo) == 0:
                break
        n[todo] = cnt
        self.uncovered = int(len(todo))
        return n

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.size_logits.device
        steps = self.thin_steps or int(steps)
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        z = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):                       # a stay always measures something
            idx = todo.nonzero(as_tuple=True)[0]
            z[idx] = self._monitoring_set(M[idx], int(steps)).float()
            todo[idx] = z[idx].sum(-1) == 0
            if not todo.any():
                break
        n, self.uncovered_total = [], 0
        for i in range(0, batch_size, 2048):
            n.append(self.counts_given(M[i:i + 2048], z[i:i + 2048]))
            self.uncovered_total += self.uncovered
        return M, torch.cat(n) / M.float().unsqueeze(-1)


class IntensityPanelTypeCountsLC(IntensityPanelTypeCounts):
    """IntensityPanelTypeCounts with the monitoring set from a latent-class model instead of the
    thinning chain, so that no stage-1 quantity is generated by a flow. A class c ~ w(M) out of
    n_z_classes, and z_f ~ Bernoulli(q_cf(M)) independently given c, conditioned on z non-empty (a
    stay measures something); w and q come from a small network of M (q around learned per-class
    logits):
        p(z | M) = sum_c w_c prod_f q_cf^z_f (1 - q_cf)^(1 - z_f) / sum_c w_c (1 - prod_f (1 - q_cf)),
    fitted by this exact likelihood and drawn exactly: c with probability proportional to
    w_c(M) P_c(z non-empty), then z given non-empty through its first monitored feature. The size
    prior, the panels and the counts are as in IntensityPanelTypeCounts (the inherited thinning
    network is not used).
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, n_regimes=32, n_types=32, n_z_classes=32, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps, n_regimes=n_regimes,
                         n_types=n_types)
        self.n_z_classes = int(n_z_classes)
        K = self.n_z_classes
        self.z_net = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                   nn.Linear(64, K * (1 + self.F)))
        self.z_logits = nn.Parameter(2.0 * torch.randn(K, self.F))

    def _z_params(self, M):
        K = self.n_z_classes
        h = self.z_net((2.0 * M.float() / self.max_occasions - 1.0).unsqueeze(-1))
        logits = self.z_logits.unsqueeze(0) + h[:, K:].view(-1, K, self.F)            # (B, K, F)
        l1q = F_.logsigmoid(-logits)
        log_nonempty = torch.log(-torch.expm1(l1q.sum(-1).clamp(max=-1e-6)))       # (B, K)
        return h[:, :K].log_softmax(-1), F_.logsigmoid(logits), l1q, log_nonempty, logits

    def z_nll(self, M, z):
        """Exact negative log-likelihood of the monitoring sets z (B, F) given M."""
        log_w, lq, l1q, log_ne, _ = self._z_params(M)
        zf = z.float().unsqueeze(1)
        ll = (zf * lq + (1 - zf) * l1q).sum(-1)                                       # (B, K)
        return -(torch.logsumexp(log_w + ll, -1) - torch.logsumexp(log_w + log_ne, -1)).mean()

    @torch.no_grad()
    def _monitoring_set(self, M, steps=None):
        log_w, _, _, log_ne, logits = self._z_params(M)
        c = torch.multinomial((log_w + log_ne).softmax(-1), 1).squeeze(-1)
        return self._nonempty(torch.sigmoid(logits[torch.arange(len(M), device=M.device), c])) > 0


class IntensityRegimeCountsLC(IntensityRegimeCounts):
    """IntensityRegimeCounts with the monitoring set from the latent-class model of IntensityPanelTypeCountsLC
    instead of the thinning chain: no stage-1 quantity is generated by a flow and nothing enumerates feature
    subsets, so it scales to any number of features F. M from the size prior; z ~ latent classes given M (exact,
    nonempty); a charting regime c ~ pi(M, z); each monitored feature's extra measurements e_f ~ BetaBinomial(M - 1;
    a_fc, b_fc) independently given c; n_f = (e_f + 1) z_f. p(z | M) and p(e | M, z) are each fitted by their exact
    likelihood and drawn ancestrally. sample() returns (M, r).
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, n_regimes=32, n_z_classes=32, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps, n_regimes=n_regimes)
        self.n_z_classes = int(n_z_classes)
        K = self.n_z_classes
        self.z_net = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                   nn.Linear(64, K * (1 + self.F)))
        self.z_logits = nn.Parameter(2.0 * torch.randn(K, self.F))

    _z_params = IntensityPanelTypeCountsLC._z_params
    z_nll = IntensityPanelTypeCountsLC.z_nll
    _monitoring_set = IntensityPanelTypeCountsLC._monitoring_set
    _nonempty = IntensityPanelTypeCounts._nonempty


class IntensityPanelTypeCountsZI(IntensityPanelTypeCounts):
    """Panel-type counts with the monitoring set implied by the panels, so that the exact likelihood needs no
    inclusion-exclusion over feature subsets and scales to any number of features F. M from the size prior
    (as in IntensityThinningCountFlowBB); a stay class c ~ w(M) out of n_regimes (the latent classes); each of
    the M occasions independently takes an occasion type u ~ rho_c(M) out of n_types (p_uf shared by all stays,
    as in IntensityPanelTypeCounts) and measures b_f ~ Bernoulli(p_uf) over all F features, conditioned on
    measuring something. Nothing is conditioned on a monitoring set: z = {f : n_f > 0} follows from the panels
    (a class whose types never carry f leaves f unmonitored), so
        p(panels | M) = sum_c w_c(M) prod_m sum_u rho_cu(M) prod_f p_uf^b_mf (1 - p_uf)^(1 - b_mf) / (1 - prod_f (1 - p_uf)),
    exact, and drawn ancestrally (a nonempty panel exactly, through its first measured feature) with no
    rejection. n_f = sum_m b_mf; sample() returns (M, r). The inherited thinning and regime networks are unused.
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, n_regimes=32, n_types=32, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps, n_regimes=n_regimes,
                         n_types=n_types)
        self.class_net = nn.Sequential(nn.Linear(1, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_hidden), nn.SiLU(),
                                       nn.Linear(d_hidden, self.n_regimes * (1 + self.n_types)))

    def _class_params(self, M):
        h = self.class_net((2.0 * M.float() / self.max_occasions - 1.0).unsqueeze(-1))
        K = self.n_regimes
        return h[:, :K].log_softmax(-1), h[:, K:].view(-1, K, self.n_types).log_softmax(-1)

    def panel_nll(self, M, panel, valid):
        """Exact negative log-likelihood of the panels (B, L, F) of the valid occasions given M."""
        log_w, log_rho = self._class_params(M)
        lp, l1p = F_.logsigmoid(self.type_logits), F_.logsigmoid(-self.type_logits)
        b = panel.float()
        ll = b @ lp.T + (1 - b) @ l1p.T                                       # (B, L, T)
        ll = ll - torch.log(-torch.expm1(l1p.sum(-1).clamp(max=-1e-6)))       # nonempty panel
        top = ll.amax(-1, keepdim=True)
        occ = torch.log(torch.bmm((ll - top).exp(), log_rho.exp().transpose(1, 2)).clamp(min=1e-300)) + top  # (B, L, K)
        stay = (occ * valid.float().unsqueeze(-1)).sum(1)                     # (B, K)
        return -torch.logsumexp(log_w + stay, -1).mean()

    @torch.no_grad()
    def counts_given_M(self, M):
        log_w, log_rho = self._class_params(M)
        p = torch.sigmoid(self.type_logits)
        L = int(M.max())
        valid = (torch.arange(L, device=M.device)[None] < M[:, None]).float().unsqueeze(-1)
        c = torch.multinomial(log_w.exp(), 1).squeeze(-1)
        u = torch.multinomial(log_rho[torch.arange(len(M), device=M.device), c].exp(), L, replacement=True)
        return (self._nonempty(p[u]) * valid).sum(1)

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.size_logits.device
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        n = torch.cat([self.counts_given_M(M[i:i + 2048]) for i in range(0, batch_size, 2048)])
        self.uncovered_total = 0
        return M, n / M.float().unsqueeze(-1)


class IntensityPanelExtraCountsLC(IntensityPanelTypeCountsLC):
    """Panel-type counts with an explicit monitoring set that scale to any number of features F: the coverage event A
    (every monitored feature measured at least once), whose probability IntensityPanelTypeCounts computes by
    inclusion-exclusion over the subsets of z, holds here by construction. M from the size prior; z ~ the latent
    classes of IntensityPanelTypeCountsLC (exact, nonempty). Each monitored feature's first measurement is set aside;
    the rest of the record, the extra panels x_m = b_m minus the features first measured at occasion m (m = 2..M;
    occasion 1's is always empty), is modelled as in IntensityPanelTypeCounts: a charting regime c ~ pi(M, z), each
    of the M - 1 extra panels independently takes an occasion type u ~ rho_c(M, z) and measures x_f ~ Bernoulli(p_uf),
    f in z (an extra panel may be empty: a later occasion's is when it holds only first measurements). So
        p(x | M, z) = sum_c pi_c prod_{m=2..M} sum_u rho_cu prod_{f in z} p_uf^x_mf (1 - p_uf)^(1 - x_mf),
    exact with no normalizer; n_f = z_f + sum_m x_mf <= M, and features charted together share their extra panels, so
    their counts agree within a stay. Drawn ancestrally with no rejection; sample() returns (M, r).
    """

    @staticmethod
    def extra_panels(panel, valid):
        """The extra panels (B, L - 1, F) of occasions 2..L and their validity: each panel minus the features
        measured there for the first time."""
        b = panel & valid.unsqueeze(-1)
        first = b & (b.long().cumsum(1) == 1)
        return (b & ~first)[:, 1:], valid[:, 1:]

    def panel_nll(self, M, z, panel, valid):
        """Exact negative log-likelihood of the extra panels of the record's panels (B, L, F) given (M, z)."""
        x, v = self.extra_panels(panel, valid)
        log_pi, log_rho = self._panel_params(M, z)
        lp, l1p = F_.logsigmoid(self.type_logits), F_.logsigmoid(-self.type_logits)
        xf = x.to(lp.dtype)
        ll = xf @ lp.T + ((1 - xf) * z.unsqueeze(1)) @ l1p.T                    # (B, L - 1, T)
        occ = torch.logsumexp(log_rho.unsqueeze(2) + ll.unsqueeze(1), -1)     # (B, K, L - 1)
        stay = (occ * v.float().unsqueeze(1)).sum(-1)                         # (B, K)
        return -torch.logsumexp(log_pi + stay, -1).mean()

    @torch.no_grad()
    def counts_given(self, M, z, max_tries=None):
        """Ancestral draw of the counts n (B, F) given (M, z): the first measurements plus the M - 1 extra panels."""
        log_pi, log_rho = self._panel_params(M, z)
        p = torch.sigmoid(self.type_logits)
        S = max(int(M.max()) - 1, 1)
        valid = (torch.arange(1, S + 1, device=M.device)[None] < M[:, None]).float().unsqueeze(-1)  # occasion j + 1 <= M
        c = torch.multinomial(log_pi.exp(), 1).squeeze(-1)
        u = torch.multinomial(log_rho[torch.arange(len(M), device=M.device), c].exp(), S, replacement=True)  # (B, S)
        x = (torch.rand(len(M), S, self.F, device=M.device) < p[u] * z.unsqueeze(1)).float()
        self.uncovered = 0
        return z.float() + (x * valid).sum(1)


def _code_of(g, exact, edges):
    """Code of each value g (minutes) in a codebook of exact values and intervals [edges[b], edges[b+1])."""
    hit = g.unsqueeze(-1) == exact
    bucket = (torch.bucketize(g, edges, right=True) - 1).clamp(0, len(edges) - 2)
    return torch.where(hit.any(-1), hit.float().argmax(-1), len(exact) + bucket)


def _value_of(c, exact, edges):
    """A value for each code: the exact value, or uniform within the interval."""
    n_exact, n_buckets = len(exact), len(edges) - 1
    b = (c - n_exact).clamp(0, n_buckets - 1)
    lo, hi = edges[b], edges[b + 1]
    within = lo + (torch.rand(c.shape, device=c.device) * (hi - lo).float()).long()
    return torch.where(c < n_exact, exact[c.clamp(max=n_exact - 1)], within)


class IntensityThinningCountFlowBBSpan(IntensityThinningCountFlowBB):
    """IntensityThinningCountFlowBB that also draws how long the stay is observed:
    the minutes from its last occasion to the end of the window, as a code of its
    own codebook (the commonest values in the training data exact, log-spaced
    intervals for the rest), from a categorical given (M, r). The stage then fixes
    how many occasions, how often each feature and over how long; sample() returns
    (M, r, span), span the last occasion's minute / (seq_length - 1), which the
    occasion-token panel head takes as a condition (not imposed).
    """

    def __init__(self, feature_size, max_occasions, d_hidden=256, d_model=128, n_layer=3, n_heads=4,
                 dropout=0.1, thin_steps=None, seq_length=1440, span_exact=32, span_buckets=16, **kwargs):
        super().__init__(feature_size, max_occasions, d_hidden=d_hidden, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads, dropout=dropout, thin_steps=thin_steps)
        self.seq_length = int(seq_length)
        self.register_buffer("span_exact", torch.zeros(int(span_exact), dtype=torch.long))
        self.register_buffer("span_edges", torch.zeros(int(span_buckets) + 1, dtype=torch.long))
        self.span_net = _mlp(1 + self.F, d_hidden, int(span_exact) + int(span_buckets), n_hidden=2)

    @torch.no_grad()
    def fit_span_codebook(self, end):
        """end: minutes from each training stay's last occasion to the end of the window (>= 1)."""
        values, counts = torch.unique(end, return_counts=True)
        self.span_exact.copy_(values[counts.argsort(descending=True)[:len(self.span_exact)]].to(self.span_exact))
        edges = torch.logspace(0, np.log10(self.seq_length + 1), len(self.span_edges)).round().long()
        edges[0], edges[-1] = 1, self.seq_length + 1
        self.span_edges.copy_(torch.cummax(edges, 0).values.to(self.span_edges))

    def _span_logits(self, M, r):
        return self.span_net(torch.cat([(2.0 * M.float() / self.max_occasions - 1.0).unsqueeze(-1), 2.0 * r - 1.0], -1))

    def span_loss(self, M, r, end):
        return F_.cross_entropy(self._span_logits(M, r), _code_of(end, self.span_exact, self.span_edges))

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        M, r = super().sample(batch_size, steps=steps)
        code = torch.multinomial(self._span_logits(M, r).softmax(-1), 1).squeeze(-1)
        end = _value_of(code, self.span_exact, self.span_edges)
        last = torch.maximum(self.seq_length - end, M - 1)          # room for M distinct minutes
        return M, r, last.float() / (self.seq_length - 1)


class IntensityRegime(IntensityThinningCountFlowBBSpan):
    """First stage as the observation regime of a stay: how many occasions (M, the
    size prior), which features are monitored at all (the monitoring set z, thinned
    over features as in IntensityMonitorFlow) and over how long (the span, a
    categorical over its codebook given (M, z)). How often each monitored feature
    is measured is left to the occasion tokens, whose panels sum to the counts.
    sample() returns (M, r = 0, span, [has_r = 0, 2z - 1]) for OccasionTokenFlow's
    regime condition; r stays an optional control there. With with_span False the
    stage is (M, z) only and sample() returns (M, r = 0, [has_r = 0, 2z - 1]).
    """

    with_span = True

    def _span_logits(self, M, z):
        return self.span_net(torch.cat([(2.0 * M.float() / self.max_occasions - 1.0).unsqueeze(-1), 2.0 * z - 1.0], -1))

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.size_logits.device
        steps = self.thin_steps or int(steps)
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        z = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):                       # a stay always measures something
            idx = todo.nonzero(as_tuple=True)[0]
            z[idx] = self._monitoring_set(M[idx], int(steps)).float()
            todo[idx] = z[idx].sum(-1) == 0
            if not todo.any():
                break
        tail = torch.cat([torch.zeros(batch_size, 1, device=device), 2.0 * z - 1.0], -1)
        if not self.with_span:
            return M, torch.zeros_like(z), tail
        code = torch.multinomial(self._span_logits(M, z).softmax(-1), 1).squeeze(-1)
        last = torch.maximum(self.seq_length - _value_of(code, self.span_exact, self.span_edges), M - 1)
        return M, torch.zeros_like(z), last.float() / (self.seq_length - 1), tail


INTENSITY_HEADS = {
    "flow": IntensityFlow,
    "spike_slab": IntensityFlowSpikeSlab,
    "count_head": IntensityFlowCountHead,
    "thin": IntensityThinFlow,
    "presence": IntensityPresenceFlow,
    "monitor": IntensityMonitorFlow,
    "thinning": IntensityThinningCountFlow,
    "thinning_bb": IntensityThinningCountFlowBB,
    "thinning_bbmix": IntensityThinningCountFlowBBMix,
    "thinning_bb_span": IntensityThinningCountFlowBBSpan,
    "regime": IntensityRegime,
    "regime_counts": IntensityRegimeCounts,
    "regime_factor_counts": IntensityRegimeFactorCounts,
    "panel_type_counts": IntensityPanelTypeCounts,
    "panel_type_counts_lc": IntensityPanelTypeCountsLC,
    "panel_type_counts_zi": IntensityPanelTypeCountsZI,
    "regime_counts_lc": IntensityRegimeCountsLC,
    "panel_extra_counts_lc": IntensityPanelExtraCountsLC,
}


# ---------------------------------------------------------------------------
# 1b. OccasionTimeFlow — sorted tau
# ---------------------------------------------------------------------------

class OccasionTimeFlow(nn.Module):
    """Set flow over M_max occasion times, conditioned on (M, r).

    The noise-to-target coupling sorts both sides, so the velocity always points
    at the target (the same monotone-transport trick the event-wise TimeFlow
    needed, but here it is a plain 1-D sort: no per-feature buckets).
    """

    def __init__(self, feature_size, max_occasions, d_model=128, n_layer=4,
                 n_heads=4, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.d_model = int(d_model)
        self.tau_proj = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.slot_embed = nn.Embedding(self.max_occasions, d_model)
        self.t_embed = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.cond_embed = _mlp(1 + self.F, d_model, d_model, n_hidden=2)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def velocity(self, z, t, cond, valid):
        B, Mm = z.shape
        slots = torch.arange(Mm, device=z.device).unsqueeze(0).expand(B, -1)
        h = (self.tau_proj(z.unsqueeze(-1))
             + self.slot_embed(slots)
             + self.t_embed(t.view(B, 1, 1)).expand(-1, Mm, -1)
             + self.cond_embed(cond).unsqueeze(1))
        h = self.encoder(h, src_key_padding_mask=~valid)
        return self.head(h).squeeze(-1) * valid.float()

    def _train_loss(self, tau, valid, M, r, cond):
        B, Mm = tau.shape
        device = tau.device
        x1 = 2.0 * tau - 1.0
        z0 = torch.randn_like(x1)
        # sort both sides with padding pushed to the end
        big = 1e6
        key0 = z0 + (~valid).float() * big
        key1 = x1 + (~valid).float() * big
        z0 = torch.gather(z0, 1, key0.argsort(dim=1))
        x1 = torch.gather(x1, 1, key1.argsort(dim=1))
        valid_s = torch.gather(valid, 1, key1.argsort(dim=1))

        t = sample_flow_t((B,), device)
        zt = (1 - t).unsqueeze(-1) * z0 + t.unsqueeze(-1) * x1
        v = self.velocity(zt, t, cond, valid_s)
        err = (v - (x1 - z0)) ** 2 * valid_s.float()
        return err.sum() / valid_s.float().sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, M, r, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        z = torch.randn(B, Mm, device=device)
        z = torch.gather(z, 1, (z + (~valid).float() * 1e6).argsort(dim=1))
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            z = z + self.velocity(z, t, cond, valid) * dt
        tau = ((z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, _ = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        return tau, valid


# ---------------------------------------------------------------------------
# 1b+2 joint variant — Time and Panel refined together instead of Time-then-
# Panel-conditioned-on-final-tau.
# ---------------------------------------------------------------------------

class OccasionTimeMaskFlow(nn.Module):
    """Joint (tau, panel) generator: one shared Transformer backbone, two
    velocity heads, both conditioned on each other's *current* noisy state at
    every refinement step.

    The split OccasionTimeFlow -> PanelHead pipeline imposes an ordering
    (panel only ever sees tau after the time ODE has fully finished). tau and
    panel are mutually informative in the data (small but nonzero panel<->
    time mutual information per docs/cooccurrence_architectures.md's C2), and
    there is no real circular-dependency problem in refining them jointly:
    within one flow step, both branches' current states are visible to a
    single attention pass, so tau's velocity can use panel's current state
    and vice versa. "tau depends on panel" and "panel depends on tau" both
    hold -- they refer to different infinitesimal steps of one joint ODE, not
    a chicken-and-egg cycle.

    ``panel`` is discrete ({0,1}^F); a full discrete/categorical flow for it
    is out of scope here, so it is relaxed the way the original
    cooccurrence_design.md PatternFlow proposal did: b in {0,1} -> s in
    {-1,+1}, rectified flow on s, sign(s) at the end of the ODE. This is an
    experimental first-cut implementation, not a citation-backed method --
    validate against scripts/diag_cooccurrence.py before trusting it.
    """

    def __init__(self, feature_size, max_occasions, d_model=128, n_layer=4,
                 n_heads=4, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.d_model = int(d_model)

        self.tau_proj = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.panel_proj = _mlp(self.F, d_model, d_model, n_hidden=1)
        self.slot_embed = nn.Embedding(self.max_occasions, d_model)
        self.t_embed = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.cond_embed = _mlp(1 + self.F, d_model, d_model, n_hidden=2)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.tau_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.panel_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.F))

    def velocities(self, tau_z, panel_z, t, cond, valid):
        B, Mm = tau_z.shape
        slots = torch.arange(Mm, device=tau_z.device).unsqueeze(0).expand(B, -1)
        h = (self.tau_proj(tau_z.unsqueeze(-1))
             + self.panel_proj(panel_z)
             + self.slot_embed(slots)
             + self.t_embed(t.view(B, 1, 1)).expand(-1, Mm, -1)
             + self.cond_embed(cond).unsqueeze(1))
        h = self.encoder(h, src_key_padding_mask=~valid)
        v_tau = self.tau_head(h).squeeze(-1) * valid.float()
        v_panel = self.panel_head(h) * valid.float().unsqueeze(-1)
        return v_tau, v_panel

    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        device = tau.device

        x1_tau = 2.0 * tau - 1.0
        z0_tau = torch.randn_like(x1_tau)
        big = 1e6
        key0 = z0_tau + (~valid).float() * big
        key1 = x1_tau + (~valid).float() * big
        perm0 = key0.argsort(dim=1)
        perm1 = key1.argsort(dim=1)
        z0_tau = torch.gather(z0_tau, 1, perm0)
        x1_tau = torch.gather(x1_tau, 1, perm1)
        valid_s = torch.gather(valid, 1, perm1)

        # panel target follows x1_tau's permutation (grid_to_occasions already
        # indexes tau/panel by real time-rank, so perm1 keeps them paired);
        # panel's noise follows the *tau-noise* permutation perm0, which is
        # what keeps "slot m" referring to the same synthetic unit in both
        # branches throughout training.
        x1_panel = 2.0 * panel.float() - 1.0
        x1_panel = torch.gather(x1_panel, 1, perm1.unsqueeze(-1).expand(-1, -1, self.F))
        z0_panel = torch.randn_like(x1_panel)
        z0_panel = torch.gather(z0_panel, 1, perm0.unsqueeze(-1).expand(-1, -1, self.F))

        t = sample_flow_t((B,), device)
        zt_tau = (1 - t).unsqueeze(-1) * z0_tau + t.unsqueeze(-1) * x1_tau
        zt_panel = (1 - t).view(B, 1, 1) * z0_panel + t.view(B, 1, 1) * x1_panel

        v_tau, v_panel = self.velocities(zt_tau, zt_panel, t, cond, valid_s)

        err_tau = (v_tau - (x1_tau - z0_tau)) ** 2 * valid_s.float()
        err_panel = (v_panel - (x1_panel - z0_panel)) ** 2 * valid_s.float().unsqueeze(-1)
        denom = valid_s.float().sum().clamp(min=1.0)
        return err_tau.sum() / denom + err_panel.sum() / (denom * self.F)

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)

        tau_z = torch.randn(B, Mm, device=device)
        tau_z = torch.gather(tau_z, 1, (tau_z + (~valid).float() * 1e6).argsort(dim=1))
        panel_z = torch.randn(B, Mm, self.F, device=device)

        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            v_tau, v_panel = self.velocities(tau_z, panel_z, t, cond, valid)
            tau_z = tau_z + v_tau * dt
            panel_z = panel_z + v_panel * dt

        tau = ((tau_z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, order = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        # re-pair panel_z with the post-sort slot order so "slot m" keeps
        # referring to the same occasion after tau's monotonicity cleanup.
        panel_z = torch.gather(panel_z, 1, order.unsqueeze(-1).expand(-1, -1, self.F))
        panel = (panel_z > 0) & valid.unsqueeze(-1)

        # an occasion exists because something was measured: force a feature on
        empty = valid & ~panel.any(-1)
        if empty.any():
            best = panel_z.argmax(-1)
            fix = torch.zeros_like(panel)
            fix.scatter_(-1, best.unsqueeze(-1), True)
            panel = torch.where(empty.unsqueeze(-1), fix, panel)

        return tau, panel, valid


class OccasionTimeMaskBudgetFlow(OccasionTimeMaskFlow):
    """Joint (tau, panel) flow on a measurement-budget-preserving path: the
    panels hold exactly the conditioned per-feature counts n_f = M * r_f at
    every point of the path, not only in expectation as OccasionTimeMaskFlow's
    soft conditioning gives.

    The source is the budget-matched null pattern: each feature's n_f
    measurements scattered over uniformly random occasions, i.e. monitoring
    with the right amount of every measurement but no co-observation
    structure, which the flow then learns. Each panel column over the M
    occasions is relaxed to the hypersimplex {x in [0,1]^M : sum_m x_m = n_f},
    whose vertices are exactly the binary columns with n_f ones, and the path
    is the straight line from the source column to the data column, so every
    point of it stays in the hypersimplex. The panel head predicts the end
    point as logits, mapped into the hypersimplex by a per-column shift
    lambda_f (sum_m sigmoid(logit + lambda_f) = n_f, by bisection), and is
    trained with BCE. The shifted prediction and the target have the same column sum, so
    the gradient through lambda_f vanishes: lambda_f is computed without grad
    and the gradient is still exact. Sampling steps
    x <- x + h / (1 - t) * (x1_hat - x), a convex combination, so the column
    sums stay n_f throughout and the last step lands on x1_hat, which is
    rounded by keeping each column's n_f largest entries. An occasion left
    empty takes one feature from an occasion holding two or more (the move
    that loses the least predicted mass), which keeps the column sums. The
    time branch is unchanged; occasions rounded to the same minute are pushed
    apart (real occasions are distinct minutes by construction), so none is
    merged on export.
    """

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_layer=4,
                 n_heads=4, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads)
        self.seq_length = int(seq_length)

    @staticmethod
    def _random_hot(n, valid):
        """Uniformly random columns with n_f ones among the valid occasions."""
        keys = torch.rand(*valid.shape, n.shape[-1], device=valid.device)
        keys = keys.masked_fill(~valid.unsqueeze(-1), 2.0)
        return (keys.argsort(1).argsort(1) < n.unsqueeze(1)).float()

    @staticmethod
    def _shift(logits, n, valid, iters=50):
        """lambda_f with sum over the valid occasions of sigmoid(logits + lambda_f) = n_f."""
        live = valid.unsqueeze(-1).float()
        logits = logits.clamp(-30.0, 30.0)
        lo, hi = torch.full_like(n, -60.0), torch.full_like(n, 60.0)
        for _ in range(iters):
            mid = (lo + hi) / 2
            over = (torch.sigmoid(logits + mid.unsqueeze(1)) * live).sum(1) > n
            hi, lo = torch.where(over, mid, hi), torch.where(over, lo, mid)
        return (lo + hi) / 2

    def _endpoint(self, logits, n, valid):
        """Predicted end point in the hypersimplex; columns with n_f in {0, M} are exact."""
        x = torch.sigmoid(logits.clamp(-30.0, 30.0) + self._shift(logits, n, valid).unsqueeze(1))
        M = valid.sum(1, keepdim=True).float()
        x = torch.where((n == 0).unsqueeze(1), torch.zeros_like(x), x)
        x = torch.where((n == M).unsqueeze(1), torch.ones_like(x), x)
        return x * valid.unsqueeze(-1).float()

    @staticmethod
    def _round(x, n, valid):
        """Binary panel closest to x with column sums exactly n and no empty occasion."""
        live = valid.unsqueeze(-1)
        rank = x.masked_fill(~live, -1.0).argsort(1, descending=True).argsort(1)
        panel = (rank < n.unsqueeze(1)) & live
        for _ in range(panel.shape[1]):
            empty = valid & ~panel.any(-1)
            rows = empty.any(1).nonzero(as_tuple=True)[0]
            if not len(rows):
                break
            m = empty[rows].float().argmax(1)                       # first empty occasion
            gain = x[rows, m]                                       # (k, F)
            donor = panel[rows] & (panel[rows].sum(-1, keepdim=True) >= 2)
            cost = (x[rows] - gain.unsqueeze(1)).masked_fill(~donor, float("inf")).flatten(1)
            best = cost.argmin(1)
            d, f = best // x.shape[-1], best % x.shape[-1]
            ok = torch.isfinite(cost.min(1).values)
            panel[rows[ok], d[ok], f[ok]] = False
            # counts with sum_f n_f < M cannot cover every occasion: switch the best feature on
            panel[rows, m, torch.where(ok, f, gain.argmax(-1))] = True
        return panel

    def _separate(self, tau, valid):
        """Push occasions rounded to the same minute apart, keeping their order and the window."""
        T = self.seq_length - 1
        idx = torch.arange(tau.shape[1], device=tau.device, dtype=tau.dtype)
        lift = torch.cummax(torch.round(tau * T) - idx, dim=1).values
        lift = torch.minimum(lift, T + 1 - valid.sum(1, keepdim=True).to(tau.dtype))
        return torch.where(valid, (lift + idx) / T, tau)

    def _train_loss(self, tau, panel, valid, cond):
        B = tau.shape[0]
        x1_tau = 2.0 * tau - 1.0
        z0_tau = torch.randn_like(x1_tau)
        perm0 = (z0_tau + (~valid).float() * 1e6).argsort(dim=1)
        perm1 = (x1_tau + (~valid).float() * 1e6).argsort(dim=1)
        z0_tau, x1_tau = z0_tau.gather(1, perm0), x1_tau.gather(1, perm1)
        valid_s = valid.gather(1, perm1)
        x1 = panel.float().gather(1, perm1.unsqueeze(-1).expand(-1, -1, self.F))
        n = x1.sum(1)
        x0 = self._random_hot(n, valid_s)

        t = sample_flow_t((B,), tau.device)
        zt_tau = (1 - t).unsqueeze(-1) * z0_tau + t.unsqueeze(-1) * x1_tau
        zt = (1 - t).view(B, 1, 1) * x0 + t.view(B, 1, 1) * x1
        v_tau, logits = self.velocities(zt_tau, zt, t, cond, valid_s)

        err_tau = (v_tau - (x1_tau - z0_tau)) ** 2 * valid_s.float()
        with torch.no_grad():
            lam = self._shift(logits, n, valid_s)
        free = valid_s.unsqueeze(-1) & ((n > 0) & (n < valid_s.sum(1, keepdim=True))).unsqueeze(1)
        bce = F_.binary_cross_entropy_with_logits(logits.clamp(-30.0, 30.0) + lam.unsqueeze(1), x1,
                                                  reduction="none")
        return (err_tau.sum() / valid_s.float().sum().clamp(min=1.0)
                + (bce * free).sum() / free.sum().clamp(min=1))

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        n = torch.round((cond[:, 1:] + 1.0) * 0.5 * M.float().unsqueeze(-1))

        tau_z = torch.randn(B, Mm, device=device)
        tau_z = torch.gather(tau_z, 1, (tau_z + (~valid).float() * 1e6).argsort(dim=1))
        x = self._random_hot(n, valid)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            v_tau, logits = self.velocities(tau_z, x, t, cond, valid)
            tau_z = tau_z + v_tau * dt
            x = x + dt / (1.0 - i / steps) * (self._endpoint(logits, n, valid) - x)

        tau = ((tau_z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, order = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        x = torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, self.F))
        return self._separate(tau, valid), self._round(x, n, valid), valid



class OccasionTimeMaskFlowRounded(OccasionTimeMaskFlow):
    """OccasionTimeMaskFlow (same weights, same soft conditioning and ODE)
    decoded to exactly the conditioned per-feature counts n_f = M * r_f:
    instead of sign(panel_z), each panel column keeps its n_f highest scores,
    an occasion left empty takes one feature from an occasion holding two or
    more, and occasions rounded to the same minute are pushed apart, as
    OccasionTimeMaskBudgetFlow decodes."""

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_layer=4,
                 n_heads=4, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads)
        self.seq_length = int(seq_length)

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)

        tau_z = torch.randn(B, Mm, device=device)
        tau_z = torch.gather(tau_z, 1, (tau_z + (~valid).float() * 1e6).argsort(dim=1))
        panel_z = torch.randn(B, Mm, self.F, device=device)

        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            v_tau, v_panel = self.velocities(tau_z, panel_z, t, cond, valid)
            tau_z = tau_z + v_tau * dt
            panel_z = panel_z + v_panel * dt

        tau = ((tau_z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, order = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        panel_z = torch.gather(panel_z, 1, order.unsqueeze(-1).expand(-1, -1, self.F))
        n = torch.round((cond[:, 1:] + 1.0) * 0.5 * M.float().unsqueeze(-1))
        panel = OccasionTimeMaskBudgetFlow._round(torch.sigmoid(panel_z), n, valid)
        return OccasionTimeMaskBudgetFlow._separate(self, tau, valid), panel, valid


class OccasionTimeMaskBudgetGaussFlow(OccasionTimeMaskFlow):
    """OccasionTimeMaskFlow restricted to the measurement-budget subspace:
    every point of the path has exactly the conditioned per-feature counts
    n_f = M * r_f as its column totals, and so do the decoded panels.

    Panels keep the {-1, +1} relaxation of OccasionTimeMaskFlow, so a column
    with n_f measurements over M occasions sums to 2 n_f - M. The source is
    Gaussian noise on that affine subspace: the budget-consistent level
    2 n_f / M - 1 plus standard Gaussian noise with its column mean removed.
    The straight path to the data keeps every column sum, the conditional
    velocity x1 - x0 has zero column sums and therefore so does the marginal
    velocity; the network's panel velocity is projected onto zero column sums
    (which can only reduce its error), so the ODE keeps the budget exactly at
    every step. The source is continuous, so a deterministic flow can reach
    every pattern (a source of random binary patterns cannot: one starting
    point cannot be split over several targets). The end point is decoded
    like OccasionTimeMaskFlowRounded: each column keeps its n_f largest
    entries, an empty occasion takes a feature from one holding two or more,
    and occasions on the same minute are pushed apart.
    """

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_layer=4,
                 n_heads=4, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads)
        self.seq_length = int(seq_length)

    @staticmethod
    def _center(z, valid):
        """Remove each column's mean over the valid occasions (zero column sums); zero elsewhere."""
        live = valid.unsqueeze(-1).float()
        mean = (z * live).sum(1, keepdim=True) / live.sum(1, keepdim=True).clamp(min=1.0)
        return (z - mean) * live

    def _train_loss(self, tau, panel, valid, cond):
        B = tau.shape[0]
        x1_tau = 2.0 * tau - 1.0
        z0_tau = torch.randn_like(x1_tau)
        perm0 = (z0_tau + (~valid).float() * 1e6).argsort(dim=1)
        perm1 = (x1_tau + (~valid).float() * 1e6).argsort(dim=1)
        z0_tau, x1_tau = z0_tau.gather(1, perm0), x1_tau.gather(1, perm1)
        valid_s = valid.gather(1, perm1)
        live = valid_s.unsqueeze(-1).float()
        x1_panel = (2.0 * panel.float() - 1.0).gather(1, perm1.unsqueeze(-1).expand(-1, -1, self.F)) * live
        level = x1_panel.sum(1, keepdim=True) / live.sum(1, keepdim=True).clamp(min=1.0)
        z0_panel = torch.randn_like(x1_panel).gather(1, perm0.unsqueeze(-1).expand(-1, -1, self.F))
        z0_panel = level * live + self._center(z0_panel, valid_s)

        t = sample_flow_t((B,), tau.device)
        zt_tau = (1 - t).unsqueeze(-1) * z0_tau + t.unsqueeze(-1) * x1_tau
        zt_panel = (1 - t).view(B, 1, 1) * z0_panel + t.view(B, 1, 1) * x1_panel
        v_tau, v_panel = self.velocities(zt_tau, zt_panel, t, cond, valid_s)
        v_panel = self._center(v_panel, valid_s)

        err_tau = (v_tau - (x1_tau - z0_tau)) ** 2 * valid_s.float()
        err_panel = (v_panel - (x1_panel - z0_panel)) ** 2 * live
        denom = valid_s.float().sum().clamp(min=1.0)
        return err_tau.sum() / denom + err_panel.sum() / (denom * self.F)

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        n = torch.round((cond[:, 1:] + 1.0) * 0.5 * M.float().unsqueeze(-1))
        level = (2.0 * n / M.float().unsqueeze(-1) - 1.0).unsqueeze(1)

        tau_z = torch.randn(B, Mm, device=device)
        tau_z = torch.gather(tau_z, 1, (tau_z + (~valid).float() * 1e6).argsort(dim=1))
        panel_z = level * valid.unsqueeze(-1).float() + self._center(
            torch.randn(B, Mm, self.F, device=device), valid)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            v_tau, v_panel = self.velocities(tau_z, panel_z, t, cond, valid)
            tau_z = tau_z + v_tau * dt
            panel_z = panel_z + self._center(v_panel, valid) * dt

        tau = ((tau_z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, order = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        panel_z = torch.gather(panel_z, 1, order.unsqueeze(-1).expand(-1, -1, self.F))
        panel = OccasionTimeMaskBudgetFlow._round(torch.sigmoid(panel_z), n, valid)
        return OccasionTimeMaskBudgetFlow._separate(self, tau, valid), panel, valid


class OccasionTimeMaskThinFlow(OccasionTimeMaskFlow):
    """Joint (tau, panel) generator with no continuous relaxation of the panels:
    the panels follow the thinning path of the measurements, the occasion times
    OccasionTimeMaskFlow's sorted straight path at the same t, and one
    Transformer sees both states.

    Each measurement (a 1 in the panel B) is kept with probability t,
    B_t = B * Bernoulli(t), so B_0 is empty and B_1 the data. Forward in time,
    feature f has U_f = n_f - sum_m B_t[m, f] measurements still to place,
    known from the conditioned counts n_f = M * r_f; over a step of length h,
    Binomial(U_f, h / (1 - t)) of them are born (the exact bridge), placed in
    the empty cells of column f without replacement with probabilities from the
    network's posterior that the cell holds a measurement (binary cross-entropy
    on the empty cells). The last step places all that remain, so every column
    ends with exactly n_f measurements. An occasion left empty takes one feature
    from an occasion holding two or more, and occasions rounded to the same
    minute are pushed apart, as OccasionTimeMaskBudgetFlow decodes.

    restarts > 0 adds restart sampling on the same path: the finished state is
    taken back to t = restart_t by the forward process itself (each measurement
    kept with probability restart_t, the times mixed with fresh sorted noise as
    on the straight path) and run forward again over restart_steps steps. The
    births refill exactly what was removed, so the counts stay exact; with most
    of the record present, a removed measurement is placed again given the rest.
    """

    restarts, restart_t, restart_steps = 0, 0.75, 25

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_layer=4,
                 n_heads=4, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, n_layer=n_layer,
                         n_heads=n_heads)
        self.seq_length = int(seq_length)

    def _births(self, tau_z, panel, t, cond, valid, n, h, remaining):
        """One step of length h at time t: the times along their velocity, and
        Binomial(U_f, 1 / remaining) births per column, placed without replacement
        in proportion to the posterior of each empty cell (Gumbel top-k)."""
        v_tau, logits = self.velocities(tau_z, panel.float(), t, cond, valid)
        tau_z = tau_z + v_tau * h
        left = (n - panel.sum(1)).clamp(min=0)
        born = torch.distributions.Binomial(total_count=left.float(), probs=torch.full_like(
            left, 1.0 / remaining, dtype=torch.float)).sample().long()
        free = valid.unsqueeze(-1) & ~panel
        gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-20, 1.0)))
        keys = (F_.logsigmoid(logits) + gumbel).masked_fill(~free, float("-inf"))
        panel = panel | ((keys.argsort(1, descending=True).argsort(1) < born.unsqueeze(1)) & free)
        return tau_z, panel, logits

    def _train_loss(self, tau, panel, valid, cond):
        B = tau.shape[0]
        x1_tau = 2.0 * tau - 1.0
        z0_tau = torch.randn_like(x1_tau)
        perm0 = (z0_tau + (~valid).float() * 1e6).argsort(dim=1)
        perm1 = (x1_tau + (~valid).float() * 1e6).argsort(dim=1)
        z0_tau, x1_tau = z0_tau.gather(1, perm0), x1_tau.gather(1, perm1)
        valid_s = valid.gather(1, perm1)
        x1 = panel.gather(1, perm1.unsqueeze(-1).expand(-1, -1, self.F)) & valid_s.unsqueeze(-1)

        t = sample_flow_t((B,), tau.device)
        kept = x1 & (torch.rand(x1.shape, device=tau.device) < t.view(B, 1, 1))
        zt_tau = (1 - t).unsqueeze(-1) * z0_tau + t.unsqueeze(-1) * x1_tau
        v_tau, logits = self.velocities(zt_tau, kept.float(), t, cond, valid_s)

        err_tau = (v_tau - (x1_tau - z0_tau)) ** 2 * valid_s.float()
        empty = valid_s.unsqueeze(-1) & ~kept
        bce = F_.binary_cross_entropy_with_logits(logits, x1.float(), reduction="none")
        return (err_tau.sum() / valid_s.float().sum().clamp(min=1.0)
                + (bce * empty).sum() / empty.sum().clamp(min=1))

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        n = torch.round((cond[:, 1:] + 1.0) * 0.5 * M.float().unsqueeze(-1)).long()

        tau_z = torch.randn(B, Mm, device=device)
        tau_z = torch.gather(tau_z, 1, (tau_z + (~valid).float() * 1e6).argsort(dim=1))
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            tau_z, panel, logits = self._births(tau_z, panel, t, cond, valid, n, 1.0 / steps, steps - i)
        tr, K = float(self.restart_t), int(self.restart_steps)
        for _ in range(int(self.restarts)):
            order = (tau_z + (~valid).float() * 1e6).argsort(dim=1)
            tau_z = tau_z.gather(1, order)
            panel = panel.gather(1, order.unsqueeze(-1).expand(-1, -1, self.F))
            z0 = torch.randn(B, Mm, device=device)
            z0 = torch.gather(z0, 1, (z0 + (~valid).float() * 1e6).argsort(dim=1))
            tau_z = (1 - tr) * z0 + tr * tau_z
            panel = panel & (torch.rand(panel.shape, device=device) < tr)
            for j in range(K):
                t = torch.full((B,), tr + (1 - tr) * j / K, device=device)
                tau_z, panel, logits = self._births(tau_z, panel, t, cond, valid, n, (1 - tr) / K, K - j)

        tau = ((tau_z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, order = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        idx = order.unsqueeze(-1).expand(-1, -1, self.F)
        score = panel.gather(1, idx).float() + 1e-3 * torch.sigmoid(logits).gather(1, idx)
        panel = OccasionTimeMaskBudgetFlow._round(score, n.float(), valid)
        return OccasionTimeMaskBudgetFlow._separate(self, tau, valid), panel, valid


class OccasionTimeMaskThinFlowNB(OccasionTimeMaskThinFlow):
    """OccasionTimeMaskThinFlow with the panel posterior as a categorical over the
    empty cells of each column: where the next measurement of feature f is born.
    On the exact bridge every unborn measurement is equally likely to be born
    next, so the target is uniform over the column's unborn cells (cross-entropy).
    The sampler draws the Binomial number of births per column from this
    categorical without replacement, as before. Independent per-cell
    probabilities (binary cross-entropy) cannot say "exactly k of these cells":
    with one measurement left and one cell that must take it, their mass on the
    other empty cells still adds up, and a share of births lands there.
    """

    def _train_loss(self, tau, panel, valid, cond):
        B = tau.shape[0]
        x1_tau = 2.0 * tau - 1.0
        z0_tau = torch.randn_like(x1_tau)
        perm0 = (z0_tau + (~valid).float() * 1e6).argsort(dim=1)
        perm1 = (x1_tau + (~valid).float() * 1e6).argsort(dim=1)
        z0_tau, x1_tau = z0_tau.gather(1, perm0), x1_tau.gather(1, perm1)
        valid_s = valid.gather(1, perm1)
        x1 = panel.gather(1, perm1.unsqueeze(-1).expand(-1, -1, self.F)) & valid_s.unsqueeze(-1)

        t = sample_flow_t((B,), tau.device)
        kept = x1 & (torch.rand(x1.shape, device=tau.device) < t.view(B, 1, 1))
        zt_tau = (1 - t).unsqueeze(-1) * z0_tau + t.unsqueeze(-1) * x1_tau
        v_tau, logits = self.velocities(zt_tau, kept.float(), t, cond, valid_s)

        err_tau = (v_tau - (x1_tau - z0_tau)) ** 2 * valid_s.float()
        free = valid_s.unsqueeze(-1) & ~kept
        unborn = x1 & ~kept
        logq = logits.masked_fill(~free, float("-inf")).log_softmax(1)
        n_unborn = unborn.sum(1)
        ce = -(logq.masked_fill(~unborn, 0.0)).sum(1) / n_unborn.clamp(min=1)
        has = n_unborn > 0
        return (err_tau.sum() / valid_s.float().sum().clamp(min=1.0)
                + ce[has].sum() / has.sum().clamp(min=1))

    def _births(self, tau_z, panel, t, cond, valid, n, h, remaining):
        v_tau, logits = self.velocities(tau_z, panel.float(), t, cond, valid)
        tau_z = tau_z + v_tau * h
        left = (n - panel.sum(1)).clamp(min=0)
        born = torch.distributions.Binomial(total_count=left.float(), probs=torch.full_like(
            left, 1.0 / remaining, dtype=torch.float)).sample().long()
        free = valid.unsqueeze(-1) & ~panel
        gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-20, 1.0)))
        keys = (logits + gumbel).masked_fill(~free, float("-inf"))
        panel = panel | ((keys.argsort(1, descending=True).argsort(1) < born.unsqueeze(1)) & free)
        return tau_z, panel, logits


class OccasionGapCodeFlow(nn.Module):
    """Prototype: PatternFlow with the occasion times as discrete gap codes.

    Clinical measurement runs on fixed rhythms (charting every 15, 30 or 60
    minutes, labs every 4 hours), so most gaps between consecutive occasions
    take a few exact values (on eICU the ten commonest cover 61%), which a
    continuous time flow smears out. Here the gaps g_1 = t_1 + 1 and
    g_m = t_m - t_{m-1} (minutes) are tokens over a codebook: the n_exact
    commonest gap values in the training data, kept exact, and n_buckets
    log-spaced intervals for the rest, decoded uniformly within the interval.
    One Transformer over the occasions generates the gap codes and the panels
    together: a gap code is revealed at a uniform time (masked tokens before),
    and the panels follow OccasionTimeMaskThinFlow's thinning path, so neither
    part is a continuous relaxation; the panels end with exactly the
    conditioned counts n_f. Times are the cumulative gaps, compressed into the
    window if they overrun it.
    """

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_layer=4, n_heads=4,
                 n_exact=32, n_buckets=16, **kwargs):
        super().__init__()
        self.F, self.max_occasions, self.seq_length = int(feature_size), int(max_occasions), int(seq_length)
        self.n_exact, self.n_buckets = int(n_exact), int(n_buckets)
        self.n_codes = self.n_exact + self.n_buckets
        self.register_buffer("exact", torch.zeros(self.n_exact, dtype=torch.long))
        self.register_buffer("edges", torch.zeros(self.n_buckets + 1, dtype=torch.long))
        self.code_embed = nn.Embedding(self.n_codes + 1, d_model)          # last id: masked
        self.panel_proj = _mlp(self.F, d_model, d_model, n_hidden=1)
        self.slot_embed = nn.Embedding(self.max_occasions, d_model)
        self.t_embed = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.cond_embed = _mlp(1 + self.F, d_model, d_model, n_hidden=2)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.code_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.n_codes))
        self.panel_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.F))

    def _gaps(self, tau, valid):
        minute = torch.round(tau * (self.seq_length - 1)).long()
        prev = torch.cat([torch.full_like(minute[:, :1], -1), minute[:, :-1]], 1)
        return (minute - prev).clamp(min=1) * valid.long()

    @torch.no_grad()
    def fit_codebook(self, tau, valid):
        """The n_exact commonest gaps of the training data, and log-spaced buckets over 1..seq_length.
        Data with fewer distinct gaps than n_exact (Activity: 15) fill the remaining exact codes with the
        smallest gaps that never occur in training, so the codes stay distinct and keep no training mass."""
        g = self._gaps(tau, valid)[valid]
        values, counts = torch.unique(g, return_counts=True)
        exact = values[counts.argsort(descending=True)[:self.n_exact]]
        if len(exact) < self.n_exact:
            unseen = torch.arange(1, self.seq_length + 1, device=exact.device)
            unseen = unseen[~torch.isin(unseen, exact)][:self.n_exact - len(exact)]
            exact = torch.cat([exact, unseen])
        self.exact.copy_(exact.to(self.exact))
        edges = torch.logspace(0, np.log10(self.seq_length + 1), self.n_buckets + 1).round().long()
        edges[0], edges[-1] = 1, self.seq_length + 1
        self.edges.copy_(torch.cummax(edges, 0).values.to(self.edges))

    def _encode(self, g):
        hit = g.unsqueeze(-1) == self.exact
        bucket = (torch.bucketize(g, self.edges, right=True) - 1).clamp(0, self.n_buckets - 1)
        return torch.where(hit.any(-1), hit.float().argmax(-1), self.n_exact + bucket)

    def _decode(self, c):
        is_exact = c < self.n_exact
        lo = self.edges[(c - self.n_exact).clamp(0, self.n_buckets - 1)]
        hi = self.edges[(c - self.n_exact).clamp(0, self.n_buckets - 1) + 1]
        within = lo + (torch.rand(c.shape, device=c.device) * (hi - lo).float()).long()
        return torch.where(is_exact, self.exact[c.clamp(max=self.n_exact - 1)], within)

    def _heads(self, codes, panel, t, cond, valid):
        B, Mm = codes.shape
        slots = torch.arange(Mm, device=codes.device).unsqueeze(0).expand(B, -1)
        h = (self.code_embed(codes) + self.panel_proj(panel) + self.slot_embed(slots)
             + self.t_embed(t.view(B, 1, 1)).expand(-1, Mm, -1) + self.cond_embed(cond).unsqueeze(1))
        h = self.encoder(h, src_key_padding_mask=~valid)
        return self.code_head(h), self.panel_head(h)

    def _train_loss(self, tau, panel, valid, cond):
        B = tau.shape[0]
        codes1 = self._encode(self._gaps(tau, valid))
        panel = panel & valid.unsqueeze(-1)
        t = sample_flow_t((B,), tau.device)
        shown = torch.rand(codes1.shape, device=tau.device) < t.unsqueeze(-1)
        codes_t = codes1.masked_fill(~shown, self.n_codes)
        kept = panel & (torch.rand(panel.shape, device=tau.device) < t.view(B, 1, 1))
        code_logits, panel_logits = self._heads(codes_t, kept.float(), t, cond, valid)
        hidden = valid & ~shown
        loss_code = F_.cross_entropy(code_logits[hidden], codes1[hidden]) if hidden.any() else tau.new_zeros(())
        empty = valid.unsqueeze(-1) & ~kept
        bce = F_.binary_cross_entropy_with_logits(panel_logits, panel.float(), reduction="none")
        return loss_code + (bce * empty).sum() / empty.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        n = torch.round((cond[:, 1:] + 1.0) * 0.5 * M.float().unsqueeze(-1)).long()
        codes = torch.full((B, Mm), self.n_codes, dtype=torch.long, device=device)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            code_logits, panel_logits = self._heads(codes, panel.float(), t, cond, valid)
            reveal = valid & (codes == self.n_codes) & (torch.rand(codes.shape, device=device) < 1.0 / (steps - i))
            if reveal.any():
                codes[reveal] = torch.multinomial(code_logits[reveal].softmax(-1), 1).squeeze(-1)
            left = (n - panel.sum(1)).clamp(min=0)
            born = torch.distributions.Binomial(total_count=left.float(), probs=torch.full_like(
                left, 1.0 / (steps - i), dtype=torch.float)).sample().long()
            free = valid.unsqueeze(-1) & ~panel
            gumbel = -torch.log(-torch.log(torch.rand_like(panel_logits).clamp(1e-20, 1.0)))
            keys = (F_.logsigmoid(panel_logits) + gumbel).masked_fill(~free, float("-inf"))
            panel = panel | ((keys.argsort(1, descending=True).argsort(1) < born.unsqueeze(1)) & free)
        g = self._decode(codes.clamp(max=self.n_codes - 1)) * valid.long()
        minute = g.cumsum(1) - 1
        last = minute.gather(1, (M - 1).clamp(min=0).unsqueeze(1)).float()
        over = last > self.seq_length - 1                       # overran the window: compress
        scale = torch.where(over, (self.seq_length - 1) / last.clamp(min=1), torch.ones_like(last))
        tau = ((minute.float() * scale).floor() / (self.seq_length - 1)).clamp(0, 1).masked_fill(~valid, 0.0)
        score = panel.float() + 1e-3 * torch.sigmoid(panel_logits)
        panel = OccasionTimeMaskBudgetFlow._round(score, n.float(), valid)
        return OccasionTimeMaskBudgetFlow._separate(self, tau, valid), panel, valid

class OccasionTokenFlow(nn.Module):
    """PatternFlow over occasion tokens. Each occasion is generated whole: the gap
    since the previous occasion, as a code of the gap codebook (the n_exact
    commonest gaps of the training data, exact, and n_buckets log-spaced
    intervals), and its panel, the set of features recorded together. Features
    measured together are one decision, not cells that have to find each other.

    Path: occasions are thinned whole. Each occasion is revealed with probability
    t (gap and panel together) and masked otherwise; forward in time, over a step
    of length h, Binomial(U, h / (1 - t)) of the U masked occasions are revealed
    (the exact bridge), chosen uniformly. A revealed occasion draws (gap code,
    panel type) from one softmax over their pairs, then its panel from the type's
    per-feature inclusion probabilities; the n_types panel types are produced by
    the network for each occasion and context (a learned mixture, no table).

    The counts n_f condition the network (with what is left of them after the
    revealed occasions) but are not imposed: the panels follow them as well as the
    model does. Only what defines a record is imposed, as the model's distribution
    restricted to it: an occasion holds at least one measurement (an exact draw of
    the type's features given a non-empty panel, by a sum DP), and a gap is allowed
    only if the later occasions still fit in the window at one minute each, so the
    times are distinct minutes inside the window. With exact_counts, the draws are
    also restricted to outcomes after which the counts can still be met exactly (a
    feature with none left is out, one with as many left as occasions left is in,
    and the panel size keeps every later occasion non-empty), so the panels end with
    exactly n_f. sample() records in last_stats how much probability the
    restrictions removed, overall and along the generation.
    """

    exact_counts = False
    # use_counts = False (panels first): the network does not see the first stage's counts n_f (nor what is left of
    # them), only M and the window; the panels are drawn as whole units and the counts are their sum, as in an event
    # model where a record's counts are a consequence of its panels. The input width is unchanged (the count columns
    # are zero), so the architecture is the same.
    use_counts = True
    # nonempty_loss: the panel likelihood is that of the type's features given a non-empty panel,
    # prod_f Bern(b_f; q_kf) / (1 - prod_f (1 - q_kf)), the distribution the sampler draws from (it redraws empty
    # panels); False keeps the plain product, which spends mass on the empty panel the data never has.
    nonempty_loss = False
    # use_span: cond carries one more column, the last occasion's minute / (seq_length - 1)
    # from the IntensityFlow; the slack the network sees is then measured to it, not to
    # the window's end (still a condition, the window is the only hard limit)
    use_span = False
    # regime: the first stage fixes the observation regime, not the counts. cond =
    # [M, 2r - 1, (span,) has_r, 2z - 1], the span column only with use_span: the monitoring
    # set z is the support of the panels (a feature not monitored is never drawn), and the
    # per-feature frequencies r are an optional condition (has_r = 0: absent, the counts are
    # just the panels' sum)
    regime = False

    def enable_regime(self):
        """Widen the condition input by has_r and z; the new inputs start with zero weight,
        so the network starts as it was."""
        if self.regime:
            return
        first = self.cond_embed[0]
        wide = nn.Linear(first.in_features + 1 + self.F, first.out_features).to(first.weight.device)
        with torch.no_grad():
            wide.weight.zero_()
            wide.weight[:, :first.in_features] = first.weight
            wide.bias.copy_(first.bias)
        self.cond_embed[0] = wide
        self.regime = True

    _gaps = OccasionGapCodeFlow._gaps
    fit_codebook = OccasionGapCodeFlow.fit_codebook
    _encode = OccasionGapCodeFlow._encode

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_layer=4, n_heads=4,
                 n_exact=32, n_buckets=16, n_types=32, **kwargs):
        super().__init__()
        self.F, self.max_occasions, self.seq_length = int(feature_size), int(max_occasions), int(seq_length)
        self.n_exact, self.n_buckets, self.K = int(n_exact), int(n_buckets), int(n_types)
        self.n_codes = self.n_exact + self.n_buckets
        self.register_buffer("exact", torch.zeros(self.n_exact, dtype=torch.long))
        self.register_buffer("edges", torch.zeros(self.n_buckets + 1, dtype=torch.long))
        self.code_embed = nn.Embedding(self.n_codes + 1, d_model)          # last id: masked
        self.panel_proj = _mlp(self.F, d_model, d_model, n_hidden=1)
        self.slot_embed = nn.Embedding(self.max_occasions, d_model)
        self.t_embed = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.cond_embed = _mlp(2 * self.F + 3, d_model, d_model, n_hidden=2)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.joint_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.n_codes * self.K))
        self.type_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.K * self.F))

    def _code_range(self):
        """Smallest and largest gap (minutes) each code decodes to."""
        return torch.cat([self.exact, self.edges[:-1]]), torch.cat([self.exact, self.edges[1:] - 1])

    def _state(self, cond, panel, gaps, shown, valid):
        """The condition plus what is left: per-feature measurements per occasion left,
        the share of occasions left, and the window's slack beyond one minute each."""
        M = valid.sum(1).float()
        base = cond[:, :1 + self.F]
        o = 1 if self.use_span else 0                    # the span column, when there is one
        has_r = cond[:, 1 + self.F + o:2 + self.F + o] if self.regime else torch.ones_like(M).unsqueeze(-1)
        base = torch.cat([base[:, :1], base[:, 1:] * has_r], -1)
        n = torch.round((cond[:, 1:1 + self.F] + 1.0) * 0.5 * M.unsqueeze(-1))
        rem_occ = (valid & ~shown).sum(1).float()
        rem_f = (n - (panel & shown.unsqueeze(-1)).sum(1).float()) * has_r
        end = (torch.round(cond[:, 1 + self.F] * (self.seq_length - 1)) + 1 if self.use_span
               else torch.full_like(M, float(self.seq_length)))
        slack = end - (gaps * shown.long()).sum(1).float() - rem_occ
        if not self.use_counts:                          # panels first: no count columns
            base = torch.cat([base[:, :1], torch.zeros_like(base[:, 1:])], -1)
            rem_f = torch.zeros_like(rem_f)
        ext = [base, rem_f / rem_occ.clamp(min=1).unsqueeze(-1), (rem_occ / M.clamp(min=1)).unsqueeze(-1),
               (slack / self.seq_length).unsqueeze(-1)]
        if self.regime:
            ext += [has_r, cond[:, 2 + self.F + o:2 + 2 * self.F + o]]
        return torch.cat(ext, -1)

    def _heads(self, codes, panel, t, ext, valid):
        B, Mm = codes.shape
        slots = torch.arange(Mm, device=codes.device).unsqueeze(0).expand(B, -1)
        h = (self.code_embed(codes) + self.panel_proj(panel) + self.slot_embed(slots)
             + self.t_embed(t.view(B, 1, 1)).expand(-1, Mm, -1) + self.cond_embed(ext).unsqueeze(1))
        h = self.encoder(h, src_key_padding_mask=~valid)
        return self.joint_head(h).view(B, Mm, self.n_codes, self.K), self.type_head(h).view(B, Mm, self.K, self.F)

    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        gaps = self._gaps(tau, valid)
        codes1 = self._encode(gaps.clamp(min=1))
        panel = panel & valid.unsqueeze(-1)
        t = sample_flow_t((B,), tau.device)
        shown = valid & (torch.rand(B, Mm, device=tau.device) < t.unsqueeze(-1))
        ext = self._state(cond, panel, gaps, shown, valid)
        joint, types = self._heads(codes1.masked_fill(~shown, self.n_codes),
                                   (panel & shown.unsqueeze(-1)).float(), t, ext, valid)
        hidden = valid & ~shown
        if not hidden.any():
            return tau.new_zeros(())
        log_pi = joint.flatten(-2).log_softmax(-1).view(B, Mm, self.n_codes, self.K)
        log_pi = log_pi.gather(2, codes1.view(B, Mm, 1, 1).expand(-1, -1, 1, self.K)).squeeze(2)
        log_panel = -F_.binary_cross_entropy_with_logits(
            types, panel.float().unsqueeze(2).expand_as(types), reduction="none").sum(-1)
        if self.nonempty_loss:
            log_panel = log_panel - self._log_nonempty(types)
        return -torch.logsumexp(log_pi + log_panel, -1)[hidden].mean()

    @staticmethod
    def _log_nonempty(types):
        """log(1 - prod_f (1 - q_kf)) for type logits (..., K, F)."""
        log_empty = F_.logsigmoid(-types).sum(-1).clamp(max=-1e-7)
        return torch.log(-torch.expm1(log_empty))

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        n = torch.round((cond[:, 1:1 + self.F] + 1.0) * 0.5 * M.float().unsqueeze(-1)).long()
        codes = torch.full((B, Mm), self.n_codes, dtype=torch.long, device=device)
        gaps = torch.zeros(B, Mm, dtype=torch.long, device=device)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        lo, hi = self._code_range()
        rows = torch.arange(B, device=device)
        stats = []                      # per reveal: code and panel probability the constraints removed, progress
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            joint, types = self._heads(codes, panel.float(), t, self._state(cond, panel, gaps, shown, valid), valid)
            hidden = valid & ~shown
            k = torch.distributions.Binomial(total_count=hidden.sum(1).float(),
                                             probs=torch.full((B,), 1.0 / (steps - i), device=device)).sample().long()
            order = torch.rand(B, Mm, device=device).masked_fill(~hidden, -1.0).argsort(1, descending=True)
            pending = []                # without exact counts: this step's occasions, panels drawn together below
            for j in range(int(k.max().item())):
                act, m = k > j, order[:, j]
                left_occ = (valid & ~shown).sum(1)                       # this occasion included
                left = n - panel.sum(1)
                budget = self.seq_length - gaps.sum(1) - (left_occ - 1)   # longest gap the rest still fits after
                ok = (lo.unsqueeze(0) <= budget.unsqueeze(1)) & (lo <= hi).unsqueeze(0)
                code_ok_mass = (joint[rows, m].flatten(1).softmax(-1).view(B, self.n_codes, self.K).sum(-1) * ok).sum(1)
                logits = joint[rows, m].masked_fill(~ok.unsqueeze(-1), float("-inf")).flatten(1)
                logits = torch.where(act.unsqueeze(1), logits, torch.zeros_like(logits))
                pick = torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
                c, kind = pick // self.K, pick % self.K
                top = torch.minimum(hi[c], budget)
                g = torch.minimum(lo[c] + (torch.rand(B, device=device) * (top - lo[c] + 1).float()).long(), top)
                r, mm = rows[act], m[act]
                codes[r, mm], gaps[r, mm] = c[act], g[act]
                progress = 1 - left_occ[act].float() / M[act].float()
                if self.exact_counts:
                    q = torch.sigmoid(types[rows, m, kind])
                    must, cannot = left >= left_occ.unsqueeze(1), left <= 0
                    n_must = must.sum(1)
                    lo_size = (1 - n_must).clamp(min=0)                   # the occasion is not empty
                    hi_size = (left.sum(1) - (left_occ - 1) - n_must).clamp(min=0)  # later ones not empty
                    b, p_ok = self._bernoulli_given_size(q, must, cannot, lo_size, torch.maximum(hi_size, lo_size))
                    panel[r, mm] = b[act]
                    stats.append(torch.stack([1 - code_ok_mass[act], 1 - p_ok[act], progress], 1))
                else:
                    pending.append((r, mm, kind[act], 1 - code_ok_mass[act], progress))
                shown[r, mm] = True
            if pending:
                # Without exact counts a panel only has to be non-empty, and occasions revealed in
                # one step do not constrain each other: draw them together, each from its type's
                # features, redrawing empty ones (an exact draw given non-empty).
                r, mm, kk, code_removed, progress = (torch.cat(x) for x in zip(*pending))
                q = torch.sigmoid(types[r, mm, kk])
                if self.regime:                         # only monitored features, the support z
                    o = 1 if self.use_span else 0
                    q = q * (cond[r, 2 + self.F + o:2 + 2 * self.F + o] > 0).float()
                b = torch.rand_like(q) < q
                for _ in range(100):
                    empty = ~b.any(1)
                    if not empty.any():
                        break
                    b[empty] = torch.rand_like(q[empty]) < q[empty]
                empty = ~b.any(1)                                         # after 100 draws, practically never
                b[empty, q[empty].argmax(1)] = True
                panel[r, mm] = b
                stats.append(torch.stack([code_removed, (1 - q).prod(1), progress], 1))
        stats = torch.cat(stats) if stats else torch.zeros(0, 3, device=device)
        self.last_stats = {"reveals": len(stats), "removed_code_mass": stats[:, 0].mean().item() if len(stats) else 0.0,
                           "removed_panel_mass": stats[:, 1].mean().item() if len(stats) else 0.0,
                           "by_progress": [(lo_, hi_, stats[(stats[:, 2] >= lo_) & (stats[:, 2] < hi_), 1].mean().item())
                                           for lo_, hi_ in ((0, .5), (.5, .9), (.9, .97), (.97, 1.01))]}
        tau = ((gaps.cumsum(1) - 1).float() / (self.seq_length - 1)).clamp(0, 1).masked_fill(~valid, 0.0)
        return tau, panel & valid.unsqueeze(-1), valid

    @staticmethod
    def _bernoulli_given_size(q, must, cannot, lo, hi):
        """Exact draw of independent Bernoulli(q) features given that the `must` ones are
        in, the `cannot` ones out and the number of the others is in [lo, hi] (a sum-DP,
        then the features in turn); also the probability that the unconditioned draw
        already meets all three, i.e. how much the constraints changed anything."""
        B, F = q.shape
        free = ~must & ~cannot
        p = torch.where(free, q.clamp(1e-6, 1 - 1e-6), torch.zeros_like(q))
        T = q.new_zeros(B, F + 1, F + 2)                  # T[:, f, s] = P(free features f.. sum to s)
        T[:, F, 0] = 1.0
        for f in range(F - 1, -1, -1):
            pf = p[:, f:f + 1]
            T[:, f] = (1 - pf) * T[:, f + 1] + pf * torch.cat([q.new_zeros(B, 1), T[:, f + 1, :-1]], 1)
        C = T.cumsum(-1)

        def between(f, a, b_):                            # P(free features f.. sum into [a, b_])
            upper = C[:, f].gather(1, b_.clamp(0, F + 1).unsqueeze(1)).squeeze(1) * (b_ >= 0)
            lower = C[:, f].gather(1, (a - 1).clamp(0, F + 1).unsqueeze(1)).squeeze(1) * (a - 1 >= 0)
            return (upper - lower).clamp(min=0)
        p_ok = (torch.where(must, q, torch.ones_like(q)).prod(1) * torch.where(cannot, 1 - q, torch.ones_like(q)).prod(1)
                * between(0, lo, hi))
        b, taken = must.clone(), torch.zeros(B, dtype=torch.long, device=q.device)
        for f in range(F):
            on = p[:, f] * between(f + 1, lo - taken - 1, hi - taken - 1)
            off = (1 - p[:, f]) * between(f + 1, lo - taken, hi - taken)
            take = free[:, f] & (torch.rand(B, device=q.device) * (on + off).clamp(min=1e-30) < on)
            b[:, f] |= take
            taken = taken + take.long()
        return b, p_ok


class OccasionTokenTailFlow(OccasionTokenFlow):
    """OccasionTokenFlow with the end of the window as one more token.

    A record's occasions are distinct minutes of the window, so the gaps g_1 = t_1 + 1,
    g_m = t_m - t_{m-1} and the tail g_{M+1} = seq_length - t_M (minutes from the last
    occasion to the end of the window, at least 1) partition it: they sum to
    seq_length + 1 exactly. The tail is a gap token like the others, without a panel, on
    the same thinning path (revealed with probability t), with its own position
    embedding. The sum is imposed as the model's distribution restricted to it: a gap is
    allowed only if every token still hidden can get a minute, and the last token
    revealed takes exactly what is left. The network's slack input is what the hidden
    gaps have to add up to beyond one minute each, exactly, so where the record ends is
    learned with the rest instead of being whatever the occasion gaps leave over.
    Counts-first conditioning only (no span, regime or exact-count options).

    support_from_counts (sampling only): the features the first stage gave a count of
    zero are not monitored in the record, so no panel holds them. The draw is the
    model's distribution restricted to that support: each (gap code, panel type) is
    reweighted by the probability that the type's panel is non-empty and inside the
    support, relative to non-empty (the per-type conditioning the sampler already uses),
    and the panel is drawn from the type inside the support, given non-empty.
    """

    support_from_counts = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tail_embed = nn.Parameter(torch.zeros(self.code_embed.embedding_dim))

    @staticmethod
    def _tokens(valid):
        """Occasion mask widened by one column, the token mask (occasions and tail), the tail flag."""
        B, Mm = valid.shape
        pos = torch.arange(Mm + 1, device=valid.device).unsqueeze(0)
        M = valid.sum(1, keepdim=True)
        return torch.cat([valid, valid.new_zeros(B, 1)], 1), pos <= M, pos == M

    def _tail_state(self, cond, panel, gaps, shown, occ, tokens):
        M = occ.sum(1).float()
        n = torch.round((cond[:, 1:1 + self.F] + 1.0) * 0.5 * M.unsqueeze(-1))
        rem_occ = (occ & ~shown).sum(1).float()
        rem_f = n - (panel & shown.unsqueeze(-1)).sum(1).float()
        slack = (self.seq_length + 1) - (gaps * shown.long()).sum(1).float() - (tokens & ~shown).sum(1).float()
        if not self.use_counts:                          # panels first: no count columns
            cond = torch.cat([cond[:, :1], torch.zeros_like(cond[:, 1:1 + self.F]), cond[:, 1 + self.F:]], -1)
            rem_f = torch.zeros_like(rem_f)
        return torch.cat([cond[:, :1 + self.F], rem_f / rem_occ.clamp(min=1).unsqueeze(-1),
                          (rem_occ / M.clamp(min=1)).unsqueeze(-1), (slack / self.seq_length).unsqueeze(-1)], -1)

    def _tail_heads(self, codes, panel, t, ext, tokens, is_tail):
        B, L = codes.shape
        slots = torch.arange(L, device=codes.device).clamp(max=self.max_occasions - 1).unsqueeze(0).expand(B, -1)
        pos = torch.where(is_tail.unsqueeze(-1), self.tail_embed.expand(B, L, -1), self.slot_embed(slots))
        h = (self.code_embed(codes) + self.panel_proj(panel) + pos
             + self.t_embed(t.view(B, 1, 1)).expand(-1, L, -1) + self.cond_embed(ext).unsqueeze(1))
        h = self.encoder(h, src_key_padding_mask=~tokens)
        return self.joint_head(h).view(B, L, self.n_codes, self.K), self.type_head(h).view(B, L, self.K, self.F)

    def _train_loss(self, tau, panel, valid, cond):
        assert not (self.regime or self.use_span or self.exact_counts)
        B, Mm = tau.shape
        occ, tokens, is_tail = self._tokens(valid)
        gaps = torch.cat([self._gaps(tau, valid), tau.new_zeros(B, 1, dtype=torch.long)], 1)
        tail = (self.seq_length + 1 - gaps.sum(1)).clamp(min=1)
        gaps = torch.where(is_tail, tail.unsqueeze(1), gaps)
        codes1 = self._encode(gaps.clamp(min=1))
        panel = torch.cat([panel & valid.unsqueeze(-1), panel.new_zeros(B, 1, self.F)], 1)
        t = sample_flow_t((B,), tau.device)
        shown = tokens & (torch.rand(B, Mm + 1, device=tau.device) < t.unsqueeze(-1))
        ext = self._tail_state(cond, panel, gaps, shown, occ, tokens)
        joint, types = self._tail_heads(codes1.masked_fill(~shown, self.n_codes),
                                        (panel & shown.unsqueeze(-1)).float(), t, ext, tokens, is_tail)
        hidden = tokens & ~shown
        if not hidden.any():
            return tau.new_zeros(())
        log_pi = joint.flatten(-2).log_softmax(-1).view(B, Mm + 1, self.n_codes, self.K)
        log_pi = log_pi.gather(2, codes1.view(B, Mm + 1, 1, 1).expand(-1, -1, 1, self.K)).squeeze(2)
        log_panel = -F_.binary_cross_entropy_with_logits(
            types, panel.float().unsqueeze(2).expand_as(types), reduction="none").sum(-1)
        if self.nonempty_loss:
            log_panel = log_panel - self._log_nonempty(types)
        log_panel = log_panel.masked_fill(is_tail.unsqueeze(-1), 0.0)          # the tail has no panel
        return -torch.logsumexp(log_pi + log_panel, -1)[hidden].mean()

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        assert not (self.regime or self.use_span) and (self.use_counts or not self.exact_counts)
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        occ, tokens, is_tail = self._tokens(valid)
        L = Mm + 1
        codes = torch.full((B, L), self.n_codes, dtype=torch.long, device=device)
        gaps = torch.zeros(B, L, dtype=torch.long, device=device)
        panel = torch.zeros(B, L, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, L, dtype=torch.bool, device=device)
        lo, hi = self._code_range()
        rows = torch.arange(B, device=device)
        total = self.seq_length + 1
        support = torch.round((cond[:, 1:1 + self.F] + 1.0) * 0.5 * M.float().unsqueeze(-1)) > 0     # n_f > 0
        removed, forced_mass = [], []   # code probability the window removed (free tokens), mass on the forced code (last token)
        n_cnt = torch.round((cond[:, 1:1 + self.F] + 1.0) * 0.5 * M.float().unsqueeze(-1)).long()      # stage-1 counts
        exact_ok = []                   # with exact_counts: probability the unrestricted panel draw already fitted
        outside = []                    # with support_from_counts: type probability outside the support, per reveal
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            joint, types = self._tail_heads(codes, panel.float(), t,
                                            self._tail_state(cond, panel, gaps, shown, occ, tokens), tokens, is_tail)
            hidden = tokens & ~shown
            k = torch.distributions.Binomial(total_count=hidden.sum(1).float(),
                                             probs=torch.full((B,), 1.0 / (steps - i), device=device)).sample().long()
            order = torch.rand(B, L, device=device).masked_fill(~hidden, -1.0).argsort(1, descending=True)
            pending = []
            for j in range(int(k.max().item())):
                act, m = k > j, order[:, j]
                left = (tokens & ~shown).sum(1)                           # this token included
                budget = total - gaps.sum(1) - (left - 1)                  # the most this gap may take
                last = left == 1                                           # it takes exactly the rest
                ok = (lo.unsqueeze(0) <= budget.unsqueeze(1)) & (lo <= hi).unsqueeze(0)
                ok = torch.where(last.unsqueeze(1),
                                 F_.one_hot(self._encode(budget.clamp(min=1)), self.n_codes).bool(), ok)
                mass = (joint[rows, m].flatten(1).softmax(-1).view(B, self.n_codes, self.K).sum(-1) * ok).sum(1)
                logits = joint[rows, m].masked_fill(~ok.unsqueeze(-1), float("-inf"))
                if self.support_from_counts:
                    # log P_k(non-empty, inside the support) - log P_k(non-empty), for occasions (not the tail)
                    log_off = F_.logsigmoid(-types[rows, m])                                   # log(1 - q), B x K x F
                    s = support.unsqueeze(1)
                    log_out = (log_off * ~s).sum(-1)                                           # nothing outside
                    log_in_any = torch.log1p(-torch.exp((log_off * s).sum(-1)).clamp(max=1 - 1e-7))
                    log_any = torch.log1p(-torch.exp(log_off.sum(-1)).clamp(max=1 - 1e-7))
                    w = (log_out + log_in_any - log_any).masked_fill(is_tail[rows, m].unsqueeze(1), 0.0)
                    pk = logits.logsumexp(1).softmax(-1)                                       # type marginal
                    outside.append((1 - (pk * w.exp()).sum(-1))[act & ~is_tail[rows, m]])
                    logits = logits + w.unsqueeze(1)
                logits = logits.flatten(1)
                logits = torch.where(act.unsqueeze(1), logits, torch.zeros_like(logits))
                pick = torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
                c, kind = pick // self.K, pick % self.K
                top = torch.minimum(hi[c], budget)
                g = torch.minimum(lo[c] + (torch.rand(B, device=device) * (top - lo[c] + 1).float()).long(), top)
                g = torch.where(last, budget, g)
                r, mm = rows[act], m[act]
                codes[r, mm], gaps[r, mm] = c[act], g[act]
                removed.append((1 - mass)[act & ~last])
                forced_mass.append(mass[act & last])
                o = act & ~is_tail[rows, m]
                if self.exact_counts:
                    # the panels end with exactly the stage-1 counts n_f: each occasion's panel is drawn from its type
                    # restricted to the outcomes after which the counts can still be met (a feature with none left is
                    # out, one with as many left as occasions left is in, and the size leaves every later occasion
                    # non-empty), one occasion at a time (the sum DP of OccasionTokenFlow)
                    left_occ = (occ & ~shown).sum(1)                       # occasions left, this one included
                    left_f = n_cnt - panel.sum(1)
                    must, cannot = left_f >= left_occ.unsqueeze(1), left_f <= 0
                    n_must = must.sum(1)
                    lo_size = (1 - n_must).clamp(min=0)
                    hi_size = (left_f.clamp(min=0).sum(1) - (left_occ - 1) - n_must).clamp(min=0)
                    b, p_ok = self._bernoulli_given_size(torch.sigmoid(types[rows, m, kind]), must, cannot, lo_size,
                                                         torch.maximum(hi_size, lo_size))
                    panel[rows[o], m[o]] = b[o]
                    exact_ok.append(p_ok[o])
                else:
                    pending.append((rows[o], m[o], kind[o]))
                shown[r, mm] = True
            if pending:
                r, mm, kk = (torch.cat(x) for x in zip(*pending))
                q = torch.sigmoid(types[r, mm, kk])
                if self.support_from_counts:
                    q = q * support[r].float()
                b = torch.rand_like(q) < q
                for _ in range(100):
                    empty = ~b.any(1)
                    if not empty.any():
                        break
                    b[empty] = torch.rand_like(q[empty]) < q[empty]
                empty = ~b.any(1)
                b[empty, q[empty].argmax(1)] = True
                panel[r, mm] = b
        removed, forced_mass = torch.cat(removed), torch.cat(forced_mass)
        if outside:
            self.last_stats_support = {"type_mass_outside_support": torch.cat(outside).mean().item()}
        if exact_ok:
            self.last_stats_exact = {"panel_mass_removed_by_counts": 1 - torch.cat(exact_ok).mean().item()}
        self.last_stats = {"removed_code_mass": removed.mean().item() if len(removed) else 0.0,
                           "forced_code_mass_mean": forced_mass.mean().item() if len(forced_mass) else 1.0,
                           "forced_code_mass_median": forced_mass.median().item() if len(forced_mass) else 1.0}
        minute = gaps[:, :Mm].cumsum(1) - 1
        tau = (minute.float() / (self.seq_length - 1)).clamp(0, 1).masked_fill(~valid, 0.0)
        return tau, panel[:, :Mm] & valid.unsqueeze(-1), valid


class OccasionTimeMaskValueFlow(nn.Module):
    """Time + Panel + Value generated jointly by one shared backbone, three
    velocity heads. Extends OccasionTimeMaskFlow by removing the *last*
    train/inference conditioning boundary: Value used to always condition on
    an already-finalized (tau, panel) -- sampled from the model at inference,
    but ground truth during training (the exact exposure-bias gap this whole
    line of changes is about). Here Value co-evolves with tau/panel through
    the same ODE, so it never conditions on a "finalized" upstream output
    even during training -- at every flow step all three are equally noisy
    states, so there is nothing for Value to overfit to that inference can't
    also provide.

    Value has no [0,1] boundedness to relax like panel does -- it is already
    a normalised continuous scalar -- so it is treated as a plain per-occasion
    F-dim vector (same shape/treatment as panel) with a direct rectified
    flow, masked to the occasions/features that are actually observed.

    Experimental first-cut, not a citation-backed method -- validate against
    scripts/diag_cooccurrence.py / set metrics before trusting it.
    """

    def __init__(self, feature_size, max_occasions, d_model=128, n_layer=4,
                 n_heads=4, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.d_model = int(d_model)

        self.tau_proj = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.panel_proj = _mlp(self.F, d_model, d_model, n_hidden=1)
        self.value_proj = _mlp(self.F, d_model, d_model, n_hidden=1)
        self.slot_embed = nn.Embedding(self.max_occasions, d_model)
        self.t_embed = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.cond_embed = _mlp(1 + self.F, d_model, d_model, n_hidden=2)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.tau_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.panel_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.F))
        self.value_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.F))

    def velocities(self, tau_z, panel_z, value_z, t, cond, valid):
        B, Mm = tau_z.shape
        slots = torch.arange(Mm, device=tau_z.device).unsqueeze(0).expand(B, -1)
        h = (self.tau_proj(tau_z.unsqueeze(-1))
             + self.panel_proj(panel_z)
             + self.value_proj(value_z)
             + self.slot_embed(slots)
             + self.t_embed(t.view(B, 1, 1)).expand(-1, Mm, -1)
             + self.cond_embed(cond).unsqueeze(1))
        h = self.encoder(h, src_key_padding_mask=~valid)
        v_tau = self.tau_head(h).squeeze(-1) * valid.float()
        v_panel = self.panel_head(h) * valid.float().unsqueeze(-1)
        v_value = self.value_head(h) * valid.float().unsqueeze(-1)
        return v_tau, v_panel, v_value

    def _train_loss(self, tau, panel, value, valid, cond):
        """``value``: (B, M, F) real value at each (occasion, feature),
        0 where ``panel`` is False (unobserved). Same real-time ordering as
        ``tau``/``panel`` (both already sorted by grid_to_occasions)."""
        B, Mm = tau.shape
        device = tau.device

        x1_tau = 2.0 * tau - 1.0
        z0_tau = torch.randn_like(x1_tau)
        big = 1e6
        key0 = z0_tau + (~valid).float() * big
        key1 = x1_tau + (~valid).float() * big
        perm0 = key0.argsort(dim=1)
        perm1 = key1.argsort(dim=1)
        z0_tau = torch.gather(z0_tau, 1, perm0)
        x1_tau = torch.gather(x1_tau, 1, perm1)
        valid_s = torch.gather(valid, 1, perm1)

        # panel/value targets follow x1_tau's permutation (real-time order,
        # already aligned); their noise follows the tau-noise permutation
        # perm0, so "slot m" keeps referring to the same synthetic unit
        # across all three branches (see OccasionTimeMaskFlow docstring).
        x1_panel = 2.0 * panel.float() - 1.0
        x1_panel = torch.gather(x1_panel, 1, perm1.unsqueeze(-1).expand(-1, -1, self.F))
        z0_panel = torch.randn_like(x1_panel)
        z0_panel = torch.gather(z0_panel, 1, perm0.unsqueeze(-1).expand(-1, -1, self.F))

        x1_value = torch.gather(value, 1, perm1.unsqueeze(-1).expand(-1, -1, self.F))
        z0_value = torch.randn_like(x1_value)
        z0_value = torch.gather(z0_value, 1, perm0.unsqueeze(-1).expand(-1, -1, self.F))
        value_mask = torch.gather(panel.float(), 1, perm1.unsqueeze(-1).expand(-1, -1, self.F))

        t = sample_flow_t((B,), device)
        zt_tau = (1 - t).unsqueeze(-1) * z0_tau + t.unsqueeze(-1) * x1_tau
        zt_panel = (1 - t).view(B, 1, 1) * z0_panel + t.view(B, 1, 1) * x1_panel
        zt_value = (1 - t).view(B, 1, 1) * z0_value + t.view(B, 1, 1) * x1_value

        v_tau, v_panel, v_value = self.velocities(
            zt_tau, zt_panel, zt_value, t, cond, valid_s
        )

        err_tau = (v_tau - (x1_tau - z0_tau)) ** 2 * valid_s.float()
        err_panel = (v_panel - (x1_panel - z0_panel)) ** 2 * valid_s.float().unsqueeze(-1)
        err_value = (v_value - (x1_value - z0_value)) ** 2 * value_mask
        denom = valid_s.float().sum().clamp(min=1.0)
        return (
            err_tau.sum() / denom
            + err_panel.sum() / (denom * self.F)
            + err_value.sum() / value_mask.sum().clamp(min=1.0)
        )

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)

        tau_z = torch.randn(B, Mm, device=device)
        tau_z = torch.gather(tau_z, 1, (tau_z + (~valid).float() * 1e6).argsort(dim=1))
        panel_z = torch.randn(B, Mm, self.F, device=device)
        value_z = torch.randn(B, Mm, self.F, device=device)

        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            v_tau, v_panel, v_value = self.velocities(
                tau_z, panel_z, value_z, t, cond, valid
            )
            tau_z = tau_z + v_tau * dt
            panel_z = panel_z + v_panel * dt
            value_z = value_z + v_value * dt

        tau = ((tau_z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, order = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        panel_z = torch.gather(panel_z, 1, order.unsqueeze(-1).expand(-1, -1, self.F))
        value_z = torch.gather(value_z, 1, order.unsqueeze(-1).expand(-1, -1, self.F))
        panel = (panel_z > 0) & valid.unsqueeze(-1)

        empty = valid & ~panel.any(-1)
        if empty.any():
            best = panel_z.argmax(-1)
            fix = torch.zeros_like(panel)
            fix.scatter_(-1, best.unsqueeze(-1), True)
            panel = torch.where(empty.unsqueeze(-1), fix, panel)

        value = value_z * panel.float()
        return tau, panel, value, valid


# ---------------------------------------------------------------------------
# 1b/2 sequential variants — the ordering ablation of OccasionTimeMaskFlow:
# same panel relaxation and empty-panel repair, but time and panel live in
# separate networks and one is finished before the other starts.
# ---------------------------------------------------------------------------

def _repair_empty_panels(panel_z, valid):
    """sign(panel_z) per slot; an occasion exists because something was
    measured, so an all-off slot gets its highest-scoring feature forced on
    (the same rule as OccasionTimeMaskFlow.sample)."""
    panel = (panel_z > 0) & valid.unsqueeze(-1)
    empty = valid & ~panel.any(-1)
    if empty.any():
        best = panel_z.argmax(-1)
        fix = torch.zeros_like(panel)
        fix.scatter_(-1, best.unsqueeze(-1), True)
        panel = torch.where(empty.unsqueeze(-1), fix, panel)
    return panel


class OccasionPanelFlow(nn.Module):
    """Panel-only flow over the M_max occasion slots: the panel half of
    OccasionTimeMaskFlow split into its own network (b in {0,1}^F relaxed to
    s in {-1,+1}^F, rectified flow on s, sign(s) at the end).

    ``tau_conditioned`` picks the ordering it serves: True for time-then-panel
    (each slot sees its finished timestamp), False for panel-then-time (a slot
    only knows its rank, through the slot embedding). grid_to_occasions orders
    slots by real time-rank, so slot m is the m-th occasion in both cases.
    """

    def __init__(self, feature_size, max_occasions, d_model=128, n_layer=4,
                 n_heads=4, tau_conditioned=True, **kwargs):
        super().__init__()
        self.F = int(feature_size)
        self.max_occasions = int(max_occasions)
        self.tau_conditioned = bool(tau_conditioned)

        self.panel_proj = _mlp(self.F, d_model, d_model, n_hidden=1)
        self.tau_proj = (_mlp(1, d_model // 2, d_model, n_hidden=1)
                         if self.tau_conditioned else None)
        self.slot_embed = nn.Embedding(self.max_occasions, d_model)
        self.t_embed = _mlp(1, d_model // 2, d_model, n_hidden=1)
        self.cond_embed = _mlp(1 + self.F, d_model, d_model, n_hidden=2)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.F))

    def velocity(self, panel_z, t, cond, valid, tau=None):
        B, Mm, _ = panel_z.shape
        slots = torch.arange(Mm, device=panel_z.device).unsqueeze(0).expand(B, -1)
        h = (self.panel_proj(panel_z)
             + self.slot_embed(slots)
             + self.t_embed(t.view(B, 1, 1)).expand(-1, Mm, -1)
             + self.cond_embed(cond).unsqueeze(1))
        if self.tau_conditioned:
            h = h + self.tau_proj((2.0 * tau - 1.0).unsqueeze(-1))
        h = self.encoder(h, src_key_padding_mask=~valid)
        return self.head(h) * valid.float().unsqueeze(-1)

    def _train_loss(self, panel, valid, cond, tau=None):
        B = panel.shape[0]
        x1 = 2.0 * panel.float() - 1.0
        z0 = torch.randn_like(x1)
        t = sample_flow_t((B,), panel.device)
        zt = (1 - t).view(B, 1, 1) * z0 + t.view(B, 1, 1) * x1
        v = self.velocity(zt, t, cond, valid, tau)
        w = valid.float().unsqueeze(-1)
        err = (v - (x1 - z0)) ** 2 * w
        return err.sum() / (w.sum() * self.F).clamp(min=1.0)

    @torch.no_grad()
    def sample(self, valid, cond, steps=50, tau=None):
        B, Mm = valid.shape
        panel_z = torch.randn(B, Mm, self.F, device=valid.device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=valid.device)
            panel_z = panel_z + self.velocity(panel_z, t, cond, valid, tau) * dt
        return _repair_empty_panels(panel_z, valid)


class OccasionTimeGivenPanelFlow(OccasionTimeFlow):
    """OccasionTimeFlow that also sees every slot's finished panel: the time
    half of the panel-then-time ordering. Same sorted coupling; the panel is
    re-paired through the tau-target permutation (training) and the final
    tau sort (sampling) exactly as in OccasionTimeMaskFlow, so slot m's panel
    stays attached to the m-th time.
    """

    def __init__(self, feature_size, max_occasions, d_model=128, n_layer=4,
                 n_heads=4, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model,
                         n_layer=n_layer, n_heads=n_heads)
        self.panel_proj = _mlp(self.F, d_model, d_model, n_hidden=1)

    def velocity(self, z, t, cond, valid, panel):
        B, Mm = z.shape
        slots = torch.arange(Mm, device=z.device).unsqueeze(0).expand(B, -1)
        h = (self.tau_proj(z.unsqueeze(-1))
             + self.panel_proj(2.0 * panel.float() - 1.0)
             + self.slot_embed(slots)
             + self.t_embed(t.view(B, 1, 1)).expand(-1, Mm, -1)
             + self.cond_embed(cond).unsqueeze(1))
        h = self.encoder(h, src_key_padding_mask=~valid)
        return self.head(h).squeeze(-1) * valid.float()

    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        x1 = 2.0 * tau - 1.0
        z0 = torch.randn_like(x1)
        big = 1e6
        perm0 = (z0 + (~valid).float() * big).argsort(dim=1)
        perm1 = (x1 + (~valid).float() * big).argsort(dim=1)
        z0 = torch.gather(z0, 1, perm0)
        x1 = torch.gather(x1, 1, perm1)
        valid_s = torch.gather(valid, 1, perm1)
        panel_s = torch.gather(panel, 1, perm1.unsqueeze(-1).expand(-1, -1, self.F))

        t = sample_flow_t((B,), tau.device)
        zt = (1 - t).unsqueeze(-1) * z0 + t.unsqueeze(-1) * x1
        v = self.velocity(zt, t, cond, valid_s, panel_s)
        err = (v - (x1 - z0)) ** 2 * valid_s.float()
        return err.sum() / valid_s.float().sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, M, cond, panel, steps=50):
        device = M.device
        B = M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        z = torch.randn(B, Mm, device=device)
        z = torch.gather(z, 1, (z + (~valid).float() * 1e6).argsort(dim=1))
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=device)
            z = z + self.velocity(z, t, cond, valid, panel) * dt
        tau = ((z + 1.0) * 0.5).clamp(0.0, 1.0)
        tau, order = torch.sort(tau.masked_fill(~valid, 2.0), dim=1)
        tau = tau.masked_fill(~valid, 0.0)
        panel = torch.gather(panel, 1, order.unsqueeze(-1).expand(-1, -1, self.F))
        return tau, panel, valid


# ---------------------------------------------------------------------------
# 2. PanelHead — codebook (P1) vs binary autoregressive (P2)
# ---------------------------------------------------------------------------

class _PanelBase(nn.Module):
    def __init__(self, feature_size, d_hidden=256):
        super().__init__()
        self.F = int(feature_size)
        self.d_hidden = int(d_hidden)
        # context per occasion: tau, m/M, r
        self.ctx = _mlp(2 + self.F, d_hidden, d_hidden, n_hidden=2)

    def context(self, tau, r, pos):
        cond = r.unsqueeze(1).expand(-1, tau.shape[1], -1)
        return self.ctx(torch.cat([tau.unsqueeze(-1), pos.unsqueeze(-1), cond], dim=-1))


class PanelHeadCodebook(_PanelBase):
    """P1: pick one of K observed patterns. Correlations live in the codebook."""

    def __init__(self, feature_size, codebook, d_hidden=256, **kwargs):
        super().__init__(feature_size, d_hidden)
        cb = torch.as_tensor(codebook, dtype=torch.float32)
        self.register_buffer("codebook", cb)
        self.K = cb.shape[0]
        self.logits = nn.Linear(d_hidden, self.K)

    def _train_loss(self, tau, panel, valid, r, pos):
        h = self.context(tau, r, pos)
        target = nearest_code(panel, self.codebook)
        loss = F_.cross_entropy(
            self.logits(h).flatten(0, 1), target.flatten(0, 1), reduction="none"
        ).view_as(target)
        return (loss * valid.float()).sum() / valid.float().sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, tau, valid, r, pos, temperature=1.0):
        h = self.context(tau, r, pos)
        probs = torch.softmax(self.logits(h) / max(temperature, 1e-6), dim=-1)
        idx = torch.multinomial(probs.flatten(0, 1), 1).view(tau.shape)
        return self.codebook[idx].bool() & valid.unsqueeze(-1)


class PanelHeadBinaryAR(_PanelBase):
    """P2: autoregressive over features, so all 2^F patterns are reachable."""

    def __init__(self, feature_size, d_hidden=256, **kwargs):
        super().__init__(feature_size, d_hidden)
        self.feat_embed = nn.Embedding(self.F, d_hidden)
        self.prefix = nn.Linear(self.F, d_hidden)          # b_{<f}, zero-padded
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(d_hidden, 1))
        # Consistency regularization (self-distillation), same rationale as
        # ValueFlow.value_consistency_* (hierarchical_rectified_flow_final.py):
        # no ground truth exists for a hypothetical model-sampled tau, so the
        # noisy-tau branch is pulled toward this module's own clean-tau
        # prediction (detached) instead of toward a nonexistent label.
        # Off by default (weight=0).
        self.panel_consistency_sigma = float(kwargs.get("panel_consistency_sigma", 0.0))
        self.panel_consistency_weight = float(kwargs.get("panel_consistency_weight", 0.0))

    def _logits(self, h, prefix, f_idx):
        return self.out(h + self.prefix(prefix) + self.feat_embed(f_idx)).squeeze(-1)

    def _all_logits(self, h, b):
        """Teacher-forced logits for every feature in one batched pass (B,M,F)."""
        B, M, F = b.shape
        causal = torch.tril(torch.ones(F, F, device=b.device), diagonal=-1)
        prefix = b.unsqueeze(-2) * causal                   # (B, M, F, F): b_{<f}
        idx = torch.arange(F, device=b.device)
        return self.out(
            h.unsqueeze(-2) + self.prefix(prefix) + self.feat_embed(idx)
        ).squeeze(-1)                                       # (B, M, F)

    def _train_loss(self, tau, panel, valid, r, pos):
        # Teacher forcing, so every feature step can be scored in one pass:
        # looping over F and calling the head F times keeps F autograd graphs
        # alive, which is what pushed this over the GPU on a shared card.
        h = self.context(tau, r, pos)                       # (B, M, H)
        b = panel.float()                                   # (B, M, F)
        F = b.shape[-1]
        logits = self._all_logits(h, b)                     # (B, M, F)
        l = F_.binary_cross_entropy_with_logits(logits, b, reduction="none")
        w = valid.float().unsqueeze(-1)
        loss = (l * w).sum() / (w.sum() * F).clamp(min=1.0)

        if self.panel_consistency_weight > 0.0:
            tau_noisy = tau + torch.randn_like(tau) * self.panel_consistency_sigma
            h_noisy = self.context(tau_noisy, r, pos)
            logits_noisy = self._all_logits(h_noisy, b)
            # soft-label self-distillation: student matches the teacher's
            # own (clean-conditioned) predicted probabilities, not the GT.
            soft_target = torch.sigmoid(logits.detach())
            cons = F_.binary_cross_entropy_with_logits(logits_noisy, soft_target, reduction="none")
            cons = (cons * w).sum() / (w.sum() * F).clamp(min=1.0)
            loss = loss + self.panel_consistency_weight * cons

        return loss

    @torch.no_grad()
    def sample(self, tau, valid, r, pos, temperature=1.0):
        h = self.context(tau, r, pos)
        b = torch.zeros(*tau.shape, self.F, device=tau.device)
        for f in range(self.F):
            idx = torch.full(tau.shape, f, dtype=torch.long, device=tau.device)
            logit = self._logits(h, b, idx) / max(temperature, 1e-6)
            b[..., f] = torch.bernoulli(torch.sigmoid(logit))
        b = b.bool()
        # an occasion exists because something was measured: force a feature on
        empty = valid & ~b.any(-1)
        if empty.any():
            h_e = h[empty]
            scores = torch.stack([
                self._logits(h_e, torch.zeros(h_e.shape[0], self.F, device=h.device),
                             torch.full((h_e.shape[0],), f, dtype=torch.long, device=h.device))
                for f in range(self.F)], dim=-1)
            pick = scores.argmax(-1)
            fill = torch.zeros(h_e.shape[0], self.F, dtype=torch.bool, device=h.device)
            fill[torch.arange(h_e.shape[0], device=h.device), pick] = True
            b[empty] = fill
        return b & valid.unsqueeze(-1)


PANEL_HEADS = {"codebook": PanelHeadCodebook, "binary_ar": PanelHeadBinaryAR}


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

class OccasionFlow(nn.Module):
    """Intensity -> Time -> Panel -> Value.

    ``panel_head`` selects the co-occurrence model: ``codebook`` (K observed
    patterns) or ``binary_ar`` (autoregressive over features, all 2^F).
    """

    def __init__(self, seq_length, feature_size, max_events,
                 max_occasions=128, panel_head="codebook", panel_codebook_size=256,
                 panel_codebook_path=None, d_model=128, n_heads=4,
                 sampling_timesteps=100, **kwargs):
        super().__init__()
        self.seq_length = int(seq_length)
        self.feature_size = int(feature_size)
        self.max_events = int(max_events)
        self.max_occasions = int(max_occasions)
        self.panel_head_name = str(panel_head)
        self.sampling_timesteps = int(sampling_timesteps)
        self.step = 0
        # sampling-time ablation only (set by the evaluator, never trained):
        # "bernoulli_r" replaces the generated panel with _bernoulli_panel.
        self.panel_override = None

        intensity_head = str(kwargs.get("intensity_head", "flow"))
        if intensity_head not in INTENSITY_HEADS:
            raise ValueError(f"intensity_head must be one of {sorted(INTENSITY_HEADS)}; "
                             f"got {intensity_head}")
        self.intensity_head_name = intensity_head
        self.intensity_flow = INTENSITY_HEADS[intensity_head](
            feature_size=feature_size, max_occasions=max_occasions,
            d_hidden=int(kwargs.get("intensity_hidden", 256)),
            count_head=str(kwargs.get("count_head", "categorical")),
            count_timesteps=int(kwargs.get("count_timesteps", 50)),
            thin_steps=kwargs.get("thin_steps"),
            **{name: int(kwargs[key]) for key, name in (("count_regimes", "n_regimes"), ("count_levels", "n_levels"),
                                                         ("count_types", "n_types"), ("count_z_classes", "n_z_classes"))
               if key in kwargs})
        if hasattr(self.intensity_flow, "span_net"):
            self.intensity_flow.seq_length = int(seq_length)
        if hasattr(self.intensity_flow, "with_span"):
            self.intensity_flow.with_span = bool(kwargs.get("regime_span", True))
        # optional PatternFlow step count, apart from the other stages' sampling_timesteps
        self.panel_steps = int(kwargs["panel_steps"]) if kwargs.get("panel_steps") else None
        # ValueFlow Euler steps at sampling (default: the shared sampling steps)
        self.value_steps = int(kwargs["value_steps"]) if kwargs.get("value_steps") else None

        # panel_head == "joint_tm" replaces OccasionTimeFlow + PanelHead with
        # one shared-backbone module (see OccasionTimeMaskFlow docstring);
        # "joint_tmv" further folds Value into the same joint ODE (see
        # OccasionTimeMaskValueFlow docstring); otherwise time and panel stay
        # the original two separate modules.
        self.time_flow = None
        self.time_mask_flow = None
        self.time_mask_value_flow = None
        self.panel = None
        self.panel_flow = None
        if panel_head in ("seq_time_panel", "seq_panel_time"):
            # ordering ablation of joint_tm: separate time and panel flows, one
            # finished before the other starts. time_n_layer / panel_n_layer
            # split the joint backbone's depth to keep the parameter count close.
            time_first = panel_head == "seq_time_panel"
            n_time = int(kwargs.get("time_n_layer", 4))
            time_cls = OccasionTimeFlow if time_first else OccasionTimeGivenPanelFlow
            self.time_flow = time_cls(
                feature_size=feature_size, max_occasions=max_occasions,
                d_model=d_model, n_heads=n_heads, n_layer=n_time)
            self.panel_flow = OccasionPanelFlow(
                feature_size=feature_size, max_occasions=max_occasions,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("panel_n_layer", n_time)),
                tau_conditioned=time_first)
        elif panel_head == "joint_tmv":
            self.time_mask_value_flow = OccasionTimeMaskValueFlow(
                feature_size=feature_size, max_occasions=max_occasions,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
        elif panel_head == "joint_tm":
            self.time_mask_flow = OccasionTimeMaskFlow(
                feature_size=feature_size, max_occasions=max_occasions,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
        elif panel_head == "gapcode":
            self.time_mask_flow = OccasionGapCodeFlow(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
        elif panel_head == "joint_tm_thin":
            self.time_mask_flow = OccasionTimeMaskThinFlow(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
            self.time_mask_flow.restarts = int(kwargs.get("panel_restarts", 0))
        elif panel_head == "occasion":
            self.time_mask_flow = OccasionTokenFlow(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads, n_layer=int(kwargs.get("time_n_layer", 4)),
                n_types=int(kwargs.get("panel_types", 32)))
            self.time_mask_flow.exact_counts = bool(kwargs.get("panel_exact_counts", False))
            self.time_mask_flow.use_span = bool(kwargs.get("panel_use_span", False))
            if kwargs.get("panel_regime"):
                self.time_mask_flow.enable_regime()
        elif panel_head == "occasion_tail":
            # panel_gap_exact: how many of the commonest train gaps the gap codebook keeps exact (default 32)
            self.time_mask_flow = OccasionTokenTailFlow(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads, n_layer=int(kwargs.get("time_n_layer", 4)),
                n_types=int(kwargs.get("panel_types", 32)), n_exact=int(kwargs.get("panel_gap_exact", 32)))
            self.time_mask_flow.support_from_counts = bool(kwargs.get("panel_support", False))
            # panel_no_counts: panels first (OccasionTokenFlow.use_counts); only M is taken from the first stage
            self.time_mask_flow.use_counts = not bool(kwargs.get("panel_no_counts", False))
            # panel_exact_counts (sampling only): the panels end with exactly the stage-1 counts
            self.time_mask_flow.exact_counts = bool(kwargs.get("panel_exact_counts", False))
            assert self.time_mask_flow.use_counts or not (self.time_mask_flow.support_from_counts
                                                          or self.time_mask_flow.exact_counts)
        elif panel_head == "occasion_time":
            self.time_mask_flow = OccasionTokenTimeFlow(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads, n_layer=int(kwargs.get("time_n_layer", 4)),
                n_types=int(kwargs.get("panel_types", 32)), use_span=bool(kwargs.get("panel_use_span", True)))
        elif panel_head == "joint_tm_thin_nb":
            self.time_mask_flow = OccasionTimeMaskThinFlowNB(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
            self.time_mask_flow.restarts = int(kwargs.get("panel_restarts", 0))
        elif panel_head == "joint_tm_rounded":
            self.time_mask_flow = OccasionTimeMaskFlowRounded(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
        elif panel_head == "joint_tm_budget_gauss":
            self.time_mask_flow = OccasionTimeMaskBudgetGaussFlow(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
        elif panel_head == "joint_tm_budget":
            self.time_mask_flow = OccasionTimeMaskBudgetFlow(
                feature_size=feature_size, max_occasions=max_occasions, seq_length=seq_length,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
        else:
            self.time_flow = OccasionTimeFlow(
                feature_size=feature_size, max_occasions=max_occasions,
                d_model=d_model, n_heads=n_heads,
                n_layer=int(kwargs.get("time_n_layer", 4)))
            if panel_head == "codebook":
                if panel_codebook_path:
                    cb = np.load(panel_codebook_path).astype(np.float32)
                else:
                    # placeholder; call fit_codebook() with data before training.
                    # Loud on purpose: every row is the same "feature 0 only"
                    # pattern, so training on it silently degenerates the head.
                    import warnings
                    warnings.warn(
                        "OccasionFlow(panel_head='codebook'): no panel_codebook_path; "
                        "using an all-identical placeholder codebook. Call "
                        "fit_codebook(obs_mask) before training.", stacklevel=2)
                    cb = np.zeros((int(panel_codebook_size), self.feature_size), np.float32)
                    cb[:, 0] = 1.0
                self.panel = PanelHeadCodebook(feature_size, cb,
                                               d_hidden=int(kwargs.get("panel_hidden", 256)))
            elif panel_head == "binary_ar":
                self.panel = PanelHeadBinaryAR(
                    feature_size,
                    d_hidden=int(kwargs.get("panel_hidden", 256)),
                    panel_consistency_sigma=float(kwargs.get("panel_consistency_sigma", 0.0)),
                    panel_consistency_weight=float(kwargs.get("panel_consistency_weight", 0.0)),
                )
            else:
                raise ValueError(
                    f"panel_head must be one of {sorted(PANEL_HEADS)}, 'joint_tm', 'joint_tm_budget', 'joint_tm_budget_gauss', 'joint_tm_rounded', 'joint_tm_thin', 'joint_tm_thin_nb', 'gapcode', 'occasion', 'occasion_time', "
                    f"'joint_tmv', 'seq_time_panel', or 'seq_panel_time'; got {panel_head}")

        # joint_tmv folds Value into time_mask_value_flow; no separate ValueFlow.
        if self.time_mask_value_flow is None:
            from models.hierarchical_rectified_flow_final import ValueFlow
            self.value_flow = ValueFlow(
                seq_length=seq_length, feature_size=feature_size,
                d_model=int(kwargs.get("value_d_model", d_model)), n_heads=n_heads,
                n_layer_enc=int(kwargs.get("value_n_layer_enc", 3)),
                n_layer_dec=int(kwargs.get("value_n_layer_dec", 1)),
                sampling_timesteps=sampling_timesteps,
                **{k: v for k, v in kwargs.items()
                   if k not in ("value_d_model", "value_n_layer_enc", "value_n_layer_dec",
                                "intensity_hidden", "panel_hidden", "time_n_layer", "panel_n_layer",
                                "intensity_head", "count_head", "count_timesteps", "thin_steps", "panel_steps", "value_steps",
                                "count_regimes", "count_levels", "count_types", "count_z_classes",
                                "panel_restarts", "panel_types", "panel_gap_exact", "panel_exact_counts", "panel_use_span", "panel_regime", "panel_support",
                                "panel_no_counts", "regime_span",
                                "panel_consistency_sigma", "panel_consistency_weight")})
        else:
            self.value_flow = None

    # -- codebook fitting -------------------------------------------------
    @torch.no_grad()
    def fit_codebook(self, obs_mask):
        """Fill the codebook from data. No-op for the binary head."""
        if self.panel_head_name != "codebook":
            return None
        _, panel, valid, _, _ = grid_to_occasions(obs_mask, self.max_occasions)
        cb, cov = build_panel_codebook(panel[valid].cpu().numpy(), self.panel.K)
        self.panel.codebook.copy_(torch.as_tensor(cb, device=self.panel.codebook.device))
        return cov

    # -- helpers ----------------------------------------------------------
    def _positions(self, valid):
        Mm = valid.shape[1]
        pos = torch.arange(Mm, device=valid.device).float().unsqueeze(0)
        return pos / valid.sum(1, keepdim=True).clamp(min=1).float()

    @staticmethod
    def _bernoulli_panel(r, valid):
        """Feature-wise independent Bernoulli(r_f) panel at every live occasion,
        ignoring time and co-occurrence. An empty draw keeps one feature drawn
        in proportion to r, since an occasion exists because something was
        measured."""
        p = r.clamp(0.0, 1.0).unsqueeze(1).expand(-1, valid.shape[1], -1)
        panel = (torch.rand_like(p) < p) & valid.unsqueeze(-1)
        empty = valid & ~panel.any(-1)
        if empty.any():
            pick = torch.multinomial(p[empty] + 1e-12, 1)
            fix = torch.zeros_like(panel[empty])
            fix.scatter_(-1, pick, True)
            panel[empty] = fix
        return panel

    def _to_sparse_set(self, tau, panel, valid):
        """(tau, panel) -> the (B, N, 3) [value, feature, time] set the rest of
        the pipeline expects, with the value column left at 0 for the caller
        to fill via the returned (b_idx, local, s_idx, f_idx) indices. Times
        use the same normalisation as grid_to_set."""
        B = tau.shape[0]
        device = tau.device
        T = self.seq_length
        t_range = torch.arange(T, dtype=torch.float32, device=device)
        t_mean, t_std = t_range.mean(), t_range.std()

        live = panel & valid.unsqueeze(-1)
        # over the event cap: thin occasions uniformly in time (whole panels
        # kept) rather than dropping the tail of the stay
        keep_occ = uniform_occasion_subset(live.sum(-1), valid, max_events=self.max_events)
        live = live & keep_occ.unsqueeze(-1)
        b_idx, s_idx, f_idx = live.nonzero(as_tuple=True)
        counts = live.flatten(1).sum(1)
        N = int(min(self.max_events, max(int(counts.max().item()), 1)))
        offs = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
        local = torch.arange(b_idx.numel(), device=device) - offs[b_idx]
        keep = local < N          # only trims a residual few events after the occasion thinning
        b_idx, s_idx, f_idx, local = b_idx[keep], s_idx[keep], f_idx[keep], local[keep]

        out = torch.zeros(B, N, 3, device=device)
        t_idx = torch.round(tau[b_idx, s_idx] * (T - 1)).clamp(0, T - 1)
        out[b_idx, local, 1] = f_idx.float()
        out[b_idx, local, 2] = (t_idx - t_mean) / t_std
        return out, (b_idx, local, s_idx, f_idx)

    # -- training ---------------------------------------------------------
    def forward(self, x, obs_mask=None, **kwargs):
        if obs_mask is None:
            raise ValueError("OccasionFlow needs obs_mask; set return_mask=True on the dataset.")
        tau, panel, valid, M, r = grid_to_occasions(obs_mask, self.max_occasions)
        M_kept = valid.sum(1)
        cond = self.intensity_flow.encode(M_kept, r)
        pos = self._positions(valid)

        intensity_loss = self.intensity_flow._train_loss(M_kept, r)

        if self.time_mask_value_flow is not None:
            # value target: (B, M, F) real value at each (occasion, feature),
            # 0 where not observed then. t_idx is per-occasion (shared across
            # features, since an occasion IS one real timestamp).
            t_idx = torch.round(tau * (self.seq_length - 1)).long().clamp(0, self.seq_length - 1)
            value_grid = torch.gather(
                x, 1, t_idx.unsqueeze(-1).expand(-1, -1, self.feature_size)
            ) * panel.float()
            tmv_loss = self.time_mask_value_flow._train_loss(
                tau, panel, value_grid, valid, cond
            )
            time_loss = tmv_loss
            panel_loss = torch.zeros((), device=x.device)  # folded into time_loss
            value_loss = torch.zeros((), device=x.device)  # folded into time_loss
        elif self.time_mask_flow is not None:
            time_loss = self.time_mask_flow._train_loss(tau, panel, valid, cond)
            panel_loss = torch.zeros((), device=x.device)  # folded into time_loss

            sparse_set, (b_idx, local, s_idx, f_idx) = self._to_sparse_set(tau, panel, valid)
            t_grid = torch.round(tau[b_idx, s_idx] * (self.seq_length - 1)).long().clamp(0, self.seq_length - 1)
            sparse_set[b_idx, local, 0] = x[b_idx, t_grid, f_idx]
            event_mask = torch.zeros(sparse_set.shape[:2], dtype=torch.bool, device=sparse_set.device)
            event_mask[b_idx, local] = True
            value_loss = self.value_flow._train_loss(sparse_set, event_mask=event_mask)
        elif self.panel_flow is not None:
            # whichever of time / panel comes second is trained on the ground-
            # truth first one (sampled at inference), like the PanelHead path
            if self.panel_head_name == "seq_time_panel":
                time_loss = self.time_flow._train_loss(tau, valid, M_kept, r, cond)
                panel_loss = self.panel_flow._train_loss(panel, valid, cond, tau=tau)
            else:
                panel_loss = self.panel_flow._train_loss(panel, valid, cond)
                time_loss = self.time_flow._train_loss(tau, panel, valid, cond)

            sparse_set, (b_idx, local, s_idx, f_idx) = self._to_sparse_set(tau, panel, valid)
            t_grid = torch.round(tau[b_idx, s_idx] * (self.seq_length - 1)).long().clamp(0, self.seq_length - 1)
            sparse_set[b_idx, local, 0] = x[b_idx, t_grid, f_idx]
            event_mask = torch.zeros(sparse_set.shape[:2], dtype=torch.bool, device=sparse_set.device)
            event_mask[b_idx, local] = True
            value_loss = self.value_flow._train_loss(sparse_set, event_mask=event_mask)
        else:
            time_loss = self.time_flow._train_loss(tau, valid, M_kept, r, cond)
            panel_loss = self.panel._train_loss(tau, panel, valid, r, pos)

            sparse_set, (b_idx, local, s_idx, f_idx) = self._to_sparse_set(tau, panel, valid)
            t_grid = torch.round(tau[b_idx, s_idx] * (self.seq_length - 1)).long().clamp(0, self.seq_length - 1)
            sparse_set[b_idx, local, 0] = x[b_idx, t_grid, f_idx]
            event_mask = torch.zeros(sparse_set.shape[:2], dtype=torch.bool, device=sparse_set.device)
            event_mask[b_idx, local] = True
            value_loss = self.value_flow._train_loss(sparse_set, event_mask=event_mask)

        self.step += 1
        # keep the parts around so training loops can watch them separately:
        # a flat total hides which stage is (or is not) learning.
        self.last_losses = {
            "intensity": float(intensity_loss.detach()),
            "time": float(time_loss.detach()),
            "panel": float(panel_loss.detach()),
            "value": float(value_loss.detach()),
        }
        return intensity_loss + time_loss + panel_loss + value_loss

    # -- sampling ---------------------------------------------------------
    @torch.no_grad()
    def sample(self, batch_size, sampling_steps: Optional[int] = None, return_details=False):
        self.eval()
        steps = int(self.sampling_timesteps if sampling_steps is None else sampling_steps)
        if steps < 1:
            raise ValueError(f"sampling_steps must be >= 1, got {steps}")
        drawn = self.intensity_flow.sample(batch_size, steps=steps)
        M, r = drawn[0], drawn[1]
        cond = self.intensity_flow.encode(M, r)
        # an IntensityFlow that also draws the observation span hands it to the panel head
        cond_panel = torch.cat([cond] + [d.unsqueeze(-1) if d.dim() == 1 else d for d in drawn[2:]], -1)

        if self.time_mask_value_flow is not None:
            tau, panel, value, valid = self.time_mask_value_flow.sample(M, cond, steps=steps)
            sparse_set, (b_idx, local, s_idx, f_idx) = self._to_sparse_set(tau, panel, valid)
            sparse_set[b_idx, local, 0] = value[b_idx, s_idx, f_idx]
            event_mask = torch.zeros(sparse_set.shape[:2], dtype=torch.bool, device=sparse_set.device)
            event_mask[b_idx, local] = True
        else:
            if self.time_mask_flow is not None:
                tau, panel, valid = self.time_mask_flow.sample(M, cond_panel, steps=self.panel_steps or steps)
            elif self.panel_head_name == "seq_time_panel":
                tau, valid = self.time_flow.sample(M, r, cond, steps=steps)
                panel = self.panel_flow.sample(valid, cond, steps=steps, tau=tau)
            elif self.panel_head_name == "seq_panel_time":
                Mm = int(M.max().item())
                valid = torch.arange(Mm, device=M.device).unsqueeze(0) < M.unsqueeze(1)
                panel = self.panel_flow.sample(valid, cond, steps=steps)
                tau, panel, valid = self.time_flow.sample(M, cond, panel, steps=steps)
            else:
                tau, valid = self.time_flow.sample(M, r, cond, steps=steps)
                pos = self._positions(valid)
                panel = self.panel.sample(tau, valid, r, pos)
            if self.panel_override == "bernoulli_r":
                panel = self._bernoulli_panel(r, valid)
            elif self.panel_override is not None:
                raise ValueError(f"unknown panel_override {self.panel_override!r}")

            sparse_set, (b_idx, local, _, _) = self._to_sparse_set(tau, panel, valid)
            # explicit live-event mask from the scatter indices: a generated value
            # (or a feature-0 event) that lands on exactly 0 is still an event
            event_mask = torch.zeros(sparse_set.shape[:2], dtype=torch.bool, device=sparse_set.device)
            event_mask[b_idx, local] = True
            x_val = self.value_flow.sample(
                pattern_time=sparse_set[:, :, 2], pattern_type=sparse_set[:, :, 1].long(),
                event_mask=event_mask.float(), steps=self.value_steps or steps)
            sparse_set[:, :, 0] = x_val.squeeze(-1) * event_mask
        if return_details:
            return {"events": sparse_set, "event_mask": event_mask, "tau": tau,
                    "panel": panel, "valid": valid}
        return sparse_set

    def generate_mts(self, batch_size=16, return_details=False, **kwargs):
        return self.sample(batch_size, return_details=return_details)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints written before the (removed) conditioning-augmentation
        # option carry a `cond_aug_sigma` buffer that no longer exists; it
        # never affected the weights, so drop it rather than refuse to load.
        # Done at the per-module hook so it also applies when this model is
        # wrapped (e.g. ema_pytorch's online_model./ema_model. prefixes).
        state_dict.pop(prefix + "cond_aug_sigma", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
