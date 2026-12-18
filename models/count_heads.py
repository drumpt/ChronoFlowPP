"""Pluggable generators for L = a per-sample occasion/event count.

Three ways to put a generative model on a strictly-positive integer, from
simplest to most "flow-matching-native". All three share the interface

    _train_loss(L)            L: (B,) long          -> scalar loss
    sample(batch_size, steps) -> L_hat: (B,) long

so they drop into ``IntensityFlowCountHead`` (occasion_flow.py) as the
generator for the M-coordinate, leaving the (r | M) presence/slab machinery
in ``IntensityFlowSpikeSlab`` untouched.

1. ``CountCategorical`` -- p(L=k) = Softmax(logits)_k over {0,...,L_max}.
   L has no internal continuous structure to exploit here (single scalar,
   no upstream conditioning yet), so a direct K-way classifier is the
   baseline to beat before reaching for diffusion/flow machinery.

2. ``CountBinomialDiffusion`` -- pure-death (binomial-thinning) diffusion,
   in the spirit of CountsDiff. Forward: each of the L_0 data units
   independently "survives" to step i with probability alpha_i (alpha_0=1,
   alpha_T~0), so L_i | L_0 ~ Binomial(L_0, alpha_i). The network only has
   to do x0-prediction (predict p(L_0 | L_i, i)); the reverse posterior for
   binomial thinning has closed form (derived in the class docstring), so
   no separate score/rate network is needed for the reverse step itself.

3. ``CountBinomialFlowBirth`` -- birth-process flow matching. Couple each of
   the L final units to an i.i.d. Uniform(0,1) "birth time" tau_i, so
   l(t) = #{i : tau_i <= t} reproduces the Binomial(L, t) bridge exactly
   (same order-statistics trick OccasionTimeFlow uses for occasion times,
   here applied to the count itself). Conditional on l(t)=l, the L-l unborn
   units still have i.i.d. Uniform(t,1) birth times, so the exact bridge
   transition is births ~ Binomial(L - l, dt/(1-t)). The network predicts
   the posterior p(L | l, t) (categorical, cross-entropy) and sampling draws
   L_hat from it each step before applying that transition.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F_


def _mlp(d_in, d_hidden, d_out, n_hidden=2):
    layers = [nn.Linear(d_in, d_hidden), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(d_hidden, d_hidden), nn.SiLU()]
    layers += [nn.Linear(d_hidden, d_out)]
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# 1. Categorical baseline
# ---------------------------------------------------------------------------

class CountCategorical(nn.Module):
    def __init__(self, L_max, d_hidden=256, **kwargs):
        super().__init__()
        self.L_max = int(L_max)
        # unconditional: L has no upstream conditioning at this stage, so a
        # single learned logit vector *is* the model (a K-way categorical).
        self.logits = nn.Parameter(torch.zeros(self.L_max + 1))

    def _train_loss(self, L):
        target = L.long().clamp(0, self.L_max)
        logits = self.logits.unsqueeze(0).expand(L.shape[0], -1)
        return F_.cross_entropy(logits, target)

    @torch.no_grad()
    def sample(self, batch_size, steps=None, **kwargs):
        probs = torch.softmax(self.logits, dim=-1)
        idx = torch.multinomial(probs, batch_size, replacement=True)
        return idx.clamp(min=1).long()


# ---------------------------------------------------------------------------
# 2. Binomial-thinning diffusion (CountsDiff-style)
# ---------------------------------------------------------------------------

class CountBinomialDiffusion(nn.Module):
    """Forward: L_i | L_0 ~ Binomial(L_0, alpha_i), alpha_0=1, alpha_T~0.

    Reverse posterior (derived from independent per-unit survival): each of
    the L_0 units independently survives to step i with prob alpha_i, and
    "survives to i" implies "survived to i-1" (thinning only removes units
    as i grows). So for a unit that is *dead* by step i,

        P(alive at i-1 | dead at i) = (alpha_{i-1} - alpha_i) / (1 - alpha_i).

    Hence, given a predicted x0 = L_0_hat and the current L_i,

        L_{i-1} = L_i + Binomial(L_0_hat - L_i, p_i),
        p_i = (alpha_{i-1} - alpha_i) / (1 - alpha_i).

    Ancestral sampling only needs the network to predict p(L_0 | L_i, i);
    the reverse step itself is this closed-form shifted binomial.
    """

    def __init__(self, L_max, d_hidden=256, timesteps=50, **kwargs):
        super().__init__()
        self.L_max = int(L_max)
        self.T = int(timesteps)
        if self.T < 1:
            raise ValueError(f"timesteps must be >= 1, got {self.T}")

        i = torch.arange(self.T + 1, dtype=torch.float32)
        alpha = (1.0 - i / self.T).clamp(min=1e-4)
        alpha[0] = 1.0
        self.register_buffer("alpha", alpha)  # (T+1,)

        self.t_embed = _mlp(1, 64, d_hidden, n_hidden=1)
        self.l_embed = _mlp(1, 64, d_hidden, n_hidden=1)
        self.net = _mlp(d_hidden, d_hidden, self.L_max + 1, n_hidden=2)

    def _logits(self, Lt, i):
        h = self.l_embed((Lt.float() / self.L_max).unsqueeze(-1)) + \
            self.t_embed((i.float() / self.T).unsqueeze(-1))
        return self.net(h)

    def _train_loss(self, L):
        B = L.shape[0]
        device = L.device
        i = torch.randint(1, self.T + 1, (B,), device=device)
        alpha_i = self.alpha[i]
        Lt = torch.distributions.Binomial(
            total_count=L.float().clamp(min=0), probs=alpha_i
        ).sample()
        logits = self._logits(Lt, i)
        target = L.long().clamp(0, self.L_max)
        return F_.cross_entropy(logits, target)

    @torch.no_grad()
    def sample(self, batch_size, steps=None, **kwargs):
        device = self.alpha.device
        Lt = torch.zeros(batch_size, device=device)
        support = torch.arange(self.L_max + 1, device=device).unsqueeze(0)
        for i in range(self.T, 0, -1):
            idx = torch.full((batch_size,), i, device=device, dtype=torch.long)
            logits = self._logits(Lt, idx)
            probs = torch.softmax(logits, dim=-1)
            # only L0 >= Lt is a consistent x0-prediction; renormalise the
            # truncated tail instead of letting the network reason about it.
            valid = (support.float() >= Lt.unsqueeze(-1)).float()
            probs = (probs * valid)
            probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-8)
            L0_hat = torch.multinomial(probs, 1).squeeze(-1).float()

            alpha_prev = self.alpha[i - 1]
            alpha_curr = self.alpha[i]
            p = ((alpha_prev - alpha_curr) / (1.0 - alpha_curr).clamp(min=1e-8)).clamp(0.0, 1.0)
            n_dead = (L0_hat - Lt).clamp(min=0)
            births = torch.distributions.Binomial(total_count=n_dead, probs=p).sample()
            Lt = Lt + births
        return Lt.clamp(1, self.L_max).long()


# ---------------------------------------------------------------------------
# 3. Binomial-bridge birth-process flow matching
# ---------------------------------------------------------------------------

class CountBinomialFlowBirth(nn.Module):
    """l(t) = #{i : tau_i <= t}, tau_i ~iid Uniform(0,1) for the L final
    units, so l(t) | L ~ Binomial(L, t) exactly (this *is* the Binomial(L,t)
    bridge -- realised as order statistics of L uniforms, same trick as
    OccasionTimeFlow's monotone coupling).

    Given l(t)=l, the L-l unborn units have i.i.d. Uniform(t,1) birth times,
    so each is born in [t, t+dt] with probability dt/(1-t): the exact bridge
    transition is births ~ Binomial(L - l, dt/(1-t)), reaching L at t=1.

    The network predicts the full posterior p(L | l, t) as a categorical over
    {l, ..., L_max} (cross-entropy on the true L), and sampling draws L_hat
    from it at every step before applying that transition. Two earlier
    variants were wrong in different ways: regressing the hazard (L-l)/(1-t)
    had an unbounded target near t -> 1 that dominated the MSE (loss in the
    hundreds) and a Bernoulli(lambda*dt) step that saturated; regressing
    E[L | l, t] and pushing births toward that mean was a mean-field
    approximation that pulled a bimodal count toward its overall mean and
    washed the modes out. Sampling L_hat from the predicted posterior
    (x0-sampling, as CountBinomialDiffusion does) keeps the mixture.
    """

    def __init__(self, L_max, d_hidden=256, **kwargs):
        super().__init__()
        self.L_max = int(L_max)
        self.net = nn.Sequential(
            nn.Linear(2, d_hidden), nn.SiLU(),
            nn.Linear(d_hidden, d_hidden), nn.SiLU(),
            nn.Linear(d_hidden, self.L_max + 1),
        )
        self.register_buffer("support", torch.arange(self.L_max + 1, dtype=torch.float32))

    def _logits(self, l, t):
        h = torch.stack([l / self.L_max, t], dim=-1)
        logits = self.net(h)
        # L >= l(t) always; mask the impossible tail instead of learning it
        return logits.masked_fill(self.support.unsqueeze(0) < l.unsqueeze(-1), float("-inf"))

    def _train_loss(self, L):
        B = L.shape[0]
        device = L.device
        Lf = L.float().clamp(min=0)
        t = torch.rand(B, device=device)
        l = torch.distributions.Binomial(total_count=Lf, probs=t).sample()
        return F_.cross_entropy(self._logits(l, t), L.long().clamp(0, self.L_max))

    @torch.no_grad()
    def sample(self, batch_size, steps=50, **kwargs):
        device = next(self.parameters()).device
        steps = int(steps)
        l = torch.zeros(batch_size, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((batch_size,), i / steps, device=device)
            L_hat = torch.multinomial(torch.softmax(self._logits(l, t), dim=-1), 1).squeeze(-1).float()
            remaining = (L_hat - l).clamp(min=0)
            p = (dt / (1.0 - t)).clamp(0.0, 1.0)      # = 1 on the last step
            births = torch.distributions.Binomial(total_count=remaining, probs=p).sample()
            l = (l + births).clamp(max=self.L_max)
        return l.clamp(1, self.L_max).long()


COUNT_HEADS = {
    "categorical": CountCategorical,
    "binomial_diffusion": CountBinomialDiffusion,
    "binomial_fm": CountBinomialFlowBirth,
}
