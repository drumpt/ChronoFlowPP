"""Stage-1 count models for the simple ChronoFlow (models/simple_occasion_flow.py), all discrete.

IntensityThinFlowBB: IntensityThinFlow (one thinning layer: M from its learned distribution, then every measurement
born back along the thinning path) with a smooth count posterior: per feature, a mixture of n_mix beta-binomial
distributions over its total count n_f in {0..M} (zero included, so no separate monitoring-set layer) in place of a
free logit for every count. The posterior of the unborn U_f is that distribution at n_f,t + U_f times the exact
Binomial thinning likelihood, as in IntensityThinFlow.

IntensityMaskFlow: masked discrete flow matching over the set of features (each feature's whole count revealed at
once), the pattern stage's path one level up.

IntensityPresenceMaskFlow: the same over the monitoring set z only (with panel_no_counts in the pattern stage).

Importing this module registers them as OccasionFlow's intensity_head "thin_bb", "mask" and "presence_mask".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F_

from models import occasion_flow as _of
from models.occasion_flow import IntensityThinFlow


class IntensityThinFlowBB(IntensityThinFlow):
    n_mix = 3

    def __init__(self, feature_size, max_occasions, d_model=128, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, **kwargs)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 3 * self.n_mix))

    def _logits(self, M, nt, t):
        x = torch.cat([M.unsqueeze(-1), nt], -1)
        level = torch.stack([x.float() / self.max_occasions, x.float() / M[:, None].float()], -1)
        h = (self.count(x) + self.scalar(level) + self.pos.weight[None]
             + self.t_embed(t.view(-1, 1)).unsqueeze(1))
        w, a, b = self.head(self.encoder(h))[:, 1:].view(*nt.shape, 3, self.n_mix).unbind(-2)
        a, b = (F_.softplus(a) + 1e-3).unsqueeze(-2), (F_.softplus(b) + 1e-3).unsqueeze(-2)
        U = self.support.float()[None, None]
        n = nt.float().unsqueeze(-1)
        Mf = M.float().view(-1, 1, 1)
        tot = torch.minimum(n + U, Mf)
        lbeta = lambda x, y: torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)
        log_bb = (self._log_choose(Mf, tot).unsqueeze(-1) + lbeta(tot.unsqueeze(-1) + a, (Mf - tot).unsqueeze(-1) + b)
                  - lbeta(a, b))
        prior = torch.logsumexp(log_bb + F_.log_softmax(w, -1).unsqueeze(-2), -1)
        lik = self._log_choose(n + U, n) + U * torch.log1p(-t.clamp(max=1 - 1e-6)).view(-1, 1, 1)
        reachable = U <= (M[:, None] - nt).unsqueeze(-1)
        return (prior + lik).masked_fill(~reachable, float("-inf"))


_of.INTENSITY_HEADS.setdefault("thin_bb", IntensityThinFlowBB)


class IntensityMaskFlow(nn.Module):
    """Stage 1 by masked discrete flow matching over the set of features, the path of the pattern stage
    (OccasionSetFlow) one level up: the size M comes from its learned distribution, then every feature's count
    n_f in {0..M} is revealed with probability t and masked otherwise (t = 0: all masked; t = 1: the data). The
    posterior of a masked feature's count, given M, the revealed (feature, count) pairs and t, is a categorical
    over 0..M read from that feature's token after a Transformer over the 1 + F tokens (cross-entropy on the masked
    features). Sampling reveals every masked feature with probability h / (1 - t) over a step of length h (the
    exact bridge; the last step reveals the rest), its count drawn from that posterior; a step changes few of the
    F features, so their dependence is kept with few steps. Draws with sum_f n_f < M (an occasion with no
    measurement, impossible in the data) are redrawn. ``encode`` is IntensityFlow's."""

    t_dist = "logit_normal"      # "uniform": training t ~ U(0, 1)
    level_feats = True           # False: no count-level inputs (count / max_occasions, count / M) beside the embeddings

    def __init__(self, feature_size, max_occasions, d_model=128, n_layer=3, n_heads=4, dropout=0.1, thin_steps=None,
                 **kwargs):
        super().__init__()
        self.F, self.max_occasions = int(feature_size), int(max_occasions)
        self.thin_steps = int(thin_steps) if thin_steps else None
        self.size_logits = nn.Parameter(torch.zeros(self.max_occasions + 1))
        self.count = nn.Embedding(self.max_occasions + 2, d_model)          # last index: masked
        self.scalar = nn.Linear(2, d_model)
        self.pos = nn.Embedding(1 + self.F, d_model)
        self.t_embed = _of._mlp(1, 64, d_model, n_hidden=1)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.max_occasions + 1))
        self.register_buffer("support", torch.arange(self.max_occasions + 1), persistent=False)

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    def _size(self):
        return self.size_logits.masked_fill(self.support == 0, float("-inf")).log_softmax(-1)

    def _logits(self, M, n, shown, t):
        """Logits (B, F, max_occasions + 1) of every feature's count, support 0..M."""
        x = torch.cat([M.unsqueeze(-1), n.masked_fill(~shown, self.max_occasions + 1)], -1)
        seen = torch.cat([torch.ones_like(M, dtype=torch.bool).unsqueeze(-1), shown], -1).float()
        v = torch.cat([M.unsqueeze(-1), n], -1).float()
        level = torch.stack([v / self.max_occasions, v / M[:, None].float()], -1) * seen.unsqueeze(-1)
        h = self.count(x) + self.pos.weight[None] + self.t_embed(t.view(-1, 1)).unsqueeze(1)
        if self.level_feats:
            h = h + self.scalar(level)
        logits = self.head(self.encoder(h))[:, 1:]
        return logits.masked_fill(self.support[None, None] > M[:, None, None], float("-inf"))

    def _train_loss(self, M, r):
        M = M.long()
        n = torch.round(r * M.float().unsqueeze(-1)).long()
        t = torch.rand(len(M), device=M.device) if self.t_dist == "uniform" else _of.sample_flow_t((len(M),), M.device)
        shown = torch.rand(len(M), self.F, device=M.device) < t.unsqueeze(-1)
        loss_M = F_.nll_loss(self._size().expand(len(M), -1), M)
        hidden = ~shown
        if not hidden.any():
            return loss_M
        logp = self._logits(M, n, shown, t).log_softmax(-1)
        return loss_M - logp.gather(-1, n.unsqueeze(-1)).squeeze(-1)[hidden].mean()

    @torch.no_grad()
    def _draw(self, batch_size, steps, device):
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        n = torch.zeros(batch_size, self.F, dtype=torch.long, device=device)
        shown = torch.zeros(batch_size, self.F, dtype=torch.bool, device=device)
        grid = torch.linspace(0.0, 1.0, steps + 1).tolist()
        for i in range(steps):
            p = 1.0 if i == steps - 1 else (grid[i + 1] - grid[i]) / (1.0 - grid[i])
            new = ~shown & (torch.rand(batch_size, self.F, device=device) < p)
            if not new.any():
                continue
            probs = self._logits(M, n, shown, torch.full((batch_size,), grid[i], device=device)).softmax(-1)
            b, f = new.nonzero(as_tuple=True)
            n[b, f] = torch.multinomial(probs[b, f], 1).squeeze(-1)
            shown |= new
        return M, n

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.pos.weight.device
        steps = self.thin_steps or int(steps)
        M_out = torch.zeros(batch_size, dtype=torch.long, device=device)
        n_out = torch.zeros(batch_size, self.F, dtype=torch.long, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):
            idx = todo.nonzero(as_tuple=True)[0]
            M, n = self._draw(len(idx), int(steps), device)
            ok = n.sum(-1) >= M
            M_out[idx[ok]], n_out[idx[ok]] = M[ok], n[ok]
            todo[idx[ok]] = False
            if not todo.any():
                break
        else:
            raise RuntimeError("count draws kept leaving occasions without measurements")
        return M_out, n_out.float() / M_out.unsqueeze(-1).float()


_of.INTENSITY_HEADS.setdefault("mask", IntensityMaskFlow)


class IntensityMaskFlowExact(IntensityMaskFlow):
    """IntensityMaskFlow whose draws are always valid, with no redraw. A record needs sum_f n_f >= M (no occasion without
    a measurement). Given all the other totals, the true conditional of the last feature has the support
    n_f >= M - sum(others); it is applied when one feature is left (training: the cross-entropy over that support;
    sampling: the last feature is drawn from it). Records in which every occasion measures a single feature
    (sum n = M) sit exactly on that boundary; redrawing invalid draws, as IntensityMaskFlow.sample does, loses them.
    Sampling reveals the features in random order with the slow-start schedule (few first), one posterior per step."""
    grow = 0.5

    def _bounded(self, logits, M, n, shown):
        """Mask a row's logits below M - sum(revealed totals) where exactly one feature is still masked."""
        one = (~shown).sum(-1) == 1
        lb = (M - (n * shown).sum(-1)).clamp(min=0)
        out = one[:, None, None] & (~shown)[:, :, None] & (self.support[None, None] < lb[:, None, None])
        return logits.masked_fill(out, float("-inf"))

    def _train_loss(self, M, r):
        M = M.long()
        n = torch.round(r * M.float().unsqueeze(-1)).long()
        t = torch.rand(len(M), device=M.device) if self.t_dist == "uniform" else _of.sample_flow_t((len(M),), M.device)
        shown = torch.rand(len(M), self.F, device=M.device) < t.unsqueeze(-1)
        loss_M = F_.nll_loss(self._size().expand(len(M), -1), M)
        hidden = ~shown
        if not hidden.any():
            return loss_M
        logp = self._bounded(self._logits(M, n, shown, t), M, n, shown).log_softmax(-1)
        return loss_M - logp.gather(-1, n.unsqueeze(-1)).squeeze(-1)[hidden].mean()

    @torch.no_grad()
    def _draw(self, batch_size, steps, device):
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        n = torch.zeros(batch_size, self.F, dtype=torch.long, device=device)
        shown = torch.zeros(batch_size, self.F, dtype=torch.bool, device=device)
        rank = torch.rand(batch_size, self.F, device=device).argsort(1).argsort(1)      # the order of revealing
        done = 0
        while done < self.F:
            k = min(max(1, int(self.grow * done)), self.F - done)
            if done + k == self.F and k > 1:
                k -= 1                                             # the last feature gets a step of its own
            new = (rank >= done) & (rank < done + k)
            logits = self._logits(M, n, shown, torch.full((batch_size,), done / self.F, device=device))
            if k == 1 and done + 1 == self.F:
                logits = self._bounded(logits, M, n, shown)
            b, f = new.nonzero(as_tuple=True)
            n[b, f] = torch.multinomial(logits[b, f].softmax(-1), 1).squeeze(-1)
            shown |= new
            done += k
        return M, n

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        M, n = self._draw(batch_size, int(steps), self.pos.weight.device)
        return M, n.float() / M.unsqueeze(-1).float()


_of.INTENSITY_HEADS.setdefault("mask_exact", IntensityMaskFlowExact)


# simplification ablations of "mask" (screens; in a one-run config the same via count_t / count_level_feats / count_dropout)
class _MaskTU(IntensityMaskFlow):
    t_dist = "uniform"


class _MaskNL(IntensityMaskFlow):
    level_feats = False


class _MaskD0(IntensityMaskFlow):
    def __init__(self, feature_size, max_occasions, **kwargs):
        kwargs["dropout"] = 0.0
        super().__init__(feature_size, max_occasions, **kwargs)


for _k, _c in (("mask_tu", _MaskTU), ("mask_nl", _MaskNL), ("mask_d0", _MaskD0)):
    _of.INTENSITY_HEADS.setdefault(_k, _c)


class IntensityPresenceMaskFlow(IntensityMaskFlow):
    """Stage 1 as the size M and the monitoring set z (z_f = 1: feature f is measured at all in the stay), z by the
    same masked discrete flow over the set of features as IntensityMaskFlow with values in {0, 1}. How often each
    feature is measured is left to the pattern stage (panel_no_counts). ``encode(M, r)`` maps any rates to
    [2 M / max_occasions - 1, 2 z - 1] with z = 1[r > 0], so training (true r) and sampling (z) give the same
    condition; ``sample`` returns (M, z). Draws with no feature are redrawn."""

    def __init__(self, feature_size, max_occasions, d_model=128, n_layer=3, n_heads=4, dropout=0.1, thin_steps=None,
                 **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, n_layer=n_layer, n_heads=n_heads,
                         dropout=dropout, thin_steps=thin_steps)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2))

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), 2.0 * (r > 0).float() - 1.0], dim=-1)

    def _logits(self, M, n, shown, t):
        x = torch.cat([M.unsqueeze(-1), n.masked_fill(~shown, self.max_occasions + 1)], -1)
        seen = torch.cat([torch.ones_like(M, dtype=torch.bool).unsqueeze(-1), shown], -1).float()
        v = torch.cat([M.unsqueeze(-1).float() / self.max_occasions, n.float()], -1)
        level = torch.stack([v, v], -1) * seen.unsqueeze(-1)
        h = self.count(x) + self.scalar(level) + self.pos.weight[None] + self.t_embed(t.view(-1, 1)).unsqueeze(1)
        return self.head(self.encoder(h))[:, 1:]

    def _train_loss(self, M, r):
        return super()._train_loss(M, (r > 0).float() / M.float().unsqueeze(-1))

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.pos.weight.device
        steps = self.thin_steps or int(steps)
        M_out = torch.zeros(batch_size, dtype=torch.long, device=device)
        z_out = torch.zeros(batch_size, self.F, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        for _ in range(100):
            idx = todo.nonzero(as_tuple=True)[0]
            M, z = self._draw(len(idx), int(steps), device)
            ok = z.sum(-1) > 0
            M_out[idx[ok]], z_out[idx[ok]] = M[ok], z[ok].float()
            todo[idx[ok]] = False
            if not todo.any():
                break
        else:
            raise RuntimeError("monitoring-set draws kept coming out empty")
        return M_out, z_out


_of.INTENSITY_HEADS.setdefault("presence_mask", IntensityPresenceMaskFlow)


class IntensitySize(nn.Module):
    """Stage 1 as the size M alone (a learned categorical), for a pattern stage that draws the counts itself
    (pattern_joint) or is conditioned on M only. ``sample`` returns (M, zero rates); ``encode`` ignores r and gives
    [2 M / max_occasions - 1, -1, ..., -1] (the encoding of zero rates), so training and sampling hand the pattern
    stage the same condition. (Before 12/14 it encoded the true r in training, which a pattern stage that reads the
    condition, e.g. OccasionSetFlowCross, saw in training but not in sampling.)"""

    def __init__(self, feature_size, max_occasions, **kwargs):
        super().__init__()
        self.F, self.max_occasions = int(feature_size), int(max_occasions)
        self.size_logits = nn.Parameter(torch.zeros(self.max_occasions + 1))
        self.register_buffer("support", torch.arange(self.max_occasions + 1), persistent=False)

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), -torch.ones_like(r)], dim=-1)

    def _size(self):
        return self.size_logits.masked_fill(self.support == 0, float("-inf")).log_softmax(-1)

    def _train_loss(self, M, r):
        return F_.nll_loss(self._size().expand(len(M), -1), M.long())

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        M = torch.multinomial(self._size().exp().expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        return M, torch.zeros(batch_size, self.F, device=M.device)


_of.INTENSITY_HEADS.setdefault("size", IntensitySize)


class IntensityTotals(IntensityMaskFlow):
    """Stage 1 for the dealing bag stage (models/deal_flow.py): the size M from its learned distribution, then the
    feature totals n | M by IntensityMaskFlow's masked flow over the features. The condition handed to the later
    stages is the size alone (IntensitySize's encoding, the same in training and sampling); the totals go to the bag
    stage as counts (third output of ``sample``, appended to the condition by OccasionFlow.sample)."""

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), -torch.ones_like(r)], dim=-1)

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        M, r = super().sample(batch_size, steps=steps)
        return M, torch.zeros_like(r), torch.round(r * M.unsqueeze(-1).float())


_of.INTENSITY_HEADS.setdefault("totals", IntensityTotals)


class IntensityTotalsBin(IntensityTotals):
    """IntensityTotals with a structured count posterior: a masked feature's total given M and the revealed totals is
    a mixture of K binomials Bin(M, p_k) read from its token (weights and success probabilities), not a free
    categorical over 0..M. The support is exactly 0..M, a total is tied to M through the share p, zero (feature
    absent) and M (feature in every occasion) are the ends p -> 0 / 1, and the tail is a binomial's."""
    n_comp = 8

    def __init__(self, feature_size, max_occasions, d_model=128, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, **kwargs)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2 * self.n_comp))

    def _logits(self, M, n, shown, t):
        """Log-probabilities (B, F, max_occasions + 1) of every feature's total, support 0..M."""
        x = torch.cat([M.unsqueeze(-1), n.masked_fill(~shown, self.max_occasions + 1)], -1)
        seen = torch.cat([torch.ones_like(M, dtype=torch.bool).unsqueeze(-1), shown], -1).float()
        v = torch.cat([M.unsqueeze(-1), n], -1).float()
        level = torch.stack([v / self.max_occasions, v / M[:, None].float()], -1) * seen.unsqueeze(-1)
        h = self.count(x) + self.pos.weight[None] + self.t_embed(t.view(-1, 1)).unsqueeze(1)
        if self.level_feats:
            h = h + self.scalar(level)
        out = self.head(self.encoder(h))[:, 1:]                                   # (B, F, 2 K)
        log_w = out[..., :self.n_comp].log_softmax(-1).unsqueeze(-2)               # (B, F, 1, K)
        lp = F_.logsigmoid(out[..., self.n_comp:]).unsqueeze(-2)                   # log p_k
        lq = F_.logsigmoid(-out[..., self.n_comp:]).unsqueeze(-2)                  # log (1 - p_k)
        k = self.support.float().view(1, 1, -1, 1)                                 # (1, 1, S, 1)
        Mf = M.float().view(-1, 1, 1, 1)
        rest = (Mf - k).clamp(min=0.0)
        log_binom = torch.lgamma(Mf + 1.0) - torch.lgamma(k + 1.0) - torch.lgamma(rest + 1.0) + k * lp + rest * lq
        logp = torch.logsumexp(log_w + log_binom, -1)                              # (B, F, S)
        return logp.masked_fill(self.support[None, None] > M[:, None, None], float("-inf"))


_of.INTENSITY_HEADS.setdefault("totals_bin", IntensityTotalsBin)

# the simple model's class, importable from here so that a config naming models.simple_counts.SimpleOccasionFlow
# has "thin_bb" registered before the model is built
from models.simple_occasion_flow import SimpleOccasionFlow  # noqa: E402,F401


class CodebookOccasionFlow(_of.OccasionFlow):
    """The original OccasionFlow with the occasion-token pattern stage over the gap codebook (panel_head "occasion" /
    "occasion_tail"). The codebook (the n_exact commonest training gaps and the log-spaced bucket edges) is read from
    ``gap_codebook_path`` (fitted on the training split by obsflow/fit_gap_codebook.py) when the model is built, so it is
    fixed before training and present in every copy of the model: the EMA copy does not update integer buffers."""

    def __init__(self, *args, gap_codebook_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.panel_head_name in ("occasion", "occasion_tail") and gap_codebook_path, "needs the gap codebook"
        import numpy as np
        z = np.load(gap_codebook_path)
        tm = self.time_mask_flow
        assert z["exact"].shape == tuple(tm.exact.shape) and z["edges"].shape == tuple(tm.edges.shape)
        tm.exact.copy_(torch.as_tensor(z["exact"], dtype=torch.long))
        tm.edges.copy_(torch.as_tensor(z["edges"], dtype=torch.long))


class IntensityCountsThenSize(IntensityMaskFlow):
    """Stage 1 with the counts first and the number of occasions last, so every draw is a valid stay (no redraws):
    the per-feature counts n_f in {0..max_occasions} by IntensityMaskFlow's masked discrete flow over the set of
    features (the size token stays masked), then the size M from a categorical over its exact support given the
    counts, max_f n_f <= M <= min(sum_f n_f, max_occasions) (an occasion holds at least one measurement and a feature
    is measured at most once per occasion), read from the size token once every count is revealed. Trained by
    cross-entropy on the masked counts plus cross-entropy of M given all counts. ``sample`` returns (M, n / M) like
    IntensityMaskFlow; a draw with no measurement at all (no valid M) is redrawn."""

    def __init__(self, feature_size, max_occasions, d_model=128, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, **kwargs)
        del self.size_logits
        self.size_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.max_occasions + 1))

    def _hidden(self, n, shown, t):
        """Transformer output (B, 1 + F, d); token 0 (the size) always masked."""
        B = n.shape[0]
        W = self.max_occasions
        x = torch.cat([n.new_full((B, 1), W + 1), n.masked_fill(~shown, W + 1)], -1)
        h = self.count(x) + self.pos.weight[None] + self.t_embed(t.view(-1, 1)).unsqueeze(1)
        if self.level_feats:
            v = torch.cat([n.new_zeros(B, 1), n], -1).float() / W
            seen = torch.cat([shown.new_zeros(B, 1), shown], -1).float()
            h = h + self.scalar(torch.stack([v, v.sqrt()], -1) * seen.unsqueeze(-1))
        return self.encoder(h)

    def _count_logits(self, n, shown, t):
        return self.head(self._hidden(n, shown, t))[:, 1:]

    def _size_logits(self, n):
        B = n.shape[0]
        h = self._hidden(n, torch.ones_like(n, dtype=torch.bool), n.new_ones(B).float())
        lo, hi = n.max(-1).values.clamp(min=1), n.sum(-1).clamp(max=self.max_occasions)
        sup = self.support[None]
        return self.size_head(h[:, 0]).masked_fill((sup < lo[:, None]) | (sup > hi[:, None]), float("-inf"))

    def _train_loss(self, M, r):
        M = M.long()
        n = torch.round(r * M.float().unsqueeze(-1)).long()
        t = torch.rand(len(M), device=M.device) if self.t_dist == "uniform" else _of.sample_flow_t((len(M),), M.device)
        shown = torch.rand(len(M), self.F, device=M.device) < t.unsqueeze(-1)
        loss_M = F_.cross_entropy(self._size_logits(n), M)
        hidden = ~shown
        if not hidden.any():
            return loss_M
        logp = self._count_logits(n, shown, t).log_softmax(-1)
        return loss_M - logp.gather(-1, n.unsqueeze(-1)).squeeze(-1)[hidden].mean()

    @torch.no_grad()
    def _draw(self, batch_size, steps, device):
        n = torch.zeros(batch_size, self.F, dtype=torch.long, device=device)
        shown = torch.zeros(batch_size, self.F, dtype=torch.bool, device=device)
        grid = torch.linspace(0.0, 1.0, steps + 1).tolist()
        for i in range(steps):
            p = 1.0 if i == steps - 1 else (grid[i + 1] - grid[i]) / (1.0 - grid[i])
            new = ~shown & (torch.rand(batch_size, self.F, device=device) < p)
            if not new.any():
                continue
            probs = self._count_logits(n, shown, torch.full((batch_size,), grid[i], device=device)).softmax(-1)
            b, f = new.nonzero(as_tuple=True)
            n[b, f] = torch.multinomial(probs[b, f], 1).squeeze(-1)
            shown |= new
        M = torch.zeros(batch_size, dtype=torch.long, device=device)
        ok = n.sum(-1) > 0
        if ok.any():
            M[ok] = torch.multinomial(self._size_logits(n[ok]).softmax(-1), 1).squeeze(-1)
        return M, n

    @torch.no_grad()
    def sample(self, batch_size, steps=50):
        device = self.pos.weight.device
        steps = self.thin_steps or int(steps)
        M_out = torch.zeros(batch_size, dtype=torch.long, device=device)
        n_out = torch.zeros(batch_size, self.F, dtype=torch.long, device=device)
        todo = torch.ones(batch_size, dtype=torch.bool, device=device)
        self.redrawn = 0
        for _ in range(100):
            idx = todo.nonzero(as_tuple=True)[0]
            M, n = self._draw(len(idx), int(steps), device)
            ok = M > 0
            self.redrawn += int((~ok).sum())
            M_out[idx[ok]], n_out[idx[ok]] = M[ok], n[ok]
            todo[idx[ok]] = False
            if not todo.any():
                break
        else:
            raise RuntimeError("count draws kept coming out empty")
        return M_out, n_out.float() / M_out.unsqueeze(-1).float()


_of.INTENSITY_HEADS.setdefault("counts_size", IntensityCountsThenSize)


class _CountsSizeTU(IntensityCountsThenSize):    # screen: uniform training t (count_t: uniform in a one-run config)
    t_dist = "uniform"


_of.INTENSITY_HEADS.setdefault("counts_size_tu", _CountsSizeTU)


class IntensityCountsThenSizeBinomial(IntensityCountsThenSize):
    """IntensityCountsThenSize with a one-parameter size given the counts: the occasions beyond the most-measured
    feature's count, K = M - max_f n_f, are Binomial(S - max_f n_f, pi) with S = min(sum_f n_f, max_occasions) and
    pi read from the size token. A free categorical over the support memorizes M for every training count vector
    (train NLL 0.02, held-out 7.9 on eICU); one probability per record cannot."""

    def __init__(self, feature_size, max_occasions, d_model=128, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, **kwargs)
        self.size_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def _size_logits(self, n):
        B = n.shape[0]
        h = self._hidden(n, torch.ones_like(n, dtype=torch.bool), n.new_ones(B).float())
        lo, hi = n.max(-1).values.clamp(min=1), n.sum(-1).clamp(max=self.max_occasions)
        N = (hi - lo).clamp(min=0).float()[:, None]
        k = (self.support[None] - lo[:, None]).float()
        a = self.size_head(h[:, 0])                              # logit pi
        logp = (torch.lgamma(N + 1) - torch.lgamma(k.clamp(min=0) + 1) - torch.lgamma((N - k).clamp(min=0) + 1)
                + k * F_.logsigmoid(a) + (N - k) * F_.logsigmoid(-a))
        return logp.masked_fill((k < 0) | (k > N), float("-inf"))


class _CountsSizeBinomTU(IntensityCountsThenSizeBinomial):
    t_dist = "uniform"


_of.INTENSITY_HEADS.setdefault("counts_binom", IntensityCountsThenSizeBinomial)
_of.INTENSITY_HEADS.setdefault("counts_binom_tu", _CountsSizeBinomTU)


class IntensityCountsThenSizeMLP(IntensityCountsThenSizeBinomial):
    """IntensityCountsThenSizeBinomial with pi from a small MLP of the count vector (n / max_occasions) instead of the
    shared Transformer's size token, which memorizes each training stay's M (eICU, 90/10 split of the train stays:
    held-out NLL 2.59 and E[M|n] - M = -0.43 for the token; 2.39 and -0.12 for the MLP at the same 30k updates)."""

    def __init__(self, feature_size, max_occasions, d_model=128, **kwargs):
        super().__init__(feature_size, max_occasions, d_model=d_model, **kwargs)
        del self.size_head
        self.size_mlp = _of._mlp(self.F, 256, 1, n_hidden=2)

    def _size_logits(self, n):
        lo, hi = n.max(-1).values.clamp(min=1), n.sum(-1).clamp(max=self.max_occasions)
        N = (hi - lo).clamp(min=0).float()[:, None]
        k = (self.support[None] - lo[:, None]).float()
        a = self.size_mlp(n.float() / self.max_occasions)
        logp = (torch.lgamma(N + 1) - torch.lgamma(k.clamp(min=0) + 1) - torch.lgamma((N - k).clamp(min=0) + 1)
                + k * F_.logsigmoid(a) + (N - k) * F_.logsigmoid(-a))
        return logp.masked_fill((k < 0) | (k > N), float("-inf"))


class _CountsSizeMLPTU(IntensityCountsThenSizeMLP):
    t_dist = "uniform"


_of.INTENSITY_HEADS.setdefault("counts_bm", IntensityCountsThenSizeMLP)
_of.INTENSITY_HEADS.setdefault("counts_bm_tu", _CountsSizeMLPTU)


class IntensityPanelMixture(nn.Module):
    """Stage 1 as the column sums of a stay's panels. A stay is a stay type c ~ pi (K types), its number of occasions
    M | c ~ Categorical (per type), and M panels drawn i.i.d. given c from a mixture of T non-empty independent-feature
    panel types shared by all stay types, q_c(b) = sum_t w_ct prod_f Bern(b_f; theta_tf) / (1 - prod_f (1 - theta_tf)).
    The counts are the column sums n_f = sum_j b_jf, so every draw is a valid stay (n_f <= M <= sum_f n_f) and the
    joint structure of the counts comes from which features are measured together. Trained by the exact
    log-likelihood of (M, panels) (the panels of the training stays; the stay type is summed out); sampled in one shot
    (no steps). ``encode`` / ``sample`` as IntensityMaskFlow: sample returns (M, n / M). The training panels are passed
    by SimpleOccasionFlow (``uses_panels``)."""
    uses_panels = True
    n_stay, n_panel = 128, 64

    def __init__(self, feature_size, max_occasions, thin_steps=None, **kwargs):
        super().__init__()
        self.F, self.max_occasions = int(feature_size), int(max_occasions)
        K, T = self.n_stay, self.n_panel
        self.stay_logits = nn.Parameter(torch.zeros(K))
        if self.m_kind == "nb":
            self.log_mu = nn.Parameter(torch.full((K,), 3.4) + 0.3 * torch.randn(K))
            self.log_phi = nn.Parameter(torch.zeros(K))
        else:
            self.stay_size_logits = nn.Parameter(torch.zeros(K, self.max_occasions + 1))
        self.mix_logits = nn.Parameter(0.01 * torch.randn(K, T))
        self.panel_logits = nn.Parameter(torch.randn(T, self.F))
        self.register_buffer("support", torch.arange(self.max_occasions + 1), persistent=False)
        self._panels = None

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.max_occasions) / self.max_occasions) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    @torch.no_grad()
    def init_from(self, M, n=None):
        """Starting point for fitting: every stay type's size distribution at the training stays' M histogram."""
        if self.m_kind == "nb":
            self.log_mu.fill_(float(M.float().mean().log()))
        else:
            h = torch.bincount(M.long().cpu(), minlength=self.max_occasions + 1).float() + 0.5
            self.stay_size_logits.copy_(h.log().to(self.stay_size_logits.device).expand_as(self.stay_size_logits))

    m_kind = "cat"           # M | c: "cat" free categorical, "nb" NegBin(mu_c, phi_c) truncated to 1..max_occasions

    def _log_size(self):
        if self.m_kind == "nb":
            mu, phi, m = self.log_mu.exp()[:, None], self.log_phi.exp()[:, None], self.support[None].float()
            lg = (torch.lgamma(m + phi) - torch.lgamma(phi) - torch.lgamma(m + 1)
                  + phi * torch.log(phi / (phi + mu)) + m * torch.log(mu / (phi + mu)))
        else:
            lg = self.stay_size_logits
        return lg.masked_fill(self.support[None] == 0, float("-inf")).log_softmax(-1)

    def log_lik(self, M, panel, valid):
        """log p(M, panels) per stay (B,)."""
        lp, ln = F_.logsigmoid(self.panel_logits), F_.logsigmoid(-self.panel_logits)          # (T, F)
        log_ne = torch.log(-torch.expm1(ln.sum(-1).clamp(max=-1e-7)))                           # (T,)
        b = panel.float()
        lq = b @ lp.T + (1.0 - b) @ ln.T - log_ne                                               # (B, Mm, T)
        mx = lq.max(-1, keepdim=True).values
        occ = torch.log((lq - mx).exp() @ self.mix_logits.softmax(-1).T + 1e-30) + mx           # (B, Mm, K)
        stay = (occ * valid.unsqueeze(-1).float()).sum(1)                                       # (B, K)
        lM = self._log_size()[:, M.long()].T                                                    # (B, K)
        return torch.logsumexp(self.stay_logits.log_softmax(-1) + lM + stay, -1)

    def _train_loss(self, M, r):
        if self._panels is None:
            raise RuntimeError("IntensityPanelMixture needs the training panels (SimpleOccasionFlow passes them)")
        panel, valid = self._panels
        self._panels = None
        return -self.log_lik(M, panel, valid).mean() / self.F

    @torch.no_grad()
    def sample(self, batch_size, steps=None):
        device = self.panel_logits.device
        c = torch.multinomial(self.stay_logits.softmax(-1).expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        M = torch.multinomial(self._log_size()[c].exp(), 1).squeeze(-1)
        Mm = int(M.max())
        t = torch.multinomial(self.mix_logits.softmax(-1)[c], Mm, replacement=True)            # (B, Mm)
        lg = self.panel_logits[t]                                                               # (B, Mm, F)
        log_off = F_.logsigmoid(-lg)
        before = torch.cumsum(log_off, -1) - log_off
        first = torch.multinomial((F_.logsigmoid(lg) + before).softmax(-1).view(-1, self.F), 1).view(batch_size, Mm)
        idx = torch.arange(self.F, device=device)
        bits = torch.rand_like(lg) < torch.sigmoid(lg)
        panel = (bits & (idx > first.unsqueeze(-1))) | (idx == first.unsqueeze(-1))
        live = torch.arange(Mm, device=device)[None] < M[:, None]
        n = (panel & live.unsqueeze(-1)).sum(1)
        return M, n.float() / M.unsqueeze(-1).float()


def _panel_mix(K, T, m="cat"):
    return type(f"IntensityPanelMixture_{K}_{T}_{m}", (IntensityPanelMixture,), {"n_stay": K, "n_panel": T, "m_kind": m})


_of.INTENSITY_HEADS.setdefault("panel_mix", IntensityPanelMixture)
for _K, _T in ((64, 32), (128, 64), (256, 64), (256, 128), (512, 64), (1024, 64), (2048, 64), (1024, 128)):
    _of.INTENSITY_HEADS.setdefault(f"panel_mix_{_K}_{_T}", _panel_mix(_K, _T))
    _of.INTENSITY_HEADS.setdefault(f"panel_mix_{_K}_{_T}_nb", _panel_mix(_K, _T, "nb"))
import models.stat_count_models  # noqa: E402,F401  (registers the stat_* heads)


class IntensityPanelMixtureOffsets(IntensityPanelMixture):
    """IntensityPanelMixture whose stay types also shift every feature's measurement odds: a panel of stay type c and
    panel type t is prod_f Bern(b_f; sigmoid(theta_tf + delta_cf)) restricted to non-empty. The panel types say which
    features are measured together, the stay type how often each feature is measured in that stay (the free
    per-feature rates of the latent-class statistical models, which the shared panel types alone lack)."""
    n_stay, n_panel, m_kind = 128, 32, "cat"

    def __init__(self, feature_size, max_occasions, **kwargs):
        super().__init__(feature_size, max_occasions, **kwargs)
        self.delta = nn.Parameter(torch.zeros(self.n_stay, self.F))

    def log_lik(self, M, panel, valid):
        lg = self.panel_logits[None] + self.delta[:, None]                                   # (K, T, F)
        lp, ln = F_.logsigmoid(lg), F_.logsigmoid(-lg)
        log_ne = torch.log(-torch.expm1(ln.sum(-1).clamp(max=-1e-7)))                         # (K, T)
        b = panel.float()
        K, T = self.n_stay, self.n_panel
        lq = (b @ lp.reshape(K * T, -1).T + (1.0 - b) @ ln.reshape(K * T, -1).T).view(*b.shape[:2], K, T) - log_ne
        occ = torch.logsumexp(lq + self.mix_logits.log_softmax(-1), -1)                       # (B, Mm, K)
        stay = (occ * valid.unsqueeze(-1).float()).sum(1)
        lM = self._log_size()[:, M.long()].T
        return torch.logsumexp(self.stay_logits.log_softmax(-1) + lM + stay, -1)

    @torch.no_grad()
    def sample(self, batch_size, steps=None):
        device = self.panel_logits.device
        c = torch.multinomial(self.stay_logits.softmax(-1).expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        M = torch.multinomial(self._log_size()[c].exp(), 1).squeeze(-1)
        Mm = int(M.max())
        t = torch.multinomial(self.mix_logits.softmax(-1)[c], Mm, replacement=True)
        lg = self.panel_logits[t] + self.delta[c][:, None]                                   # (B, Mm, F)
        log_off = F_.logsigmoid(-lg)
        before = torch.cumsum(log_off, -1) - log_off
        first = torch.multinomial((F_.logsigmoid(lg) + before).softmax(-1).view(-1, self.F), 1).view(batch_size, Mm)
        idx = torch.arange(self.F, device=device)
        bits = torch.rand_like(lg) < torch.sigmoid(lg)
        panel = (bits & (idx > first.unsqueeze(-1))) | (idx == first.unsqueeze(-1))
        live = torch.arange(Mm, device=device)[None] < M[:, None]
        n = (panel & live.unsqueeze(-1)).sum(1)
        return M, n.float() / M.unsqueeze(-1).float()


for _K, _T in ((64, 16), (128, 32), (256, 32), (128, 64)):
    for _m in ("cat", "nb"):
        _of.INTENSITY_HEADS.setdefault(f"panel_mixd_{_K}_{_T}_{_m}", type(
            f"IntensityPanelMixtureOffsets_{_K}_{_T}_{_m}", (IntensityPanelMixtureOffsets,),
            {"n_stay": _K, "n_panel": _T, "m_kind": _m}))
for _K, _T in ((256, 256), (1024, 256)):
    _of.INTENSITY_HEADS.setdefault(f"panel_mix_{_K}_{_T}_nb", _panel_mix(_K, _T, "nb"))


def _totals_head(base):
    """A stage-1 head that draws (M, r = n / M), turned into the "totals" interface of the dealing bag stage
    (models/deal_flow.py): the condition handed on is the size alone, the totals n go to the bag stage as counts."""
    class Totals(base):
        def encode(self, M, r):
            W = getattr(self, "max_occasions", None) or self.W          # StatCounts names the largest size W
            m_norm = (2.0 * M.float().clamp(1, W) / W) - 1.0
            return torch.cat([m_norm.unsqueeze(-1), -torch.ones_like(r)], dim=-1)

        @torch.no_grad()
        def sample(self, batch_size, steps=None):
            M, r = super().sample(batch_size, steps=steps)
            return M, torch.zeros_like(r), torch.round(r * M.unsqueeze(-1).float())
    Totals.__name__ = "Totals" + base.__name__
    return Totals


for _name in [k for k in list(_of.INTENSITY_HEADS) if k.startswith("class_panels_")]:
    _of.INTENSITY_HEADS.setdefault("totals_" + _name, _totals_head(_of.INTENSITY_HEADS[_name]))
