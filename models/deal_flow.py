"""Bag stage by dealing ("u4"): the record's feature totals n (F,) are given together with its size M.

The M panels of a record are then a way of dealing n_f copies of every feature f over M occasions (a feature at most once per
occasion, no occasion empty). A masked flow over the M exchangeable occasions as in the bag stage of panel_first_flow, but a
masked occasion's panel is drawn given what is LEFT: c (F,) = the totals still to deal, U = the occasions still masked.
  - By exchangeability of the masked occasions, P(f in the panel | c, U) = c_f / U exactly; it is added to the member logits as
    log(c_f / U), so the network models only which features go together.
  - The true conditional has the support used here: a feature with c_f = 0 never appears, a feature with c_f = U appears in every
    remaining occasion, and the panel size k satisfies max(1, #forced) <= k <= min(#{c_f > 0}, sum(c) - (U - 1)).
    With these, every sample ends with c = 0: the totals are met exactly, for any weights, with no rounding or rejection.
Training computes c and U from the masked occasions of a real record (the sum of their panels), sampling from n minus what has
been dealt: the same input. Occasions revealed in one step are dealt one after another (c and U updated in between; the bag
summary h is shared), so they cannot overshoot. The time stage (b) is panel_first_flow's."""
import torch
import torch.nn as nn
import torch.nn.functional as F_

from models.panel_first_flow import OccasionPanelFirstFlow
from models.panel_set_tokens import PanelSetFlowK, _fourier


def deal_bounds(c, U):
    """c (n, F) left to deal, U (n,) occasions left -> forced (n, F) bool, lo (n,), hi (n,): the feasible panel sizes."""
    forced = (c >= U.unsqueeze(-1)) & (c > 0)
    lo = forced.sum(-1).clamp(min=1)
    hi = torch.minimum((c > 0).sum(-1), c.sum(-1) - (U - 1))
    return forced, lo, hi


class DealPanelFlow(PanelSetFlowK):
    """PanelSetFlowK (size, then one member per step) for a panel dealt from the totals left."""

    def __init__(self, F, d_model=128, **kwargs):
        super().__init__(F, d_model, steps=0, **kwargs)
        self.c_in = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.e_in = nn.Linear(32, d_model)            # the mean panel size left, sum(c) / U

    def _ctx(self, ctx, c, U):
        Uf = U.float().clamp(min=1).unsqueeze(-1)
        share = c.float() / Uf                                             # (n, F): base rate of each feature
        ctx = ctx + self.c_in(share @ self.emb) + self.e_in(_fourier(share.sum(-1)))
        return ctx, share.clamp(min=1e-30).log().masked_fill(c <= 0, float("-inf"))

    def _size_logits(self, ctx, lo, hi):
        k = torch.arange(1, self.K + 1, device=ctx.device).unsqueeze(0)
        return self.size_head(ctx).masked_fill((k < lo.unsqueeze(-1)) | (k > hi.unsqueeze(-1)), float("-inf"))

    def loss(self, ctx, target, c, U):
        forced, lo, hi = deal_bounds(c, U)
        ctx, prior = self._ctx(ctx, c, U)
        k = target.sum(-1)
        size_ce = F_.cross_entropy(self._size_logits(ctx, lo, hi), k - 1, reduction="none")
        s = torch.rand(target.shape[0], device=target.device)
        rev = forced | (target & (torch.rand(target.shape, device=target.device) < s.unsqueeze(-1)))
        hid = target & ~rev
        sc = self._scores(ctx, rev, k, s) + prior
        sc = sc.masked_fill(~hid.any(-1, keepdim=True), 0.0)       # a panel with nothing left to reveal: no member term (and no NaN)
        return size_ce - sc.log_softmax(-1).masked_fill(~hid, 0.0).sum(-1)

    @torch.no_grad()
    def sample(self, ctx, c, U):
        forced, lo, hi = deal_bounds(c, U)
        ctx, prior = self._ctx(ctx, c, U)
        k = torch.multinomial(self._size_logits(ctx, lo, hi).softmax(-1), 1).squeeze(-1) + 1
        rev = forced.clone()
        for _ in range(int((k - rev.sum(-1)).max())):
            act = ((k - rev.sum(-1)) > 0).nonzero(as_tuple=True)[0]
            if len(act) == 0:
                break
            sc = self._scores(ctx[act], rev[act], k[act], rev[act].sum(-1).float() / k[act].float()) + prior[act]
            rev[act, torch.multinomial(sc.softmax(-1), 1).squeeze(-1)] = True
        return rev


class OccasionDealFlow(OccasionPanelFirstFlow):
    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_heads=4, pf_layers=2, **kwargs):
        kwargs["pf_bag"] = True
        super().__init__(feature_size, max_occasions, seq_length, d_model=d_model, n_heads=n_heads, pf_layers=pf_layers, **kwargs)
        self.pf = DealPanelFlow(self.F, d_model, n_layer=pf_layers, n_heads=n_heads)

    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        dev = tau.device
        minute = torch.round(tau * (self.T - 1)).long().clamp(0, self.T - 1)
        panel = panel & valid.unsqueeze(-1)
        draw_t = (lambda: torch.rand(B, device=dev)) if self.t_dist == "uniform" else (lambda: self._flow_t(B, dev))
        # (b) the minutes, all panels given
        t = draw_t()
        shown = valid & (torch.rand(B, Mm, device=dev) < t.unsqueeze(-1))
        hidden = valid & ~shown
        minute_loss = tau.new_zeros(())
        if hidden.any():
            h, taken = self._time_states(cond, minute, panel, shown, valid, t)
            score, x = self._minute_logits(h, minute, panel, shown, taken)
            logits = self._placed_logits(score, x, self._occ_states).masked_fill(taken.unsqueeze(1), float("-inf")).log_softmax(-1)
            b, s = hidden.nonzero(as_tuple=True)
            minute_loss = -logits[b, s, minute[b, s]].mean()
        # (a) the bag, on its own clock: a masked occasion's panel given the totals left
        tb = draw_t()
        shown_b = valid & (torch.rand(B, Mm, device=dev) < tb.unsqueeze(-1))
        hidden_b = valid & ~shown_b
        panel_loss = tau.new_zeros(())
        if hidden_b.any():
            c = (panel & hidden_b.unsqueeze(-1)).sum(1)
            U = hidden_b.sum(1)
            bb, sb = hidden_b.nonzero(as_tuple=True)
            if len(bb) > self.pf_cap:
                keep = torch.randperm(len(bb), device=dev)[:self.pf_cap]
                bb, sb = bb[keep], sb[keep]
            hb = self._bag_summary(cond, panel, shown_b, valid, tb)
            panel_loss = self.pf.loss(hb[bb], panel[bb, sb], c[bb], U[bb]).mean()
        return minute_loss + panel_loss

    @staticmethod
    def _flow_t(B, dev):
        from models.simple_occasion_flow import sample_flow_t
        return sample_flow_t((B,), dev)

    @torch.no_grad()
    def sample(self, M, cond, steps=50, counts=None):
        """counts (B, F): the feature totals to deal (n_f <= M, sum(n) >= M); default: the last F entries of cond."""
        if counts is None:                      # stage 1 "totals" appends the totals to the condition (OccasionFlow.sample)
            assert cond.shape[-1] >= 1 + 2 * self.F, "the dealing bag stage needs the record's feature totals"
            counts = cond[:, 1 + self.F:1 + 2 * self.F].round().long()
        device, B = M.device, M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        minute = torch.zeros(B, Mm, dtype=torch.long, device=device)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        c = counts.long().clone()
        assert bool((c <= M.unsqueeze(-1)).all()) and bool((c.sum(-1) >= M).all()), "infeasible feature totals"
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        for k, t, hidden in self._schedule(valid, shown, M, self.bag_steps):   # (a) deal the bag
            h = self._bag_summary(cond, panel, shown, valid, t)
            first = shown.sum(1)                                 # masked occasions are the slots first, first + 1, ...
            U = hidden.sum(1)
            for j in range(int(k.max())):
                rows = (k > j).nonzero(as_tuple=True)[0]
                p = self.pf.sample(h[rows], c[rows], U[rows] - j)
                panel[rows, first[rows] + j] = p
                c[rows] -= p.long()
            shown |= hidden & ((hidden.long().cumsum(1) - 1) < k.unsqueeze(1))
        assert int(c.abs().sum()) == 0, "totals not met"
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        for k, t, hidden in self._schedule(valid, shown, M, steps):            # (b) the minutes
            order = torch.rand(B, Mm, device=device).masked_fill(~hidden, 2.0).argsort(1).argsort(1)
            new = hidden & (order < k.unsqueeze(1))
            h, taken = self._time_states(cond, minute, panel, shown, valid, t)
            score, x = self._minute_logits(h, minute, panel, shown, taken)
            minute = self._place(new, score, x, self._occ_states, taken, minute)
            shown |= new
        order = minute.masked_fill(~valid, self.T).argsort(1)
        minute = minute.gather(1, order)
        panel = panel.gather(1, order.unsqueeze(-1).expand(-1, -1, self.F)) & valid.unsqueeze(-1)
        return minute.float() / max(self.T - 1, 1) * valid, panel, valid
