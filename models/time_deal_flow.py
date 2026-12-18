"""Stage 2 "when, then which" by dealing ("u5"). Stage 1 gives the record's size M and feature totals n (the condition's rates).

  (a) when: the set of M distinct minutes, a masked flow over the occasions as OccasionSetFlowCross (every minute cross-attends
      to the revealed minutes), with no panel information; slow-start schedule.
  (b) which: the panels are dealt onto the M timed occasions from the totals n (models/deal_flow.DealPanelFlow): a masked flow
      over the occasions; every occasion is a token (its minute + its panel if dealt, else an "unknown" embedding), and a masked
      occasion's panel is drawn from its own state given what is left (c, U). The support rules of the dealing (a feature with
      c_f = 0 never, with c_f = U always, the size bounds) make the totals exact for any weights; log(c_f / U) is the prior of the
      member logits. Occasions revealed in one step are dealt one after another (c, U updated; the encoder states are shared)."""
import torch
import torch.nn as nn

from models.deal_flow import DealPanelFlow
from models.feature_panel_flow import slow_start_counts
from models.occasion_flow import _mlp
from models.simple_occasion_flow import OccasionSetFlowCross, sample_flow_t


class OccasionTimeDealFlow(OccasionSetFlowCross):
    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_heads=4, pf_layers=2, pf_cap=2048,
                 pf_grow=0.5, pf_deal_layers=4, **kwargs):
        for k in [k for k in kwargs if k.startswith("pf_")]:
            kwargs.pop(k)
        super().__init__(feature_size, max_occasions, seq_length, d_model=d_model, n_heads=n_heads, **kwargs)
        del self.type_head
        assert not self.count_feats, "u5 uses panel_count_feats false"
        self.grow, self.pf_cap = (float(pf_grow) or 0.5), int(pf_cap)
        self.pf = DealPanelFlow(self.F, d_model, n_layer=pf_layers, n_heads=n_heads)
        self.unknown = nn.Parameter(torch.zeros(d_model))
        self.deal_panel_in = _mlp(self.F, d_model, d_model, n_hidden=1)
        self.deal_cond_in = _mlp(self.F + 3, d_model, d_model, n_hidden=2)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.deal_enc = nn.TransformerEncoder(layer, num_layers=int(pf_deal_layers))

    def _deal_states(self, cond, minute, panel, shown, valid, t):
        """(b): every occasion's state (B, Mm, d); its panel is an input only where already dealt."""
        B, Mm = minute.shape
        M = valid.sum(1).float().clamp(min=1)
        ext = torch.cat([cond[:, :1 + self.F], ((valid & ~shown).sum(1).float() / M).unsqueeze(-1), t.view(B, 1)], -1)
        tok = self._minute_embed(minute) + torch.where(shown.unsqueeze(-1), self.deal_panel_in(panel.float()),
                                                       self.unknown.expand(B, Mm, -1))
        tokens = torch.cat([self.deal_cond_in(ext).unsqueeze(1), tok], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=minute.device), ~valid], 1)
        return self.deal_enc(tokens, src_key_padding_mask=pad)[:, 1:]

    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        dev = tau.device
        minute = torch.round(tau * (self.T - 1)).long().clamp(0, self.T - 1)
        panel = panel & valid.unsqueeze(-1)
        blank = torch.zeros_like(panel)
        draw_t = (lambda: torch.rand(B, device=dev)) if self.t_dist == "uniform" else (lambda: sample_flow_t((B,), dev))
        t = draw_t()                                                         # (a) the minutes
        shown = valid & (torch.rand(B, Mm, device=dev) < t.unsqueeze(-1))
        hidden = valid & ~shown
        minute_loss = tau.new_zeros(())
        if hidden.any():
            h, taken = self._query(cond, minute, blank, shown, valid, t)
            score, _ = self._minute_logits(h, minute, blank, shown, taken)
            logp = score.masked_fill(taken, float("-inf")).log_softmax(-1)
            b, s = hidden.nonzero(as_tuple=True)
            minute_loss = -logp[b, minute[b, s]].mean()
        tb = draw_t()                                                        # (b) the panels, dealt from what is left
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
            states = self._deal_states(cond, minute, panel, shown_b, valid, tb)
            panel_loss = self.pf.loss(states[bb, sb], panel[bb, sb], c[bb], U[bb]).mean()
        return minute_loss + panel_loss

    @torch.no_grad()
    def sample(self, M, cond, steps=50, counts=None):
        device, B = M.device, M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        if counts is None:                               # stage 1's rates r = n / M, encoded as 2 r - 1
            counts = torch.round((cond[:, 1:1 + self.F] + 1.0) * 0.5 * M.unsqueeze(-1).float())
        c = counts.long().clone()
        assert bool((c <= M.unsqueeze(-1)).all()) and bool((c.sum(-1) >= M).all()), "infeasible feature totals"
        minute = torch.zeros(B, Mm, dtype=torch.long, device=device)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        while True:                                      # (a) when
            hidden = valid & ~shown
            U = hidden.sum(1)
            if int(U.sum()) == 0:
                break
            k = slow_start_counts(shown.sum(1), U, self.grow)
            h, taken = self._query(cond, minute, panel, shown, valid, shown.sum(1).float() / M.clamp(min=1).float())
            score, _ = self._minute_logits(h, minute, panel, shown, taken)
            score = score.masked_fill(taken, float("-inf"))
            score = score - torch.log(-torch.log(torch.rand_like(score).clamp(1e-20, 1.0 - 1e-7)))
            kmax = int(k.max())
            draw = score.topk(kmax, -1).indices
            rank = hidden.long().cumsum(1) - 1
            new = hidden & (rank < k.unsqueeze(1))
            minute = torch.where(new, draw.gather(1, rank.clamp(0, kmax - 1)), minute)
            shown |= new
        minute = minute.masked_fill(~valid, self.T).sort(1).values.masked_fill(~valid, 0)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        rows_all = torch.arange(B, device=device)
        while True:                                      # (b) which: deal the totals onto the timed occasions
            hidden = valid & ~shown
            U = hidden.sum(1)
            if int(U.sum()) == 0:
                break
            k = slow_start_counts(shown.sum(1), U, self.grow)
            states = self._deal_states(cond, minute, panel, shown, valid, shown.sum(1).float() / M.clamp(min=1).float())
            order = torch.rand(B, Mm, device=device).masked_fill(~hidden, 2.0).argsort(1).argsort(1)   # random rank among the masked
            for j in range(int(k.max())):
                rows = (k > j).nonzero(as_tuple=True)[0]
                slot = (order[rows] == j).float().argmax(1)
                p = self.pf.sample(states[rows, slot], c[rows], U[rows] - j)
                panel[rows, slot] = p
                c[rows] -= p.long()
            shown |= hidden & (order < k.unsqueeze(1))
        assert int(c.abs().sum()) == 0, "totals not met"
        return minute.float() / max(self.T - 1, 1) * valid, panel & valid.unsqueeze(-1), valid
