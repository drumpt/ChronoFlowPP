"""Stage 2 "what, when, which goes where" ("u6"). Stage 1 gives only the record's size M.

  (a) what: the M panels as a bag, no time (panel_first_flow's bag stage): a masked flow over the M exchangeable occasions.
  (b) when: the set of M distinct minutes given the bag (its feature totals as the condition; with pf_when = "bag" the bag's
      panels are also tokens of the summary encoder). A masked flow over the occasions as OccasionSetFlowCross.
  (c) which goes where: a masked flow over the matching of the bag's panels to the M minutes. Tokens: every minute (with its
      panel if matched, else an "unknown" embedding) and every panel still unmatched (untimed). A masked minute draws one
      of the unmatched panels, logits <q(minute state), g(panel state)>; equal panels are interchangeable.
Panels are moved whole, so the bag's feature totals and co-measured groups are kept exactly. Slow-start schedule in all
three flows; minutes matched in one step draw in turn from the panels still unmatched."""
import torch
import torch.nn as nn

from models.feature_panel_flow import slow_start_counts
from models.occasion_flow import _mlp
from models.panel_first_flow import OccasionPanelFirstFlow
from models.simple_occasion_flow import sample_flow_t


class OccasionBagMatchFlow(OccasionPanelFirstFlow):
    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_heads=4, pf_grow=0.5, pf_match_layers=4,
                 pf_when="totals", **kwargs):
        kwargs["pf_bag"] = True
        super().__init__(feature_size, max_occasions, seq_length, d_model=d_model, n_heads=n_heads,
                         pf_grow=(float(pf_grow) or 0.5), **kwargs)
        assert not self.count_feats, "u6 uses panel_count_feats false"
        self.when_bag = str(pf_when) == "bag"
        self.unknown = nn.Parameter(torch.zeros(d_model))
        self.match_panel_in = _mlp(self.F, d_model, d_model, n_hidden=1)
        self.match_cond_in = _mlp(self.F + 3, d_model, d_model, n_hidden=2)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.match_enc = nn.TransformerEncoder(layer, num_layers=int(pf_match_layers))

    # -- pieces -------------------------------------------------------------
    def _bag_cond(self, cond, bag, valid):
        """The condition of (b) and (c): the size and the bag's feature rates n / M, encoded as 2 r - 1."""
        M = valid.sum(1).float().clamp(min=1)
        return torch.cat([cond[:, :1], 2.0 * (bag & valid.unsqueeze(-1)).sum(1).float() / M.unsqueeze(-1) - 1.0], -1)

    def _when(self, cond_b, minute, shown, valid, t, bag):
        """(b): the minute logits (B, T) given the revealed minutes and the bag, and the minutes taken."""
        B, Mm = minute.shape
        blank = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=minute.device)
        if not self.when_bag:
            h, taken = self._query(cond_b, minute, blank, shown, valid, t)
        else:                                            # the bag's panels are tokens too (untimed)
            ext = torch.cat([cond_b, t.view(B, 1)], -1)
            tokens = torch.cat([self.cond_in(ext).unsqueeze(1), self.query.expand(B, 1, -1),
                                self._minute_embed(minute) + self.panel_in(blank.float()),
                                self.panel_in(bag.float()) + self.untimed], 1)
            pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=minute.device), ~shown, ~valid], 1)
            out = self.encoder(tokens, src_key_padding_mask=pad)
            h, self._occ_states = out[:, 1], out[:, 2:2 + Mm]
            taken = torch.zeros(B, self.T, device=minute.device).scatter_add_(1, minute, shown.float()) > 0
        score, _ = self._minute_logits(h, minute, blank, shown, taken)
        return score.masked_fill(taken, float("-inf")), taken

    def _match_logits(self, cond_b, minute, placed, shown, bag, left, valid, t):
        """(c): logits (B, Mm, Mm) of minute i taking bag panel j; -inf on the panels already matched.
        placed (B, Mm, F): the panels at the matched minutes (shown); left (B, Mm): the bag's panels still unmatched."""
        B, Mm = minute.shape
        M = valid.sum(1).float().clamp(min=1)
        ext = torch.cat([cond_b, (left.sum(1).float() / M).unsqueeze(-1), t.view(B, 1)], -1)
        slots = self._minute_embed(minute) + torch.where(shown.unsqueeze(-1), self.match_panel_in(placed.float()),
                                                         self.unknown.expand(B, Mm, -1))
        items = self.match_panel_in(bag.float()) + self.untimed
        tokens = torch.cat([self.match_cond_in(ext).unsqueeze(1), slots, items], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=minute.device), ~valid, ~left], 1)
        out = self.match_enc(tokens, src_key_padding_mask=pad)
        logits = (self.pm_q(out[:, 1:1 + Mm]) @ self.pm_g(out[:, 1 + Mm:]).transpose(1, 2)) * self.scale
        return logits.masked_fill(~left.unsqueeze(1), float("-inf"))

    # -- training -----------------------------------------------------------
    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        dev = tau.device
        minute = torch.round(tau * (self.T - 1)).long().clamp(0, self.T - 1)
        panel = panel & valid.unsqueeze(-1)
        draw_t = (lambda: torch.rand(B, device=dev)) if self.t_dist == "uniform" else (lambda: sample_flow_t((B,), dev))
        zero = tau.new_zeros(())
        ta = draw_t()                                                        # (a) the bag
        shown_a = valid & (torch.rand(B, Mm, device=dev) < ta.unsqueeze(-1))
        ba, sa = (valid & ~shown_a).nonzero(as_tuple=True)
        if len(ba) > self.pf_cap:
            keep = torch.randperm(len(ba), device=dev)[:self.pf_cap]
            ba, sa = ba[keep], sa[keep]
        bag_loss = self.pf.loss(self._bag_summary(cond, panel, shown_a, valid, ta)[ba], panel[ba, sa]).mean() if len(ba) else zero
        cond_b = self._bag_cond(cond, panel, valid)
        tb = draw_t()                                                        # (b) the minutes
        shown_b = valid & (torch.rand(B, Mm, device=dev) < tb.unsqueeze(-1))
        hidden_b = valid & ~shown_b
        minute_loss = zero
        if hidden_b.any():
            score, _ = self._when(cond_b, minute, shown_b, valid, tb, panel)
            b, s = hidden_b.nonzero(as_tuple=True)
            minute_loss = -score.log_softmax(-1)[b, minute[b, s]].mean()
        tc = draw_t()                                                        # (c) the matching
        shown_c = valid & (torch.rand(B, Mm, device=dev) < tc.unsqueeze(-1))
        hidden_c = valid & ~shown_c
        match_loss = zero
        if hidden_c.any():
            logits = self._match_logits(cond_b, minute, panel, shown_c, panel, hidden_c, valid, tc)
            p = panel.float()
            same = ((p @ p.transpose(1, 2) + (1 - p) @ (1 - p).transpose(1, 2)) > self.F - 0.5) & hidden_c.unsqueeze(1)
            b, s = hidden_c.nonzero(as_tuple=True)
            lg, sm = logits[b, s], same[b, s]
            match_loss = (lg.logsumexp(-1) - lg.masked_fill(~sm, float("-inf")).logsumexp(-1)).mean()
        return bag_loss + minute_loss + match_loss

    # -- sampling -----------------------------------------------------------
    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device, B = M.device, M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        bag = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        for k, t, hidden in self._schedule(valid, shown, M, steps):          # (a) what
            h = self._bag_summary(cond, bag, shown, valid, t)
            new = hidden & ((hidden.long().cumsum(1) - 1) < k.unsqueeze(1))
            b, s = new.nonzero(as_tuple=True)
            bag[b, s] = self.pf.sample(h[b])
            shown |= new
        cond_b = self._bag_cond(cond, bag, valid)
        minute = torch.zeros(B, Mm, dtype=torch.long, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        for k, t, hidden in self._schedule(valid, shown, M, steps):          # (b) when
            score, _ = self._when(cond_b, minute, shown, valid, t, bag)
            score = score - torch.log(-torch.log(torch.rand_like(score).clamp(1e-20, 1.0 - 1e-7)))
            kmax = int(k.max())
            draw = score.topk(kmax, -1).indices
            rank = hidden.long().cumsum(1) - 1
            new = hidden & (rank < k.unsqueeze(1))
            minute = torch.where(new, draw.gather(1, rank.clamp(0, kmax - 1)), minute)
            shown |= new
        minute = minute.masked_fill(~valid, self.T).sort(1).values.masked_fill(~valid, 0)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        left = valid.clone()
        for k, t, hidden in self._schedule(valid, shown, M, steps):          # (c) which goes where
            logits = self._match_logits(cond_b, minute, panel, shown, bag, left, valid, t)
            order = torch.rand(B, Mm, device=device).masked_fill(~hidden, 2.0).argsort(1).argsort(1)   # random rank among the masked
            for j in range(int(k.max())):
                rows = (k > j).nonzero(as_tuple=True)[0]
                slot = (order[rows] == j).float().argmax(1)
                lg = logits[rows, slot].masked_fill(~left[rows], float("-inf"))
                item = torch.multinomial(lg.softmax(-1), 1).squeeze(-1)
                panel[rows, slot] = bag[rows, item]
                left[rows, item] = False
            shown |= hidden & (order < k.unsqueeze(1))
        assert not bool(left.any()), "bag not fully matched"
        return minute.float() / max(self.T - 1, 1) * valid, panel & valid.unsqueeze(-1), valid
