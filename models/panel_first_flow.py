"""Stage 2 with the panel decided before its minute (two designs, one class).

    interleaved (bag = False, "u3"): one masked flow over the set of occasions, as OccasionSetFlowCross, but a
        revealed occasion draws its PANEL first, from the record summary h (PanelSetFlowK), and then its MINUTE given
        the panel: minute logits = the usual per-minute score + <g(panel), q(x_m)> (x_m: the minute queries that
        cross-attend to the revealed occasions). "What is measured" picks "where it goes".
    bag (bag = True, "u2"): two flows in sequence.
        (a) what and how many: the M panels as a bag, no time. Masked flow over the M exchangeable occasions; a masked
            occasion's panel is drawn by PanelSetFlowK from the bag summary (an encoder over the revealed panels).
        (b) when: all M panels are given. Masked flow over their minutes: every occasion is a token (panel + its minute
            if revealed, else an "untimed" embedding), so the encoder sees everything still to be placed; a masked
            occasion's minute logits = per-minute score + <g(its state), q(x_m)>.
Minutes are distinct: occasions revealed in the same step draw in turn from the minutes still free."""
import torch
import torch.nn as nn

from models.occasion_flow import _mlp
from models.feature_panel_flow import slow_start_counts
from models.panel_set_tokens import PanelSetFlowK
from models.simple_occasion_flow import OccasionSetFlowCross, sample_flow_t


class OccasionPanelFirstFlow(OccasionSetFlowCross):
    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_heads=4, pf_layers=2, pf_cap=2048,
                 pf_bag=False, pf_bag_steps=16, pf_bag_layers=2, pf_grow=0.0, **kwargs):
        for k in [k for k in kwargs if k.startswith("pf_")]:
            kwargs.pop(k)
        super().__init__(feature_size, max_occasions, seq_length, d_model=d_model, n_heads=n_heads, **kwargs)
        del self.type_head
        self.bag, self.bag_steps, self.pf_cap = bool(pf_bag), int(pf_bag_steps), int(pf_cap)
        self.grow = float(pf_grow)       # sampling, slow start: a step reveals max(1, floor(grow * #revealed)) occasions (0: uniform grids)
        self.pf = PanelSetFlowK(self.F, d_model, n_layer=pf_layers, n_heads=n_heads, steps=0)
        self.pm_g = nn.Linear(d_model, d_model)
        self.pm_q = nn.Linear(d_model, d_model)
        self.scale = d_model ** -0.5
        if self.bag:
            self.untimed = nn.Parameter(torch.zeros(d_model))
            self.bag_panel_in = _mlp(self.F, d_model, d_model, n_hidden=1)
            self.bag_cond_in = _mlp(3, d_model, d_model, n_hidden=2)
            self.bag_query = nn.Parameter(torch.zeros(d_model))
            layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True)
            self.bag_enc = nn.TransformerEncoder(layer, num_layers=int(pf_bag_layers))

    # -- pieces -------------------------------------------------------------
    def _bag_summary(self, cond, panel, shown, valid, t):
        """(a): h (B, d) from the revealed panels (no time), the size M, the share still masked and t."""
        B = panel.shape[0]
        M = valid.sum(1).float().clamp(min=1)
        ext = torch.stack([cond[:, 0], (valid & ~shown).sum(1).float() / M, t.view(B)], -1)
        tokens = torch.cat([self.bag_cond_in(ext).unsqueeze(1), self.bag_query.expand(B, 1, -1),
                            self.bag_panel_in(panel.float())], 1)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=panel.device), ~shown], 1)
        return self.bag_enc(tokens, src_key_padding_mask=pad)[:, 1]

    def _time_states(self, cond, minute, panel, shown, valid, t):
        """(b): every occasion a token (untimed if its minute is masked). Returns h, taken, the occasion states."""
        B, Mm = minute.shape
        ext = torch.cat([cond[:, :1 + self.F], t.view(B, 1)], -1) if not self.count_feats else None
        assert ext is not None, "panel-first flows use panel_count_feats false"
        time_emb = torch.where(shown.unsqueeze(-1), self._minute_embed(minute), self.untimed.expand(B, Mm, -1))
        tokens = torch.cat([self.cond_in(ext).unsqueeze(1), self.query.expand(B, 1, -1),
                            time_emb + self.panel_in(panel.float())], 1)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=minute.device), ~valid], 1)
        out = self.encoder(tokens, src_key_padding_mask=pad)
        self._occ_states = out[:, 2:]
        taken = torch.zeros(B, self.T, device=minute.device).scatter_add_(1, minute, shown.float()) > 0
        return out[:, 1], taken

    def _placed_logits(self, score, x, g):
        """Per-occasion minute logits (B, Mm, T): the shared per-minute score plus <g, q(x_m)>."""
        return score.unsqueeze(1) + (self.pm_g(g) @ self.pm_q(x).transpose(1, 2)) * self.scale

    # -- training -----------------------------------------------------------
    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        dev = tau.device
        minute = torch.round(tau * (self.T - 1)).long().clamp(0, self.T - 1)
        panel = panel & valid.unsqueeze(-1)
        draw_t = (lambda: torch.rand(B, device=dev)) if self.t_dist == "uniform" else (lambda: sample_flow_t((B,), dev))
        t = draw_t()
        shown = valid & (torch.rand(B, Mm, device=dev) < t.unsqueeze(-1))
        hidden = valid & ~shown
        if not hidden.any():
            return tau.new_zeros(())
        b, s = hidden.nonzero(as_tuple=True)
        if self.bag:
            h, taken = self._time_states(cond, minute, panel, shown, valid, t)
            score, x = self._minute_logits(h, minute, panel, shown, taken)
            g = self._occ_states
            # (a) the bag, on its own clock
            tb = draw_t()
            shown_b = valid & (torch.rand(B, Mm, device=dev) < tb.unsqueeze(-1))
            bb, sb = (valid & ~shown_b).nonzero(as_tuple=True)
            if len(bb) > self.pf_cap:
                keep = torch.randperm(len(bb), device=dev)[:self.pf_cap]
                bb, sb = bb[keep], sb[keep]
            panel_loss = (self.pf.loss(self._bag_summary(cond, panel, shown_b, valid, tb)[bb], panel[bb, sb]).mean()
                          if len(bb) else tau.new_zeros(()))
        else:
            h, taken = self._query(cond, minute, panel, shown, valid, t)
            score, x = self._minute_logits(h, minute, panel, shown, taken)
            g = self.panel_in(panel.float())
            bp, sp = b, s
            if len(bp) > self.pf_cap:
                keep = torch.randperm(len(bp), device=dev)[:self.pf_cap]
                bp, sp = bp[keep], sp[keep]
            panel_loss = self.pf.loss(h[bp], panel[bp, sp]).mean()
        logits = self._placed_logits(score, x, g).masked_fill(taken.unsqueeze(1), float("-inf")).log_softmax(-1)
        minute_loss = -logits[b, s, minute[b, s]].mean()
        return minute_loss + panel_loss

    # -- sampling -----------------------------------------------------------
    @torch.no_grad()
    def _place(self, new, score, x, g, taken, minute):
        """Give the occasions in ``new`` (B, Mm) their minutes, one per record at a time, from the minutes still free."""
        logits = self._placed_logits(score, x, g)
        rank = new.long().cumsum(1) - 1
        taken = taken.clone()
        for j in range(int(new.sum(1).max())):
            pick = new & (rank == j)
            rows, col = pick.nonzero(as_tuple=True)
            lg = logits[rows, col].masked_fill(taken[rows], float("-inf"))
            m = torch.multinomial(lg.softmax(-1), 1).squeeze(-1)
            minute[rows, col] = m
            taken[rows, m] = True
        return minute

    def _schedule(self, valid, shown, M, steps):
        """Yields (k, t, hidden) per step until every occasion is revealed; ``shown`` is updated in place by the caller.
        grow > 0: slow start, k = max(1, floor(grow * #revealed)); else Binomial thinning on a uniform grid of ``steps``."""
        B, device = M.shape[0], M.device
        grid = torch.linspace(0.0, 1.0, steps + 1).tolist()
        i = -1
        while True:
            i += 1
            hidden = valid & ~shown
            U = hidden.sum(1)
            if self.grow > 0:
                if int(U.sum()) == 0:
                    return
                yield slow_start_counts(shown.sum(1), U, self.grow), shown.sum(1).float() / M.clamp(min=1).float(), hidden
            else:
                if i >= steps:
                    return
                k = U if i == steps - 1 else torch.binomial(
                    U.float(), torch.full_like(U, (grid[i + 1] - grid[i]) / (1.0 - grid[i]), dtype=torch.float)).long()
                if int(k.sum()) == 0:
                    continue
                yield k, torch.full((B,), grid[i], device=device), hidden

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device, B = M.device, M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        minute = torch.zeros(B, Mm, dtype=torch.long, device=device)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        if self.bag:                                           # (a) the bag of panels
            shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
            for k, t, hidden in self._schedule(valid, shown, M, self.bag_steps):
                h = self._bag_summary(cond, panel, shown, valid, t)
                new = hidden & ((hidden.long().cumsum(1) - 1) < k.unsqueeze(1))
                b, s = new.nonzero(as_tuple=True)
                panel[b, s] = self.pf.sample(h[b])
                shown |= new
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        for k, t, hidden in self._schedule(valid, shown, M, steps):
            if self.bag:      # the occasions are distinct now: reveal a uniformly random k of the masked ones
                order = torch.rand(B, Mm, device=device).masked_fill(~hidden, 2.0).argsort(1).argsort(1)
                new = hidden & (order < k.unsqueeze(1))
                h, taken = self._time_states(cond, minute, panel, shown, valid, t)
                score, x = self._minute_logits(h, minute, panel, shown, taken)
                g = self._occ_states
            else:
                new = hidden & ((hidden.long().cumsum(1) - 1) < k.unsqueeze(1))
                h, taken = self._query(cond, minute, panel, shown, valid, t)
                score, x = self._minute_logits(h, minute, panel, shown, taken)
                b, s = new.nonzero(as_tuple=True)
                panel[b, s] = self.pf.sample(h[b])
                g = self.panel_in(panel.float())
            minute = self._place(new, score, x, g, taken, minute)
            shown |= new
        order = minute.masked_fill(~valid, self.T).argsort(1)
        minute = minute.gather(1, order)
        panel = panel.gather(1, order.unsqueeze(-1).expand(-1, -1, self.F)) & valid.unsqueeze(-1)
        return minute.float() / max(self.T - 1, 1) * valid, panel, valid
