"""Stage 2 with the panel of an occasion generated feature by feature, jointly, by a masked discrete flow over its F
binary features (no K-type mixture).

OccasionSetFlowCross decides which minutes hold occasions exactly as before (masked flow over the set of occasions;
each minute a query that cross-attends to the revealed occasions). Given an occasion's minute m and its query state
x_m, its panel b in {0,1}^F \\ {0} is drawn by PanelFeatureFlow: F feature tokens (feature embedding + bit state
{off, on, masked} + x_m + the inner time), a Transformer over the F tokens, a Bernoulli logit per masked feature.
Inner path: each bit revealed with probability s (s = 0: all masked; s = 1: the panel). Trained by cross-entropy on
the masked bits; sampled in ``steps`` steps revealing Binomial(masked, h / (1 - s)) bits (the exact bridge), the step
that would leave the panel empty drawing its revealed bits conditioned on at least one on. Feature interactions are
modelled directly, so co-measured groups of any size cost nothing extra and the cost is linear in F.

Options: hist (each feature token also cross-attends, with relative time, to the states of the revealed occasions,
so a feature can look up when it was last measured); sampler "random" (the bridge) or "confidence" (the same number
of bits per step, the most confident ones first)."""
import torch
import torch.nn as nn
import torch.nn.functional as F_

from models.simple_occasion_flow import OccasionSetFlowCross, _CrossBlock, sample_flow_t


class PanelFeatureFlow(nn.Module):
    OFF, ON, MASK = 0, 1, 2

    def __init__(self, F, d_model=128, n_layer=2, n_heads=4, steps=4, hist=False, sampler="random"):
        super().__init__()
        self.F, self.steps, self.hist, self.sampler = int(F), int(steps), bool(hist), str(sampler)
        assert self.sampler in ("random", "confidence"), sampler
        self.feat = nn.Parameter(0.02 * torch.randn(self.F, d_model))
        self.state = nn.Embedding(3, d_model)
        self.ctx_in = nn.Linear(d_model, d_model)
        self.s_in = nn.Linear(1, d_model)
        self.self_layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0,
                                                                    batch_first=True, norm_first=True)
                                          for _ in range(int(n_layer))])
        self.cross_layers = nn.ModuleList([_CrossBlock(d_model, n_heads) for _ in range(int(n_layer))]) if self.hist else None
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def logits(self, ctx, state, s, mem=None):
        """ctx (n, d), state (n, F) long, s (n,) -> logits (n, F). mem: (keys (n, N, d), kpos (n, N), keep (n, N),
        qpos (n,), inv_freq) for hist."""
        x = self.feat.unsqueeze(0) + self.state(state) + (self.ctx_in(ctx) + self.s_in(s.view(-1, 1))).unsqueeze(1)
        for i, layer in enumerate(self.self_layers):
            if self.hist:
                keys, kpos, keep, qpos, inv_freq = mem
                x = self.cross_layers[i](x, qpos.view(-1, 1).expand(-1, self.F), keys, kpos, keep, inv_freq)
            x = layer(x)
        return self.out(x).squeeze(-1)

    def loss(self, ctx, target, mem=None):
        """Sum over the masked bits of the cross-entropy, per occasion: (n,)."""
        n = target.shape[0]
        s = torch.rand(n, device=target.device)
        shown = torch.rand(n, self.F, device=target.device) < s.unsqueeze(-1)
        state = torch.where(shown, target.long(), torch.full_like(target, self.MASK, dtype=torch.long))
        lg = self.logits(ctx, state, s, mem)
        ce = F_.binary_cross_entropy_with_logits(lg, target.float(), reduction="none")
        return (ce * (~shown).float()).sum(-1)

    @staticmethod
    def _at_least_one(lg, pos):
        """Bits at positions pos (n, F) drawn from independent Bernoulli(sigmoid(lg)) conditioned on at least one on
        among pos (exact: the first position on is drawn from its marginal, the later ones independently)."""
        lg = lg.masked_fill(~pos, float("-inf"))
        log_off = F_.logsigmoid(-lg).masked_fill(~pos, 0.0)
        before = torch.cumsum(log_off, -1) - log_off
        first = torch.multinomial((F_.logsigmoid(lg) + before).masked_fill(~pos, float("-inf")).softmax(-1), 1)
        idx = torch.arange(lg.shape[-1], device=lg.device).unsqueeze(0)
        bits = (torch.rand_like(lg) < torch.sigmoid(lg)) & pos
        return (bits & (idx > first)) | (idx == first)

    @torch.no_grad()
    def sample(self, ctx, mem=None):
        n, dev = ctx.shape[0], ctx.device
        state = torch.full((n, self.F), self.MASK, dtype=torch.long, device=dev)
        grid = torch.linspace(0.0, 1.0, self.steps + 1).tolist()
        for i in range(self.steps):
            masked = state == self.MASK
            lg = self.logits(ctx, state, torch.full((n,), grid[i], device=dev), mem)
            if i == self.steps - 1:
                reveal = masked
            else:
                p = (grid[i + 1] - grid[i]) / (1.0 - grid[i])
                if self.sampler == "random":
                    reveal = masked & (torch.rand(n, self.F, device=dev) < p)
                else:   # as many bits as the bridge would reveal, the most confident first
                    k = torch.binomial(masked.sum(-1).float(), torch.full((n,), p, device=dev)).long()
                    conf = (torch.sigmoid(lg) - 0.5).abs().masked_fill(~masked, -1.0)
                    rank = conf.argsort(-1, descending=True).argsort(-1)
                    reveal = masked & (rank < k.unsqueeze(-1))
            bits = (torch.rand(n, self.F, device=dev) < torch.sigmoid(lg)) & reveal
            # would this step leave the panel empty (no bit on, none masked)? then draw its bits given >= 1 on
            empty = ~((state == self.ON) | bits).any(-1) & ~(masked & ~reveal).any(-1)
            if empty.any():
                bits[empty] = self._at_least_one(lg[empty], reveal[empty])
            state = torch.where(reveal, bits.long(), state)
        return state == self.ON


class PanelSetFlow(nn.Module):
    """Panel of one occasion as its size k and the set of its k features. k ~ Categorical(1..F | x_m) in one draw; the
    k members are k exchangeable slots, each a feature id, filled by a masked flow: each slot revealed with
    probability s, a masked slot's posterior q(f) = softmax over the features not yet revealed (one posterior for all
    masked slots, as they are exchangeable), read from F feature tokens (feature embedding + revealed-member flag +
    x_m + k + s) after a Transformer over the F tokens. Trained by cross-entropy of every masked member under q plus
    that of k; sampled in ``steps`` steps revealing Binomial(U, h / (1 - s)) of the U masked slots, drawn without
    replacement from q (the last step reveals the rest). Only measured features are ever revealed, so each step
    carries information, and the panel is never empty."""

    def __init__(self, F, d_model=128, n_layer=2, n_heads=4, steps=4, hist=False, sampler="random"):
        super().__init__()
        self.F, self.steps, self.hist = int(F), int(steps), bool(hist)
        self.feat = nn.Parameter(0.02 * torch.randn(self.F, d_model))
        self.member = nn.Embedding(2, d_model)
        self.ctx_in = nn.Linear(d_model, d_model)
        self.k_emb = nn.Embedding(self.F + 1, d_model)
        self.s_in = nn.Linear(1, d_model)
        self.size_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.F))   # k = 1..F
        self.self_layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0,
                                                                    batch_first=True, norm_first=True)
                                          for _ in range(int(n_layer))])
        self.cross_layers = nn.ModuleList([_CrossBlock(d_model, n_heads) for _ in range(int(n_layer))]) if self.hist else None
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def _scores(self, ctx, rev, k, s, mem=None):
        """Logits (n, F) of a masked slot; -inf on the revealed features."""
        x = self.feat.unsqueeze(0) + self.member(rev.long()) + (self.ctx_in(ctx) + self.k_emb(k)
                                                                + self.s_in(s.view(-1, 1))).unsqueeze(1)
        for i, layer in enumerate(self.self_layers):
            if self.hist:
                keys, kpos, keep, qpos, inv_freq = mem
                x = self.cross_layers[i](x, qpos.view(-1, 1).expand(-1, self.F), keys, kpos, keep, inv_freq)
            x = layer(x)
        return self.out(x).squeeze(-1).masked_fill(rev, float("-inf"))

    def loss(self, ctx, target, mem=None):
        """Per occasion: -log p(k) - sum over the masked members of log q(member)."""
        k = target.sum(-1)
        size_ce = F_.cross_entropy(self.size_head(ctx), (k - 1).clamp(min=0), reduction="none")
        s = torch.rand(target.shape[0], device=target.device)
        rev = target & (torch.rand(target.shape, device=target.device) < s.unsqueeze(-1))
        hid = target & ~rev
        logq = self._scores(ctx, rev, k, s, mem).log_softmax(-1)
        return size_ce - (logq.masked_fill(~hid, 0.0)).sum(-1)

    @torch.no_grad()
    def sample(self, ctx, mem=None):
        n, dev = ctx.shape[0], ctx.device
        k = torch.multinomial(self.size_head(ctx).softmax(-1), 1).squeeze(-1) + 1
        rev = torch.zeros(n, self.F, dtype=torch.bool, device=dev)
        grid = torch.linspace(0.0, 1.0, self.steps + 1).tolist()
        for i in range(self.steps):
            U = k - rev.sum(-1)
            if i == self.steps - 1:
                c = U
            else:
                p = (grid[i + 1] - grid[i]) / (1.0 - grid[i])
                c = torch.binomial(U.float(), torch.full((n,), p, device=dev)).long()
            if int(c.sum()) == 0:
                continue
            sc = self._scores(ctx, rev, k, torch.full((n,), grid[i], device=dev), mem)
            g = sc - torch.log(-torch.log(torch.rand_like(sc).clamp(1e-20, 1.0 - 1e-7)))   # Gumbel top-c = draws w/o replacement
            rank = g.argsort(-1, descending=True).argsort(-1)
            rev |= rank < c.unsqueeze(-1)
        return rev


def slow_start_counts(n_shown, U, grow):
    """Occasions to reveal in one step: max(1, floor(grow * #revealed)), at most the U still masked (0 where none is left)."""
    return torch.minimum(U, (grow * n_shown.float()).floor().long().clamp(min=1))


class OccasionSetFlowCrossPF(OccasionSetFlowCross):
    """OccasionSetFlowCross with the panel drawn by PanelFeatureFlow from the occasion's query state."""

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_heads=4, pf_steps=4, pf_layers=2,
                 pf_hist=False, pf_sampler="random", pf_cap=2048, pf_kind="bits", pf_dropout=0.0, pf_grow=0.0, **kwargs):
        super().__init__(feature_size, max_occasions, seq_length, d_model=d_model, n_heads=n_heads, **kwargs)
        del self.type_head
        self.grow = float(pf_grow)       # sampling, slow start: a step reveals max(1, floor(grow * #revealed)) occasions (0: uniform grid)
        from models.panel_set_tokens import PanelSetFlowK
        self.pf = ({"bits": PanelFeatureFlow, "set": PanelSetFlow, "setk": PanelSetFlowK}[str(pf_kind)])(self.F, d_model, n_layer=pf_layers, n_heads=n_heads, steps=pf_steps, hist=pf_hist,
                                   sampler=pf_sampler)
        self.pf_cap = int(pf_cap)        # training: at most this many masked occasions per batch get the panel loss
        if float(pf_dropout) > 0:        # dropout in every Transformer layer of stage 2 (occasion encoder and panel flow)
            for mod in self.modules():
                if isinstance(mod, nn.Dropout):
                    mod.p = float(pf_dropout)
                elif isinstance(mod, nn.MultiheadAttention):
                    mod.dropout = float(pf_dropout)

    def _mem(self, b, m, minute, shown):
        if not getattr(self.pf, "hist", False):
            return None
        return (self._occ_states[b], minute[b].float(), shown[b], m.float(), self.inv_freq)

    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        minute = torch.round(tau * (self.T - 1)).long().clamp(0, self.T - 1)
        panel = panel & valid.unsqueeze(-1)
        t = torch.rand(B, device=tau.device) if self.t_dist == "uniform" else sample_flow_t((B,), tau.device)
        shown = valid & (torch.rand(B, Mm, device=tau.device) < t.unsqueeze(-1))
        hidden = valid & ~shown
        if not hidden.any():
            return tau.new_zeros(())
        h, taken = self._query(cond, minute, panel, shown, valid, t)
        score, ctx = self._minute_logits(h, minute, panel, shown, taken)
        log_p_minute = score.masked_fill(taken, float("-inf")).log_softmax(-1)
        b, s = hidden.nonzero(as_tuple=True)
        m = minute[b, s]
        minute_loss = -log_p_minute[b, m].mean()
        if len(b) > self.pf_cap:           # an unbiased random subset of the masked occasions for the panel term
            keep = torch.randperm(len(b), device=b.device)[:self.pf_cap]
            b, s, m = b[keep], s[keep], m[keep]
        panel_loss = self.pf.loss(ctx[b, m], panel[b, s], self._mem(b, m, minute, shown)).mean()
        return minute_loss + panel_loss

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device, B = M.device, M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        minute = torch.zeros(B, Mm, dtype=torch.long, device=device)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        grid = torch.linspace(0.0, 1.0, steps + 1).tolist()
        i = -1
        while True:
            i += 1
            hidden = valid & ~shown
            U = hidden.sum(1)
            if self.grow > 0:          # slow start: the occasions of one step are drawn independently, so few first
                if int(U.sum()) == 0:
                    break
                k = slow_start_counts(shown.sum(1), U, self.grow)
                t = shown.sum(1).float() / M.clamp(min=1).float()
            else:
                if i >= steps:
                    break
                if i == steps - 1:
                    k = U
                else:
                    p = (grid[i + 1] - grid[i]) / (1.0 - grid[i])
                    k = torch.binomial(U.float(), torch.full_like(U, p, dtype=torch.float)).long()
                if int(k.sum()) == 0:
                    continue
                t = torch.full((B,), grid[i], device=device)
            h, taken = self._query(cond, minute, panel, shown, valid, t)
            rows = (k > 0).nonzero(as_tuple=True)[0]
            score, ctx = self._minute_logits(h, minute, panel, shown, taken)
            score = score[rows].masked_fill(taken[rows], float("-inf"))
            score = score - torch.log(-torch.log(torch.rand_like(score).clamp(1e-20, 1.0 - 1e-7)))
            kmax = int(k.max())
            draw = torch.zeros(B, kmax, dtype=torch.long, device=device)
            draw[rows] = score.topk(kmax, -1).indices
            rank = hidden.long().cumsum(1) - 1
            new = hidden & (rank < k.unsqueeze(1))
            minute = torch.where(new, draw.gather(1, rank.clamp(0, kmax - 1)), minute)
            b, s = new.nonzero(as_tuple=True)
            m = minute[b, s]
            panel[b, s] = self.pf.sample(ctx[b, m], self._mem(b, m, minute, shown))
            shown |= new
        order = minute.masked_fill(~valid, self.T).argsort(1)
        minute = minute.gather(1, order)
        panel = panel.gather(1, order.unsqueeze(-1).expand(-1, -1, self.F)) & valid.unsqueeze(-1)
        return minute.float() / max(self.T - 1, 1) * valid, panel, valid
