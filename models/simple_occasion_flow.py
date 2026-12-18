"""Simple ChronoFlow: the original three stages, with the pattern stage generated discretely.

    Stage 1  counts      (M occasions, n_f measurements per feature): any OccasionFlow intensity head
                         (``intensity_head: thin`` is the discrete thinning flow, no relaxation, no rounding)
    Stage 2  pattern     OccasionSetFlow below: masked discrete flow matching over the set of occasions
    Stage 3  values      the original ValueFlow

One model, one training run: OccasionFlow.forward sums the three stages' losses, as in the original.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F_

from models.occasion_flow import OccasionFlow, _mlp, sample_flow_t
from models.occasion_utils import grid_to_occasions


def _sinusoid(minute, T, n_freq=32):
    """Minutes (...,) of 0..T-1 -> (..., 2 n_freq) fixed Fourier features, periods from 2 minutes to 2 T."""
    freqs = torch.pi * torch.logspace(0.0, float(torch.log10(torch.tensor(float(T)))), n_freq, device=minute.device)
    a = (minute.float() / T).unsqueeze(-1) * freqs
    return torch.cat([a.sin(), a.cos()], -1)


class OccasionSetFlow(nn.Module):
    """PatternFlow over the set of occasions by masked discrete flow matching.

    A record's pattern is a set of M occasions, each a pair (minute, panel): the grid minute it happens at (distinct
    minutes of 0..T-1) and its panel, the non-empty set of features measured then.

    Path: every occasion is revealed with probability t and masked otherwise (t = 0: all masked; t = 1: the data).
    The masked occasions are exchangeable, so one posterior serves all of them: given the revealed occasions, the
    first stage's counts n_f, what is left of them, the number of masked occasions and t,
        p(minute)          a softmax over the minutes no revealed occasion holds,
        p(panel | minute)  sum_k pi_k prod_f Bern(b_f; q_kf) / (1 - prod_f (1 - q_kf)),
    a mixture of K independent-feature types, each restricted to non-empty panels. Trained by cross-entropy on the
    masked occasions. Sampling reveals Binomial(U, h / (1 - t)) of the U masked occasions over a step of length h
    (the exact bridge; the last step reveals the rest), their minutes drawn without replacement from p(minute),
    then their panels.
    """

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_layer=4, n_heads=4, n_types=32,
                 use_counts=True, count_feats=True, t_dist="logit_normal", **kwargs):
        super().__init__()
        self.F, self.max_occasions, self.T, self.K = int(feature_size), int(max_occasions), int(seq_length), int(n_types)
        # use_counts False: the condition's second part is the monitoring set z (2 z - 1), not the rates, and the
        # counts are what the occasions add up to instead of a condition
        self.use_counts = bool(use_counts)
        # count_feats False: the condition and t only (no counts-left / occasions-left inputs); t_dist "uniform": the
        # training t ~ U(0, 1) instead of logit-normal
        self.count_feats, self.t_dist = bool(count_feats), str(t_dist)
        self.minute_in = _mlp(64, d_model, d_model, n_hidden=1)
        self.panel_in = _mlp(self.F, d_model, d_model, n_hidden=1)
        cond_dim = (self.F + 2) if not self.count_feats else ((2 * self.F + 3) if self.use_counts else (self.F + 3))
        self.cond_in = _mlp(cond_dim, d_model, d_model, n_hidden=2)
        self.query = nn.Parameter(torch.zeros(d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.minute_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.T))
        self.type_head = nn.Sequential(nn.LayerNorm(d_model), _mlp(d_model, d_model, self.K * (1 + self.F), n_hidden=1))

    # -- network ------------------------------------------------------------
    def _minute_embed(self, minute):
        return self.minute_in(_sinusoid(minute, self.T))

    def _query(self, cond, minute, panel, shown, valid, t):
        """The posterior's summary h (B, d) and the minutes taken (B, T)."""
        B, Mm = minute.shape
        M = valid.sum(1).float()
        U = (valid & ~shown).sum(1).float()
        if not self.count_feats:
            ext = torch.cat([cond[:, :1 + self.F], t.view(B, 1)], -1)
        elif self.use_counts:
            n = torch.round((cond[:, 1:1 + self.F] + 1.0) * 0.5 * M.unsqueeze(-1))
            left = n - (panel & shown.unsqueeze(-1)).sum(1).float()
            ext = torch.cat([cond[:, :1 + self.F], left / U.clamp(min=1).unsqueeze(-1),
                             (U / M.clamp(min=1)).unsqueeze(-1), t.view(B, 1)], -1)
        else:
            ext = torch.cat([cond[:, :1 + self.F], (U / M.clamp(min=1)).unsqueeze(-1), t.view(B, 1)], -1)
        tokens = torch.cat([self.cond_in(ext).unsqueeze(1), self.query.expand(B, 1, -1),
                            self._minute_embed(minute) + self.panel_in(panel.float())], 1)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=minute.device), ~shown], 1)
        out = self.encoder(tokens, src_key_padding_mask=pad)
        h, self._occ_states = out[:, 1], out[:, 2:]          # the summary; every occasion's state (for subclasses)
        taken = torch.zeros(B, self.T, device=minute.device).scatter_add_(1, minute, shown.float()) > 0
        return h, taken

    def _minute_logits(self, h, minute, panel, shown, taken):
        """Logits (B, T) of a masked occasion's minute, and a context for _type_input."""
        return self.minute_head(h), None

    def _type_input(self, h, b, m, ctx):
        """The type head's input (n, d) for the occasions of rows b at minutes m."""
        return h[b] + self._minute_embed(m)

    def _types(self, x):
        """For occasions with type-head inputs x (n, d): log pi (n, K), type logits (n, K, F)."""
        z = self.type_head(x).view(-1, self.K, 1 + self.F)
        return z[..., 0].log_softmax(-1), z[..., 1:]

    @staticmethod
    def _log_nonempty(logits):
        """log(1 - prod_f (1 - q_f)) for logits (..., F)."""
        log_empty = F_.logsigmoid(-logits).sum(-1).clamp(max=-1e-7)
        return torch.log(-torch.expm1(log_empty))

    # -- training -----------------------------------------------------------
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
        log_pi, logits = self._types(self._type_input(h, b, m, ctx))
        target = panel[b, s].float().unsqueeze(1).expand_as(logits)
        log_panel = -F_.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(-1)
        log_panel = torch.logsumexp(log_pi + log_panel - self._log_nonempty(logits), -1)
        return -(log_p_minute[b, m] + log_panel).mean()

    # -- sampling -----------------------------------------------------------
    count_exact = False      # condition the panel posterior on the counts left (see _condition_on_counts)

    def _condition_on_counts(self, log_pi, logits, left, U):
        """The panel posterior given what the counts left imply for certain: a feature with no count left is in
        no remaining occasion, one with as many counts left as occasions left is in every one. Conditioning the
        type mixture on that (rows: left (n, F), U (n,)): pi_k reweighted by the probability of the constraint
        under type k, its features fixed off / on. Rows whose constraint would leave an empty panel are left as
        they are. Returns log pi, logits (+-inf where fixed)."""
        off = left <= 0
        on = (left >= U.unsqueeze(-1)) & ~off
        keep = (~off).any(-1, keepdim=True)
        off, on = off & keep, on & keep
        lsp, lsn = F_.logsigmoid(logits), F_.logsigmoid(-logits)
        free = (~off & ~on).unsqueeze(1)
        log_empty_free = (lsn * free).sum(-1).clamp(max=-1e-7)
        log_nonempty = torch.where(on.any(-1, keepdim=True), torch.zeros_like(log_empty_free),
                                   torch.log(-torch.expm1(log_empty_free)))
        log_w = (log_pi + (lsn * off.unsqueeze(1)).sum(-1) + (lsp * on.unsqueeze(1)).sum(-1) + log_nonempty
                 - self._log_nonempty(logits))
        logits = logits.masked_fill(off.unsqueeze(1), float("-inf")).masked_fill(on.unsqueeze(1), float("inf"))
        return log_w.log_softmax(-1), logits

    @torch.no_grad()
    def _draw_panels(self, log_pi, logits):
        """One panel per row: type k ~ pi, then the type's features given a non-empty panel (exact: the first
        feature present is drawn from its marginal, the later ones independently)."""
        k = torch.multinomial(log_pi.exp(), 1).squeeze(1)
        lg = logits[torch.arange(len(k), device=k.device), k]
        forced = torch.isposinf(lg).any(-1, keepdim=True)         # non-empty already: features independent
        lg_free = lg.masked_fill(torch.isposinf(lg), 0.0)          # (the first-on draw is unused in those rows)
        log_off = F_.logsigmoid(-lg_free)
        before = torch.cumsum(log_off, -1) - log_off
        first = torch.multinomial((F_.logsigmoid(lg_free) + before).softmax(-1), 1).squeeze(1)
        idx = torch.arange(lg.shape[-1], device=k.device).unsqueeze(0)
        bits = torch.rand_like(lg) < torch.sigmoid(lg)
        return torch.where(forced, bits, (bits & (idx > first.unsqueeze(1))) | (idx == first.unsqueeze(1)))

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device, B = M.device, M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        minute = torch.zeros(B, Mm, dtype=torch.long, device=device)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        grid = torch.linspace(0.0, 1.0, steps + 1).tolist()
        for i in range(steps):
            hidden = valid & ~shown
            U = hidden.sum(1)
            if i == steps - 1:
                k = U
            else:
                p = (grid[i + 1] - grid[i]) / (1.0 - grid[i])
                k = torch.binomial(U.float(), torch.full_like(U, p, dtype=torch.float)).long()
            if int(k.sum()) == 0:
                continue
            h, taken = self._query(cond, minute, panel, shown, valid, torch.full((B,), grid[i], device=device))
            rows = (k > 0).nonzero(as_tuple=True)[0]
            # without replacement: the top kmax of log p + Gumbel noise (exact sequential draws; a row uses its
            # first k draws, never more than its free minutes)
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
            log_pi, logits = self._types(self._type_input(h, b, minute[b, s], ctx))
            if self.count_exact:
                n = torch.round((cond[:, 1:1 + self.F] + 1.0) * 0.5 * valid.sum(1, keepdim=True).float())
                left = n - (panel & shown.unsqueeze(-1)).sum(1).float()
                log_pi, logits = self._condition_on_counts(log_pi, logits, left[b], U[b].float())
            panel[b, s] = self._draw_panels(log_pi, logits)
            shown |= new
        order = minute.masked_fill(~valid, self.T).argsort(1)
        minute = minute.gather(1, order)
        panel = panel.gather(1, order.unsqueeze(-1).expand(-1, -1, self.F)) & valid.unsqueeze(-1)
        return minute.float() / max(self.T - 1, 1) * valid, panel, valid


class OccasionSetFlowLocal(OccasionSetFlow):
    """OccasionSetFlow whose posterior of a masked occasion at minute m also sees m's neighbourhood: the distance to
    the nearest revealed occasion before m and after m, and those two occasions' panels. The minute logit is then
    an MLP of h + x_m for every minute m (x_m: m's embedding plus the neighbourhood's), and the panel types are read
    from h + x_m at the chosen minute, so gaps and panel transitions between neighbouring occasions are modelled
    directly instead of through the one summary h.

    recency (panel_recency): "none" (the above), "add" (also, for every feature f, the log distance from m to the
    nearest revealed occasion measuring f before m and after m, and whether there is one), "only" (the per-feature
    distances alone; they contain the nearest occasion's distance and panel)."""

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, recency="none", **kwargs):
        super().__init__(feature_size, max_occasions, seq_length, d_model=d_model, **kwargs)
        self.recency = str(recency)
        assert self.recency in ("none", "add", "only"), self.recency
        dim = (0 if self.recency == "only" else 2 * 64 + 2 + 2 * self.F) + (0 if self.recency == "none" else 4 * self.F)
        self.local_in = _mlp(dim, d_model, d_model, n_hidden=1)
        self.minute_head = nn.Sequential(nn.LayerNorm(d_model), _mlp(d_model, d_model, 1, n_hidden=1))
        self.register_buffer("grid", torch.arange(self.T), persistent=False)

    def _neighbourhood(self, minute, panel, shown, taken):
        """x (B, T, d): every minute's embedding plus its revealed neighbours' distances and panels."""
        B, T = taken.shape
        ar = self.grid.expand(B, T)
        at = torch.zeros(B, T, self.F, device=taken.device).scatter_add_(
            1, minute.unsqueeze(-1).expand(-1, -1, self.F), (panel & shown.unsqueeze(-1)).float())
        parts = []
        if self.recency != "only":
            last = torch.where(taken, ar, -1).cummax(1).values              # last revealed minute <= m
            first = torch.where(taken, ar, T).flip(1).cummin(1).values.flip(1)   # first revealed minute >= m
            left = torch.cat([last.new_full((B, 1), -1), last[:, :-1]], 1)  # strictly before m
            right = torch.cat([first[:, 1:], first.new_full((B, 1), T)], 1)  # strictly after m
            has_l, has_r = (left >= 0).float(), (right < T).float()
            p_l = at.gather(1, left.clamp(min=0).unsqueeze(-1).expand(-1, -1, self.F)) * has_l.unsqueeze(-1)
            p_r = at.gather(1, right.clamp(max=T - 1).unsqueeze(-1).expand(-1, -1, self.F)) * has_r.unsqueeze(-1)
            parts += [_sinusoid(ar - left, T) * has_l.unsqueeze(-1), _sinusoid(right - ar, T) * has_r.unsqueeze(-1),
                      has_l.unsqueeze(-1), has_r.unsqueeze(-1), p_l, p_r]
        if self.recency != "none":
            on = at > 0                                                      # (B, T, F) revealed measurements
            ar3 = ar.unsqueeze(-1).expand(B, T, self.F)
            last_f = torch.where(on, ar3, -1).cummax(1).values
            first_f = torch.where(on, ar3, T).flip(1).cummin(1).values.flip(1)
            left_f = torch.cat([last_f.new_full((B, 1, self.F), -1), last_f[:, :-1]], 1)   # strictly before m
            right_f = torch.cat([first_f[:, 1:], first_f.new_full((B, 1, self.F), T)], 1)  # strictly after m
            hl, hr = (left_f >= 0).float(), (right_f < T).float()
            scale = 1.0 / math.log1p(float(T))
            parts += [torch.log1p((ar3 - left_f).float()) * scale * hl, torch.log1p((right_f - ar3).float()) * scale * hr,
                      hl, hr]
        return self._minute_embed(self.grid).unsqueeze(0) + self.local_in(torch.cat(parts, -1))

    def _minute_logits(self, h, minute, panel, shown, taken):
        x = self._neighbourhood(minute, panel, shown, taken)
        return self.minute_head(h.unsqueeze(1) + x).squeeze(-1), x

    def _type_input(self, h, b, m, ctx):
        return h[b] + ctx[b, m]


def _rope(x, pos, inv_freq):
    """Rotary position embedding: x (B, H, N, dh) rotated by pos (B, N) minutes at frequencies inv_freq (dh / 2,)."""
    a = pos.unsqueeze(1).unsqueeze(-1) * inv_freq
    c, s = a.cos(), a.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


class _CrossBlock(nn.Module):
    """Pre-norm cross-attention block: queries (B, T, d) at minutes attend to keys (B, N, d) at minutes, relative
    time by RoPE, plus one learned null key / value (so a query with nothing revealed attends to it); then an FFN."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.H = int(n_heads)
        self.ln_q, self.ln_kv, self.ln_f = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.q, self.kv, self.o = nn.Linear(d_model, d_model), nn.Linear(d_model, 2 * d_model), nn.Linear(d_model, d_model)
        self.null = nn.Parameter(torch.zeros(2, d_model))
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x, qpos, s, kpos, keep, inv_freq):
        B, T, d = x.shape
        N, H, dh = s.shape[1], self.H, d // self.H
        q = _rope(self.q(self.ln_q(x)).view(B, T, H, dh).transpose(1, 2), qpos, inv_freq)
        k, v = self.kv(self.ln_kv(s)).view(B, N, 2, H, dh).permute(2, 0, 3, 1, 4)
        k = torch.cat([self.null[0].view(1, H, 1, dh).expand(B, -1, -1, -1), _rope(k, kpos, inv_freq)], 2)
        v = torch.cat([self.null[1].view(1, H, 1, dh).expand(B, -1, -1, -1), v], 2)
        keep = torch.cat([keep.new_ones(B, 1), keep], 1)[:, None, None, :]
        a = F_.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d))
        return x + self.ff(self.ln_f(x))


class OccasionSetFlowCross(OccasionSetFlow):
    """OccasionSetFlow whose posterior of a masked occasion at minute m sees every revealed occasion from m: each
    minute is a query (its embedding plus the summary h) that cross-attends to the states of all revealed occasions
    (the summary Transformer's outputs), relative time by RoPE, n_cross blocks. The minute logit is an MLP of that
    query's output, and the panel types are read from it at the chosen minute. No hand-made neighbourhood inputs."""

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, n_heads=4, n_cross=2, **kwargs):
        super().__init__(feature_size, max_occasions, seq_length, d_model=d_model, n_heads=n_heads, **kwargs)
        dh = d_model // n_heads
        periods = torch.logspace(math.log10(2.0), math.log10(4.0 * self.T), dh // 2)   # 2 minutes .. 4 T
        self.register_buffer("inv_freq", 2 * math.pi / periods, persistent=False)
        self.cross = nn.ModuleList([_CrossBlock(d_model, n_heads) for _ in range(int(n_cross))])
        self.minute_head = nn.Sequential(nn.LayerNorm(d_model), _mlp(d_model, d_model, 1, n_hidden=1))
        self.register_buffer("grid", torch.arange(self.T), persistent=False)

    def _minute_logits(self, h, minute, panel, shown, taken):
        B = h.shape[0]
        x = self._minute_embed(self.grid).unsqueeze(0) + h.unsqueeze(1)
        qpos, kpos = self.grid.float().expand(B, -1), minute.float()
        for blk in self.cross:
            x = blk(x, qpos, self._occ_states, kpos, shown, self.inv_freq)
        return self.minute_head(x).squeeze(-1), x

    def _type_input(self, h, b, m, ctx):
        return ctx[b, m]


class OccasionCountSetFlow(OccasionSetFlowLocal):
    """Stages 1 and 2 as one masked discrete flow over one set, given the size M only: the F features' counts n_f and
    the M occasions. On one clock t every count and every occasion is revealed with probability t. A masked count's
    posterior is a categorical over the counts the revealed occasions allow (from the revealed occasions holding f to
    that plus the masked occasions), read from the feature's token; a masked occasion's posterior is
    OccasionSetFlowLocal's, its summary now also attending to the revealed counts. The counts are auxiliary: the record
    is the set of occasions, so counts drawn early guide the occasions drawn later without binding them (the step that
    reveals the last occasions draws no counts). The condition's rates are not read (only M)."""

    def __init__(self, feature_size, max_occasions, seq_length, d_model=128, **kwargs):
        kwargs.pop("use_counts", None)
        super().__init__(feature_size, max_occasions, seq_length, d_model=d_model, use_counts=False, **kwargs)
        self.cond_in = _mlp(3, d_model, d_model, n_hidden=2)
        self.feat = nn.Embedding(self.F, d_model)
        self.count = nn.Embedding(self.max_occasions + 2, d_model)          # last index: masked
        self.count_level = nn.Linear(3, d_model)
        self.count_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.max_occasions + 1))
        self.register_buffer("support", torch.arange(self.max_occasions + 1), persistent=False)

    def _query_joint(self, M, minute, panel, shown, valid, n, nshown, t):
        """h (B, d), the minutes taken (B, T), the feature tokens' outputs g (B, F, d), the count bounds lo / hi (B, F)."""
        B, Mm = minute.shape
        Mf = M.float().clamp(min=1)
        U = (valid & ~shown).sum(1)
        ext = torch.stack([2.0 * Mf / self.max_occasions - 1.0, U.float() / Mf, t.view(B)], -1)
        lo = (panel & shown.unsqueeze(-1)).sum(1)
        hi = lo + U.unsqueeze(-1)
        level = torch.stack([n.float() * nshown, lo.float(), hi.float()], -1) / Mf.view(B, 1, 1)
        ftok = self.feat.weight.unsqueeze(0) + self.count(n.masked_fill(~nshown, self.max_occasions + 1)) \
            + self.count_level(level)
        tokens = torch.cat([self.cond_in(ext).unsqueeze(1), self.query.expand(B, 1, -1), ftok,
                            self._minute_embed(minute) + self.panel_in(panel.float())], 1)
        pad = torch.cat([torch.zeros(B, 2 + self.F, dtype=torch.bool, device=minute.device), ~shown], 1)
        out = self.encoder(tokens, src_key_padding_mask=pad)
        taken = torch.zeros(B, self.T, device=minute.device).scatter_add_(1, minute, shown.float()) > 0
        return out[:, 1], taken, out[:, 2:2 + self.F], lo, hi

    def _count_logp(self, g, lo, hi):
        s = self.support.view(1, 1, -1)
        out = (s < lo.unsqueeze(-1)) | (s > hi.unsqueeze(-1))
        return self.count_head(g).masked_fill(out, float("-inf")).log_softmax(-1)

    def _train_loss(self, tau, panel, valid, cond):
        B, Mm = tau.shape
        minute = torch.round(tau * (self.T - 1)).long().clamp(0, self.T - 1)
        panel = panel & valid.unsqueeze(-1)
        n = panel.sum(1)
        t = sample_flow_t((B,), tau.device)
        shown = valid & (torch.rand(B, Mm, device=tau.device) < t.unsqueeze(-1))
        nshown = torch.rand(B, self.F, device=tau.device) < t.unsqueeze(-1)
        h, taken, g, lo, hi = self._query_joint(valid.sum(1), minute, panel, shown, valid, n, nshown, t)
        loss = tau.new_zeros(())
        hidden = valid & ~shown
        if hidden.any():
            score, ctx = self._minute_logits(h, minute, panel, shown, taken)
            log_p_minute = score.masked_fill(taken, float("-inf")).log_softmax(-1)
            b, s = hidden.nonzero(as_tuple=True)
            m = minute[b, s]
            log_pi, logits = self._types(self._type_input(h, b, m, ctx))
            target = panel[b, s].float().unsqueeze(1).expand_as(logits)
            log_panel = -F_.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(-1)
            log_panel = torch.logsumexp(log_pi + log_panel - self._log_nonempty(logits), -1)
            loss = loss - (log_p_minute[b, m] + log_panel).mean()
        if (~nshown).any():
            lp = self._count_logp(g, lo, hi).gather(-1, n.unsqueeze(-1)).squeeze(-1)
            loss = loss - lp[~nshown].mean()
        return loss

    @torch.no_grad()
    def sample(self, M, cond, steps=50):
        device, B = M.device, M.shape[0]
        Mm = int(M.max().item())
        valid = torch.arange(Mm, device=device).unsqueeze(0) < M.unsqueeze(1)
        minute = torch.zeros(B, Mm, dtype=torch.long, device=device)
        panel = torch.zeros(B, Mm, self.F, dtype=torch.bool, device=device)
        shown = torch.zeros(B, Mm, dtype=torch.bool, device=device)
        n = torch.zeros(B, self.F, dtype=torch.long, device=device)
        nshown = torch.zeros(B, self.F, dtype=torch.bool, device=device)
        grid = torch.linspace(0.0, 1.0, steps + 1).tolist()
        for i in range(steps):
            hidden = valid & ~shown
            U = hidden.sum(1)
            if i == steps - 1:
                k, newf = U, torch.zeros_like(nshown)
            else:
                p = (grid[i + 1] - grid[i]) / (1.0 - grid[i])
                k = torch.binomial(U.float(), torch.full_like(U, p, dtype=torch.float)).long()
                newf = ~nshown & (torch.rand(B, self.F, device=device) < p)
            if int(k.sum()) == 0 and not newf.any():
                continue
            h, taken, g, lo, hi = self._query_joint(M, minute, panel, shown, valid, n, nshown,
                                                     torch.full((B,), grid[i], device=device))
            if newf.any():
                bf, ff = newf.nonzero(as_tuple=True)
                n[bf, ff] = torch.multinomial(self._count_logp(g, lo, hi)[bf, ff].exp(), 1).squeeze(-1)
                nshown |= newf
            if int(k.sum()) == 0:
                continue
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
            log_pi, logits = self._types(self._type_input(h, b, minute[b, s], ctx))
            panel[b, s] = self._draw_panels(log_pi, logits)
            shown |= new
        order = minute.masked_fill(~valid, self.T).argsort(1)
        minute = minute.gather(1, order)
        panel = panel.gather(1, order.unsqueeze(-1).expand(-1, -1, self.F)) & valid.unsqueeze(-1)
        return minute.float() / max(self.T - 1, 1) * valid, panel, valid


class SimpleOccasionFlow(OccasionFlow):
    """OccasionFlow with OccasionSetFlow as the pattern stage (panel_types: K, time_n_layer: its depth,
    panel_steps: its sampling steps; pattern_local: true for OccasionSetFlowLocal; panel_count_exact: sample panels
    conditioned on the counts left; panel_no_counts: the pattern stage conditioned on (M, z) only, with stage 1 an
    (M, z) head such as intensity_head "presence_mask"; pattern_joint: OccasionCountSetFlow, counts and occasions in
    one flow given M, with stage 1 the size alone, intensity_head "size"). Everything else, the losses and their sum, is OccasionFlow's."""

    def __init__(self, seq_length, feature_size, max_events, d_model=128, n_heads=4, **kwargs):
        kwargs["panel_head"] = "joint_tm"
        local = bool(kwargs.pop("pattern_local", False))
        cross = bool(kwargs.pop("pattern_cross", False))            # stage 2: OccasionSetFlowCross
        n_cross = int(kwargs.pop("pattern_cross_layers", 2))
        pf = kwargs.pop("panel_feature_flow", None)                # stage 2: panel by PanelFeatureFlow (dict of pf_* options)
        joint = bool(kwargs.pop("pattern_joint", False))
        count_exact = bool(kwargs.pop("panel_count_exact", False))
        use_counts = not bool(kwargs.pop("panel_no_counts", False))
        count_feats = bool(kwargs.pop("panel_count_feats", True))
        t_dist = str(kwargs.pop("panel_t", "logit_normal"))
        recency = str(kwargs.pop("panel_recency", "none"))         # stage 2 (pattern_local): per-feature distances
        count_t = kwargs.pop("count_t", None)                     # stage 1 (intensity_head mask): training t
        count_level_feats = kwargs.pop("count_level_feats", None)  # stage 1: count-level inputs
        count_dropout = kwargs.pop("count_dropout", None)          # stage 1: dropout of its Transformer
        super().__init__(seq_length, feature_size, max_events, d_model=d_model, n_heads=n_heads, **kwargs)
        self.panel_head_name = "occasion_set"
        flow = OccasionCountSetFlow if joint else (OccasionSetFlowLocal if local else OccasionSetFlow)
        extra = {"recency": recency} if (local or joint) else {}
        assert recency == "none" or extra, "panel_recency needs pattern_local"
        if cross:
            assert not (local or joint), "pattern_cross replaces pattern_local"
            flow, extra = OccasionSetFlowCross, {"n_cross": n_cross}
        if pf is not None:
            assert cross, "panel_feature_flow needs pattern_cross"
            from models.feature_panel_flow import OccasionSetFlowCrossPF
            flow, extra = OccasionSetFlowCrossPF, dict(extra, **{f"pf_{k}": v for k, v in dict(pf).items()})
            if str(dict(pf).get("kind")) in ("panel_first", "bag"):     # panel before minute (models/panel_first_flow.py)
                from models.panel_first_flow import OccasionPanelFirstFlow
                flow = OccasionPanelFirstFlow
                extra["pf_bag"] = str(dict(pf)["kind"]) == "bag"
            if str(dict(pf).get("kind")) == "deal":                     # bag dealt from the feature totals (models/deal_flow.py)
                from models.deal_flow import OccasionDealFlow
                flow = OccasionDealFlow
            if str(dict(pf).get("kind")) == "time_deal":                # minutes, then panels dealt from the totals (models/time_deal_flow.py)
                from models.time_deal_flow import OccasionTimeDealFlow
                flow = OccasionTimeDealFlow
            if str(dict(pf).get("kind")) == "bag_match":                # bag of panels, the minutes, then the matching (models/bag_match_flow.py)
                from models.bag_match_flow import OccasionBagMatchFlow
                flow = OccasionBagMatchFlow
        self.time_mask_flow = flow(feature_size, self.max_occasions, seq_length, d_model=d_model,
                                   n_layer=int(kwargs.get("time_n_layer", 4)), n_heads=n_heads,
                                   n_types=int(kwargs.get("panel_types", 32)), use_counts=use_counts,
                                   count_feats=count_feats, t_dist=t_dist, **extra)
        self.time_mask_flow.count_exact = count_exact
        if count_t is not None:
            self.intensity_flow.t_dist = str(count_t)
        self.intensity_flow_needs_panels = bool(getattr(self.intensity_flow, "uses_panels", False))
        if count_level_feats is not None:
            self.intensity_flow.level_feats = bool(count_level_feats)
        if count_dropout is not None:
            for m in self.intensity_flow.modules():
                if isinstance(m, nn.Dropout):
                    m.p = float(count_dropout)
                elif isinstance(m, nn.MultiheadAttention):
                    m.dropout = float(count_dropout)

    def forward(self, x, obs_mask=None, **kwargs):
        if self.intensity_flow_needs_panels and obs_mask is not None:   # stage 1 fit on the panels themselves
            _, panel, valid, _, _ = grid_to_occasions(obs_mask, self.max_occasions)
            self.intensity_flow._panels = (panel, valid)
        return super().forward(x, obs_mask=obs_mask, **kwargs)
