"""PanelSetFlowK: the panel of an occasion as its size k and its k member features, with cost in k, not in F.

Same model as feature_panel_flow.PanelSetFlow (size first, then a masked flow over k exchangeable slots, one posterior
over the not-yet-revealed features, drawn without replacement), but the network never builds F tokens: its input is
the revealed members (feature embeddings, at most k tokens) and one query token (context + k + s); the query's output
is scored against the feature embedding table (tied input / output embeddings). F enters only through that table and
the final softmax, as a vocabulary does in a language model, so thousands of features cost the same per occasion."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F_

from models.simple_occasion_flow import _CrossBlock


def _fourier(x, n=16):
    """x (n,) >= 0 -> (n, 2n) features of log1p(x)."""
    f = torch.exp(torch.linspace(0.0, math.log(64.0), n, device=x.device))
    a = torch.log1p(x.float()).unsqueeze(-1) * f
    return torch.cat([a.sin(), a.cos()], -1)


class PanelSetFlowK(nn.Module):
    def __init__(self, F, d_model=128, n_layer=2, n_heads=4, steps=8, max_size=None, hist=False, **_):
        super().__init__()
        self.F, self.steps = int(F), int(steps)
        self.K = int(max_size or F)                                  # largest panel size
        self.emb = nn.Parameter(0.02 * torch.randn(self.F, d_model))   # feature embeddings, input and output
        self.bias = nn.Parameter(torch.zeros(self.F))
        self.query = nn.Parameter(torch.zeros(d_model))
        self.ctx_in = nn.Linear(d_model, d_model)
        self.k_in = nn.Linear(32, d_model)
        self.s_in = nn.Linear(1, d_model)
        self.size_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.K))
        self.hist = bool(hist)    # the tokens also cross-attend, with relative time, to the revealed occasions' states
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, int(n_layer))       # its layers are applied one by one in _scores
        self.cross = nn.ModuleList([_CrossBlock(d_model, n_heads) for _ in range(int(n_layer))]) if self.hist else None
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

    def _scores(self, ctx, rev, k, s, mem=None):
        """rev (n, F) bool revealed members -> logits (n, F) of a masked slot, -inf on the revealed features."""
        n = rev.shape[0]
        cnt = rev.sum(-1)
        kmax = max(int(cnt.max()), 1)
        ids = torch.sort(rev.float(), dim=-1, descending=True, stable=True).indices[:, :kmax]          # revealed ids first
        pad = torch.arange(kmax, device=rev.device).unsqueeze(0) >= cnt.unsqueeze(-1)
        q = self.query + self.ctx_in(ctx) + self.k_in(_fourier(k)) + self.s_in(s.view(-1, 1))
        x = torch.cat([q.unsqueeze(1), self.emb[ids]], 1)
        mask = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=rev.device), pad], 1)
        for i, layer in enumerate(self.enc.layers):
            if self.hist:
                keys, kpos, keep, qpos, inv_freq = mem
                x = self.cross[i](x, qpos.view(-1, 1).expand(-1, x.shape[1]), keys, kpos, keep, inv_freq)
            x = layer(x, src_key_padding_mask=mask)
        h = self.out(x[:, 0])
        return (h @ self.emb.T + self.bias).masked_fill(rev, float("-inf"))

    def loss(self, ctx, target, mem=None):
        k = target.sum(-1)
        size_ce = F_.cross_entropy(self.size_head(ctx), (k - 1).clamp(0, self.K - 1), reduction="none")
        s = torch.rand(target.shape[0], device=target.device)
        rev = target & (torch.rand(target.shape, device=target.device) < s.unsqueeze(-1))
        hid = target & ~rev
        logq = self._scores(ctx, rev, k, s, mem).log_softmax(-1)
        return size_ce - logq.masked_fill(~hid, 0.0).sum(-1)

    @torch.no_grad()
    def sample(self, ctx, mem=None):
        n, dev = ctx.shape[0], ctx.device
        k = torch.multinomial(self.size_head(ctx).softmax(-1), 1).squeeze(-1) + 1
        rev = torch.zeros(n, self.F, dtype=torch.bool, device=dev)
        if self.steps <= 0:        # one member per step: k steps, exact given exact posteriors
            for _ in range(int(k.max())):
                act = (k - rev.sum(-1)) > 0
                sc = self._scores(ctx, rev, k, rev.sum(-1).float() / k.float(), mem)
                f = torch.multinomial(sc.softmax(-1), 1).squeeze(-1)
                rev[act, f[act]] = True
            return rev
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
            g = sc - torch.log(-torch.log(torch.rand_like(sc).clamp(1e-20, 1.0 - 1e-7)))
            rank = g.argsort(-1, descending=True).argsort(-1)
            rev |= rank < c.unsqueeze(-1)
        return rev
