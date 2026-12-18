"""Standard statistical models for stage 1 of the simple ChronoFlow (the counts (M, n_1..n_F)), all discrete, exact
likelihood, one-shot sampling, as OccasionFlow intensity heads ("stat_K_M_N"):

    c ~ Categorical(pi)                                   K latent classes (K = 1: no mixture)
    M | c       "cat": a free categorical over 1..max_occasions   "nb": NegBin(mu_c, phi_c) truncated to 1..max
    n_f | M, c  independent over f given (M, c):
                "bin":  Binomial(M, p_cf)
                "bb":   Beta-binomial(M, a_cf, b_cf)       (over-dispersed)
                "hbin": hurdle, n_f = 0 w.p. 1 - rho_cf, else 1 + Binomial(M - 1, p_cf)

A stay is valid only if every occasion holds a measurement (sum_f n_f >= M); sampling draws n again given the same
(c, M) until valid (the model conditioned on validity; the first-pass invalid share is kept in ``invalid_rate``).
``encode`` and ``sample`` (-> (M, n / M)) as IntensityMaskFlow. ``init_from(M, n)`` sets a data-based starting point
for fitting (random soft classes, closed-form rates); it is not used at sampling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F_

from models import occasion_flow as _of


def _lbeta(a, b):
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


class StatCounts(nn.Module):
    K, m_kind, n_kind = 1, "cat", "bin"

    def __init__(self, feature_size, max_occasions, thin_steps=None, **kwargs):
        super().__init__()
        self.F, self.W = int(feature_size), int(max_occasions)
        K, F = self.K, self.F
        self.logit_pi = nn.Parameter(torch.zeros(K))
        if self.m_kind == "cat":
            self.m_logits = nn.Parameter(0.01 * torch.randn(K, self.W + 1))
        else:
            self.log_mu = nn.Parameter(torch.full((K,), 3.4) + 0.1 * torch.randn(K))
            self.log_phi = nn.Parameter(torch.zeros(K))
        self.a = nn.Parameter(0.5 * torch.randn(K, F))           # logit p (bin, hbin) or log alpha (bb)
        if self.n_kind == "bb":
            self.b = nn.Parameter(0.5 * torch.randn(K, F))       # log beta
        if self.n_kind == "hbin":
            self.rho = nn.Parameter(torch.zeros(K, F))           # logit rho
        self.register_buffer("support", torch.arange(self.W + 1), persistent=False)
        self.invalid_rate = 0.0

    @torch.no_grad()
    def init_from(self, M, n, seed=12345):
        g = torch.Generator().manual_seed(seed)
        resp = torch.rand(len(M), self.K, generator=g).to(M.device)
        resp = resp / resp.sum(1, keepdim=True)
        Mf, nf = M.float(), n.float()
        w = resp.sum(0)
        if self.n_kind == "hbin":
            z = (nf > 0).float()
            self.rho.copy_(torch.logit(((resp.T @ z + 0.5) / (w[:, None] + 1.0)).clamp(1e-4, 1 - 1e-4)))
            p = (resp.T @ (nf - z) + 0.5) / (resp.T @ (z * (Mf[:, None] - 1)) + 1.0)
        else:
            p = (resp.T @ nf + 0.5) / (resp.T @ Mf[:, None].expand_as(nf) + 1.0)
        p = p.clamp(1e-4, 1 - 1e-4)
        if self.n_kind == "bb":
            self.a.copy_(torch.log(5.0 * p)); self.b.copy_(torch.log(5.0 * (1 - p)))
        else:
            self.a.copy_(torch.logit(p))
        if self.m_kind == "nb":
            self.log_mu.copy_(((resp.T @ Mf) / w).log())
        else:                                                # every class starts at the (smoothed) M histogram
            h = torch.bincount(M.long(), minlength=self.W + 1)[: self.W + 1].float()
            k = torch.exp(-0.5 * (torch.arange(-6, 7, device=h.device).float() / 2.0) ** 2)
            h = F_.conv1d(h.view(1, 1, -1), (k / k.sum()).view(1, 1, -1), padding=6).view(-1) + 0.5
            self.m_logits.copy_(h.log().expand_as(self.m_logits))

    def encode(self, M, r):
        m_norm = (2.0 * M.float().clamp(1, self.W) / self.W) - 1.0
        return torch.cat([m_norm.unsqueeze(-1), 2.0 * r - 1.0], dim=-1)

    def log_pM(self):                                        # (K, W + 1), -inf at M = 0
        if self.m_kind == "cat":
            lg = self.m_logits
        else:
            mu, phi, m = self.log_mu.exp()[:, None], self.log_phi.exp()[:, None], self.support[None].float()
            lg = (torch.lgamma(m + phi) - torch.lgamma(phi) - torch.lgamma(m + 1)
                  + phi * torch.log(phi / (phi + mu)) + m * torch.log(mu / (phi + mu)))
        return lg.masked_fill(self.support[None] == 0, float("-inf")).log_softmax(-1)

    def _log_pn(self, M, n):                                 # (B, K): log P(n | M, c)
        Mf, nf = M.float()[:, None, None], n.float()[:, None, :]
        logc = lambda N, k: torch.lgamma(N + 1) - torch.lgamma(k + 1) - torch.lgamma(N - k + 1)
        if self.n_kind == "bin":
            lp = logc(Mf, nf) + nf * F_.logsigmoid(self.a)[None] + (Mf - nf) * F_.logsigmoid(-self.a)[None]
        elif self.n_kind == "bb":                            # float64 and a, b >= 1e-2: lbeta cancels badly in float32
            al = self.a.double().exp().clamp(min=1e-2)[None]
            be = self.b.double().exp().clamp(min=1e-2)[None]
            M64, n64 = Mf.double(), nf.double()
            lp = (logc(M64, n64) + _lbeta(n64 + al, M64 - n64 + be) - _lbeta(al, be)).float()
        else:
            k, N = (nf - 1).clamp(min=0), (Mf - 1).clamp(min=0)
            pos = (F_.logsigmoid(self.rho)[None] + logc(N, k) + k * F_.logsigmoid(self.a)[None]
                   + (N - k) * F_.logsigmoid(-self.a)[None])
            lp = torch.where(nf > 0, pos, F_.logsigmoid(-self.rho)[None].expand_as(pos))
        return lp.sum(-1)

    def log_lik(self, M, n):
        M = M.long()
        return torch.logsumexp(self.logit_pi.log_softmax(-1)[None] + self.log_pM()[:, M].T + self._log_pn(M, n), -1)

    def _train_loss(self, M, r):
        n = torch.round(r * M.float().unsqueeze(-1))
        return -self.log_lik(M, n).mean() / self.F

    @torch.no_grad()
    def _draw_n(self, M, c):
        Mf = M.float()[:, None].expand(-1, self.F)
        if self.n_kind == "bin":
            return torch.distributions.Binomial(Mf, logits=self.a[c]).sample()
        if self.n_kind == "bb":
            p = torch.distributions.Beta(self.a.exp().clamp(min=1e-2)[c], self.b.exp().clamp(min=1e-2)[c]).sample().clamp(1e-6, 1 - 1e-6)
            return torch.distributions.Binomial(Mf, probs=p).sample()
        z = torch.rand_like(Mf) < torch.sigmoid(self.rho[c])
        return z.float() * (1 + torch.distributions.Binomial((Mf - 1).clamp(min=0), logits=self.a[c]).sample())

    @torch.no_grad()
    def sample(self, batch_size, steps=None):
        dev = self.a.device
        c = torch.multinomial(self.logit_pi.softmax(-1).expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        M = torch.multinomial(self.log_pM().exp()[c], 1).squeeze(-1)
        n = self._draw_n(M, c)
        bad = n.sum(-1) < M
        self.invalid_rate = float(bad.float().mean())
        for _ in range(200):
            if not bad.any():
                break
            idx = bad.nonzero(as_tuple=True)[0]
            n[idx] = self._draw_n(M[idx], c[idx])
            bad = n.sum(-1) < M
        if bad.any():                                        # practically never; keep every draw valid
            n[bad, 0] = torch.maximum(n[bad, 0], (M[bad] - n[bad].sum(-1) + n[bad, 0]).float())
        return M, n / M[:, None].float()


def _stat(K, m, nk):
    return type(f"StatCounts_{K}_{m}_{nk}", (StatCounts,), {"K": K, "m_kind": m, "n_kind": nk})


for _K in (1, 4, 16, 64, 256):
    for _m in ("cat", "nb"):
        for _n in ("bin", "bb", "hbin"):
            _of.INTENSITY_HEADS.setdefault(f"stat_{_K}_{_m}_{_n}", _stat(_K, _m, _n))


class ClassPanels(StatCounts):
    """Stage 1 in two layers. Layer 1 is the latent-class count model (StatCounts with M "cat" and n "bin"):
    a stay class c ~ pi and its size M | c, fitted on the counts, which sets the stay's per-feature rate profile.
    Layer 2 draws the stay's M panels i.i.d. from its class's panel distribution, a mixture of T non-empty
    independent-feature panel types shared by all classes,
        q_c(b) = sum_t w_ct prod_f Bern(b_f; theta_tf) / (1 - prod_f (1 - theta_tf)).
    The counts are the panels' column sums (every draw is valid). Training loss: the count log-likelihood of layer 1
    plus the panels' log-likelihood under each class weighted by the stay's class posterior from layer 1 (held fixed
    within a step), so the panels fit the co-measurement within the classes that the counts define, without
    blurring them. Needs the training panels (uses_panels; SimpleOccasionFlow / train_counts_const pass them)."""
    uses_panels = True
    K, m_kind, n_kind, T = 256, "cat", "bin", 64

    def __init__(self, feature_size, max_occasions, **kwargs):
        super().__init__(feature_size, max_occasions, **kwargs)
        self.mix_logits = nn.Parameter(0.01 * torch.randn(self.K, self.T))
        self.panel_logits = nn.Parameter(torch.randn(self.T, self.F))
        self._panels = None
        # data-dependent start (as ActNorm): the first training batch sets init_from (class rates from random soft
        # classes, every class's size distribution at the batch's smoothed M histogram); kept in the state dict
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    def _log_q(self, panel):                                 # (B, Mm, K): log q_c(b)
        lp, ln = F_.logsigmoid(self.panel_logits), F_.logsigmoid(-self.panel_logits)
        log_ne = torch.log(-torch.expm1(ln.sum(-1).clamp(max=-1e-7)))
        b = panel.float()
        lq = b @ lp.T + (1.0 - b) @ ln.T - log_ne
        mx = lq.max(-1, keepdim=True).values
        return torch.log((lq - mx).exp() @ self.mix_logits.softmax(-1).T + 1e-30) + mx

    def _train_loss(self, M, r):
        if self._panels is None:
            raise RuntimeError("ClassPanels needs the training panels")
        panel, valid = self._panels
        self._panels = None
        M = M.long()
        n = torch.round(r * M.float().unsqueeze(-1))
        if not bool(self.initialized):
            self.init_from(M, n)
            self.initialized.fill_(True)
        joint = self.logit_pi.log_softmax(-1)[None] + self.log_pM()[:, M].T + self._log_pn(M, n)       # (B, K)
        count_ll = torch.logsumexp(joint, -1)
        post = joint.softmax(-1).detach()
        panel_ll = ((self._log_q(panel) * valid.unsqueeze(-1).float()).sum(1) * post).sum(-1)
        return -(count_ll + panel_ll).mean() / self.F

    @torch.no_grad()
    def sample(self, batch_size, steps=None):
        dev = self.a.device
        c = torch.multinomial(self.logit_pi.softmax(-1).expand(batch_size, -1).contiguous(), 1).squeeze(-1)
        M = torch.multinomial(self.log_pM().exp()[c], 1).squeeze(-1)
        Mm = int(M.max())
        t = torch.multinomial(self.mix_logits.softmax(-1)[c], Mm, replacement=True)
        lg = self.panel_logits[t]
        log_off = F_.logsigmoid(-lg)
        before = torch.cumsum(log_off, -1) - log_off
        first = torch.multinomial((F_.logsigmoid(lg) + before).softmax(-1).view(-1, self.F), 1).view(batch_size, Mm)
        idx = torch.arange(self.F, device=dev)
        bits = torch.rand_like(lg) < torch.sigmoid(lg)
        panel = (bits & (idx > first.unsqueeze(-1))) | (idx == first.unsqueeze(-1))
        live = torch.arange(Mm, device=dev)[None] < M[:, None]
        n = (panel & live.unsqueeze(-1)).sum(1).float()
        return M, n / M[:, None].float()


for _K, _T in ((64, 64), (256, 64), (256, 128), (512, 64), (1024, 64), (512, 128)):
    _of.INTENSITY_HEADS.setdefault(f"class_panels_{_K}_{_T}", type(
        f"ClassPanels_{_K}_{_T}", (ClassPanels,), {"K": _K, "T": _T}))
