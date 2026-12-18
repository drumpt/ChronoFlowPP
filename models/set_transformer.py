import os
import math
import torch
from torch import nn
import torch.nn.functional as F


def grid_to_event_batch(
    x: torch.Tensor,
    obs_mask: torch.Tensor,
    max_events: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    x: (B,T,F)
    obs_mask: (B,T,F) bool
    returns:
      x_val: (B,N,1)
      x_time: (B,N,1) in [0,1] (normalized by time index)
      x_type: (B,N) long in [0,F-1]
      event_mask: (B,N) bool (True valid, False padding)
      t_idx: (B,N) long (time index, for optional scatter)
      f_idx: (B,N) long (feature index, for optional scatter)
    """
    device = x.device
    B, T, F_ = x.shape
    obs = obs_mask.bool()

    idx_b, idx_t, idx_f = torch.where(obs)  # all observed events
    counts = torch.bincount(idx_b, minlength=B) if idx_b.numel() > 0 else torch.zeros(B, device=device, dtype=torch.long)
    Nmax_raw = int(counts.max().item()) if counts.numel() > 0 else 0
    N = Nmax_raw if max_events is None else min(Nmax_raw, max_events)
    N = max(N, 1)  # avoid empty tensors (edge cases)

    x_val = x.new_zeros((B, N, 1))
    x_time = x.new_zeros((B, N, 1))
    x_type = torch.zeros((B, N), device=device, dtype=torch.long)
    event_mask = torch.zeros((B, N), device=device, dtype=torch.bool)
    t_idx = torch.zeros((B, N), device=device, dtype=torch.long)
    f_idx = torch.zeros((B, N), device=device, dtype=torch.long)

    if T == 1:
        t_norm = torch.zeros((T,), device=device)
    else:
        t_norm = torch.arange(T, device=device).float() / float(T - 1)

    for b in range(B):
        sel = (idx_b == b)
        tb = idx_t[sel]
        fb = idx_f[sel]
        nb = tb.numel()
        if nb == 0:
            continue

        if nb > N:
            perm = torch.randperm(nb, device=device)[:N]
            tb, fb = tb[perm], fb[perm]
            nb = N

        x_val[b, :nb, 0] = x[b, tb, fb]
        x_time[b, :nb, 0] = t_norm[tb]
        x_type[b, :nb] = fb
        event_mask[b, :nb] = True
        t_idx[b, :nb] = tb
        f_idx[b, :nb] = fb

    return x_val, x_time, x_type, event_mask, t_idx, f_idx


class SinusoidalPosEmb(nn.Module):
    """
    Sinusoidal embedding for scalar timestep (B,).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half = self.dim // 2
        if half < 1:
            raise ValueError("SinusoidalPosEmb dim must be >= 2")
        scale = math.log(10000.0) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=device) * -scale)
        angles = x[:, None] * freqs[None, :]
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class AdaLayerNorm(nn.Module):
    """
    Adaptive LayerNorm conditioned on rectified-flow timestep (B,).
    """
    def __init__(self, n_embd: int):
        super().__init__()
        self.emb = SinusoidalPosEmb(n_embd)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(n_embd, n_embd * 2)
        self.layernorm = nn.LayerNorm(n_embd, elementwise_affine=False)

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, label_emb: torch.Tensor | None = None) -> torch.Tensor:
        # timestep: (B,)
        emb = self.emb(timestep)
        if label_emb is not None:
            emb = emb + label_emb
        emb = self.linear(self.silu(emb)).unsqueeze(1)  # (B,1,2C)
        scale, shift = torch.chunk(emb, 2, dim=2)
        return self.layernorm(x) * (1 + scale) + shift


class FourierTimeEmbedding(nn.Module):
    """
    Event timestamp embedding: t_event in [0,1] -> (B,N,out_dim)
    """
    def __init__(self, num_freqs: int, out_dim: int):
        super().__init__()
        freqs = 2 * math.pi * (2.0 ** torch.arange(num_freqs).float())
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(2 * num_freqs, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t_evt: torch.Tensor) -> torch.Tensor:
        # t_evt: (B,N,1) or (B,N)
        if t_evt.dim() == 3:
            t_evt = t_evt.squeeze(-1)
        angles = t_evt.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.proj(emb)


class FullAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, attn_pdrop: float = 0.1, resid_pdrop: float = 0.1):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)

        self.attn_pdrop = attn_pdrop
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        x: (B,T,C)
        mask: (B,T) bool or 0/1, True means valid token, False means padding token
        Returns (y, None). The attention map is no longer materialised — SDPA
        runs in fused/flash backends that don't expose it.
        """
        B, T, C = x.size()
        hs = C // self.n_head

        k = self.key(x).view(B, T, self.n_head, hs).transpose(1, 2)  # (B,nh,T,hs)
        q = self.query(x).view(B, T, self.n_head, hs).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, hs).transpose(1, 2)

        attn_mask = None
        if mask is not None:
            mask_bool = mask.bool() if mask.dtype != torch.bool else mask
            # SDPA bool mask: True = attend, False = mask out. Our `mask` already
            # uses True = valid, so use it directly. Shape (B,1,1,T) broadcasts
            # over heads and queries.
            attn_mask = mask_bool.unsqueeze(1).unsqueeze(2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_pdrop if self.training else 0.0,
        )  # (B,nh,T,hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_drop(self.proj(y))
        return y, None


class EncoderBlock(nn.Module):
    def __init__(
        self,
        n_embd: int = 512,
        n_head: int = 8,
        attn_pdrop: float = 0.1,
        resid_pdrop: float = 0.1,
        mlp_hidden_times: int = 4,
        activate: str = "GELU",
    ):
        super().__init__()
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = FullAttention(n_embd=n_embd, n_head=n_head, attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop)

        if activate not in ["GELU", "GELU2"]:
            raise ValueError("activate must be GELU or GELU2")

        act = nn.GELU() if activate == "GELU" else nn.SiLU()

        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd),
            act,
            nn.Linear(mlp_hidden_times * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, mask: torch.Tensor | None = None, label_emb=None):
        a, _ = self.attn(self.ln1(x, timestep, label_emb), mask=mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        n_layer: int = 6,
        n_embd: int = 512,
        n_head: int = 8,
        attn_pdrop: float = 0.1,
        resid_pdrop: float = 0.1,
        mlp_hidden_times: int = 4,
        block_activate: str = "GELU",
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            EncoderBlock(
                n_embd=n_embd,
                n_head=n_head,
                attn_pdrop=attn_pdrop,
                resid_pdrop=resid_pdrop,
                mlp_hidden_times=mlp_hidden_times,
                activate=block_activate,
            )
            for _ in range(n_layer)
        ])

    def forward(self, x: torch.Tensor, t: torch.Tensor, padding_masks: torch.Tensor | None = None, label_emb=None) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, t, mask=padding_masks, label_emb=label_emb)
        return x


class ValueRegisterTransformer(nn.Module):
    """
    ValueFlow Transformer with learnable register tokens.

    Register tokens are prepended to the event sequence and participate in
    self-attention, but are stripped before the output head. This gives the
    model extra "working memory" slots for global information aggregation.

    Input state is [value, feature_id, time] with FiLM conditioning on the
    feature id, plus register tokens.
    """

    def __init__(
        self,
        num_types: int,
        d_x: int = 1,
        n_embd: int = 512,
        n_layer: int = 6,
        n_heads: int = 8,
        n_registers: int = 8,
        attn_pdrop: float = 0.1,
        resid_pdrop: float = 0.1,
        mlp_hidden_times: int = 4,
        block_activate: str = "GELU",
    ):
        super().__init__()
        self.num_types = num_types
        self.d_x = d_x
        self.n_registers = n_registers

        self.feature_emb = nn.Embedding(num_types, n_embd)
        self.value_proj = nn.Linear(d_x, n_embd)
        self.time_proj = nn.Linear(1, n_embd)
        self.film_gen = nn.Linear(n_embd, 2 * n_embd)

        # Learnable register tokens
        self.register_tokens = nn.Parameter(torch.randn(1, n_registers, n_embd) * 0.02)

        self.encoder = Encoder(
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_heads,
            attn_pdrop=attn_pdrop,
            resid_pdrop=resid_pdrop,
            mlp_hidden_times=mlp_hidden_times,
            block_activate=block_activate,
        )

        self.out_head = nn.Sequential(
            nn.LayerNorm(n_embd),
            nn.Linear(n_embd, d_x),
        )

    def split_state(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        expected_state_dim = self.d_x + 2
        if s.size(-1) != expected_state_dim:
            raise ValueError(
                f"Expected state dim {expected_state_dim} ([value, feature_id, time]), got {s.size(-1)}"
            )
        x = s[..., : self.d_x]
        type_ids = s[..., self.d_x].round().long().clamp(0, self.num_types - 1)
        t_evt = s[..., self.d_x + 1 : self.d_x + 2]
        return x, type_ids, t_evt

    def forward(
        self,
        s: torch.Tensor,
        flow_t: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        label_emb=None,
    ) -> torch.Tensor:
        B = s.size(0)
        x, type_ids, t_evt = self.split_state(s)

        # FiLM conditioning
        feat_tok = self.feature_emb(type_ids)
        gamma, beta = torch.chunk(self.film_gen(feat_tok), 2, dim=-1)
        tok = self.value_proj(x)
        tok = tok * (1 + gamma) + beta
        tok = tok + self.time_proj(t_evt)

        # Prepend register tokens
        regs = self.register_tokens.expand(B, -1, -1)  # (B, R, C)
        tok = torch.cat([regs, tok], dim=1)  # (B, R+N, C)

        # Extend mask for registers (always valid)
        if event_mask is not None:
            reg_mask = event_mask.new_ones(B, self.n_registers)
            extended_mask = torch.cat([reg_mask, event_mask], dim=1)
        else:
            extended_mask = None

        enc = self.encoder(tok, flow_t, padding_masks=extended_mask, label_emb=label_emb)

        # Strip register tokens
        enc = enc[:, self.n_registers:, :]
        v = self.out_head(enc)

        if event_mask is not None:
            v = v * event_mask.unsqueeze(-1).to(v.dtype)
        return v
