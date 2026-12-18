"""Bidirectional transformer used as MaskGIT prior.

Ported from ``timevqvae.models.bidirectional_transformer`` (active path only).
"""

import math
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.nn.utils import weight_norm


def _calculate_padding(kernel_size, stride, dilation):
    effective_kernel_size = dilation * (kernel_size - 1) + 1
    return math.floor((effective_kernel_size - stride) / 2)


class Upscale(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, h_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            weight_norm(nn.Conv1d(in_channels, h_dim, kernel_size=7, stride=1, dilation=1, padding=_calculate_padding(7, 1, 1))),
            nn.GELU(),
            nn.BatchNorm1d(h_dim),
            weight_norm(nn.Conv1d(h_dim, out_channels, kernel_size=7, stride=1, dilation=2, padding=_calculate_padding(7, 1, 2))),
        )

    def forward(self, x, upscale_size: int):
        x = rearrange(x, "b n d -> b d n")
        x = F.interpolate(x, size=(upscale_size,), mode="nearest")
        x = self.conv(x)
        x = rearrange(x, "b d m -> b m d")
        return x


def _feed_forward(dim, mult=4):
    inner_dim = int(dim * mult * 2 / 3)
    return nn.Sequential(
        nn.LayerNorm(dim),
        weight_norm(nn.Linear(dim, inner_dim, bias=False)),
        nn.GELU(),
        weight_norm(nn.LayerNorm(inner_dim)),
        nn.Linear(inner_dim, dim, bias=False),
    )


def _l2norm(t):
    return F.normalize(t, dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8, cross_attend=False):
        super().__init__()
        self.heads = heads
        inner_dim = dim_head * heads

        self.cross_attend = cross_attend
        self.norm = nn.LayerNorm(dim)
        self.null_kv = nn.Parameter(torch.randn(2, heads, 1, dim_head))
        self.to_q = weight_norm(nn.Linear(dim, inner_dim, bias=False))
        self.to_kv = weight_norm(nn.Linear(dim, inner_dim * 2, bias=False))
        self.q_scale = nn.Parameter(torch.ones(dim_head))
        self.k_scale = nn.Parameter(torch.ones(dim_head))
        self.to_out = weight_norm(nn.Linear(inner_dim, dim, bias=False))
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x, context=None, mask=None):
        if (context is not None and not self.cross_attend) or (context is None and self.cross_attend):
            raise AssertionError("Context and cross_attend must either both be present or both be absent.")
        h = self.heads
        x = self.norm(x)
        kv_input = context if self.cross_attend else x

        q, k, v = (self.to_q(x), *self.to_kv(kv_input).chunk(2, dim=-1))
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))

        nk, nv = self.null_kv
        nk, nv = map(lambda t: repeat(t, "h 1 d -> b h 1 d", b=x.shape[0]), (nk, nv))
        k = torch.cat((nk, k), dim=-2)
        v = torch.cat((nv, v), dim=-2)

        q, k = map(_l2norm, (q, k))
        q = q * self.q_scale
        k = k * self.k_scale

        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.to_out(out)
        out = self.norm_out(out)
        return out


class TransformerBlocks(nn.Module):
    def __init__(self, *, dim, depth, dim_head=64, heads=8, ff_mult=4):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim=dim, dim_head=dim_head, heads=heads),
                _feed_forward(dim=dim, mult=ff_mult),
            ]))

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = x + attn(x)
            x = x + ff(x)
        return x


class BidirectionalTransformer(nn.Module):
    def __init__(
        self,
        kind: str,
        num_tokens: int,
        codebook_sizes: dict,
        embed_dim: int,
        hidden_dim: int,
        n_layers: int,
        heads: int,
        ff_mult: int,
        use_rmsnorm: bool,
        p_unconditional: float,
        n_classes: int,
        model_dropout: float = 0.3,
        emb_dropout: float = 0.3,
        **kwargs,
    ):
        super().__init__()
        kind = kind.lower()
        assert kind in ["lf", "hf"], "invalid `kind`."
        self.kind = kind
        self.num_tokens = num_tokens
        self.n_classes = n_classes
        self.p_unconditional = p_unconditional
        in_dim = embed_dim if kind == "lf" else 2 * embed_dim
        self.emb_dropout = emb_dropout
        self.mask_token_ind = {"lf": codebook_sizes["lf"], "hf": codebook_sizes["hf"]}

        self.tok_emb_l = nn.Embedding(codebook_sizes["lf"] + 1, embed_dim)
        if kind == "hf":
            self.tok_emb_h = nn.Embedding(codebook_sizes["hf"] + 1, embed_dim)

        self.pos_emb = nn.Embedding(self.num_tokens + 1, in_dim)
        self.class_condition_emb = nn.Embedding(n_classes + 1, in_dim)
        self.proj_in = nn.Linear(in_dim, hidden_dim)
        self.blocks = TransformerBlocks(dim=hidden_dim, depth=n_layers, dim_head=64, heads=heads, ff_mult=ff_mult)
        codebook_size = codebook_sizes["lf"] if kind == "lf" else codebook_sizes["hf"]
        self.pred_head = nn.Sequential(*[
            weight_norm(nn.Linear(in_features=hidden_dim, out_features=hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(hidden_dim, eps=1e-12),
            weight_norm(nn.Linear(in_features=hidden_dim, out_features=codebook_size)),
        ])

        if kind == "hf":
            self.projector = Upscale(embed_dim, embed_dim, 2 * embed_dim)

    def class_embedding(self, class_condition: Union[None, torch.Tensor], batch_size: int, device):
        if class_condition is None:
            class_uncondition = repeat(torch.Tensor([self.n_classes]).long().to(device), "i -> b i", b=batch_size)
            return self.class_condition_emb(class_uncondition)

        if self.training:
            ind = torch.rand(class_condition.shape).to(device) > self.p_unconditional
        else:
            ind = torch.ones_like(class_condition, dtype=torch.bool).to(device)
        class_condition = torch.where(ind, class_condition.long(), self.n_classes)
        return self.class_condition_emb(class_condition)

    def _token_emb_dropout(self, s: torch.LongTensor, token_emb: torch.FloatTensor, freq_type: str, p: float):
        mask_ind = (s == self.mask_token_ind[freq_type])[:, :, None]
        token_emb_dropout = F.dropout(token_emb, p=p)
        return torch.where(mask_ind, token_emb, token_emb_dropout)

    def forward_lf(self, s_M_l, class_condition: Union[None, torch.Tensor] = None):
        device = s_M_l.device
        token_embeddings = self.tok_emb_l(s_M_l)
        if self.training:
            token_embeddings = self._token_emb_dropout(s_M_l, token_embeddings, "lf", p=self.emb_dropout)

        cls_emb = self.class_embedding(class_condition, s_M_l.shape[0], device)

        n = token_embeddings.shape[1]
        position_embeddings = self.pos_emb.weight[:n, :]
        embed = token_embeddings + position_embeddings
        embed = torch.cat((cls_emb, embed), dim=1)
        embed = self.proj_in(embed)
        embed = self.blocks(embed)
        logits = self.pred_head(embed)[:, 1:, :]
        return logits

    def forward_hf(self, s_l, s_M_h, class_condition=None):
        device = s_l.device
        token_embeddings_l = self.tok_emb_l(s_l)
        token_embeddings_h = self.tok_emb_h(s_M_h)

        if self.training:
            token_embeddings_l = self._token_emb_dropout(s_l, token_embeddings_l, "lf", p=self.emb_dropout)
            token_embeddings_h = self._token_emb_dropout(s_M_h, token_embeddings_h, "hf", p=self.emb_dropout)

        token_embeddings_l = self.projector(token_embeddings_l, upscale_size=token_embeddings_h.shape[1])
        token_embeddings = torch.cat((token_embeddings_l, token_embeddings_h), dim=-1)

        cls_emb = self.class_embedding(class_condition, s_l.shape[0], device)

        n = token_embeddings.shape[1]
        position_embeddings = self.pos_emb.weight[:n, :]
        embed = token_embeddings + position_embeddings
        embed = torch.cat((cls_emb, embed), dim=1)
        embed = self.proj_in(embed)
        embed = self.blocks(embed)
        logits = self.pred_head(embed)[:, 1:, :]
        return logits

    def forward(self, s_M_l, s_M_h=None, class_condition: Union[None, torch.Tensor] = None):
        if self.kind == "lf":
            return self.forward_lf(s_M_l, class_condition)
        if self.kind == "hf":
            return self.forward_hf(s_M_l, s_M_h, class_condition)
        raise ValueError
