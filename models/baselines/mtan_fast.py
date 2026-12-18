"""Algebraically equivalent mTAN runtime operations; pinned vendor stays intact.

The decoder shares one attention distribution across value channels; the
encoder's feature-masked numerator and denominator also admit matrix products.
Both avoid materializing time scores once per channel. Learned time embeddings
do not need a CPU round trip. Parameters, masks and loss weights stay the same.
"""
from __future__ import annotations

import math
from types import MethodType

import torch

from models.baselines.vendor.mtan.models import (
    dec_mtan_rnn, enc_mtan_rnn, multiTimeAttention,
)


def _attention(self, query, key, value, mask=None, dropout=None):
    # Dropout in the reference draws independently for each value channel.
    if dropout is not None:
        return multiTimeAttention.attention(self, query, key, value, mask, dropout)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    if mask is not None:
        # softmax over valid times for feature f:
        # sum_t exp(s_t-c)*m_tf*v_tf / sum_t exp(s_t-c)*m_tf.
        # Two matrix products implement every feature-specific distribution
        # without expanding scores over the feature dimension.
        valid = (mask != 0).to(value.dtype)
        weights = (scores - scores.amax(dim=-1, keepdim=True)).exp()
        normalizer = torch.matmul(weights, valid)
        has_observation = valid.any(dim=-2).unsqueeze(-2)
        # A global time maximum can belong to a masked key. If its shift
        # would make a feature's valid weights numerically tiny, retain the
        # original feature-wise stable softmax for this exceptional batch.
        if torch.any((normalizer < 1e-12) & has_observation):
            return multiTimeAttention.attention(self, query, key, value, mask, dropout)
        numerator = torch.matmul(weights, valid * value)
        output = numerator / normalizer.clamp_min(torch.finfo(value.dtype).tiny)
        # Reference's all-masked logits are all -1e9, hence uniform weights.
        output = torch.where(has_observation, output, value.mean(dim=-2, keepdim=True))
        return output, None
    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, value)
    # Preserve the reference return shape without allocating its repeated copy.
    return output, weights.unsqueeze(-1).expand(*weights.shape, value.size(-1))


def _encoder_forward(self, x, time_steps):
    if not self.learn_emb:
        return enc_mtan_rnn.forward(self, x, time_steps)
    mask = x[:, :, self.dim:]
    mask = torch.cat((mask, mask), 2)
    key = self.learn_time_embedding(time_steps)
    query = self.learn_time_embedding(self.query.unsqueeze(0))
    out = self.att(query, key, x, mask)
    out, _ = self.gru_rnn(out)
    return self.hiddens_to_z0(out)


def _decoder_forward(self, z, time_steps):
    if not self.learn_emb:
        return dec_mtan_rnn.forward(self, z, time_steps)
    out, _ = self.gru_rnn(z)
    query = self.learn_time_embedding(time_steps)
    key = self.learn_time_embedding(self.query.unsqueeze(0))
    return self.z0_to_obs(self.att(query, key, out))


def enable_fast_implementation(encoder, decoder):
    encoder.forward = MethodType(_encoder_forward, encoder)
    decoder.forward = MethodType(_decoder_forward, decoder)
    encoder.att.attention = MethodType(_attention, encoder.att)
    decoder.att.attention = MethodType(_attention, decoder.att)
