"""Pinned FlexTPP backbone and spline density, adapted to EHR event streams.

Event grammar: feature-or-EOS, zero-gap flag, log positive grid gap, value.
The positive-gap token is missing when the gap is zero. EOS is learned; no real
length, label, timestamp or mask is supplied at generation. The grammar and grid
projection are EHR adaptations, not functionality claimed for the upstream task.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.baselines.vendor.flextpp.model import PropertyMTPPFlexTPPModel
from models.baselines.vendor.flextpp.data.base import BatchSpec
from models.baselines.irregular_vae import gather_occasions
from models.occasion_joint import occasions_to_sparse
from utils.grouped_loss import masked_group_mean


class FlexTPPGenerator(nn.Module):
    stable_grad_clip = True

    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 d_model=128, n_heads=4, n_layer=4, spline_bins=16,
                 loss_reduction='token_mean', virtual_loss_batch=None,
                 fast_embedding=False, attention_chunk_size=None,
                 training_bucket_size=None, dense_short_limit=None, **kwargs):
        super().__init__()
        self.seq_length, self.feature_size = int(seq_length), int(feature_size)
        self.max_events, self.max_occasions = int(max_events), int(max_occasions)
        if loss_reduction not in ('token_mean', 'sequence_mean'):
            raise ValueError('Expected native token_mean or legacy sequence_mean')
        self.loss_reduction = loss_reduction
        if virtual_loss_batch is not None and int(virtual_loss_batch) < 1:
            raise ValueError('virtual_loss_batch must be positive')
        self.virtual_loss_batch = virtual_loss_batch
        self.fast_embedding = bool(fast_embedding)
        if attention_chunk_size is not None and int(attention_chunk_size) < 1:
            raise ValueError('attention_chunk_size must be positive')
        self.attention_chunk_size = attention_chunk_size
        if training_bucket_size is not None and int(training_bucket_size) < 1:
            raise ValueError('training_bucket_size must be positive')
        self.training_bucket_size = training_bucket_size
        self.dense_short_limit = dense_short_limit
        self.net = PropertyMTPPFlexTPPModel(dim=4, dim_m=d_model,
            dim_k=d_model // n_heads, dim_ff=4 * d_model, depth=n_layer,
            normalize=True, non_linearity="Softplus", dropout=0,
            monotonic_bins=spline_bins, max_num_classes=feature_size + 1,
            embed_event_index=True)

    @staticmethod
    def _batch(tokens):
        batch, length = tokens.shape
        positions = torch.arange(length, device=tokens.device)[None].expand(batch, -1)
        roles = positions % 4
        return BatchSpec(tokens, (roles < 2).long(), None, None,
                         {"position_in_event": roles, "event_index": positions // 4})

    def _training_tokens(self, x, obs_mask):
        values, tau, panel, valid = gather_occasions(x, obs_mask, self.max_occasions)
        events, mask = occasions_to_sparse(tau, panel, valid, self.seq_length, self.max_events, values)
        return self.tokens_from_events(events, mask)

    def tokens_from_events(self, events, mask):
        """Grammar tokens for explicit [value, feature, standardized time] events."""
        x = events
        grid = torch.arange(self.seq_length, device=x.device, dtype=x.dtype)
        ticks = (events[..., 2] * grid.std() + grid.mean()).round().clamp(0, self.seq_length - 1)
        gaps = ticks - F.pad(ticks[:, :-1], (1, 0))
        token = x.new_full((len(x), events.shape[1] * 4 + 1), float("nan"))
        token[:, :-1:4] = events[..., 1].masked_fill(~mask, float("nan"))
        token[:, 1::4] = (gaps == 0).float().masked_fill(~mask, float("nan"))
        token[:, 2::4] = gaps.clamp_min(1).log().masked_fill(~mask | (gaps == 0), float("nan"))
        token[:, 3::4] = events[..., 0].masked_fill(~mask, float("nan"))
        token[torch.arange(len(x), device=x.device), mask.sum(1) * 4] = self.feature_size
        return token

    def _training_embedding(self, tokens):
        """Vectorized upstream embedding for this adapter's fixed four-token grammar.

        The modality/role are known from position, so do not inspect four
        boolean CUDA masks in Python. NaN still uses the learned placeholder;
        padding, the zero-gap hurdle and the categorical start token are kept.
        """
        position = torch.arange(tokens.shape[1], device=tokens.device)
        role = position % 4
        previous = F.pad(tokens[:, :-1], (1, 0))
        finite = torch.isfinite(previous)
        previous = previous.masked_fill(~finite, 0)
        categorical = ((position - 1) % 4 < 2) | (position == 0)
        disc = self.net.disc_embedding(previous.clamp(0, self.feature_size).long())
        cont = self.net.cont_embedding(previous[..., None])
        embedded = torch.where(categorical[None, :, None], disc, cont)
        embedded = torch.where(finite[..., None], embedded, self.net.nan_placeholder)
        # Preserve upstream addition grouping for close numerical equivalence.
        positional = (self.net.dim_embedding(role)
                      + self.net.event_index_embedding(position // 4))
        return embedded + self.net.type_embedding((role < 2).long()) + positional

    def _chunked_attention(self, q, k, v):
        """Exact causal attention, recomputing bounded query blocks backward.

        Future keys have identically zero causal weight, so each block only
        needs the key prefix through its last query. Keep the caller's SDPA
        backend/dtype (including deterministic math); never enable fused
        attention globally. Recompute avoids retaining all quadratic matrices.
        """
        outputs = []
        size = int(self.attention_chunk_size)
        for start in range(0, q.shape[-2], size):
            end = min(start + size, q.shape[-2])
            query = q[..., start:end, :]
            key, value = k[..., :end, :], v[..., :end, :]
            causal = (torch.arange(end, device=q.device)[None, :]
                      <= torch.arange(start, end, device=q.device)[:, None])

            def attend(query, key, value, causal):
                return F.scaled_dot_product_attention(query, key, value,
                    attn_mask=causal, dropout_p=0., is_causal=False)

            if torch.is_grad_enabled():
                result = checkpoint(attend, query, key, value, causal,
                    use_reentrant=False, preserve_rng_state=False)
            else:
                result = attend(query, key, value, causal)
            outputs.append(result)
        return torch.cat(outputs, dim=-2)

    def _training_transformer(self, embedded):
        if self.attention_chunk_size is None or (self.dense_short_limit is not None
                and embedded.shape[1] <= int(self.dense_short_limit)):
            return self.net.transformer(embedded)
        tr = self.net.transformer
        x = embedded
        for layer in range(tr.depth):
            before = x
            y = getattr(tr, f'attn_norm_{layer}')(x) if tr.normalize else x
            block = getattr(tr, f'block_{layer}')
            batch, length, _ = y.shape
            q, k, v = [projection(y).view(batch, length, block.num_heads,
                block.head_dim).transpose(1, 2) for projection in (block.q, block.k, block.v)]
            attention = self._chunked_attention(q, k, v)
            attention = attention.transpose(1, 2).reshape(batch, length, tr.dim_m)
            x = before + block.out_proj(attention)
            before = x
            y = getattr(tr, f'ff_norm_{layer}')(x) if tr.normalize else x
            x = before + getattr(tr, f'ff_{layer}')(y)
        return x

    def _token_log_prob(self, tokens):
        batch = self._batch(tokens)
        if self.fast_embedding:
            embedded = self._training_embedding(tokens)
        else:
            _, embedded, _ = self.net.embed(batch)
        hidden = self._training_transformer(embedded)
        finite = torch.isfinite(tokens)
        role = batch.extras["position_in_event"]
        logp = torch.zeros_like(tokens)
        for r, classes in ((0, self.feature_size + 1), (1, 2)):
            active = finite & (role == r)
            logits = self.net.disc_parameter_net(hidden[active])[..., :classes]
            logp[active] = -F.cross_entropy(logits, tokens[active].long(), reduction="none")
        active = finite & (role >= 2)
        # Keep the backbone in float32; spline knot arithmetic needs float64
        # near learned bin boundaries to avoid spuriously enormous gradients.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            parameters = self.net.cont_parameter_net(hidden[active].float())
            logp[active] = self.net.monotonic_network(tokens[active].double(), parameters.double()).to(logp.dtype)
        return logp

    def forward(self, x, obs_mask=None, **kwargs):
        if obs_mask is None:
            raise ValueError('FlexTPP training requires true obs_mask')
        tokens = self._training_tokens(x, obs_mask)
        finite = torch.isfinite(tokens)
        bucket = self.training_bucket_size
        if self.dense_short_limit is not None and tokens.shape[1] <= int(self.dense_short_limit):
            bucket = None
        if bucket is None or len(tokens) <= int(bucket):
            logp = self._token_log_prob(tokens)
        else:
            # Reorder only execution; retain every real token including EOS.
            # Restore original patient order before native virtual-group loss.
            position = torch.arange(tokens.shape[1], device=tokens.device)
            lengths = (finite * (position + 1)).amax(1)
            order = lengths.argsort(stable=True)
            widths = lengths[order][int(bucket)-1::int(bucket)].tolist()
            if len(tokens) % int(bucket):
                widths.append(int(lengths.max()))
            chunks = []
            for start, width in zip(range(0, len(tokens), int(bucket)), widths):
                chunk = self._token_log_prob(tokens[order[start:start+int(bucket)], :width])
                chunks.append(F.pad(chunk, (0, tokens.shape[1] - width)))
            logp = torch.cat(chunks, 0)[order.argsort()]
        loss = self.reduce_token_nll(logp, finite)
        self.last_losses = {"token_nll": float(loss.detach())}
        return loss

    def reduce_token_nll(self, logp, finite):
        logp = logp.masked_fill(~finite, 0.)
        if self.loss_reduction == 'sequence_mean':
            # Historical EHR adapter: retained only as an explicit control.
            return -(logp.sum(1) / finite.sum(1).clamp_min(1)).mean()
        # Upstream model_pl.py averages over finite tokens in the minibatch.
        # Preserve the original logical minibatch weights when execution is
        # vectorized into a larger physical batch.
        group = getattr(self, 'virtual_loss_batch', None)
        if group is not None and len(logp) % int(group):
            # Canonical dataloaders retain the final partial physical batch.
            # Give its last partial virtual group the same native minibatch
            # weight as the complete groups, rather than discarding patients.
            group = int(group)
            full = len(logp) // group
            boundary = full * group
            tail = masked_group_mean(-logp[boundary:], finite[boundary:])
            if not full:
                return tail
            head = masked_group_mean(-logp[:boundary], finite[:boundary], group)
            return (head * full + tail) / (full + 1)
        return masked_group_mean(-logp, finite, group)

    def _incremental_hidden(self, embedded, caches):
        """Exact causal decoding with cached K/V; no repeated prefix forwards."""
        tr = self.net.transformer
        x = embedded
        for layer in range(tr.depth):
            before = x
            y = getattr(tr, f"attn_norm_{layer}")(x) if tr.normalize else x
            block = getattr(tr, f"block_{layer}")
            batch = len(y)
            q, k, v = [projection(y).view(batch, 1, block.num_heads, block.head_dim).transpose(1, 2)
                       for projection in (block.q, block.k, block.v)]
            if caches[layer] is not None:
                k = torch.cat([caches[layer][0], k], 2)
                v = torch.cat([caches[layer][1], v], 2)
            caches[layer] = (k, v)
            attention = F.scaled_dot_product_attention(q, k, v, dropout_p=0, is_causal=False)
            attention = attention.transpose(1, 2).reshape(batch, 1, tr.dim_m)
            x = before + block.out_proj(attention)
            before = x
            y = getattr(tr, f"ff_norm_{layer}")(x) if tr.normalize else x
            x = before + getattr(tr, f"ff_{layer}")(y)
        return x[:, 0]

    def _next_embedding(self, previous, previous_role, role, event_index):
        finite = torch.isfinite(previous)
        h = self.net.nan_placeholder[None].expand(len(previous), -1).clone()
        if previous_role < 2:
            h[finite] = self.net.disc_embedding(previous[finite].long())
        else:
            h[finite] = self.net.cont_embedding(previous[finite, None])
        h = h + self.net.type_embedding.weight[1 if role < 2 else 0]
        h = h + self.net.dim_embedding.weight[role]
        h = h + self.net.event_index_embedding.positional_encoding[0, event_index]
        return h[:, None]

    @torch.no_grad()
    def sample(self, batch_size, sampling_steps=None, return_details=False, return_diagnostics=False):
        self.eval()
        device = next(self.parameters()).device
        events = torch.zeros(batch_size, self.max_events, 3, device=device)
        valid = torch.zeros(batch_size, self.max_events, device=device, dtype=torch.bool)
        alive = torch.ones(batch_size, device=device, dtype=torch.bool)
        stop_reason = torch.zeros(batch_size, device=device, dtype=torch.long)
        proposed_zero = torch.zeros(batch_size, device=device, dtype=torch.long)
        proposed_positive = torch.zeros(batch_size, device=device, dtype=torch.long)
        positive_gap_sum = torch.zeros(batch_size, device=device)
        time = torch.zeros(batch_size, device=device)
        previous = torch.zeros(batch_size, device=device)
        previous_role = 0  # upstream start token is a categorical zero
        caches = [None] * self.net.depth
        grid = torch.arange(self.seq_length, device=device, dtype=torch.float32)
        for index in range(self.max_events):
            feature = zero_gap = None
            for role in range(4):
                hidden = self._incremental_hidden(
                    self._next_embedding(previous, previous_role, role, index), caches)
                if role < 2:
                    classes = self.feature_size + 1 if role == 0 else 2
                    logits = self.net.disc_parameter_net(hidden)[..., :classes]
                    output = torch.multinomial(logits.softmax(-1), 1)[:, 0].float()
                else:
                    parameters = self.net.cont_parameter_net(hidden)
                    output = self.net.monotonic_network.sample(parameters.double()).to(parameters.dtype)
                if role == 0:
                    feature = output.long()
                    if return_diagnostics:
                        stop_reason[alive & (feature == self.feature_size)] = 1
                    alive &= feature != self.feature_size
                    if not alive.any():
                        break
                elif role == 1:
                    zero_gap = output.bool()
                elif role == 2:
                    # Finite window and dataset-grid projection; positive gaps >= 1 tick.
                    gap = output.clamp(max=math.log(self.seq_length) + 1).exp().round().clamp_min(1)
                    if return_diagnostics:
                        proposed_zero += (alive & zero_gap).long()
                        proposed_positive += (alive & ~zero_gap).long()
                        positive_gap_sum += gap * (alive & ~zero_gap)
                    time += torch.where(zero_gap, 0., gap)
                    if return_diagnostics:
                        stop_reason[alive & (time >= self.seq_length)] = 2
                    alive &= time < self.seq_length
                    output = output.masked_fill(zero_gap, float("nan"))
                else:
                    events[:, index, 0] = output
                    events[:, index, 1] = feature.float()
                    events[:, index, 2] = (time - grid.mean()) / grid.std()
                    valid[:, index] = alive
                previous, previous_role = output, role
            if not alive.any():
                break
        events = events.masked_fill(~valid[..., None], 0)
        if return_details or return_diagnostics:
            result = {"events": events, "event_mask": valid}
            if return_diagnostics:
                stop_reason[alive] = 3
                result['diagnostics'] = dict(stop_reason=stop_reason.cpu().tolist(),
                    stop_reason_codes={'eos': 1, 'window': 2, 'event_cap': 3},
                    raw_events=valid.sum(1).cpu().tolist(),
                    proposed_zero_gaps=proposed_zero.cpu().tolist(),
                    proposed_positive_gaps=proposed_positive.cpu().tolist(),
                    proposed_positive_gap_sum=positive_gap_sum.cpu().tolist())
            return result
        return events


class FlexTPPGeneratorFast4(FlexTPPGenerator):
    """Bounded deterministic execution, retaining native groups of four patients."""
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('virtual_loss_batch', 4)
        kwargs.setdefault('fast_embedding', True)
        kwargs.setdefault('attention_chunk_size', 512)
        kwargs.setdefault('training_bucket_size', 16)
        super().__init__(*args, **kwargs)


class FlexTPPGeneratorFast16(FlexTPPGeneratorFast4):
    """The same execution optimization with native groups of sixteen patients."""
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('virtual_loss_batch', 16)
        super().__init__(*args, **kwargs)


class FlexTPPGeneratorFast16Short(FlexTPPGeneratorFast16):
    """Dense math for <= 256 events; retain bounded execution for longer rows."""
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('dense_short_limit', 1025)
        super().__init__(*args, **kwargs)
