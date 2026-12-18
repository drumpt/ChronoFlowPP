"""TarDiff — faithful port (work in progress; see Tasks 7-12)."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines.baseline_base import BaselineBase


def _group_norm(ch: int) -> nn.GroupNorm:
    """Use 8 groups when possible; fall back to 1 for tiny channel counts."""
    groups = 8 if ch % 8 == 0 else 1
    return nn.GroupNorm(groups, ch)


class _ResBlock1D(nn.Module):
    """Conv1d residual block with FiLM (scale+shift) conditioning.

    Takes a flat conditioning vector ``cond`` (shape (B, cond_dim)), projects
    it to (2·out_ch) and splits into per-channel scale and shift applied
    after the first GroupNorm/Conv1d pair.
    """

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = _group_norm(in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.norm2 = _group_norm(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class _SinusoidalTimeEmb(nn.Module):
    """Transformer-style sinusoidal position embedding of a scalar step."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if self.dim % 2 == 1:  # pad if odd
            emb = F.pad(emb, (0, 1))
        return emb


class _Downsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _Upsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(ch, ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _SelfAttention1D(nn.Module):
    """Temporal self-attention block used at U-Net resolutions."""

    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        heads = min(num_heads, ch)
        while ch % heads != 0:
            heads -= 1
        self.norm = _group_norm(ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h, _ = self.attn(h, h, h, need_weights=False)
        return x + h.transpose(1, 2)


class _DenoiseUNet1D(nn.Module):
    """1D U-Net denoiser with FiLM conditioning on (step, label).

    Input:  (B, T, F) float, t (B,) long, labels (B,) long.
    Output: (B, T, F) predicted noise ε̂.
    """

    def __init__(
        self,
        seq_length: int,
        feature_size: int,
        num_classes: int,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 4),
        n_res_blocks: int = 3,
        label_embed_dim: int = 16,
        time_embed_dim: int = 64,
        use_attention: bool = True,
        attention_heads: int = 4,
        attention_levels: Optional[Tuple[int, ...]] = None,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.feature_size = feature_size

        # Time + label -> combined cond
        self.time_emb = _SinusoidalTimeEmb(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 4, time_embed_dim * 4),
        )
        self.label_emb = nn.Embedding(num_classes, label_embed_dim)
        cond_dim = time_embed_dim * 4 + label_embed_dim

        self.in_proj = nn.Conv1d(feature_size, base_channels, kernel_size=3, padding=1)
        if attention_levels is None:
            attention_levels = (len(channel_mults) - 1,)
        attention_levels = tuple(int(i) for i in attention_levels)

        # Down path
        self.down_blocks = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = base_channels
        channel_trace: List[int] = [ch]  # track channels for skip connections
        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()
            for _ in range(n_res_blocks):
                blocks.append(_ResBlock1D(ch, out_ch, cond_dim))
                ch = out_ch
                channel_trace.append(ch)
            self.down_blocks.append(blocks)
            self.down_attn.append(
                _SelfAttention1D(ch, attention_heads)
                if use_attention and i in attention_levels
                else nn.Identity()
            )
            # only downsample if not last level
            if i < len(channel_mults) - 1:
                self.downs.append(_Downsample1D(ch))
                channel_trace.append(ch)
            else:
                self.downs.append(nn.Identity())

        # Mid
        self.mid1 = _ResBlock1D(ch, ch, cond_dim)
        self.mid_attn = _SelfAttention1D(ch, attention_heads) if use_attention else nn.Identity()
        self.mid2 = _ResBlock1D(ch, ch, cond_dim)

        # Up path — channel count MUST match reversed channel_trace
        self.up_blocks = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i, mult in enumerate(reversed(channel_mults)):
            level_idx = len(channel_mults) - 1 - i
            out_ch = base_channels * mult
            blocks = nn.ModuleList()
            for _ in range(n_res_blocks + 1):  # +1 to consume the skip from this level
                skip_ch = channel_trace.pop()
                blocks.append(_ResBlock1D(ch + skip_ch, out_ch, cond_dim))
                ch = out_ch
            self.up_blocks.append(blocks)
            self.up_attn.append(
                _SelfAttention1D(ch, attention_heads)
                if use_attention and level_idx in attention_levels
                else nn.Identity()
            )
            if i < len(channel_mults) - 1:
                self.ups.append(_Upsample1D(ch))
            else:
                self.ups.append(nn.Identity())

        self.out_norm = _group_norm(ch)
        self.out_proj = nn.Conv1d(ch, feature_size, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        h = x.transpose(1, 2)
        h = self.in_proj(h)

        # Condition vector
        t_emb = self.time_mlp(self.time_emb(t))
        l_emb = self.label_emb(labels)
        cond = torch.cat([t_emb, l_emb], dim=-1)

        skips: List[torch.Tensor] = [h]
        for i, blocks in enumerate(self.down_blocks):
            for blk in blocks:
                h = blk(h, cond)
                skips.append(h)
            h = self.down_attn[i](h)
            if not isinstance(self.downs[i], nn.Identity):
                h = self.downs[i](h)
                skips.append(h)

        h = self.mid1(h, cond)
        h = self.mid_attn(h)
        h = self.mid2(h, cond)

        for i, blocks in enumerate(self.up_blocks):
            for blk in blocks:
                skip = skips.pop()
                # pad / crop to match T if down/up produced an off-by-one length
                if skip.shape[-1] != h.shape[-1]:
                    target = min(skip.shape[-1], h.shape[-1])
                    skip = skip[..., :target]
                    h = h[..., :target]
                h = torch.cat([h, skip], dim=1)
                h = blk(h, cond)
            h = self.up_attn[i](h)
            if not isinstance(self.ups[i], nn.Identity):
                h = self.ups[i](h)

        h = F.silu(self.out_norm(h))
        h = self.out_proj(h)
        # Crop/pad back to seq_length in case strides shifted length
        if h.shape[-1] != self.seq_length:
            if h.shape[-1] > self.seq_length:
                h = h[..., : self.seq_length]
            else:
                h = F.pad(h, (0, self.seq_length - h.shape[-1]))
        return h.transpose(1, 2)  # (B, T, F)


from aug_methods.tardiff.timesnet import _TimesNet  # placed after private defs to avoid circular init


def _cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-4, 0.999)


class TarDiff(BaselineBase):
    """Paper-faithful TarDiff: conditional DDPM + influence-guided sampling.

    Heavy lifting is split across helper classes in this file
    (`_DenoiseUNet1D`, `_ResBlock1D`, ...) and `timesnet.py` (`_TimesNet`).
    """

    def __init__(
        self,
        seq_length: int,
        feature_size: int,
        num_classes: int,
        diffusion_steps: int = 1000,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 4),
        n_res_blocks: int = 3,
        label_embed_dim: int = 16,
        time_embed_dim: int = 64,
        timesnet_blocks: int = 6,
        timesnet_d_model: int = 64,
        timesnet_d_ff: int = 64,
        timesnet_top_k: int = 5,
        phi_checkpoint_path: str = "output/tardiff_phi/checkpoint_best.pt",
        G_cache_path: str = "output/tardiff_phi/G_cache.pt",
        lr: float = 1.0e-4,
        guidance_scale: float = 100.0,
        guidance_clip_norm: Optional[float] = 1.0,
        x0_clip_value: Optional[float] = 16.0,
        use_attention: bool = True,
        attention_heads: int = 4,
        attention_levels: Optional[Tuple[int, ...]] = None,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.feature_size = feature_size
        self.num_classes = num_classes
        self.T = diffusion_steps
        self.lr = lr
        self.guidance_scale = guidance_scale
        self.guidance_clip_norm = guidance_clip_norm
        self.x0_clip_value = x0_clip_value

        # DDPM buffers
        betas = _cosine_beta_schedule(diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef1 = betas * alphas_cumprod_prev.sqrt() / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev) * alphas.sqrt() / (1.0 - alphas_cumprod)
        )
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt())
        self.register_buffer("posterior_variance", posterior_variance.clamp_min(1e-20))
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1, persistent=False)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2, persistent=False)

        # U-Net denoiser (trainable)
        self.denoiser = _DenoiseUNet1D(
            seq_length=seq_length,
            feature_size=feature_size,
            num_classes=num_classes,
            base_channels=base_channels,
            channel_mults=channel_mults,
            n_res_blocks=n_res_blocks,
            label_embed_dim=label_embed_dim,
            time_embed_dim=time_embed_dim,
            use_attention=use_attention,
            attention_heads=attention_heads,
            attention_levels=attention_levels,
        )

        # TimesNet phi (frozen; loaded from Stage A ckpt if available)
        self.phi = _TimesNet(
            seq_length=seq_length,
            feature_size=feature_size,
            num_classes=num_classes,
            n_blocks=timesnet_blocks,
            d_model=timesnet_d_model,
            d_ff=timesnet_d_ff,
            top_k=timesnet_top_k,
        )

        import os as _os
        if _os.path.exists(phi_checkpoint_path):
            state = torch.load(phi_checkpoint_path, map_location="cpu")
            self.phi.load_state_dict(state)
        self.phi.eval()
        for p in self.phi.parameters():
            p.requires_grad_(False)

        # Influence cache G (stored as a buffer so it moves with .cuda() / saves to checkpoints)
        G_size = sum(p.numel() for p in self.phi.parameters())
        if _os.path.exists(G_cache_path):
            G_tensor = torch.load(G_cache_path, map_location="cpu").to(torch.float32)
            if G_tensor.numel() != G_size:
                raise ValueError(
                    f"G_cache size mismatch: expected {G_size}, got {G_tensor.numel()}. "
                    f"Re-run Stage A with matching TimesNet hyperparams."
                )
        else:
            G_tensor = torch.zeros(G_size, dtype=torch.float32)
        self.register_buffer("G", G_tensor)

    def _scaled_guidance(self, J_t: torch.Tensor) -> torch.Tensor:
        """Scale and optionally clip per-sample guidance before adding it to x/mean."""
        if self.guidance_clip_norm is not None and self.guidance_clip_norm > 0:
            flat = J_t.flatten(1)
            norms = flat.norm(dim=1).clamp_min(1e-12)
            scale = (float(self.guidance_clip_norm) / norms).clamp(max=1.0)
            J_t = J_t * scale.view(-1, 1, 1)
        return self.guidance_scale * J_t

    def _clip_x0(self, x0: torch.Tensor) -> torch.Tensor:
        """Bound denoised predictions to the normalized data support."""
        if self.x0_clip_value is None or self.x0_clip_value <= 0:
            return x0
        limit = float(self.x0_clip_value)
        return x0.clamp(min=-limit, max=limit)

    # DDPM math
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        sac = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        somac = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sac * x0 + somac * noise

    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        # Only the U-Net trains. phi is frozen via requires_grad_(False).
        return [torch.optim.Adam(self.denoiser.parameters(), lr=self.lr)]

    def training_step(
        self,
        batch: torch.Tensor,
        labels: torch.Tensor,
        optimizers: List[torch.optim.Optimizer],
        global_step: int,
    ) -> Dict[str, float]:
        opt = optimizers[0]
        B = batch.shape[0]
        t = torch.randint(0, self.T, (B,), device=batch.device)
        noise = torch.randn_like(batch)
        x_t = self.q_sample(batch, t, noise)
        noise_pred = self.denoiser(x_t, t, labels.long())
        loss = F.mse_loss(noise_pred, noise)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return {"loss": loss.item()}

    @torch.no_grad()
    def sample(
        self,
        n_samples_per_class: Dict[int, int],
        device: torch.device,
        sample_batch_size: int = 64,
        ddim_steps: Optional[int] = None,
        partial_save_path: Optional[str] = None,
        log_every_steps: int = 100,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        grids, labels_out = [], []
        total_chunks = sum(
            math.ceil(n / sample_batch_size) for n in n_samples_per_class.values() if n > 0
        )
        chunk_idx = 0
        for cls, n in n_samples_per_class.items():
            if n <= 0:
                continue
            remaining = n
            while remaining > 0:
                chunk_idx += 1
                bs = min(sample_batch_size, remaining)
                chunk_start = time.time()
                print(
                    f"[tardiff.sample] chunk {chunk_idx}/{total_chunks} cls={cls} bs={bs} start",
                    flush=True,
                )
                lab = torch.full((bs,), int(cls), dtype=torch.long, device=device)
                x = torch.randn(bs, self.seq_length, self.feature_size, device=device)
                if ddim_steps is None:
                    for t_int in reversed(range(self.T)):
                        t = torch.full((bs,), t_int, device=device, dtype=torch.long)
                        eps = self.denoiser(x, t, lab)

                        alpha_t = self.alphas[t_int]
                        acp_t = self.alphas_cumprod[t_int]
                        somac_t = (1.0 - acp_t).sqrt()
                        sac_t = acp_t.sqrt()
                        if self.guidance_scale != 0.0:
                            J_t = self._influence_gradient(x, lab, t, somac_t, sac_t)
                            x_for_update = x + self._scaled_guidance(J_t)
                        else:
                            x_for_update = x
                        pred_x0 = self._clip_x0((x_for_update - somac_t * eps) / sac_t)
                        mean = (
                            self.posterior_mean_coef1[t_int] * pred_x0
                            + self.posterior_mean_coef2[t_int] * x
                        )

                        if t_int > 0:
                            noise = torch.randn_like(x)
                            x = mean + self.posterior_variance[t_int].sqrt() * noise
                        else:
                            x = mean

                        if log_every_steps > 0 and (t_int % log_every_steps == 0):
                            elapsed = time.time() - chunk_start
                            print(
                                f"[tardiff.sample] chunk {chunk_idx}/{total_chunks} t={t_int} elapsed={elapsed:.1f}s",
                                flush=True,
                            )
                else:
                    ddim_steps = int(ddim_steps)
                    step_ids = torch.linspace(
                        0, self.T - 1, steps=min(ddim_steps, self.T), device=device
                    ).round().to(torch.long)
                    step_ids = torch.unique_consecutive(step_ids)
                    if step_ids[-1].item() != self.T - 1:
                        step_ids[-1] = self.T - 1
                    step_ids_rev = step_ids.flip(0)
                    # DDIM subset sampling (Song et al. 2021); guidance applied at every visited step.
                    for idx, t_int in enumerate(step_ids_rev.tolist()):
                        t = torch.full((bs,), t_int, device=device, dtype=torch.long)
                        eps = self.denoiser(x, t, lab)

                        acp_t = self.alphas_cumprod[t_int]
                        somac_t = (1.0 - acp_t).sqrt()
                        sac_t = acp_t.sqrt()
                        if self.guidance_scale != 0.0:
                            J_t = self._influence_gradient(x, lab, t, somac_t, sac_t)
                            # Approximate TarDiff's reverse-mean shift before the DDIM map.
                            x_for_update = x + self._scaled_guidance(J_t)
                        else:
                            x_for_update = x
                        pred_x0 = self._clip_x0((x_for_update - somac_t * eps) / sac_t)

                        next_t = step_ids_rev[idx + 1].item() if idx + 1 < len(step_ids_rev) else None
                        if next_t is not None:
                            acp_next = self.alphas_cumprod[next_t]
                            x = acp_next.sqrt() * pred_x0 + (1.0 - acp_next).sqrt() * eps
                        else:
                            x = pred_x0

                        if log_every_steps > 0 and (idx % log_every_steps == 0):
                            elapsed = time.time() - chunk_start
                            print(
                                f"[tardiff.sample] chunk {chunk_idx}/{total_chunks} t={t_int} elapsed={elapsed:.1f}s",
                                flush=True,
                            )
                grids.append(x)
                labels_out.append(lab)
                remaining -= bs
                chunk_dur = time.time() - chunk_start
                print(
                    f"[tardiff.sample] chunk {chunk_idx}/{total_chunks} done in {chunk_dur:.1f}s, remaining_in_cls={remaining}",
                    flush=True,
                )
                if partial_save_path is not None:
                    tmp = partial_save_path + ".tmp"
                    torch.save(
                        {
                            "grids": torch.cat(grids, dim=0).detach().cpu(),
                            "labels": torch.cat(labels_out, dim=0).detach().cpu(),
                            "chunks_done": chunk_idx,
                            "total_chunks": total_chunks,
                        },
                        tmp,
                    )
                    import os as _os
                    _os.replace(tmp, partial_save_path)
        return torch.cat(grids, dim=0), torch.cat(labels_out, dim=0)

    def _influence_gradient(self, x, labels, t, somac_t, sac_t):
        """Compute J_t = ∇_{x_t}[G · ∇_φ CE(φ(x̂₀(x_t)), y)] via nested autograd.

        Runs inside ``@torch.no_grad`` sample(); locally re-enables grad,
        toggles phi to requires_grad=True, does two backward passes, then
        restores phi to frozen state.
        """
        with torch.enable_grad():
            x_req = x.detach().requires_grad_(True)
            eps_g = self.denoiser(x_req, t, labels)
            x0_hat = (x_req - somac_t * eps_g) / sac_t

            # enable phi grad temporarily
            for p in self.phi.parameters():
                p.requires_grad_(True)
            try:
                ell = F.cross_entropy(self.phi(x0_hat), labels, reduction="sum")
                phi_params = list(self.phi.parameters())
                g_phi = torch.autograd.grad(ell, phi_params, create_graph=True)
                g_phi_flat = torch.cat([g.reshape(-1) for g in g_phi])
                dot = (self.G * g_phi_flat).sum()
                J_t = torch.autograd.grad(dot, x_req)[0]
            finally:
                for p in self.phi.parameters():
                    p.requires_grad_(False)
        return J_t.detach()
