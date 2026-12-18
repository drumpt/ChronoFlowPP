import os
import math
from tqdm.auto import tqdm

import torch
import torch.nn.functional as F
from torch import nn
from einops import reduce

from models.baselines.transformer import Transformer


class FlowTS(nn.Module):
    def __init__(
        self,
        seq_length,
        feature_size,
        n_layer_enc=3,
        n_layer_dec=6,
        d_model=None,
        n_heads=4,
        mlp_hidden_times=4,
        attn_pd=0.0,
        resid_pd=0.0,
        kernel_size=None,
        padding_size=None,
        sampling_timesteps=100,  # config에서 받아오는 파라미터 추가
        timesteps=1000,
        **kwargs
    ):
        super(FlowTS, self).__init__()

        self.seq_length = seq_length
        self.feature_size = feature_size

        self.model = Transformer(
            n_feat=feature_size,
            n_channel=seq_length,
            n_layer_enc=n_layer_enc,
            n_layer_dec=n_layer_dec,
            n_heads=n_heads,
            attn_pdrop=attn_pd,
            resid_pdrop=resid_pd,
            mlp_hidden_times=mlp_hidden_times,
            max_len=seq_length,
            n_embd=d_model,
            conv_params=[kernel_size, padding_size],
            **kwargs
        )

        self.alpha = 1
        self.time_scalar = 1000

        self.num_timesteps = int(
            os.environ.get("hucfg_num_steps", str(sampling_timesteps))
        )

    def output(self, x, t, padding_masks=None):

        trend, season = self.model(x, t, padding_masks=padding_masks)
        return trend + season

    @torch.no_grad()
    def sample(self, shape):
        self.eval()
        device = next(self.parameters()).device
        zt = torch.randn(shape).to(device)  ## init the noise
        
        # Debug: Log initial noise statistics for reproducibility check
        print(f"Initial noise - Mean: {zt.mean().item():.6f}, Std: {zt.std().item():.6f}, First 3 values: {zt.flatten()[:3].tolist()}")

        # Debug: Log initial noise statistics for reproducibility check
        print(f"Initial noise - Mean: {zt.mean().item():.6f}, Std: {zt.std().item():.6f}, First 3 values: {zt.flatten()[:3].tolist()}")

        ## t shifting from stable diffusion 3
        timesteps = torch.linspace(0, 1, self.num_timesteps + 1)
        t_shifted = 1 - (self.alpha * timesteps) / (1 + (self.alpha - 1) * timesteps)
        t_shifted = t_shifted.flip(0)

        for t_curr, t_prev in zip(t_shifted[:-1], t_shifted[1:]):
            step = t_prev - t_curr
            # Prepare time tensor: (B,)
            t_tensor = (
                torch.tensor([t_curr * self.time_scalar])
                .unsqueeze(0)
                .repeat(zt.shape[0], 1)
                .to(device)
                .squeeze()
            )

            v = self.output(zt.clone(), t_tensor, padding_masks=None)
            zt = zt.clone() + step * v

        return zt

    def _grid_to_set(self, grid: torch.Tensor) -> torch.Tensor:
        """
        Convert grid (B, T, F) to set (B, N, 3) with N = T * F.
        Each row: [value, feature_id, time_std], where time_std matches
        the standardized index convention used in the hierarchical flow.
        """
        B, T, F = grid.shape
        device = grid.device

        t_range = torch.arange(T, device=device, dtype=grid.dtype)
        t_mean, t_std = t_range.mean(), t_range.std() + 1e-8
        time_std = (t_range - t_mean) / t_std

        # Flatten (t, f) indices to length T*F, then map back to t,f
        k_t = torch.arange(T * F, device=device) // F
        k_f = torch.arange(T * F, device=device) % F
        time_vals = time_std[k_t]

        set_out = torch.zeros(B, T * F, 3, device=device, dtype=grid.dtype)
        set_out[:, :, 0] = grid.reshape(B, -1)  # values
        set_out[:, :, 1] = k_f.unsqueeze(0).expand(B, -1).to(grid.dtype)  # feature ids
        set_out[:, :, 2] = time_vals.unsqueeze(0).expand(B, -1)  # standardized time
        return set_out

    def generate_mts(self, batch_size=16, model_kwargs=None, cond_fn=None):
        feature_size, seq_length = self.feature_size, self.seq_length
        grid = self.sample((batch_size, seq_length, feature_size))
        return self._grid_to_set(grid)

    def _train_loss(self, x_start):
        z0 = torch.randn_like(x_start)
        z1 = x_start

        t = torch.rand(z0.shape[0], 1, 1).to(z0.device)
        if str(os.environ.get("hucfg_t_sampling", "uniform")) == "logitnorm":
            t = torch.sigmoid(torch.randn(z0.shape[0], 1, 1)).to(z0.device)

        z_t = t * z1 + (1.0 - t) * z0

        target = z1 - z0

        t_input = t.squeeze() * self.time_scalar

        model_out = self.output(z_t, t_input, None)
        train_loss = F.mse_loss(model_out, target, reduction="none")

        train_loss = reduce(train_loss, "b ... -> b (...)", "mean")
        train_loss = train_loss.mean()
        return train_loss

    def forward(self, x, **kwargs):
        # x is the real data batch
        (
            b,
            c,
            n,
            device,
            feature_size,
        ) = (
            *x.shape,
            x.device,
            self.feature_size,
        )
        # assert n == feature_size, f'number of variable must be {feature_size}'
        return self._train_loss(x_start=x)

    def fast_sample_infill(self, shape, target, partial_mask=None):
        device = next(self.parameters()).device
        z0 = torch.randn(shape).to(device)
        z1 = zt = z0

        # Kscale for t-power sampling
        k_scale = float(os.environ.get("hucfg_Kscale", "1.0"))

        for t_step in range(self.num_timesteps):
            t = t_step / self.num_timesteps  ## scale to 0-1
            t = t ** (k_scale)  ## perform t-power sampling

            z0 = torch.randn(shape).to(device)  ## re init the z0

            target_t = target * t + z0 * (1 - t)  ## get the noisy target
            zt = z1 * t + z0 * (1 - t)  ##

            if partial_mask is not None:
                zt[partial_mask] = target_t[
                    partial_mask
                ]  ## replace with the noisy version of given ground truth information

            t_tensor = torch.tensor([t * self.time_scalar]).to(device).repeat(shape[0])
            v = self.output(zt, t_tensor, None)

            z1 = zt.clone() + (1 - t) * v  ## one step euler
            z1 = torch.clamp(
                z1, min=-1, max=1
            )  ## make sure the upper and lower bound dont exceed

        return z1
