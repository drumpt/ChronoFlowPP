"""Adapters of pinned mTAN and Latent ODE implementations to true-mask EHR data.

Value samplers draw latent variables from the PRIOR. They never encode evaluation
values. mTAN and LatentODE without Poisson are component baselines; only the
Poisson variant implements unconditional pattern-and-value generation.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.distributions import Normal

from models.occasion_utils import grid_to_occasions
from models.occasion_joint import cap_occasion_panel, occasions_to_sparse


def gather_occasions(x, obs_mask, max_occasions, max_events=None):
    """Gather true observations using the canonical time-uniform cap policy.

    Optional event capping gives value baselines the same retained observations
    as the canonical ValueFlow. Unobserved cells never contribute values.
    """
    tau, panel, valid, _, _ = grid_to_occasions(obs_mask, max_occasions)
    if max_events is not None:
        panel = cap_occasion_panel(panel, valid, max_events)
        valid = panel.any(-1)
        width = max(1, int(valid.sum(1).max()))
        order = (~valid).long().argsort(dim=1, stable=True)[:, :width]
        tau = tau.gather(1, order)
        panel = panel.gather(1, order[..., None].expand(-1, -1, panel.shape[-1]))
        valid = valid.gather(1, order)
        tau = tau.masked_fill(~valid, 0)
    idx = (tau * (x.shape[1] - 1)).round().long()
    # Missing placeholders can be NaN; multiplication by zero does not remove
    # NaNs and must not turn unobserved cells into training targets.
    values = x.gather(1, idx[..., None].expand_as(panel)).masked_fill(~panel, 0)
    return values, tau, panel, valid


class MTANValue(nn.Module):
    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 latent_dim=32, rec_hidden=32, gen_hidden=50, num_ref_points=128,
                 obs_std=.1, iwae_samples=3, implementation="reference", **kwargs):
        super().__init__()
        from models.baselines.vendor.mtan.models import enc_mtan_rnn, dec_mtan_rnn
        self.seq_length, self.feature_size = int(seq_length), int(feature_size)
        self.max_events, self.max_occasions = int(max_events), int(max_occasions)
        self.latent_dim, self.num_ref_points = int(latent_dim), int(num_ref_points)
        self.obs_std, self.iwae_samples = float(obs_std), int(iwae_samples)
        query = torch.linspace(0, 1, num_ref_points)
        self.encoder = enc_mtan_rnn(feature_size, query, latent_dim, rec_hidden,
                                   embed_time=128, learn_emb=True, device="cpu")
        self.decoder = dec_mtan_rnn(feature_size, query, latent_dim, gen_hidden,
                                   embed_time=128, learn_emb=True, device="cpu")
        if implementation not in {"reference", "fast"}:
            raise ValueError("implementation must be reference or fast")
        self.implementation = implementation
        if implementation == "fast":
            from models.baselines.mtan_fast import enable_fast_implementation
            enable_fast_implementation(self.encoder, self.decoder)

    def _device(self, device):
        self.encoder.device = self.decoder.device = device

    def forward(self, x, obs_mask=None, kl_coef=1., **kwargs):
        if obs_mask is None:
            raise ValueError("mTAN requires a true observation mask")
        self._device(x.device)
        values, tau, panel, valid = gather_occasions(x, obs_mask, self.max_occasions, self.max_events)
        posterior = self.encoder(torch.cat([values, panel.float()], -1), tau)
        mean, logvar = posterior.chunk(2, -1)
        k = self.iwae_samples
        noise = torch.randn(k, *mean.shape, device=x.device)
        latent = mean[None] + (.5 * logvar[None]).exp() * noise
        prediction = self.decoder(latent.flatten(0, 1), tau.repeat(k, 1))
        prediction = prediction.view(k, *values.shape)
        logpx = (-.5 * ((prediction - values) / self.obs_std) ** 2
                 - math.log(self.obs_std * math.sqrt(2 * math.pi))) * panel
        count = panel.sum((1, 2)).clamp_min(1)
        logpx = logpx.sum((2, 3)) / count
        kl = .5 * (mean.square() + logvar.exp() - 1 - logvar).sum((1, 2)) / count
        loss = -(torch.logsumexp(logpx - float(kl_coef) * kl, 0) - math.log(k)).mean()
        self.last_losses = {"negative_log_likelihood": float(-logpx.mean().detach()),
                            "kl": float(kl.mean().detach())}
        return loss

    @torch.no_grad()
    def sample_values(self, tau, panel, valid, **kwargs):
        self.eval()
        self._device(tau.device)
        latent = torch.randn(len(tau), self.num_ref_points, self.latent_dim, device=tau.device)
        values = self.decoder(latent, tau)
        values = values + self.obs_std * torch.randn_like(values)
        return values * panel * valid[..., None]

    def sample(self, *args, **kwargs):
        raise ValueError("mTAN is a value component; call sample_values with a pattern")


class MTANValueFast(MTANValue):
    """Select equivalent runtime kernels through the existing model.target option."""
    def __init__(self, *args, **kwargs):
        kwargs["implementation"] = "fast"
        super().__init__(*args, **kwargs)


class LatentODEGenerator(nn.Module):
    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 latents=20, units=100, rec_dims=40, poisson=False,
                 encoder="odernn", obs_std=.1, iwae_samples=1,
                 implementation="reference", encoder_cuda_graph=False,
                 poisson_rtol=1e-5, poisson_atol=1e-7, poisson_likelihood="legacy", **kwargs):
        super().__init__()
        from models.baselines.vendor.latent_ode.create_latent_ode_model import create_LatentODE_model
        self.seq_length, self.feature_size = int(seq_length), int(feature_size)
        self.max_events, self.max_occasions = int(max_events), int(max_occasions)
        self.latents, self.poisson = int(latents), bool(poisson)
        self.obs_std, self.iwae_samples = float(obs_std), int(iwae_samples)
        args = SimpleNamespace(latents=latents, poisson=poisson, units=units,
            gen_layers=1, rec_layers=1, rec_dims=rec_dims, gru_units=100,
            z0_encoder=encoder, classif=False, linear_classif=False, dataset="ehr")
        self.net = create_LatentODE_model(args, feature_size,
            Normal(torch.tensor([0.]), torch.tensor([1.])), torch.tensor([obs_std]),
            torch.device("cpu"))
        if self.poisson:
            if not (math.isfinite(poisson_rtol) and math.isfinite(poisson_atol)
                    and poisson_rtol > 0 and poisson_atol > 0):
                raise ValueError('Poisson integration tolerances must be finite and positive')
            self.net.diffeq_solver.odeint_rtol = float(poisson_rtol)
            self.net.diffeq_solver.odeint_atol = float(poisson_atol)
        if implementation not in {'reference', 'fast'}:
            raise ValueError('implementation must be reference or fast')
        if poisson_likelihood not in {'legacy', 'full'}:
            raise ValueError('poisson_likelihood must be legacy or full')
        if poisson_likelihood == 'full' and not self.poisson:
            raise ValueError('Full Poisson likelihood requires poisson=True')
        self.poisson_likelihood = self.net.poisson_likelihood = poisson_likelihood
        if poisson_likelihood == 'full':
            from models.baselines.latent_ode_poisson import FullWindowPoissonLatentODE
            self.net.__class__ = FullWindowPoissonLatentODE
        self.implementation = implementation
        if implementation == 'fast':
            from models.baselines.latent_ode_fast import enable_fast_implementation
            enable_fast_implementation(self.net)
            self.net.encoder_z0.cuda_graph_max_steps = self.seq_length if encoder_cuda_graph else 0
        elif encoder_cuda_graph:
            raise ValueError('encoder_cuda_graph requires implementation=fast')

    def _device(self, device):
        for module in self.net.modules():
            if hasattr(module, "device"):
                module.device = device
            if hasattr(module, "const_for_lambda"):
                module.const_for_lambda = module.const_for_lambda.to(device)
        self.net.z0_prior = Normal(torch.zeros(1, device=device), torch.ones(1, device=device))
        self.net.obsrv_std = torch.tensor([self.obs_std], device=device)

    def forward(self, x, obs_mask=None, kl_coef=1., **kwargs):
        if obs_mask is None:
            raise ValueError("Latent ODE requires a true observation mask")
        self._device(x.device)
        # Same occasion cap as OccasionFlow; union times retain irregularity.
        values, tau, panel, valid = gather_occasions(x, obs_mask, self.max_occasions, self.max_events)
        indices = (tau * (self.seq_length - 1)).round().long()
        support = torch.cat([indices[valid], indices.new_tensor([0, self.seq_length - 1])]).unique(sorted=True)
        dense = x.new_zeros(len(x), len(support), self.feature_size)
        mask = torch.zeros_like(dense, dtype=torch.bool)
        bi, mi = valid.nonzero(as_tuple=True)
        slot = torch.searchsorted(support, indices[bi, mi])
        dense[bi, slot] = values[bi, mi]
        mask[bi, slot] = panel[bi, mi]
        times = support.float() / (self.seq_length - 1)
        batch = {"observed_data": dense, "observed_mask": mask.float(),
                 "observed_tp": times, "tp_to_predict": times,
                 "data_to_predict": dense, "mask_predicted_data": mask.float(),
                 "mode": "interp", "labels": None}
        result = self.net.compute_all_losses(batch, n_traj_samples=self.iwae_samples, kl_coef=float(kl_coef))
        self.last_losses = {key: float(result[key]) for key in ("likelihood", "kl_first_p", "pois_likelihood")}
        return result["loss"]

    def _prior_trajectory(self, batch_size, times):
        self._device(times.device)
        dim = self.latents * (2 if self.poisson else 1)
        latent = torch.randn(1, batch_size, dim, device=times.device)
        if self.poisson:
            latent = torch.cat([latent, latent.new_zeros(1, batch_size, self.feature_size)], -1)
        trajectory = self.net.diffeq_solver(latent, times)
        log_rate = None
        if self.poisson:
            trajectory, log_rate, _, _ = self.net.diffeq_solver.ode_func.extract_poisson_rate(trajectory)
        values = self.net.decoder(trajectory)[0]
        return values, None if log_rate is None else log_rate[0]

    @torch.no_grad()
    def sample_values(self, tau, panel, valid, **kwargs):
        self.eval()
        # Include t=0: the prior is at the start of the fixed observation window.
        times = torch.cat([tau[valid], tau.new_zeros(1)]).unique(sorted=True)
        if len(times) == 1:
            times = torch.cat([times, times.new_ones(1)])
        values, _ = self._prior_trajectory(len(tau), times)
        slots = torch.searchsorted(times, tau).clamp_max(len(times) - 1)
        values = values.gather(1, slots[..., None].expand_as(panel))
        return (values + self.obs_std * torch.randn_like(values)) * panel * valid[..., None]

    @torch.no_grad()
    def sample(self, batch_size, sampling_steps=None, return_details=False):
        if not self.poisson:
            raise ValueError("LatentODE without Poisson is a value component")
        self.eval()
        device = next(self.parameters()).device
        times = torch.linspace(0, 1, self.seq_length, device=device)
        values, log_rate = self._prior_trajectory(batch_size, times)
        # Grid projection of the Poisson process: endpoint bins have half width.
        width = torch.full_like(times, 1 / (self.seq_length - 1))
        width[[0, -1]] *= .5
        rate = log_rate.exp() * width[None, :, None]
        if not torch.isfinite(rate).all():
            raise FloatingPointError("Non-finite generated Poisson rate")
        mask = torch.rand_like(rate) < -torch.expm1(-rate)
        tau, panel, valid, _, _ = grid_to_occasions(mask, self.max_occasions)
        idx = (tau * (self.seq_length - 1)).round().long()
        values = values.gather(1, idx[..., None].expand_as(panel))
        values = values + self.obs_std * torch.randn_like(values)
        events, event_mask = occasions_to_sparse(tau, panel, valid, self.seq_length, self.max_events, values)
        if return_details:
            return {"events": events, "event_mask": event_mask, "tau": tau,
                    "panel": panel, "valid": valid,
                    "poisson_grid_projection": True}
        return events


class LatentODEGeneratorGraph(LatentODEGenerator):
    """Optional CUDA graph execution with the same Latent ODE parameters/loss."""
    def __init__(self, *args, **kwargs):
        kwargs['implementation'] = 'fast'
        kwargs['encoder_cuda_graph'] = True
        super().__init__(*args, **kwargs)


class LatentODEGeneratorSparse(LatentODEGeneratorGraph):
    """Same ODE/loss; skip masked output heads and recover FP32 cancellation."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from models.baselines.latent_ode_fast import (
            enable_observed_rows_outputs, enable_z0_precision_rescue)
        enable_observed_rows_outputs(self.net)
        enable_z0_precision_rescue(self.net)


class LatentODEPoissonFull(LatentODEGeneratorSparse):
    """Explicit training target for the corrected full-window Poisson loss."""
    def __init__(self, *args, **kwargs):
        kwargs['poisson_likelihood'] = 'full'
        super().__init__(*args, **kwargs)
