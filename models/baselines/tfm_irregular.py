"""TFM with pinned upstream drift/noise nets and a true-mask EHR adapter.

See vendor/tfm/provenance.json for task adaptations. The existing dense legacy
TFM wrapper is left intact. No evaluation value is used for prior generation.
"""
import math
import torch
from torch import nn

from models.baselines.irregular_vae import gather_occasions
from models.baselines.vendor.tfm.networks import MLP_conditional_memory, MLP_conditional_memory_sde_noise


class TFMValue(nn.Module):
    def __init__(self, seq_length, feature_size, max_events, max_occasions=128,
                 hidden_width=256, memory=3, sigma=.1, time_clip=.01,
                 inner_steps=8, implementation="reference", **kwargs):
        super().__init__()
        self.seq_length, self.feature_size = int(seq_length), int(feature_size)
        self.max_events, self.max_occasions = int(max_events), int(max_occasions)
        self.memory, self.inner_steps = int(memory), int(inner_steps)
        self.sigma = float(sigma)
        self.time_clip = float(time_clip)
        if implementation not in {"reference", "fast"}:
            raise ValueError("implementation must be reference or fast")
        self.implementation = implementation
        options = dict(dim=feature_size, treatment_cond=0, memory=memory,
                       w=hidden_width, time_varying=True, conditional=True, clip=time_clip)
        self.flow = MLP_conditional_memory(**options)
        self.noise = MLP_conditional_memory_sde_noise(**options)
        self.initial_mean = nn.Parameter(torch.zeros(feature_size))
        self.initial_logstd = nn.Parameter(torch.zeros(feature_size))
        # Match the upstream CPU float32 frequency construction exactly, but
        # transfer it only with the model rather than twice on every network call.
        from models.baselines.vendor.tfm.positional_encoding import NUM_FREQS, PE_BASE
        self.register_buffer("_time_frequencies", torch.pow(
            PE_BASE, -torch.arange(NUM_FREQS, dtype=torch.float32) / NUM_FREQS),
            persistent=False)

    def _forward_networks(self, inp):
        if self.implementation == "reference":
            return self.flow.forward_train(inp), self.noise.forward_train(inp)
        angles = inp[:, -1:].clamp(0, 1) * self._time_frequencies
        encoding = ((torch.stack((angles.sin(), angles.cos()), -1) + 1) / 2).flatten(1)
        encoded = torch.cat((inp[:, :-1], encoding), -1)
        prediction = self.flow.net(encoded)
        prediction = torch.cat((prediction[:, :-1], inp[:, self.feature_size:-1],
                                prediction[:, -1:]), -1)
        return prediction, self.noise.net(encoded)

    @staticmethod
    def carry_forward(values, panel):
        slots = torch.arange(values.shape[1], device=values.device)[None, :, None].expand_as(values)
        previous = torch.where(panel, slots, -1).cummax(1).values
        return values.gather(1, previous.clamp_min(0)) * (previous >= 0)

    def forward(self, x, obs_mask=None, **kwargs):
        if obs_mask is None:
            raise ValueError("TFM requires true obs_mask")
        values, tau, panel, valid = gather_occasions(
            x, obs_mask, self.max_occasions, max_events=self.max_events)
        return self.loss_from_occasions(values, tau, panel, valid)

    def loss_from_occasions(self, values, tau, panel, valid):
        """Use already gathered canonical observations in a modular generator."""
        x = values
        std = self.initial_logstd.exp()
        initial_loss = ((.5 * ((values[:, 0] - self.initial_mean) / std) ** 2
                         + self.initial_logstd + .5 * math.log(2 * math.pi)) * panel[:, 0]).sum()
        initial_loss = initial_loss / panel[:, 0].sum().clamp_min(1)
        eligible = valid.sum(1) >= 2
        if not eligible.any():
            return initial_loss
        values, tau, panel, valid = [a[eligible] for a in (values, tau, panel, valid)]
        carried = self.carry_forward(values, panel)
        batch = len(values)
        rows = torch.arange(batch, device=x.device)
        i = (torch.rand(batch, device=x.device) * (valid.sum(1) - 1)).long()
        x0, x1 = carried[rows, i], values[rows, i + 1]
        # Unmeasured endpoint coordinates use the last observed value, and have no loss.
        x1 = torch.where(panel[rows, i + 1], x1, x0)
        t0, t1 = tau[rows, i], tau[rows, i + 1]
        history = []
        for lag in range(self.memory, 0, -1):
            idx = i - lag
            history.append(carried[rows, idx.clamp_min(0)] * (idx >= 0)[:, None])
        history = torch.cat(history, -1) if history else x.new_zeros(batch, 0)
        alpha = torch.rand(batch, 1, device=x.device)
        xt = (1 - alpha) * x0 + alpha * x1 + self.sigma * torch.randn_like(x0)
        physical_time = t0[:, None] + alpha * (t1 - t0)[:, None]
        inp = torch.cat([xt, history, physical_time], -1)
        prediction, diffusion = self._forward_networks(inp)
        perturbation = torch.randn_like(x1) * (alpha * (1 - alpha)).sqrt() * diffusion
        observed = panel[rows, i + 1]
        flow_loss = (((prediction[:, :self.feature_size] + perturbation.detach() - x1) ** 2) * observed).sum() / observed.sum()
        flow_loss += ((prediction[:, -1:] - (t1[:, None] - physical_time)) ** 2).mean()
        noise_loss = (((prediction[:, :self.feature_size].detach() + perturbation - x1) ** 2) * observed).sum() / observed.sum()
        self.last_losses = {"flow": float(flow_loss.detach()), "noise": float(noise_loss.detach()),
                            "initial_nll": float(initial_loss.detach())}
        return flow_loss + noise_loss + initial_loss

    @torch.no_grad()
    def sample_values(self, tau, panel, valid, inner_steps=None, **kwargs):
        self.eval()
        steps = int(inner_steps or self.inner_steps)
        values = tau.new_zeros(*tau.shape, self.feature_size)
        current = self.initial_mean + self.initial_logstd.exp() * torch.randn_like(values[:, 0])
        current = current * panel[:, 0]
        values[:, 0] = current
        history = tau.new_zeros(len(tau), self.memory, self.feature_size)
        for i in range(1, tau.shape[1]):
            alive = valid[:, i]
            start = current.clone()
            delta = (tau[:, i] - tau[:, i - 1]).clamp_min(0) * alive
            interval_steps = max(steps, math.ceil(float(delta.max()) / (self.time_clip * .5)))
            dt = delta / interval_steps
            context = history.flatten(1)
            observed = panel[:, i] & alive[:, None]
            for k in range(interval_steps):
                time = tau[:, i - 1] + k * dt
                inp = torch.cat([current, context, time[:, None]], -1)
                prediction, diffusion = self._forward_networks(inp)
                # Upstream forward used a (B,) denominator (only safe for B=1).
                drift = (prediction[:, :self.feature_size] - current) / prediction[:, -1:].clamp_min(self.time_clip)
                diffusion = diffusion * (time * (1 - time)).clamp_min(0).sqrt()[:, None]
                current = current + drift * dt[:, None] + diffusion * dt.sqrt()[:, None] * torch.randn_like(current)
                # Training keeps unobserved endpoints at the carried value.
                # Restore them before another network call can mix their drift
                # into the observed coordinates.
                current = torch.where(observed, current, start)
            # Only observed generated coordinates update the carried clinical history.
            current = torch.where(observed, current, start)
            values[:, i] = current * panel[:, i]
            if self.memory:
                history = torch.cat([history[:, 1:], start[:, None]], 1)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Non-finite TFM prior rollout")
        return values * valid[..., None]

    def sample(self, *args, **kwargs):
        raise ValueError("TFMValue needs a pattern; use sample_values")


class TFMValueFast(TFMValue):
    """Explicit runtime variant selectable via the existing model.target option."""
    def __init__(self, *args, **kwargs):
        kwargs['implementation'] = 'fast'
        super().__init__(*args, **kwargs)
