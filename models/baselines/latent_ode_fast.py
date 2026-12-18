"""Execution-only optimizations for the pinned Rubanova Latent ODE code.

Keeps the original modules/parameter keys, encoder Euler branches and grids,
decoder dopri5 tolerances, feature-wise normalization, KL and Poisson weight.
No observations or integration steps are removed. The reference remains
available through LatentODEGenerator(implementation='reference').
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence
from torch.utils.checkpoint import checkpoint

from models.baselines.vendor.latent_ode import utils
from models.baselines.vendor.latent_ode.encoder_decoder import Encoder_z0_ODE_RNN, GRU_unit
from models.baselines.vendor.latent_ode.latent_ode import LatentODE
from models.baselines.vendor.latent_ode.diffeq_solver import DiffeqSolver
from torchdiffeq._impl.dopri5 import Dopri5Solver
from torchdiffeq._impl.misc import _check_inputs
from torchdiffeq._impl.odeint import SOLVERS


class StackedDopri5Solver(Dopri5Solver):
    """Keep Dopri5 steps; batch the unchanged dense-output polynomial.

    Upstream writes one observation time into ``solution[i]`` at a time.
    Its CopySlices backward copies the full trajectory for every timestamp.
    Concatenating output blocks avoids those copies. Times covered by the
    same accepted RK step share coefficients, so their interpolation can
    also run together without changing the adaptive integration decisions.
    """
    def integrate(self, t):
        t = t.to(self.dtype)
        self._before_integrate(t)
        output = [self.y0.unsqueeze(0)]
        index = 1
        while index < len(t):
            # The original advance performs exactly the same accepted/rejected
            # steps and evaluates the first requested point in this interval.
            output.append(self._advance(t[index]).unsqueeze(0))
            index += 1
            # Limit transient broadcast/reduction buffers for large Poisson
            # batches; this only splits dense output, never integration steps.
            end = min(len(t), index + 128,
                      int(torch.searchsorted(t, self.rk_state.t1, right=True)))
            if end > index:
                coefficients = self.rk_state.interp_coeff
                x = ((t[index:end] - self.rk_state.t0)
                     / (self.rk_state.t1 - self.rk_state.t0))
                x = x.to(coefficients[0].dtype).reshape(-1, *([1] * self.y0.ndim))
                # Preserve torchdiffeq._impl.interp._interp_evaluate's operation
                # order; only the observation-time dimension is broadcast.
                total = coefficients[0] + x * coefficients[1]
                x_power = x
                for coefficient in coefficients[2:]:
                    x_power = x_power * x
                    total = total + x_power * coefficient
                output.append(total)
                index = end
        return torch.cat(output, dim=0)


class FastDiffeqSolver(DiffeqSolver):
    def forward(self, first_point, time_steps_to_predict, backwards=False):
        if self.ode_method != 'dopri5':
            return super().forward(first_point, time_steps_to_predict, backwards)
        # Use the installed solver's own input normalization, reverse-time
        # handling and default norm. The Latent ODE state is always one tensor.
        shapes, func, y0, t, rtol, atol, _, options, _, _ = _check_inputs(
            self.ode_func, first_point, time_steps_to_predict,
            self.odeint_rtol, self.odeint_atol, self.ode_method, None, None, SOLVERS)
        if shapes is not None:
            raise TypeError('Latent ODE expects a tensor-valued ODE state')
        solver = StackedDopri5Solver(func=func, y0=y0, rtol=rtol, atol=atol, **options)
        prediction = solver.integrate(t).permute(1, 2, 0, 3)
        assert torch.mean(prediction[:, :, 0, :] - first_point) < 0.001
        return prediction


class CheckpointedPoissonRate(nn.Sequential):
    """Bound saved lambda-MLP activations on a dense decoded trajectory.

    The adaptive solver calls this network on 3D states and stays untouched.
    Only a large 4D trajectory uses chunks/recomputation of the same MLP.
    """
    chunk_size = 16384

    def forward(self, data):
        if (data.ndim != 4 or not torch.is_grad_enabled()
                or data.numel() // data.shape[-1] <= self.chunk_size):
            return super().forward(data)
        flat = data.reshape(-1, data.shape[-1])
        forward = super().forward
        outputs = [checkpoint(forward, chunk, use_reentrant=False,
                              preserve_rng_state=False)
                   for chunk in flat.split(self.chunk_size)]
        return torch.cat(outputs, dim=0).reshape(*data.shape[:-1], -1)


class FastGRUUnit(GRU_unit):
    def forward(self, y_mean, y_std, x, masked_update: bool = True):
        joined = torch.cat([y_mean, y_std, x], -1)
        update = self.update_gate(joined)
        reset = self.reset_gate(joined)
        joined = torch.cat([y_mean * reset, y_std * reset, x], -1)
        new, new_std = self.new_state_net(joined).chunk(2, -1)
        new_std = new_std.abs()
        mean = (1 - update) * new + update * y_mean
        std = (1 - update) * new_std + update * y_std
        if masked_update:
            # Input/mask validity is checked once on the entire encoder input.
            present = (x[..., x.shape[-1] // 2:].sum(-1, keepdim=True) > 0).float()
            mean = present * mean + (1 - present) * y_mean
            std = present * std + (1 - present) * y_std
        return mean, std.abs()


class _EulerGRUBlock(nn.Module):
    """A fixed-length block of the original short-interval Euler/GRU updates."""
    def __init__(self, encoder):
        super().__init__()
        self.ode_func = encoder.z0_diffeq_solver.ode_func
        self.gru = encoder.GRU_update

    def forward(self, previous, std, data, starts, deltas):
        states = []
        for index in range(data.shape[1]):
            predicted = previous + self.ode_func(starts[index], previous) * deltas[index]
            previous, std = self.gru(predicted, std, data[:, index].unsqueeze(0))
            states.append(previous)
        return previous, std, torch.stack(states, dim=1)


class _EncoderGraphCache:
    """Runtime-only capture; excluded from parameters and dropped on deepcopy."""
    block_size = 64

    def __deepcopy__(self, memo):
        # EMA copies and copied models must build captures for their own weights.
        return None

    def __init__(self, encoder, data, starts, deltas):
        self.batch_size = data.shape[0]
        self.device, self.dtype = data.device, data.dtype
        self.parameter_pointers = tuple(p.data_ptr() for p in encoder.parameters())
        self.inflight = False
        capacity = int(encoder.cuda_graph_max_steps) // self.block_size
        modules = tuple(_EulerGRUBlock(encoder) for _ in range(capacity))
        first_data = data[:, :self.block_size].contiguous()
        first_starts, first_deltas = starts[:self.block_size], deltas[:self.block_size]
        args = tuple((data.new_zeros(1, len(data), encoder.latent_dim, requires_grad=True),
                      data.new_zeros(1, len(data), encoder.latent_dim, requires_grad=True),
                      first_data.clone(), first_starts.clone(), first_deltas.clone())
                     for _ in modules)
        # Distinct captures per block retain independent saved activations until
        # backward. Replaying one capture repeatedly would overwrite them.
        self.blocks = torch.cuda.make_graphed_callables(
            modules, args, num_warmup_iters=1, allow_unused_input=True)

    def matches(self, encoder, data):
        return (self.batch_size == len(data) and self.device == data.device
                and self.dtype == data.dtype
                and self.parameter_pointers == tuple(p.data_ptr() for p in encoder.parameters()))

    def release(self, gradient):
        self.inflight = False
        return gradient

    def run(self, encoder, data, starts, deltas):
        self.inflight = True
        previous = data.new_zeros(1, len(data), encoder.latent_dim, requires_grad=True)
        std = torch.zeros_like(previous, requires_grad=True)
        # This leaf receives its gradient after the recurrent blocks' backward.
        # A second forward while this one is pending uses the uncaptured path.
        previous.register_hook(self.release)
        states = []
        count = data.shape[1] // self.block_size
        for index in range(count):
            left, right = index * self.block_size, (index + 1) * self.block_size
            previous, std, block_states = self.blocks[index](
                previous, std, data[:, left:right].contiguous(),
                starts[left:right].contiguous(), deltas[left:right].contiguous())
            states.append(block_states)
        # Preserve every remaining time point, including variable-length tails.
        for index in range(count * self.block_size, data.shape[1]):
            predicted = previous + encoder.z0_diffeq_solver.ode_func(starts[index], previous) * deltas[index]
            previous, std = encoder.GRU_update(predicted, std, data[:, index].unsqueeze(0))
            states.append(previous.unsqueeze(1))
        return previous, std, torch.cat(states, dim=1), []


class FastODEEncoder(Encoder_z0_ODE_RNN):
    def forward(self, data, time_steps, run_backwards=True, save_info=False):
        dims = data.shape[-1] // 2
        utils.check_mask(data[..., :dims], data[..., dims:])
        result = super().forward(data, time_steps, run_backwards, save_info)
        if not all(torch.isfinite(x).all() for x in result):
            raise FloatingPointError('Non-finite Latent ODE encoder output')
        return result

    def run_odernn(self, data, time_steps, run_backwards=True, save_info=False):
        if not run_backwards or save_info:
            return super().run_odernn(data, time_steps, run_backwards, save_info)
        batch = data.shape[0]
        previous = data.new_zeros(1, batch, self.latent_dim)
        std = torch.zeros_like(previous)
        ends = time_steps.flip(0)
        starts = torch.cat((time_steps[-1:] + 0.01, ends[:-1]))
        minimum = (time_steps[-1] - time_steps[0]) / 50
        # The same FP32 comparisons/division as upstream, transferred once.
        deltas = starts - ends
        short = (deltas < minimum).detach().cpu().tolist()
        counts = (deltas / minimum).int().clamp_min(2).detach().cpu().tolist()
        if (getattr(self, 'cuda_graph_max_steps', 0) >= len(time_steps) >= 64
                and self.training and data.is_cuda and data.dtype == torch.float32
                and torch.is_grad_enabled() and not torch.is_autocast_enabled()
                and all(short)
                and not any(m._forward_hooks or m._forward_pre_hooks
                            for root in (self.z0_diffeq_solver.ode_func, self.GRU_update)
                            for m in root.modules())):
            cache = self.__dict__.get('_cuda_graph_cache')
            reversed_data = data.flip(1)
            if cache is None:
                cache = _EncoderGraphCache(self, reversed_data, starts, -deltas)
                self.__dict__['_cuda_graph_cache'] = cache
            # Cache only one physical batch. A last partial batch, altered
            # device/weights storage, or overlapping forward safely falls back.
            if cache.matches(self, data) and not cache.inflight:
                return cache.run(self, reversed_data, starts, -deltas)
        states = []
        for offset, index in enumerate(range(len(time_steps) - 1, -1, -1)):
            if short[offset]:
                inc = self.z0_diffeq_solver.ode_func(starts[offset], previous) * (ends[offset] - starts[offset])
                predicted = previous + inc
            else:
                # Retain the original solver and exactly the original grid builder.
                grid = utils.linspace_vector(starts[offset], ends[offset], counts[offset])
                predicted = self.z0_diffeq_solver(previous, grid)[:, :, -1, :]
            previous, std = self.GRU_update(predicted, std, data[:, index].unsqueeze(0))
            states.append(previous)
        return previous, std, torch.stack(states, 1), []


def feature_average(values, mask, normalize_time=True):
    """Preserve upstream: zero empty features, then mean over ALL features."""
    mask = mask.to(torch.bool)
    count = mask.sum(-2)
    summed = torch.where(mask, values, 0).sum(-2)
    if normalize_time:
        summed = summed / count.clamp_min(1)
    return summed, count


class FastLatentODE(LatentODE):
    def compute_all_losses(self, batch_dict, n_traj_samples=1, kl_coef=1.):
        if self.use_binary_classif or batch_dict['mask_predicted_data'] is None:
            return super().compute_all_losses(batch_dict, n_traj_samples, kl_coef)
        prediction, info = self.get_reconstruction(
            batch_dict['tp_to_predict'], batch_dict['observed_data'], batch_dict['observed_tp'],
            mask=batch_dict['observed_mask'], n_traj_samples=n_traj_samples, mode=batch_dict['mode'])
        mean, std, _ = info['first_point']
        std = std.abs()
        kl = kl_divergence(Normal(mean, std), self.z0_prior).mean((1, 2))
        truth = batch_dict['data_to_predict'].unsqueeze(0).expand_as(prediction)
        mask = batch_dict['mask_predicted_data']
        mask = mask.unsqueeze(0).expand_as(prediction).bool()
        # The same formula used by torch.distributions.Normal.log_prob.
        variance = self.obsrv_std ** 2
        logp = -((truth - prediction) ** 2) / (2 * variance) - self.obsrv_std.log() - math.log(math.sqrt(2 * math.pi))
        per_feature, _ = feature_average(logp, mask)
        likelihood = per_feature.mean(-1).mean(1)
        error, _ = feature_average((prediction - truth) ** 2, mask)
        mse = error.mean()
        poisson = prediction.new_zeros(1)
        if self.use_poisson_proc:
            from models.baselines.latent_ode_poisson import poisson_log_likelihood
            poisson = poisson_log_likelihood(
                info['log_lambda_y'], info['int_lambda'], mask,
                mode=getattr(self, 'poisson_likelihood', 'legacy')).mean(1)
        loss = -torch.logsumexp(likelihood - kl_coef * kl, 0)
        if torch.isnan(loss):
            loss = -(likelihood - kl_coef * kl).mean(0)
        if self.use_poisson_proc:
            loss = loss - 0.1 * poisson
        return dict(loss=loss.mean(), likelihood=likelihood.mean().detach(),
                    mse=mse.detach(), pois_likelihood=poisson.mean().detach(),
                    ce_loss=prediction.new_zeros(()), kl_first_p=kl.mean().detach(),
                    std_first_p=std.mean().detach())


def observed_rows_output(network, data, rows):
    """Evaluate a pointwise output head only at loss-supported patient/times.

    Keep dense output/reduction shapes, including zero-weight missing features.
    This is never used inside adaptive ODE integration or during sampling.
    """
    selected = network(data[:, rows])
    output = selected.new_zeros(*data.shape[:-1], selected.shape[-1])
    output[:, rows] = selected
    return output


class ObservedRowsPoissonRate(CheckpointedPoissonRate):
    def forward(self, data):
        rows = getattr(self, '_loss_observed_rows', None)
        if rows is None or data.ndim != 4:
            return super().forward(data)
        return observed_rows_output(lambda x: nn.Sequential.forward(self, x), data, rows)


class ObservedRowsDecoder(nn.Module):
    def forward(self, data):
        rows = getattr(self, '_loss_observed_rows', None)
        if rows is None:
            return self.decoder(data)
        return observed_rows_output(self.decoder, data, rows)


class ObservedRowsLatentODE(FastLatentODE):
    def compute_all_losses(self, batch_dict, n_traj_samples=1, kl_coef=1.):
        mask = batch_dict['mask_predicted_data']
        if self.use_binary_classif or mask is None:
            return super().compute_all_losses(batch_dict, n_traj_samples, kl_coef)
        rows = mask.bool().any(-1)
        heads = [self.decoder]
        if self.use_poisson_proc:
            heads.append(self.diffeq_solver.ode_func.lambda_net)
        try:
            for head in heads:
                head._loss_observed_rows = rows
            return super().compute_all_losses(batch_dict, n_traj_samples, kl_coef)
        finally:
            for head in heads:
                head._loss_observed_rows = None


def enable_observed_rows_outputs(net):
    """Keep all ODE states, integrals, observations and parameter names."""
    if not isinstance(net, FastLatentODE):
        raise TypeError('Observed-row outputs require the checked fast implementation')
    before = set(net.state_dict())
    net.__class__ = ObservedRowsLatentODE
    net.decoder.__class__ = ObservedRowsDecoder
    if net.use_poisson_proc:
        net.diffeq_solver.ode_func.lambda_net.__class__ = ObservedRowsPoissonRate
    if set(net.state_dict()) != before:
        raise AssertionError('Observed-row outputs changed checkpoint keys')


def enable_fast_implementation(net):
    if not isinstance(net.encoder_z0, Encoder_z0_ODE_RNN):
        raise ValueError('Execution optimization currently requires the ODE-RNN encoder')
    if net.encoder_z0.z0_diffeq_solver.ode_method != 'euler':
        raise ValueError('Expected the original encoder Euler solver')
    # No modules or parameters are added: reference checkpoints remain strict-loadable.
    net.__class__ = FastLatentODE
    net.encoder_z0.__class__ = FastODEEncoder
    net.encoder_z0.GRU_update.__class__ = FastGRUUnit
    net.diffeq_solver.__class__ = FastDiffeqSolver
    if net.use_poisson_proc:
        rate = net.diffeq_solver.ode_func.lambda_net
        if not isinstance(rate, nn.Sequential):
            raise TypeError('Expected the pinned Poisson rate MLP')
        rate.__class__ = CheckpointedPoissonRate


def enable_scripted_kernels(net):
    """Compile repeated GRU arithmetic; preserve parameters and ODE solvers."""
    before = set(net.state_dict())
    net.encoder_z0.GRU_update = torch.jit.script(net.encoder_z0.GRU_update)
    if set(net.state_dict()) != before:
        raise AssertionError('Compiled kernel changed checkpoint keys')


class PrecisionRescueZ0Transform(nn.Sequential):
    """Re-evaluate exact-zero scale projections in FP64, without a scale floor.

    The original Linear/Tanh/Linear expression and parameters are unchanged.
    Only scale entries rounded to exactly zero use the higher precision result.
    An exact zero that persists in FP64 remains zero and is still rejected by
    the original Normal distribution validation.
    """
    def forward(self, x):
        result = super().forward(x)
        half = result.shape[-1] // 2
        zero = result[..., half:] == 0
        if result.dtype == torch.float32 and bool(zero.any()):
            precise = x.double()
            for layer in self:
                if isinstance(layer, nn.Linear):
                    precise = F.linear(precise, layer.weight.double(),
                                       None if layer.bias is None else layer.bias.double())
                elif isinstance(layer, nn.Tanh):
                    precise = precise.tanh()
                else:
                    raise TypeError('Unexpected original z0 projection layer')
            scales = precise[..., half:].to(result.dtype)
            recovered = int((zero & (scales != 0)).sum().detach())
            previous = getattr(self, 'precision_rescued_entries', 0)
            self.precision_rescued_entries = previous + recovered
            if recovered and not previous:
                print(f'Z0_PRECISION_RESCUE recovered={recovered}; FP64 recomputation, no scale floor', flush=True)
            self.last_precision_rescued_scales = scales[zero].detach().cpu().tolist()
            result = torch.cat((result[..., :half],
                                torch.where(zero, scales, result[..., half:])), -1)
        return result


def enable_z0_precision_rescue(net):
    """Execution option: recover FP32 cancellation without changing variance rules."""
    before = set(net.state_dict())
    transform = net.encoder_z0.transform_z0
    if not (len(transform) == 3 and isinstance(transform[0], nn.Linear)
            and isinstance(transform[1], nn.Tanh) and isinstance(transform[2], nn.Linear)):
        raise ValueError('Expected the original Linear/Tanh/Linear z0 transform')
    transform.__class__ = PrecisionRescueZ0Transform
    if set(net.state_dict()) != before:
        raise AssertionError('Precision rescue changed checkpoint keys')
