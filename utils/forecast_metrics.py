"""Conditional value forecasting on real observation patterns.

Two protocols, both giving a model the real observation pattern (times and
measured features) of a held-out patient plus the REAL values of a prefix of
occasions, and scoring the values it predicts afterwards:

* ``one_step``: for a target occasion m, occasions [0, m) are known and only
  occasion m is scored (Trajectory Flow Matching's next-observation MSE,
  teacher forcing on the real history).
* ``prefix_half``: occasions before the middle of the window are known and
  every later occasion is scored (Latent ODE's extrapolation split).
* ``interp_half``: a random half of a patient's occasions is known and the
  other half is scored (the interpolation task of Latent ODE / mTAN). Only
  forecasters that accept an arbitrary known set support it (ValueFlow
  inpainting); the carry-forward reference repeats the last known value.

Every problem is a (patient, known_count) pair, so a model only needs one
interface: predict values for all occasions given the pattern and the first
``known_count`` occasions' values. Causal models (TFM, FlexTPP) roll forward;
encoder-decoder models (mTAN, Latent ODE) encode the prefix; ChronoFlow's
ValueFlow inpaints the unknown coordinates. Predictions are averaged over
``draws`` samples before scoring, so the MSE is that of the predictive mean.
"""
from __future__ import annotations

import math

import numpy as np
import torch


PROTOCOLS = ("one_step", "prefix_half", "interp_half")


def carry_forward(values, panel):
    """Last measured value of each feature at or before each occasion; 0 before the first."""
    slots = torch.arange(values.shape[1], device=values.device)[None, :, None].expand_as(values)
    previous = torch.where(panel, slots, -1).cummax(1).values
    return values.gather(1, previous.clamp_min(0)) * (previous >= 0)


def build_problems(tau, valid, protocol, targets_per_patient=0, seed=12345):
    """Return (patient, known_count) pairs for a protocol as int64 arrays."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown forecast protocol {protocol!r}")
    tau = np.asarray(tau, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    counts = valid.sum(1)
    rng = np.random.default_rng(seed)
    patients, known = [], []
    for patient, n in enumerate(counts):
        if n < 2:
            continue
        if protocol == "one_step":
            candidates = np.arange(1, n)
            if targets_per_patient and len(candidates) > targets_per_patient:
                candidates = np.sort(rng.choice(candidates, targets_per_patient, replace=False))
        elif protocol == "interp_half":
            candidates = np.array([n // 2])            # number of known occasions; which ones: interp_known_masks
        else:
            m = int((tau[patient, :n] < .5).sum())
            if m < 1 or m >= n:
                continue
            candidates = np.array([m])
        patients.extend([patient] * len(candidates))
        known.extend(candidates.tolist())
    return np.asarray(patients, dtype=np.int64), np.asarray(known, dtype=np.int64)


def interp_known_masks(valid, seed=12345):
    """(N, M) bool: for each patient a random floor(n / 2) of its n occasions (at least one) is known."""
    valid = np.asarray(valid, dtype=bool)
    rng = np.random.default_rng(seed + 1)
    known = np.zeros_like(valid)
    for patient, n in enumerate(valid.sum(1)):
        if n >= 2:
            known[patient, rng.choice(n, n // 2, replace=False)] = True
    return known


def scored_cells(panel, valid, known_count, protocol):
    """Boolean (B, M, F) of the coordinates a protocol scores."""
    slots = torch.arange(panel.shape[1], device=panel.device)[None]
    if protocol == "one_step":
        occasions = slots == known_count[:, None]
    else:
        occasions = slots >= known_count[:, None]
    return panel & valid[..., None] & occasions[..., None]


# ---------------------------------------------------------------------------
# Per-model conditional forecasters. Each returns (draws, B, M, F) predictions.
# ---------------------------------------------------------------------------

def _known_cells(panel, valid, known_count):
    slots = torch.arange(panel.shape[1], device=panel.device)[None]
    return panel & valid[..., None] & (slots < known_count[:, None])[..., None]


def _repeat(tensor, draws):
    return tensor.repeat(draws, *([1] * (tensor.dim() - 1)))


def _last_needed(scored, valid):
    """Index of the last occasion whose prediction is scored, per row."""
    slots = torch.arange(valid.shape[1], device=valid.device)[None]
    needed = scored.any(2) if scored is not None else valid
    return (needed * slots).max(1).values


@torch.no_grad()
def _forecast_tfm(tfm, tau, panel, valid, values, known_count, draws, scored=None, **_):
    """Euler-Maruyama rollout from the last known occasion; real history before it.

    Rolling stops after the last scored occasion of each row: later occasions
    cannot influence earlier predictions and are left at zero.
    """
    last_needed = _repeat(_last_needed(scored, valid), draws)
    tau, panel, valid, values = [_repeat(t, draws) for t in (tau, panel, valid, values)]
    known_count = _repeat(known_count, draws)
    carried = carry_forward(values, panel)
    batch, slots, features = values.shape
    out = torch.zeros_like(values)
    current = carried[:, 0]
    out[:, 0] = values[:, 0]
    history = tau.new_zeros(batch, tfm.memory, features)
    for i in range(1, slots):
        alive = valid[:, i]
        rolling = (i >= known_count) & alive & (i <= last_needed)
        if not bool((alive & (i <= last_needed)).any()):
            break
        start = current.clone()
        if rolling.any():
            delta = (tau[:, i] - tau[:, i - 1]).clamp_min(0) * rolling
            interval_steps = max(tfm.inner_steps, math.ceil(float(delta.max()) / (tfm.time_clip * .5)))
            dt = delta / interval_steps
            context = history.flatten(1)
            observed = panel[:, i] & rolling[:, None]
            for k in range(interval_steps):
                time = tau[:, i - 1] + k * dt
                inp = torch.cat([current, context, time[:, None]], -1)
                prediction = tfm.flow.forward_train(inp)
                drift = (prediction[:, :features] - current) / prediction[:, -1:].clamp_min(tfm.time_clip)
                diffusion = tfm.noise.forward_train(inp)
                diffusion = diffusion * (time * (1 - time)).clamp_min(0).sqrt()[:, None]
                current = current + drift * dt[:, None] + diffusion * dt.sqrt()[:, None] * torch.randn_like(current)
                # Match TFM's carried training endpoints at every substep, so
                # unobserved coordinates cannot alter the observed forecast.
                current = torch.where(observed, current, start)
            current = torch.where(observed, current, start)
        # Known occasions follow the real carried trajectory exactly.
        current = torch.where(rolling[:, None], current, carried[:, i])
        out[:, i] = current * panel[:, i]
        if tfm.memory:
            history = torch.cat([history[:, 1:], start[:, None]], 1)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite TFM forecast rollout")
    return out.view(draws, -1, slots, features)


@torch.no_grad()
def _forecast_mtan(model, tau, panel, valid, values, known_count, draws, **_):
    model._device(tau.device)
    known = _known_cells(panel, valid, known_count)
    posterior = model.encoder(torch.cat([values * known, known.float()], -1), tau)
    mean, logvar = posterior.chunk(2, -1)
    noise = torch.randn(draws, *mean.shape, device=tau.device)
    latent = mean[None] + (.5 * logvar[None]).exp() * noise
    prediction = model.decoder(latent.flatten(0, 1), tau.repeat(draws, 1))
    return prediction.view(draws, *values.shape) * (panel & valid[..., None])


@torch.no_grad()
def _forecast_latent_ode(model, tau, panel, valid, values, known_count, draws, **_):
    model._device(tau.device)
    known = _known_cells(panel, valid, known_count)
    indices = (tau * (model.seq_length - 1)).round().long()
    support = torch.cat([indices[valid], indices.new_tensor([0, model.seq_length - 1])]).unique(sorted=True)
    dense = values.new_zeros(len(values), len(support), model.feature_size)
    mask = torch.zeros_like(dense, dtype=torch.bool)
    bi, mi = valid.nonzero(as_tuple=True)
    slot = torch.searchsorted(support, indices[bi, mi])
    dense[bi, slot] = values[bi, mi] * known[bi, mi]
    mask[bi, slot] = known[bi, mi]
    times = support.float() / (model.seq_length - 1)
    prediction, _ = model.net.get_reconstruction(times, dense, times, mask=mask.float(),
                                                 n_traj_samples=draws, mode="interp")
    out = values.new_zeros(draws, *values.shape)
    out[:, bi, mi] = prediction[:, bi, slot]
    return out * (panel & valid[..., None])


@torch.no_grad()
def _forecast_valueflow(value_flow, tau, panel, valid, values, known_count, draws, steps=100,
                        seq_length=None, max_events=None, resample=1, known_mask=None, **_):
    """Rectified-flow inpainting: known coordinates ride their own interpolant.

    ``resample`` > 1 adds RePaint-style refinement: at every step the clean
    estimate x1 = x_t + (1 - t) v is re-noised back to the same t with fresh
    noise (known coordinates re-pinned), and the velocity is recomputed, so the
    unknown coordinates are corrected against the known ones several times.
    """
    if resample < 1:
        raise ValueError("resample must be >= 1")
    known = (_known_cells(panel, valid, known_count) if known_mask is None
             else panel & valid[..., None] & known_mask[..., None])
    events, mask, known_event = _events_with_known(tau, panel, valid, values, known, seq_length, max_events)
    features = values.shape[-1]
    events, mask, known_event = [_repeat(t, draws) for t in (events, mask, known_event)]
    device = events.device
    batch, width = mask.shape
    truth = events[..., :1]
    fids = events[..., 1:2]
    times = events[..., 2:3]
    noise = torch.randn((batch, width, 1), device=device)
    x_val = noise.clone()
    keep = known_event[..., None]
    m_exp = mask[..., None].to(x_val.dtype)
    timesteps = torch.linspace(0, 1, steps + 1, device=device)
    t_shifted = 1 - (value_flow.alpha * timesteps) / (1 + (value_flow.alpha - 1) * timesteps)
    t_shifted = t_shifted.flip(0)
    for t_curr, t_prev in zip(t_shifted[:-1], t_shifted[1:]):
        x_val = torch.where(keep, t_curr * truth + (1 - t_curr) * noise, x_val)
        step = t_prev - t_curr
        flow_t = torch.full((batch,), float(t_curr * value_flow.time_scalar), device=device)
        v = value_flow.model(torch.cat([x_val, fids, times], -1), flow_t, event_mask=mask)
        for _round in range(int(resample) - 1):
            clean = x_val + (1 - t_curr) * v
            noise = torch.randn_like(noise)
            x_val = t_curr * torch.where(keep, truth, clean) + (1 - t_curr) * noise
            v = value_flow.model(torch.cat([x_val, fids, times], -1), flow_t, event_mask=mask)
        x_val = x_val + step * v * m_exp
    x_val = torch.where(keep, truth, x_val)
    return _events_to_panel(x_val.squeeze(-1), events, mask, tau, seq_length, draws, features)


def _events_with_known(tau, panel, valid, values, known, seq_length, max_events):
    """Explicit events for the live cells plus a per-event known flag.

    occasions_to_sparse enumerates live cells in (patient, occasion, feature)
    order, the same order as boolean indexing of the live mask, so the flags
    line up as long as the event cap did not thin any occasion.
    """
    from models.occasion_joint import occasions_to_sparse
    live = panel & valid[..., None]
    events, mask = occasions_to_sparse(tau, panel, valid, seq_length, max_events, values)
    if int(mask.sum()) != int(live.sum()):
        raise ValueError("Event cap changed the live cell set; forecasting needs uncapped occasions")
    known_event = torch.zeros_like(mask)
    known_event[mask] = known[live]
    return events, mask, known_event


def _events_to_panel(pred, events, mask, tau, seq_length, draws, features):
    """Scatter event predictions back to (draws, B, M, F) occasion cells."""
    batch = tau.shape[0]
    grid = torch.arange(seq_length, device=tau.device, dtype=events.dtype)
    ticks = (events[..., 2] * grid.std() + grid.mean()).round().long()
    occasion_ticks = (tau * (seq_length - 1)).round().long()  # (B, M)
    bi, ei = mask.nonzero(as_tuple=True)
    patient = bi % batch
    hits = occasion_ticks[patient] == ticks[bi, ei][:, None]
    if not bool(hits.any(1).all()):
        raise ValueError("An event time does not match any occasion of its patient")
    slot = hits.long().argmax(1)
    feature = events[bi, ei, 1].long()
    out = pred.new_zeros(draws * batch, tau.shape[1], features)
    out[bi, slot, feature] = pred[bi, ei]
    return out.view(draws, batch, tau.shape[1], features)


@torch.no_grad()
def _forecast_flextpp(model, tau, panel, valid, values, known_count, draws, seq_length=None,
                      max_events=None, scored=None, **_):
    """Teacher-forced pattern tokens; unknown value tokens sampled autoregressively.

    Only scored cells are resolved, in sequence order. Unknown cells after the
    last scored one stay NaN: they come later in the causal sequence, so they
    never condition a scored prediction.
    """
    known = _known_cells(panel, valid, known_count)
    live = panel & valid[..., None]
    needed = live if scored is None else (scored & live)
    events, mask, known_event = _events_with_known(tau, panel, valid, values, known, seq_length, max_events)
    needed_event = torch.zeros_like(mask)
    needed_event[mask] = needed[live]
    features = values.shape[-1]
    events, mask, known_event, needed_event = [_repeat(t, draws) for t in (events, mask, known_event, needed_event)]
    tokens = model.tokens_from_events(events, mask)
    value_positions = torch.arange(events.shape[1], device=tau.device) * 4 + 3
    tokens[:, 3::4] = tokens[:, 3::4].masked_fill(mask & ~known_event, float("nan"))
    unresolved = mask & ~known_event & needed_event
    order = torch.where(unresolved, torch.arange(events.shape[1], device=tau.device)[None], events.shape[1])
    ranks = order.argsort(1)  # unresolved events first, in sequence order
    rounds = int(unresolved.sum(1).max())
    rows = torch.arange(len(tokens), device=tau.device)
    for r in range(rounds):
        event = ranks[:, r]
        active = unresolved[rows, event]
        if not active.any():
            break
        batch = model._batch(tokens)
        _, embedded, _ = model.net.embed(batch)
        hidden = model.net.transformer(embedded)
        position = value_positions[event]
        with torch.autocast(device_type=tau.device.type, enabled=False):
            parameters = model.net.cont_parameter_net(hidden[rows, position].float())
            sampled = model.net.monotonic_network.sample(parameters.double()).to(tokens.dtype)
        tokens[rows[active], position[active]] = sampled[active]
    pred = tokens[:, 3::4]
    if not torch.isfinite(pred[known_event | needed_event]).all():
        raise FloatingPointError("FlexTPP left unresolved value tokens")
    return _events_to_panel(pred.nan_to_num(0.), events, mask, tau, seq_length, draws, features)


def forecaster_for(model):
    """Pick the conditional forecaster for a model, or None when unsupported."""
    from models.baselines.irregular_vae import MTANValue, LatentODEGenerator
    from models.baselines.tfm_irregular import TFMValue
    from models.baselines.lognormmix import MarkedLogNormMix
    from models.baselines.flextpp import FlexTPPGenerator
    if isinstance(model, TFMValue):
        return lambda **kw: _forecast_tfm(model, **kw)
    if isinstance(model, MarkedLogNormMix):
        return (lambda **kw: _forecast_tfm(model.tfm, **kw)) if model.with_tfm else None
    if isinstance(model, MTANValue):
        return lambda **kw: _forecast_mtan(model, **kw)
    if isinstance(model, LatentODEGenerator):
        return lambda **kw: _forecast_latent_ode(model, **kw)
    if isinstance(model, FlexTPPGenerator):
        return lambda **kw: _forecast_flextpp(model, **kw)
    if getattr(model, "value_flow", None) is not None:
        forecaster = lambda **kw: _forecast_valueflow(model.value_flow, **kw)
        forecaster.supports_known_mask = True
        return forecaster
    return None


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_forecast(forecaster, values, tau, panel, valid, protocol, draws=8, targets_per_patient=8,
                 seed=12345, batch_size=32, device="cpu", **model_kwargs):
    """Score a forecaster and two reference baselines (carry-forward, train mean).

    Values are z-scored with the train scaler, so the constant 0 prediction is
    the train mean of each feature; carry-forward repeats the last known value.

    ``values``/``tau``/``panel``/``valid`` are the real occasion tensors of the
    reference patients (train-normalized values). Returns pooled MSE, per-feature
    MSE, coordinate counts and problem counts, JSON-serializable.
    """
    device = torch.device(device)
    values = torch.as_tensor(values, dtype=torch.float32)
    tau = torch.as_tensor(tau, dtype=torch.float32)
    panel = torch.as_tensor(panel, dtype=torch.bool)
    valid = torch.as_tensor(valid, dtype=torch.bool)
    if draws < 1 or batch_size < 1:
        raise ValueError("draws and batch_size must be positive")
    patients, known = build_problems(tau.numpy(), valid.numpy(), protocol, targets_per_patient, seed)
    known_masks = None
    if protocol == "interp_half":
        if not getattr(forecaster, "supports_known_mask", False):
            raise ValueError("interp_half needs a forecaster that accepts an arbitrary known set")
        known_masks = torch.as_tensor(interp_known_masks(valid.numpy(), seed))
    features = values.shape[-1]
    sums = {key: torch.zeros(features, dtype=torch.float64) for key in ("model", "carry_forward", "train_mean")}
    counts = torch.zeros(features, dtype=torch.float64)
    per_problem = []
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        for offset in range(0, len(patients), batch_size):
            rows = torch.as_tensor(patients[offset:offset + batch_size])
            m = torch.as_tensor(known[offset:offset + batch_size]).to(device)
            b_values, b_tau, b_panel, b_valid = [t[rows].to(device) for t in (values, tau, panel, valid)]
            if known_masks is None:
                target = scored_cells(b_panel, b_valid, m, protocol)
                prediction = forecaster(tau=b_tau, panel=b_panel, valid=b_valid, values=b_values,
                                        known_count=m, draws=draws, scored=target, **model_kwargs)
            else:
                b_known = known_masks[rows].to(device)
                target = b_panel & b_valid[..., None] & ~b_known[..., None]
                prediction = forecaster(tau=b_tau, panel=b_panel, valid=b_valid, values=b_values,
                                        known_count=m, draws=draws, scored=target, known_mask=b_known, **model_kwargs)
            if prediction.shape != (draws, *b_values.shape):
                raise ValueError(f"Forecaster returned {tuple(prediction.shape)}, "
                                 f"expected {(draws, *b_values.shape)}")
            if not torch.isfinite(prediction[:, target]).all():
                raise FloatingPointError("Non-finite forecast")
            mean = prediction.mean(0)
            if known_masks is None:
                carried = carry_forward(b_values, b_panel)
                last_known = carried[torch.arange(len(rows), device=device), m - 1]  # (b, F)
                baseline = last_known[:, None, :].expand_as(b_values)
            else:                                    # last known value of the feature before each occasion
                baseline = carry_forward(b_values, b_panel & b_known[..., None])
            errors = {"model": (mean - b_values) ** 2, "carry_forward": (baseline - b_values) ** 2,
                      "train_mean": b_values ** 2}
            weight = target.to(torch.float64)
            for key, err in errors.items():
                sums[key] += (err.to(torch.float64) * weight).sum((0, 1)).cpu()
            counts += weight.sum((0, 1)).cpu()
            per_row = (errors["model"] * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1)
            per_problem.extend(per_row.cpu().tolist())
    finally:
        torch.random.set_rng_state(generator_state)
    total = float(counts.sum())

    def summary(key):
        pooled = float(sums[key].sum() / total) if total else None
        per_feature = [float(s / c) if c else None for s, c in zip(sums[key], counts)]
        supported = [x for x in per_feature if x is not None]
        return {"mse": pooled, "mse_macro": float(np.mean(supported)) if supported else None,
                "per_feature": per_feature}

    return {
        "protocol": protocol, "draws": int(draws), "problems": int(len(patients)),
        "patients": int(len(np.unique(patients))), "scored_coordinates": int(total),
        "coordinates_per_feature": counts.long().tolist(),
        "model": summary("model"), "carry_forward": summary("carry_forward"),
        "train_mean": summary("train_mean"),
        "per_problem_mse": per_problem,
        "definition": ("one_step (Next-Step-MSE): occasions [0,m) real, occasion m scored, "
                       "all m>=1 (subsampled per patient); prefix_half (Extrapolation-MSE): "
                       "occasions before the window midpoint real, every later occasion "
                       "scored; interp_half (Interpolation-MSE): a random half of the occasions "
                       "real, the other half scored. MSE of the mean of `draws` predictions over scored "
                       "coordinates, train z-scored space."),
    }
