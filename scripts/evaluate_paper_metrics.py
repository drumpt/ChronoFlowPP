"""Evaluate frozen checkpoints with common references; never alter training loaders.

The reference is the whole test split by default. The real-vs-real control is a
seeded train subsample of the same size, disjoint from the calibration sample;
it is scored in its own run (``--real-control``, once per config, no checkpoint)
so model evaluations do not pay for it. Calibration uses training records only,
and reference/calibration seeds do not depend on the training seed.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import yaml

from models.baselines.irregular_vae import gather_occasions
from models.occasion_joint import occasions_to_sparse
from utils.io_utils import instantiate_from_config, seed_everything
from utils.irregular_trainer import (events_to_grid, project_observations,
                                    read_observed_rows, read_pattern_masks,
                                    values_in_training_space)
from utils.solver import pad_and_concat_set_batches
from utils.paper_metrics import (EXCLUDED_METRICS, calibrate, calibration_hash, energy_score,
                                 load_calibration, score)
from utils.forecast_metrics import PROTOCOLS, forecaster_for, run_forecast

# Conditional ensemble Energy Score is switched off for now; the code paths are
# kept so it can be re-enabled by flipping this constant.
ENERGY_SCORE_ENABLED = False


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def array_hash(*arrays):
    result = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        result.update(str((array.shape, array.dtype.str)).encode())
        result.update(memoryview(array).cast('B'))
    return result.hexdigest()


def pack_values(values, observed, width):
    packed = np.zeros((len(values), width), dtype=np.float32)
    valid = np.zeros_like(packed, dtype=bool)
    for patient, (row, mask) in enumerate(zip(values, observed)):
        vector = row[mask]
        packed[patient, :len(vector)] = vector
        valid[patient, :len(vector)] = True
    return packed, valid


def atomic_json(path, value):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def projected(values, mask, model, diagnostics=None, label=None):
    events, live = project_observations(values, mask, model.max_occasions, model.max_events)
    result = events_to_grid(events, live, model.seq_length, model.feature_size)
    if diagnostics is not None:
        before = np.asarray(mask, dtype=bool).sum(axis=(1, 2))
        after = np.asarray(result[1], dtype=bool).sum(axis=(1, 2))
        diagnostics[label] = dict(patients=int(len(before)),
            events_before=int(before.sum()), events_after=int(after.sum()),
            events_removed=int((before-after).sum()), patients_with_removal=int((before>after).sum()),
            max_events=int(model.max_events), max_occasions=int(model.max_occasions))
    return result


def dataset_spec(config, split, output):
    spec = copy.deepcopy(config['dataloader']['train_dataset' if split == 'train' else 'test_dataset'])
    spec['params'].update(split=split, period=split, output_dir=str(output))
    return spec


def resolve_seed_contract(args):
    """Keep training, reference, sampling and metric randomness explicit."""
    training_seed = 0 if args.training_seed is None else args.training_seed
    sampling_seed = training_seed if args.sampling_seed is None else args.sampling_seed
    return {
        'training_seed': int(training_seed),
        'reference_seed': int(args.reference_seed),
        'sampling_seed': int(sampling_seed),
        'metric_seed': int(args.metric_seed),
    }


def evaluate(args):
    torch.set_num_threads(2)
    seeds = resolve_seed_contract(args)
    seed_everything(seeds['reference_seed'])
    cfg = yaml.safe_load(Path(args.config).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0 else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if args.energy_draws < 2 or min(args.batch_size, args.metric_batch_size,
                                    args.samples, args.calibration_samples) < 1:
        raise ValueError('Positive sizes and energy_draws >= 2 required')
    train = instantiate_from_config(dataset_spec(cfg, 'train', output))
    reference = instantiate_from_config(dataset_spec(cfg, args.split, output))
    model = instantiate_from_config(cfg['model']).to(device)
    saved, weight_kind = None, None
    if not args.real_control:
        if not args.checkpoint or args.training_seed is None:
            raise ValueError('--checkpoint and --training-seed are required unless --real-control')
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        contract = saved.get('training_contract')
        if contract:
            if contract.get('seed') != args.training_seed:
                raise ValueError('Checkpoint training seed does not match --training-seed')
            if contract.get('model') != cfg['model']:
                raise ValueError('Checkpoint model contract does not match config')
        policy = cfg['solver'].get('training_policy', {})
        weight_kind = policy.get('weights', 'ema')
        if weight_kind == 'ema':
            if saved.get('ema') is None:
                raise ValueError('Configured EMA weights missing from checkpoint')
            weights = {k[len('ema_model.'):]: v for k, v in saved['ema'].items()
                       if k.startswith('ema_model.')}
        else:
            weights = saved['model']
        model.load_state_dict(weights, strict=True)
    model.eval()
    if args.panel_override:
        if not hasattr(model, 'panel_override'):
            raise ValueError(f'{type(model).__name__} has no panel_override')
        model.panel_override = args.panel_override
    # Reference = the WHOLE evaluation split. The real-vs-real control is a
    # seeded subsample of TRAIN with exactly the reference count: it is the score
    # a generator that reproduced the training distribution perfectly would get.
    # Every metric here (MMD, CoOb, energy distances, the C2ST split) has a
    # sample-size-dependent noise floor, so the counts must match. Calibration
    # patients used to fit kernels remain excluded from the control.
    count = min(args.samples, len(reference))
    train_ids = np.random.default_rng(seeds['reference_seed'] + 1).permutation(len(train))[:args.calibration_samples]
    control_pool = np.setdiff1d(np.arange(len(train)), train_ids)
    if count < 8 or len(control_pool) < count:
        raise ValueError('Insufficient reference records or train records outside the calibration sample')
    selected = np.random.default_rng(seeds['reference_seed']).permutation(len(reference))[:count]
    control_ids = control_pool[np.random.default_rng(seeds['reference_seed'] + 2).permutation(len(control_pool))[:count]]
    control_x, control_m = read_observed_rows(train, control_ids)
    real_x, real_m = read_observed_rows(reference, selected[:count])
    real_x = values_in_training_space(real_x, real_m, reference, train)
    projection_diagnostics = {}
    real_x, real_m = projected(real_x, real_m, model, projection_diagnostics, "reference")
    control_x, control_m = projected(control_x, control_m, model, projection_diagnostics, "control")
    tx, tm = read_observed_rows(train, train_ids)
    tx, tm = projected(tx, tm, model, projection_diagnostics, "calibration")
    identity = dict(dataset=dataset_spec(cfg, 'train', ''),
                    records=len(train), train_ids=train_ids.tolist(),
                    mean=np.asarray(train.scaler.mean_).tolist(),
                    scale=np.asarray(train.scaler.scale_).tolist(),
                    max_events=model.max_events, max_occasions=model.max_occasions,
                    reference_seed=seeds['reference_seed'], metric_seed=seeds['metric_seed'],
                    transition_limit=int(args.transition_limit),
                    train_content_sha256=array_hash(tx, tm))
    # output_dir is a run destination, not part of a data/calibration identity.
    identity['dataset']['params'].pop('output_dir', None)
    cache_dir = Path(args.calibration_dir) if args.calibration_dir else ROOT/'output'/'paper_metric_calibrations'
    cache_path = cache_dir / f'{digest(identity)}.json'
    if cache_path.exists():
        calibration = load_calibration(cache_path)
        if calibration['metadata'].get('training_identity') != digest(identity):
            raise ValueError('Cached calibration identity mismatch')
    else:
        calibration = calibrate(tx, tm, seed=seeds['metric_seed'],
                                transition_limit=args.transition_limit,
                                metadata={'training_identity': digest(identity)})
        atomic_json(cache_path, calibration)
    calibration_sha256 = calibration_hash(calibration)
    atomic_json(output / 'calibration.json', calibration)
    options = dict(include_discriminative=not args.fast, device=str(device), seed=seeds['metric_seed'],
                   classifier_steps=args.classifier_steps,
                   classifier_epochs=args.classifier_epochs or None,
                   batch_size=args.metric_batch_size)
    if args.real_control:
        # Real-vs-real control as its own evaluation: the train subsample scored
        # against the reference with the frozen calibration. It is the score a
        # generator reproducing the training distribution would receive, and it
        # does not depend on any checkpoint, so it is run once per config.
        begun = time.perf_counter()
        control = score(real_x, real_m, control_x, control_m, calibration, **options)
        result = dict(split=args.split, control_split='train', mode='real_real_control',
                      phase='real_real_control', seed_contract_version='explicit-v1', **seeds,
                      excluded_metrics=list(EXCLUDED_METRICS),
                      evaluation_seed=seeds['reference_seed'], samples=count,
                      config_sha256=file_hash(args.config), calibration_sha256=calibration_sha256,
                      training_identity=digest(identity), train_ids=train_ids.tolist(),
                      reference_ids=selected[:count].tolist(), control_ids=control_ids.tolist(),
                      reference_content_sha256=array_hash(real_x, real_m, control_x, control_m),
                      projection_diagnostics=projection_diagnostics,
                      scoring_seconds=time.perf_counter() - begun, metrics=control,
                      note='Train-subsample control; calibration patients excluded from the control.')
        atomic_json(output/'metrics.json', result)
        print(json.dumps({'output': str(output), 'real_real_control': control['metrics']}, allow_nan=False))
        return
    mode = args.mode or cfg.get('sampling', {}).get('mode', 'full_joint')
    if mode not in {'full_joint', 'value_given_pattern'}:
        raise ValueError(mode)
    source_paths = [Path(__file__).resolve()]
    for directory in ('models', 'data', 'utils'):
        source_paths.extend(sorted((ROOT/directory).rglob('*.py')))
    source_hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in source_paths}
    provenance = dict(
        split=args.split, control_split='train', mode=mode, seed_contract_version='explicit-v1', **seeds,
        excluded_metrics=list(EXCLUDED_METRICS),
        evaluation_seed=seeds['reference_seed'],
        checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_step=int(saved['step']),
        checkpoint_sha256=file_hash(args.checkpoint), weights=weight_kind,
        config_sha256=file_hash(args.config), source_sha256=digest(source_hashes),
        source_files=source_hashes, calibration_sha256=calibration_sha256,
        training_identity=digest(identity), train_ids=train_ids.tolist(),
        reference_ids=selected[:count].tolist(), control_ids=control_ids.tolist(),
        reference_content_sha256=array_hash(real_x, real_m, control_x, control_m),
        energy_draws=args.energy_draws if (ENERGY_SCORE_ENABLED and mode == 'value_given_pattern') else 0,
        sampling_steps=args.sampling_steps, panel_override=args.panel_override,
        tfm_inner_steps=getattr(getattr(model, 'tfm', model), 'inner_steps', None),
        sampler_batch_size=args.batch_size, metric_batch_size=args.metric_batch_size,
        projection_diagnostics=projection_diagnostics)
    atomic_json(output/'protocol.json', provenance)
    # Conditional value forecasting on the real reference patterns: real
    # prefix values in, later values scored (see utils/forecast_metrics.py).
    # Independent of the generative sampling below; the same reference patients.
    forecast = None
    protocols = [p for p in args.forecast.split(',') if p and p != 'none']
    if protocols:
        unknown = set(protocols) - set(PROTOCOLS)
        if unknown:
            raise ValueError(f'Unknown forecast protocols {sorted(unknown)}; choose from {PROTOCOLS}')
        forecaster = forecaster_for(model)
        if forecaster is None:
            forecast = {'status': f'unsupported: {type(model).__name__} has no conditional value interface'}
            print(forecast['status'])
        else:
            forecast = {}
            values_t, tau_t, panel_t, valid_t = gather_occasions(
                torch.as_tensor(real_x), torch.as_tensor(real_m), model.max_occasions, model.max_events)
            begun_forecast = time.perf_counter()
            for protocol in protocols:
                forecast[protocol] = run_forecast(
                    forecaster, values_t, tau_t, panel_t, valid_t, protocol,
                    draws=args.forecast_draws, targets_per_patient=args.forecast_targets_per_patient,
                    seed=seeds['metric_seed'], batch_size=args.forecast_batch_size, device=str(device),
                    steps=args.forecast_steps, resample=args.forecast_resample,
                    seq_length=model.seq_length, max_events=model.max_events)
                print(json.dumps({'forecast': protocol, 'model_mse': forecast[protocol]['model']['mse'],
                                  'carry_forward_mse': forecast[protocol]['carry_forward']['mse'],
                                  'train_mean_mse': forecast[protocol]['train_mean']['mse'],
                                  'problems': forecast[protocol]['problems']}))
            forecast['seconds'] = time.perf_counter() - begun_forecast
        atomic_json(output/'forecast.json', forecast)
    if args.forecast_only:
        # Backfill mode: forecast metrics only, written next to an existing run's
        # metrics.json; sampling and the set metrics are left untouched.
        print(json.dumps({'output': str(output), 'forecast_only': True,
                          'forecast': {k: v.get('model', {}).get('mse') if isinstance(v, dict) else v
                                       for k, v in (forecast or {}).items()}}, allow_nan=False, default=str))
        return
    energy_draws = None
    if ENERGY_SCORE_ENABLED and mode == 'value_given_pattern':
        width = int(real_m.sum((1, 2)).max())
        energy_target, energy_mask = pack_values(real_x, real_m, width)
        energy_draws = np.empty((args.energy_draws, count, width), dtype=np.float32)
    batches, masks = [], []
    seed_everything(seeds['sampling_seed'])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    begun = time.perf_counter()
    with torch.no_grad():
        for offset in range(0, count, args.batch_size):
            size = min(args.batch_size, count-offset)
            if mode == 'full_joint':
                details = model.sample(size, sampling_steps=args.sampling_steps, return_details=True)
                if details.get('has_values') is False:
                    raise ValueError('Pattern-only samples cannot be scored as full generators')
                events, live = details['events'], details['event_mask']
            else:
                observed = torch.as_tensor(read_pattern_masks(reference, selected[offset:offset+size]),
                                           device=device, dtype=torch.bool)
                _, tau, panel, valid = gather_occasions(torch.zeros(observed.shape, device=device),
                                      observed, model.max_occasions, model.max_events)
                # No real values enter this generation loop. Each call consumes
                # fresh prior noise on exactly the same supplied mask and times.
                for draw in range(args.energy_draws if energy_draws is not None else 1):
                    if hasattr(model, 'sample_values'):
                        values = model.sample_values(tau, panel, valid)
                        draw_events, draw_live = occasions_to_sparse(
                            tau, panel, valid, model.seq_length, model.max_events, values)
                    elif hasattr(model, 'value_flow'):
                        draw_events, draw_live = occasions_to_sparse(
                            tau, panel, valid, model.seq_length, model.max_events)
                        values = model.value_flow.sample(draw_events[..., 2], draw_events[..., 1].long(),
                                                         draw_live, args.sampling_steps)
                        draw_events[..., 0] = values.squeeze(-1).masked_fill(~draw_live, 0)
                    else:
                        raise ValueError('Model has no real-pattern value sampling interface')
                    draw_x, draw_m = events_to_grid(draw_events.cpu().numpy(), draw_live.cpu().numpy(),
                                                  model.seq_length, model.feature_size)
                    draw_x, draw_m = projected(draw_x, draw_m, model)
                    if not np.array_equal(draw_m, real_m[offset:offset + size]):
                        raise AssertionError('An Energy Score draw changed the supplied pattern')
                    if energy_draws is not None:
                        energy_draws[draw, offset:offset + size], _ = pack_values(draw_x, draw_m, width)
                    if draw == 0:
                        events, live = draw_events, draw_live
            if not torch.isfinite(events[live]).all():
                raise FloatingPointError('Nonfinite generated observations')
            batches.append(events.cpu().numpy())
            masks.append(live.cpu().numpy()[..., None])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    sampling_seconds = time.perf_counter()-begun
    events = pad_and_concat_set_batches(batches)
    live = pad_and_concat_set_batches(masks)[..., 0].astype(bool)
    gx, gm = events_to_grid(events, live, model.seq_length, model.feature_size)
    projection_diagnostics['generated_decode'] = dict(
        emitted_events=int(live.sum()), grid_observations=int(gm.sum()),
        removed_during_decode=int(live.sum()-gm.sum()),
        interpretation='May include duplicate-cell aggregation; inspect saved native events for the cause.')
    gx, gm = projected(gx, gm, model, projection_diagnostics, "generated")
    atomic_json(output/'protocol.json', provenance)
    if mode == 'value_given_pattern' and not np.array_equal(gm, real_m):
        raise AssertionError('Conditional sampler changed supplied observation pattern')
    # Persist expensive samples before any classifier or metric can fail.
    np.savez_compressed(output/'events.npz', events=events, event_mask=live,
                        time_convention='standardized_index_ddof1', window=model.seq_length,
                        feature_size=model.feature_size, mode=mode, split=args.split,
                        reference_ids=selected[:count], control_ids=control_ids,
                        training_seed=seeds['training_seed'], reference_seed=seeds['reference_seed'],
                        sampling_seed=seeds['sampling_seed'], metric_seed=seeds['metric_seed'],
                        real_values=real_x, real_mask=real_m, generated_values=gx, generated_mask=gm,
                        control_values=control_x, control_mask=control_m)
    energy = None
    if energy_draws is not None:
        energy = energy_score(energy_target, energy_mask, energy_draws)
        np.savez_compressed(output/'energy_draws.npz', draws=energy_draws, target=energy_target,
                            observed=energy_mask, reference_ids=selected[:count],
                            per_patient=energy['per_patient'], per_patient_rms=energy['per_patient_rms'],
                            observed_counts=energy['observed_counts'], split=args.split)
        atomic_json(output/'energy_score.json', energy)
    # The generator is not needed any more: release its weights and cached
    # activations so the metric networks (batch 256 on up-to-672-event sets)
    # get the whole GPU. Without this the classifier phase OOMs on a 24 GB card.
    model.cpu()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    results = score(real_x, real_m, gx, gm, calibration, **options)
    results['metrics']['Energy-Score'] = energy['metrics']['Energy-Score'] if energy else None
    if energy:
        results['metrics']['Energy-Score-RMS'] = energy['metrics']['Energy-Score-RMS']
    results['energy_score'] = energy or {'status': 'disabled' if not ENERGY_SCORE_ENABLED
                                         else 'not applicable: full-joint patterns differ'}
    names = {'one_step': 'Next-Step-MSE', 'prefix_half': 'Extrapolation-MSE', 'interp_half': 'Interpolation-MSE'}
    for protocol, name in names.items():
        results['metrics'][name] = (forecast[protocol]['model']['mse']
                                    if forecast and protocol in forecast else None)
    results['forecast'] = forecast if forecast is not None else {'status': 'not requested'}
    result = dict(split=args.split, control_split='train', mode=mode, phase='validation_screen' if args.fast else 'paper_evaluation',
                  seed_contract_version='explicit-v1', **seeds,
                  evaluation_seed=seeds['reference_seed'], samples=count,
                  checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_step=int(saved['step']),
                  weights=weight_kind, config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                  calibration_sha256=calibration_sha256, training_identity=digest(identity),
                  reference_ids=selected[:count].tolist(), control_ids=control_ids.tolist(),
                  sampling_seconds=sampling_seconds, metrics=results,
                  real_real_control='separate run: --real-control (same config, reference seed, calibration)',
                  energy_draws=args.energy_draws if energy else 0,
                  protocol=provenance,
                  metric_choice='Feature-Value-W1 evaluated; Energy Score disabled (ENERGY_SCORE_ENABLED)',
                  caveats=['Shared-GPU sampling time is not an efficiency benchmark.',
                           'No held-out values are passed to conditional generation.'])
    atomic_json(output/'metrics.json', result)
    print(json.dumps({'output': str(output), 'step': saved['step'], 'metrics': results}, allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', help='Required unless --real-control')
    p.add_argument('--output', required=True)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--mode', choices=['full_joint', 'value_given_pattern'])
    p.add_argument('--training-seed', type=int, choices=[12345, 12346, 12347],
                   help='Required unless --real-control')
    p.add_argument('--real-control', action='store_true',
                   help='Score the train-subsample control against the reference and exit; '
                        'no checkpoint, sampling or forecasting. Run once per config.')
    p.add_argument('--reference-seed', type=int, default=12345,
                   help='Fixed seed for common reference (test) and control (train subsample) patient IDs')
    p.add_argument('--sampling-seed', type=int,
                   help='Generation RNG seed; defaults to the checkpoint training seed')
    p.add_argument('--metric-seed', type=int, default=12345,
                   help='Fixed seed for train-calibrated kernels and learned metrics')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--samples', type=int, default=10**9,
                   help='Cap on reference/generated records; default = the whole evaluation split')
    p.add_argument('--calibration-samples', type=int, default=1024)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--metric-batch-size', type=int, default=256,
                   help='Set-Discriminative classifier batch; matches the generators\' training batch')
    p.add_argument('--energy-draws', type=int, default=16)
    p.add_argument('--calibration-dir', help='Shared train-only metric calibration cache')
    p.add_argument('--sampling-steps', type=int, default=100)
    p.add_argument('--panel-override', choices=['bernoulli_r'],
                   help='Sampling-time panel ablation for OccasionFlow (see OccasionFlow._bernoulli_panel)')
    p.add_argument('--classifier-steps', type=int, default=300,
                   help='Only used when --classifier-epochs is 0')
    p.add_argument('--classifier-epochs', type=int, default=100,
                   help='Set-Discriminative classifier epochs over the full 80%% train split of both classes; 0 = step mode')
    p.add_argument('--transition-limit', type=int, default=8192,
                   help='Max transitions per feature used by Transition-MMD (train calibration and scoring)')
    p.add_argument('--forecast', default='one_step,prefix_half',
                   help='Comma-separated conditional forecasting protocols on the real reference '
                        'patterns (one_step, prefix_half); "none" disables')
    p.add_argument('--forecast-only', action='store_true',
                   help='Run only the forecast protocols and write forecast.json into --output (backfill for finished runs)')
    p.add_argument('--forecast-draws', type=int, default=8,
                   help='Predictive draws averaged before the forecast MSE')
    p.add_argument('--forecast-steps', type=int, default=20,
                   help='Flow steps for ValueFlow inpainting forecasts (20 matches 100 within noise)')
    p.add_argument('--forecast-resample', type=int, default=3,
                   help='RePaint-style resampling rounds per flow step for ValueFlow inpainting (1 = plain replacement)')
    p.add_argument('--forecast-batch-size', type=int, default=32,
                   help='Forecast problems per batch; the model sees batch x --forecast-draws sequences')
    p.add_argument('--forecast-targets-per-patient', type=int, default=8,
                   help='one_step target occasions sampled per patient; 0 = every occasion')
    p.add_argument('--fast', action='store_true', help='Skip Set-Discriminative; validation diagnostics only')
    evaluate(p.parse_args())
