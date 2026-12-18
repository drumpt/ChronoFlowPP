"""Main-table-only metric validation; no changes to model or metric definitions."""
import argparse
import copy
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'output' / 'metric_validation'
# Parse filesystem arguments before importing the selected metric implementation.
_boot = argparse.ArgumentParser(add_help=False)
_boot.add_argument('--run-dir', type=Path, default=ROOT)
_boot.add_argument('--source-dir', type=Path, default=REPO)
_boot_args, _ = _boot.parse_known_args()
ROOT = _boot_args.run_dir.resolve()
SOURCE = _boot_args.source_dir.resolve()
sys.path.insert(0, str(SOURCE))
import numpy as np
import torch
from scipy.stats import wasserstein_distance
from utils import paper_metrics as pm
from utils import set_metrics as sm

METRICS = ['Set-Discriminative', 'CoOb', 'Pattern-MMD', 'Transition-MMD',
           'Feature-Value-W1', 'Set-Correlational']
KINDS = ['count_dropout', 'time_jitter', 'coob_shift', 'value_noise',
         'transition_shuffle', 'cross_feature_shuffle', 'panel_time_permutation',
         'occasion_order_shuffle']
SEEDS = [12345, 12346, 12347]
LEVELS = [0., .25, .5, .75, 1.]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer, np.bool_)):
        return obj.item()
    return obj


def corrupt(x, mask, kind, severity, seed):
    """First five operators reproduce the archived experiments exactly.

    Cross-feature corruption transfers ordered value sequences independently
    per feature between patients with identical feature counts. Recipient
    times/masks stay fixed. All feature marginals AND adjacent value-pair
    multisets are preserved, but gap/value coupling need not be preserved.
    Selected patients are nested prefixes of a fixed random ordering.

    Occasion-order shuffle is an exploratory candidate, not a final target. It keeps
    the time grid and all occupied timestamps fixed, then permutes complete
    occasion rows over those timestamps. Counts, the multiset of occasion
    sizes, the co-observation panels, and feature-value marginals are
    preserved, while the feature-time coupling is broken. Unlike the earlier
    equal-size-bucket implementation, it does not select a subset of panels
    with a particular cardinality and therefore gives a cleaner intervention.
    """
    assert kind in KINDS and 0 <= severity <= 1
    rng = np.random.default_rng(seed)
    y, b = np.where(mask, x, 0).copy(), mask.copy()
    n, t, f = mask.shape
    if severity == 0:
        return y, b
    if kind == 'count_dropout':
        b &= rng.random(mask.shape) >= .6 * severity
        y[~b] = 0
    elif kind == 'value_noise':
        y[mask] += (.5 * severity * rng.standard_normal(int(mask.sum()))).astype(np.float32)
    elif kind == 'transition_shuffle':
        for i in range(n):
            for j in range(f):
                selected = rng.random() < severity
                idx = np.flatnonzero(mask[i, :, j])
                perm = rng.permutation(len(idx))
                if selected:
                    y[i, idx, j] = x[i, idx[perm], j]
    elif kind == 'coob_shift':
        for i in range(n):
            for j in range(f):
                selected = rng.random() < severity
                shift = int(rng.integers(1, t))
                if selected:
                    y[i, :, j] = np.roll(y[i, :, j], shift)
                    b[i, :, j] = np.roll(b[i, :, j], shift)
    elif kind == 'time_jitter':
        y.fill(0)
        b.fill(False)
        for i in range(n):
            old = np.flatnonzero(mask[i].any(1))
            desired = np.clip(np.rint(old + severity * .25 * t * rng.standard_normal(len(old))), 0, t-1).astype(int)
            used = np.zeros(t, bool)
            for old_t, want in zip(old, desired):
                available = np.flatnonzero(~used)
                new_t = int(available[np.argmin(np.abs(available - want))])
                used[new_t] = True
                y[i, new_t], b[i, new_t] = x[i, old_t], mask[i, old_t]
    elif kind == 'panel_time_permutation':
        for i in range(n):
            occupied = np.flatnonzero(mask[i].any(1))
            sizes = mask[i, occupied].sum(1)
            for size in np.unique(sizes):
                bucket = occupied[sizes == size]
                if len(bucket) < 2:
                    continue
                order = rng.permutation(bucket)
                selected = order[:int(np.floor(severity * len(order)))]
                if len(selected) < 2:
                    continue
                donors = np.roll(selected, 1)
                for target_t, donor_t in zip(selected, donors):
                    y[i, target_t] = x[i, donor_t]
                    b[i, target_t] = mask[i, donor_t]
    elif kind == 'occasion_order_shuffle':
        for i in range(n):
            occupied = np.flatnonzero(mask[i].any(1))
            if len(occupied) < 2:
                continue
            count = int(np.floor(severity * len(occupied)))
            if count < 2:
                continue
            selected = occupied[:count]
            donors = rng.permutation(selected)
            for target_t, donor_t in zip(selected, donors):
                y[i, target_t] = x[i, donor_t]
                b[i, target_t] = mask[i, donor_t]
    else:
        for j in range(f):
            counts = mask[:, :, j].sum(1)
            for count in np.unique(counts[counts > 0]):
                group = rng.permutation(np.flatnonzero(counts == count))
                selected = group[:int(np.floor(severity * len(group)))]
                if len(selected) < 2:
                    continue
                for target, donor in zip(selected, np.roll(selected, 1)):
                    y[target, mask[target, :, j], j] = x[donor, mask[donor, :, j], j]
    assert np.isfinite(y[b]).all()
    return y, b


def invariants(x, mask, y, b, kind):
    marginal = []
    for f in range(mask.shape[-1]):
        left, right = x[:, :, f][mask[:, :, f]], y[:, :, f][b[:, :, f]]
        marginal.append(len(left) == len(right) and np.array_equal(np.sort(left), np.sort(right)))
    result = dict(mask_unchanged=bool(np.array_equal(mask, b)),
                  patient_feature_counts_unchanged=bool(np.array_equal(mask.sum(1), b.sum(1))),
                  feature_value_multisets_unchanged=all(marginal),
                  events_before=int(mask.sum()), events_after=int(b.sum()),
                  changed_values_on_common_mask=int(np.count_nonzero((x != y) & mask & b)))
    if kind in ['value_noise', 'transition_shuffle', 'cross_feature_shuffle']:
        assert result['mask_unchanged']
    if kind in ['time_jitter', 'coob_shift', 'transition_shuffle', 'cross_feature_shuffle',
                'panel_time_permutation', 'occasion_order_shuffle']:
        assert result['patient_feature_counts_unchanged'] and result['feature_value_multisets_unchanged']
    if kind in ['panel_time_permutation', 'occasion_order_shuffle']:
        assert result['events_before'] == result['events_after']
    return result


class Evaluator:
    """Cache immutable real-side summaries; call the frozen metric arithmetic."""
    def __init__(self, x, mask, cal):
        self.x, self.mask, self.cal = x, mask, cal
        self.events = sm.eventize_grid_with_mask(x, mask, max_events=None)
        self.real_embeddings = {}
        self.real_transitions = {}
        self.real_correlations = {}

    def score(self, y, mask, selected=None, options=None):
        selected = selected or METRICS[1:]
        options = options or {}
        out, details = {}, {}
        cal = copy.deepcopy(self.cal)
        time_scale = options.get('pattern_time_scale', 1.)
        cal['time_frequencies'] = (np.asarray(cal['time_frequencies']) / time_scale).tolist()
        # Bandwidth stays train-fitted; a multiplier is explicitly a sensitivity
        # intervention and never estimated from corrupted/test observations.
        multiplier = options.get('mmd_bandwidth_multiplier', 1.)
        cap = options.get('transition_limit', cal['transition_limit'])
        F = mask.shape[-1]
        events = None
        if 'CoOb' in selected or 'Set-Correlational' in selected:
            events = sm.eventize_grid_with_mask(y, mask, max_events=None)
        if 'CoOb' in selected:
            d = sm.run_coob_metric(self.events, events, num_types=F,
                                   time_bin_size=options.get('coob_time_bin_size', 1))
            out['CoOb'] = d['score']
        if 'Set-Correlational' in selected:
            bw = options.get('correlation_bandwidth', .05)
            support = options.get('min_support', cal['min_support'])
            key = (bw, support)
            if key not in self.real_correlations:
                self.real_correlations[key] = sm.compute_kernel_event_correlations(
                    self.events, F, support, bw)
            real_corr, _ = self.real_correlations[key]
            fake_corr, _ = sm.compute_kernel_event_correlations(events, F, support, bw)
            required = np.triu(np.isfinite(real_corr), k=1)
            missing = required & ~np.isfinite(fake_corr)
            valid = bool(required.any() and not missing.any())
            out['Set-Correlational'] = float(np.abs(real_corr[required] - fake_corr[required]).mean()) if valid else None
            details['correlation_support'] = dict(required_pairs=int(required.sum()),
                missing_pairs=np.argwhere(missing).tolist(), valid_for_comparison=valid)
        if 'Feature-Value-W1' in selected:
            vals = []
            for f in cal['value_features']:
                l, r = self.x[:, :, f][self.mask[:, :, f]], y[:, :, f][mask[:, :, f]]
                vals.append(float(wasserstein_distance(l, r)) if len(l) and len(r) else None)
            out['Feature-Value-W1'] = float(np.mean(vals)) if vals and None not in vals else None
        if 'Pattern-MMD' in selected:
            if time_scale not in self.real_embeddings:
                self.real_embeddings[time_scale] = pm.pattern_embedding(self.mask, cal)
            out['Pattern-MMD'], details['pattern_signed_u'] = pm.mmd_squared(
                self.real_embeddings[time_scale], pm.pattern_embedding(mask, cal),
                cal['pattern_bandwidth'] * multiplier, return_raw=True)
        if 'Transition-MMD' in selected:
            vals, raw = [], []
            for f in cal['transition_features']:
                key = (cap, f)
                if key not in self.real_transitions:
                    self.real_transitions[key] = pm.transitions(self.x, self.mask, f, cap, 12345)
                l = self.real_transitions[key]
                r = pm.transitions(y, mask, f, cap, 12345)
                scale = np.asarray(cal['transition_scale'][f])
                a, b = pm.mmd_squared(l / scale, r / scale,
                    cal['transition_bandwidth'][f] * multiplier, return_raw=True)
                vals.append(a)
                raw.append(b)
            out['Transition-MMD'] = float(np.mean(vals)) if vals and None not in vals else None
            details['transition_signed_u_per_feature'] = raw
        assert set(out) <= set(METRICS)
        return clean(dict(metrics=out, diagnostics=details))


def load(ds):
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    row = manifest['datasets'][ds]
    for rel, expected in manifest['source_hashes'].items():
        assert sha(SOURCE / rel) == expected
    cache = Path(row['cache'])
    if not cache.is_absolute():
        cache = ROOT / cache
    if not cache.exists():
        cache = ROOT / 'inputs' / ds / 'events.npz'
    assert sha(cache) == row['cache_sha256']
    with np.load(cache, allow_pickle=False) as z:
        x, m, y, b = [z[k] for k in ['real_values', 'real_mask', 'control_values', 'control_mask']]
    assert len(x) == len(y) == row['samples']
    cal = json.loads((ROOT / 'inputs' / ds / 'calibration.json').read_text())
    assert pm.calibration_hash(cal) == row['calibration_sha256']
    return x, m, y, b, cal


def result_path(ds, kind, seed, level, mode):
    if level == 0:
        return ROOT / 'results' / ds / mode / 'uncorrupted.json'
    return ROOT / 'results' / ds / mode / kind / f'seed{seed}' / f'level{level:.2f}.json'


def archived_direct(ds, kind, seed, level):
    """Portable runs recompute scores instead of looking up server-local archives."""
    return None


def run_direct(ds):
    x, m, c, b, cal = load(ds)
    ev = Evaluator(x, m, cal)
    basefile = result_path(ds, KINDS[0], SEEDS[0], 0, 'direct')
    if not basefile.exists():
        start = time.time()
        r = ev.score(c, b)
        write(basefile, dict(dataset=ds, level=0, seconds=time.time()-start, **r))
    # Endpoints first for an early sanity check, then complete intermediate levels.
    for level in [1., .5, .25, .75]:
        for kind in KINDS:
            for seed in SEEDS:
                path = result_path(ds, kind, seed, level, 'direct')
                if path.exists():
                    continue
                start = time.time()
                y, mask = corrupt(c, b, kind, level, seed)
                checks = invariants(c, b, y, mask, kind)
                reused = archived_direct(ds, kind, seed, level)
                r = ev.score(y, mask, ['Set-Correlational']) if reused else ev.score(y, mask)
                if reused:
                    r['metrics'].update(reused['metrics'])
                    r['reused_unchanged_statistics'] = reused
                write(path, dict(dataset=ds, kind=kind, seed=seed, level=level,
                    invariants=checks, seconds=time.time()-start, **r))
                print(json.dumps(dict(path=str(path), seconds=time.time()-start, **r['metrics'])), flush=True)
                del y, mask
                gc.collect()


def run_sds(ds, kind, seed, level, gpu):
    path = result_path(ds, kind, seed, level, 'sds')
    if path.exists():
        return
    start = time.time()
    x, m, c, b, _ = load(ds)
    y, mask = corrupt(c, b, kind, level, seed)
    checks = invariants(c, b, y, mask, kind)
    real = sm.eventize_grid_with_mask(x, m, max_events=None)
    fake = sm.eventize_grid_with_mask(y, mask, max_events=None)
    del x, m, c, b, y, mask
    gc.collect()
    torch.set_num_threads(2)
    torch.cuda.set_device(gpu)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    policy = json.loads((ROOT / 'sds_policy.json').read_text())
    original_step = torch.optim.Adam.step
    updates = 0
    def step(opt, *args, **kwargs):
        nonlocal updates
        result = original_step(opt, *args, **kwargs)
        updates += 1
        if updates % 100 == 0:
            print(json.dumps(dict(dataset=ds, kind=kind, seed=seed, level=level,
                updates=updates, seconds=time.time()-start)), flush=True)
        return result
    torch.optim.Adam.step = step
    try:
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            d = sm.run_binary_set_metric(real, fake,
                num_types=json.loads((ROOT/'manifest.json').read_text())['datasets'][ds]['features'],
                device=torch.device(f'cuda:{gpu}'), steps=300, epochs=100,
                batch_size=256, encoder_dim=128, n_heads=4, n_layers=2, dropout=.1,
                seed=12345, use_value=True, checkpoint_selection='validation',
                classifier_lr=policy['classifier_lr'])
    finally:
        torch.optim.Adam.step = original_step
    write(path, clean(dict(dataset=ds, kind=kind, seed=seed, level=level,
        metrics={'Set-Discriminative': d['score']}, classifier=d, invariants=checks,
        seconds=time.time()-start, policy=policy)))


def sensitivity(ds):
    x, m, c, b, cal = load(ds)
    ev = Evaluator(x, m, cal)
    grid = [
        ('mmd_bandwidth_multiplier', [.5, 1., 2.], ['Pattern-MMD','Transition-MMD'], ['panel_time_permutation','time_jitter']),
        ('pattern_time_scale', [.5, 1., 2.], ['Pattern-MMD'], ['panel_time_permutation']),
        ('coob_time_bin_size', [1, 2, 5], ['CoOb'], ['coob_shift']),
        ('correlation_bandwidth', [.025, .05, .1], ['Set-Correlational'], ['cross_feature_shuffle']),
        ('min_support', [16, 32, 64], ['Set-Correlational'], ['cross_feature_shuffle']),
        ('transition_limit', [2048, 8192, 16384], ['Transition-MMD'], ['transition_shuffle']),
        ('sample_fraction', [.25, .5, 1.], METRICS[1:], ['value_noise']),
    ]
    rng = np.random.default_rng(12345)
    ri, ci = rng.permutation(len(x)), rng.permutation(len(c))
    for name, settings, metrics, kinds in grid:
        for setting in settings:
            subset_ev = ev
            if name == 'sample_fraction':
                n = max(2, int(setting * len(x)))
                subset_ev = Evaluator(x[ri[:n]], m[ri[:n]], cal)
            for kind in kinds:
                for seed in SEEDS:
                    for level in [0., .5, 1.]:
                        # No duplicated identical baseline estimates.
                        if level == 0 and seed != SEEDS[0]:
                            continue
                        path = ROOT/'sensitivity'/ds/name/str(setting)/kind/f'seed{seed}_level{level:.2f}.json'
                        if path.exists():
                            continue
                        start = time.time()
                        y, mask = corrupt(c, b, kind, level, seed)
                        if name == 'sample_fraction':
                            y, mask = y[ci[:n]], mask[ci[:n]]
                        r = subset_ev.score(y, mask, metrics, {name: setting})
                        write(path, dict(dataset=ds, hyperparameter=name, setting=setting,
                            kind=kind, level=level, seed=seed, seconds=time.time()-start, **r))
                        print(json.dumps(dict(path=str(path), seconds=time.time()-start)), flush=True)
                        del y, mask
                        gc.collect()


def main():
    p = argparse.ArgumentParser(parents=[_boot])
    p.add_argument('mode', choices=['direct', 'sds', 'sensitivity'])
    p.add_argument('--dataset', default='eicu')
    p.add_argument('--kind', choices=KINDS, default='value_noise')
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--level', type=float, default=0.)
    p.add_argument('--gpu', type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.mode == 'direct':
        run_direct(a.dataset)
    elif a.mode == 'sensitivity':
        sensitivity(a.dataset)
    else:
        run_sds(a.dataset, a.kind, a.seed, a.level, a.gpu)


if __name__ == '__main__':
    main()
