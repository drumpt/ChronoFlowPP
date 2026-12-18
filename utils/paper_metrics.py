"""Additive paper evaluation on already projected, train-normalized observations.

Pattern/transition MMD use the archived experiment definitions: nonnegative
zero-clipped Gaussian U-statistic estimates of MMD squared, patient-level Fourier pattern embeddings,
and macro feature-level (log1p gap, current value, next value) transitions.
CoOb, Time-Gap and Set-Discriminative call main's existing implementations.
Feature-Value-W1 and conditional ensemble Energy Score are distinct metrics.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import wasserstein_distance
import torch

from utils.set_metrics import (
    EVALUATION_REVISION, eventize_grid_with_mask, run_binary_set_metric, run_coob_metric,
    run_conditional_predictive_metric, run_feature_persistence_metric,
    run_set_correlation_metric, run_temporal_neighborhood_metric,
    run_time_gap_metric, run_value_local_metric,
)


VERSION = "paper-metrics-v1"
EXCLUDED_METRICS = ("Set-FID",)


def _observations(values, mask):
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if values.ndim != 3 or values.shape != mask.shape or min(values.shape) < 1:
        raise ValueError("Expected nonempty matching [patient, time, feature] arrays")
    if not np.isfinite(values[mask]).all():
        raise ValueError("Observed values must be finite")
    # Missing values may contain NaN; observed zeros remain observations.
    return np.where(mask, values, 0), mask


def transitions(values, masks, feature, limit=512, seed=12345):
    rows = []
    for values_i, mask_i in zip(values, masks):
        times = np.flatnonzero(mask_i[:, feature])
        if len(times) >= 2:
            rows.append(np.stack((np.log1p(np.diff(times)),
                                  values_i[times[:-1], feature],
                                  values_i[times[1:], feature]), axis=-1))
    result = np.concatenate(rows) if rows else np.empty((0, 3), dtype=np.float64)
    if len(result) > limit:
        ids = np.random.default_rng(seed + feature).choice(len(result), limit, replace=False)
        result = result[ids]
    return result


def pattern_embedding(mask, calibration):
    patients, window, _ = mask.shape
    times = np.linspace(0., 1., window)
    frequencies = np.asarray(calibration["time_frequencies"])
    phase = times[:, None] * frequencies
    basis = np.concatenate((np.cos(phase), np.sin(phase)), axis=1)
    basis /= np.sqrt(len(frequencies))
    embedding = np.einsum("btf,tr->bfr", mask.astype(np.float32), basis, optimize=True)
    return (embedding / calibration["mean_train_events"]).reshape(patients, -1)


def _median_distance(rows):
    distances = pdist(rows[:2048], "sqeuclidean")
    positive = distances[distances > 1e-12]
    return float(np.sqrt(np.median(positive))) if len(positive) else 1.


def mmd_squared(left, right, bandwidth, block_size=256, return_raw=False):
    """Zero-clipped Gaussian U estimate of MMD squared; blocks only save memory.

    The signed estimate before clipping is unbiased for independent samples.
    The reported nonnegative value is clipped and is not unbiased. Optionally
    return (legacy_clipped_value, signed_value) without changing its arithmetic.
    """
    left, right = np.asarray(left), np.asarray(right)
    if len(left) < 2 or len(right) < 2:
        return (None, None) if return_raw else None
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("MMD bandwidth must be positive and finite")

    def kernel_mean(a, b, exclude_diagonal):
        total = 0.
        for offset in range(0, len(a), block_size):
            distances = cdist(a[offset:offset + block_size], b, "sqeuclidean")
            total += np.exp(-distances / (2 * bandwidth ** 2)).sum()
        if exclude_diagonal:  # a is b: every self pair contributes exactly 1
            return float((total - len(a)) / (len(a) * (len(a) - 1)))
        return float(total / (len(a) * len(b)))

    raw = (kernel_mean(left, left, True) + kernel_mean(right, right, True)
           - 2 * kernel_mean(left, right, False))
    clipped = max(0., raw)
    return (clipped, raw) if return_raw else clipped


def calibrate(train_values, train_mask, seed=12345, transition_limit=8192,
              min_support=32, metadata=None):
    """Fit kernels/support using training observations only; persist this once.

    The caller chooses and records train IDs. A saved specification must be
    reused across models and evaluation splits, rather than recalibrated on
    each model's generated samples or the held-out references.
    """
    values, mask = _observations(train_values, train_mask)
    if transition_limit < 2 or min_support < 1:
        raise ValueError("Need transition_limit >= 2 and min_support >= 1")
    counts = mask.sum(axis=1)
    transition_counts = np.maximum(counts - 1, 0).sum(axis=0)
    spec = {
        "version": VERSION, "calibration_split": "train", "seed": int(seed),
        "window": int(mask.shape[1]), "features": int(mask.shape[2]),
        "train_patients": int(len(mask)), "transition_limit": int(transition_limit),
        "min_support": int(min_support),
        "time_frequencies": (np.random.default_rng(seed).normal(size=32) / .15).tolist(),
        "mean_train_events": max(1., float(mask.sum((1, 2)).mean())),
        "value_features": np.flatnonzero(counts.sum(0) > 0).tolist(),
        "transition_features": np.flatnonzero(transition_counts >= 2).tolist(),
        "time_gap_features": np.flatnonzero(transition_counts >= min_support).tolist(),
        "train_value_counts": counts.sum(0).astype(int).tolist(),
        "train_transition_counts": transition_counts.astype(int).tolist(),
        "transition_scale": [None] * mask.shape[2],
        "transition_bandwidth": [None] * mask.shape[2],
        "metadata": dict(metadata or {}),
    }
    spec["pattern_bandwidth"] = _median_distance(pattern_embedding(mask, spec))
    for feature in spec["transition_features"]:
        rows = transitions(values, mask, feature, transition_limit, seed)
        scale = np.maximum(rows.std(axis=0), .05)
        spec["transition_scale"][feature] = scale.tolist()
        spec["transition_bandwidth"][feature] = _median_distance(rows / scale)
    return spec


def calibration_hash(calibration):
    encoded = json.dumps(calibration, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def save_calibration(calibration, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_calibration(path):
    spec = json.loads(Path(path).read_text())
    if spec.get("version") != VERSION or spec.get("calibration_split") != "train":
        raise ValueError("Unsupported metric calibration or non-training calibration")
    return spec


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _macro(per_feature, required):
    if not required or any(per_feature[f] is None for f in required):
        return None
    return float(np.mean([per_feature[f] for f in required]))


def energy_score(target_values, observed, draws):
    """Conditional Energy Score on K independent draws of the SAME pattern.

    Arrays are target/mask [patient, ...], draws [K, patient, ...], K >= 2.
    Missing coordinates are excluded, including masked NaNs; measured zeros
    remain coordinates. The diversity term uses the off-diagonal U estimator.
    Euclidean ES is reported raw, with ES/sqrt(D) separately as a diagnostic.
    """
    target = np.asarray(target_values, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    draws = np.asarray(draws)
    if (target.ndim < 2 or target.shape != observed.shape or draws.ndim != target.ndim + 1
            or draws.shape[1:] != target.shape or draws.shape[0] < 2):
        raise ValueError("Energy Score needs K>=2 draws on the identical observed coordinates")
    counts = observed.reshape(len(target), -1).sum(1)
    if not len(target) or np.any(counts == 0):
        raise ValueError("Energy Score requires observed coordinates for every patient")
    raw, normalized, errors, diversity = [], [], [], []
    for patient in range(len(target)):
        truth = target[patient][observed[patient]]
        prediction = draws[:, patient][:, observed[patient]].astype(np.float64)
        if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
            raise ValueError("Observed targets and predictive draws must be finite")
        error = float(np.linalg.norm(prediction - truth, axis=1).mean())
        # pdist averages each unordered distinct pair; this equals the ordered
        # off-diagonal sum divided by K*(K-1), before multiplying by one half.
        spread = float(pdist(prediction, metric="euclidean").mean())
        value = error - .5 * spread
        raw.append(value)  # Never clamp or replace the U estimate.
        normalized.append(value / np.sqrt(counts[patient]))
        errors.append(error)
        diversity.append(spread)
    return {
        "metrics": {"Energy-Score": float(np.mean(raw)),
                    "Energy-Score-RMS": float(np.mean(normalized))},
        "per_patient": raw, "per_patient_rms": normalized,
        "observed_counts": counts.astype(int).tolist(),
        "mean_distance_to_target": errors, "mean_pairwise_distance": diversity,
        "draws": int(draws.shape[0]),
        "definition": "mean Euclidean distance to target minus half off-diagonal mean draw distance",
        "normalization": "raw primary; RMS diagnostic divides each patient score by sqrt(observed coordinates)",
    }


def score(real_values, real_mask, fake_values, fake_mask, calibration,
          include_discriminative=False, device="cpu", seed=12345,
          classifier_steps=300, classifier_epochs=None, batch_size=64, encoder_dim=128,
          n_heads=4, n_layers=2, dropout=.1, coob_time_bin_size=1,
          train_values=None, train_mask=None, cps_mask_ratio=.2, sfid_drop_prob=.3):
    """Score projected sets with frozen train calibration and explicit support.

    The inexpensive metrics are returned by default: main's canonical set suite
    (CoOb, Time-Gap, Set-Correlational, Feature-Persistence,
    Temporal-Neighborhood, Value-Local) plus the train-calibrated Pattern-MMD,
    Transition-MMD and Feature-Value-W1. ``include_discriminative`` adds the
    learned metrics (Set-Discriminative, Pattern-Fidelity, Conditional-Predictive);
    the protocol records whether they ran. Set-FID is excluded. The legacy
    train_values/train_mask/sfid_drop_prob arguments remain accepted for archived
    callers but are unused. Unsupported required features invalidate the corresponding
    aggregate instead of allowing a generator to improve its score by failing
    to emit a feature.
    """
    real_values, real_mask = _observations(real_values, real_mask)
    fake_values, fake_mask = _observations(fake_values, fake_mask)
    shape = (calibration["window"], calibration["features"])
    if (real_mask.shape[1:] != shape or fake_mask.shape[1:] != shape
            or calibration.get("version") != VERSION
            or calibration.get("calibration_split") != "train"):
        raise ValueError("Arrays do not match the frozen training calibration")
    features = shape[1]
    real_count, fake_count = real_mask.sum(1), fake_mask.sum(1)
    real_gaps = np.maximum(real_count - 1, 0).sum(0)
    fake_gaps = np.maximum(fake_count - 1, 0).sum(0)
    value_scores, transition_scores = [None] * features, [None] * features
    transition_raw = [None] * features
    missing_value, missing_transition, missing_gap = [], [], []
    for feature in calibration["value_features"]:
        left = real_values[..., feature][real_mask[..., feature]]
        right = fake_values[..., feature][fake_mask[..., feature]]
        if len(left) and len(right):
            value_scores[feature] = float(wasserstein_distance(left, right))
        else:
            missing_value.append(feature)
    for feature in calibration["transition_features"]:
        left = transitions(real_values, real_mask, feature,
                           calibration["transition_limit"], seed)
        right = transitions(fake_values, fake_mask, feature,
                            calibration["transition_limit"], seed)
        if len(left) < 2 or len(right) < 2:
            missing_transition.append(feature)
            continue
        scale = np.asarray(calibration["transition_scale"][feature])
        transition_scores[feature], transition_raw[feature] = mmd_squared(
            left / scale, right / scale, calibration["transition_bandwidth"][feature], return_raw=True)
    for feature in calibration["time_gap_features"]:
        if min(real_gaps[feature], fake_gaps[feature]) < calibration["min_support"]:
            missing_gap.append(feature)

    real = eventize_grid_with_mask(real_values, real_mask, max_events=None)
    fake = eventize_grid_with_mask(fake_values, fake_mask, max_events=None)
    coob = run_coob_metric(real, fake, num_types=features, time_bin_size=coob_time_bin_size)
    # Keep main's metric unchanged while fixing its eligible feature set from
    # train. Other features are masked out only for this metric's input view.
    keep = np.asarray(calibration["time_gap_features"], dtype=int)
    gap_real, gap_fake = dict(real), dict(fake)
    gap_real["mask"] = real["mask"] & np.isin(real["types"], keep)
    gap_fake["mask"] = fake["mask"] & np.isin(fake["types"], keep)
    time_gap = None
    if len(keep) and not missing_gap:
        time_gap = _finite(run_time_gap_metric(
            gap_real, gap_fake, num_types=features,
            min_gaps=calibration["min_support"])["score"])
    min_support = calibration["min_support"]
    correlation = run_set_correlation_metric(real, fake, num_types=features, min_support=min_support)
    persistence = run_feature_persistence_metric(real, fake, num_types=features, min_transitions=min_support)
    local = run_value_local_metric(real, fake, num_types=features, min_transitions=min_support)
    pattern_score, pattern_raw = mmd_squared(
        pattern_embedding(real_mask, calibration), pattern_embedding(fake_mask, calibration),
        calibration["pattern_bandwidth"], return_raw=True)
    def guarded(details):
        return _finite(details["score"]) if details["valid_for_comparison"] else None
    metrics = {
        "CoOb": _finite(coob["score"]), "Time-Gap": time_gap,
        "Set-Correlational": guarded(correlation),
        "Feature-Persistence": guarded(persistence),
        "Temporal-Neighborhood": _finite(run_temporal_neighborhood_metric(
            real, fake, min_events=min_support)["score"]),
        "Value-Local": guarded(local),
        "Pattern-MMD": pattern_score,
        "Transition-MMD": _macro(transition_scores, calibration["transition_features"]),
        "Feature-Value-W1": _macro(value_scores, calibration["value_features"]),
    }
    classifier_details, learned = None, None
    if include_discriminative:
        if min(len(real_mask), len(fake_mask)) < 2:
            raise ValueError("Set-Discriminative needs disjoint classifier train/test samples")
        device = torch.device(device)
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] \
            if device.type == "cuda" else []
        network = dict(num_types=features, device=device, batch_size=batch_size,
                       encoder_dim=encoder_dim, n_heads=n_heads, n_layers=n_layers,
                       dropout=dropout, steps=classifier_steps, epochs=classifier_epochs)
        # Seed the learned metrics independently of model sampling, and restore
        # the caller's RNG afterwards. Seed offsets follow main's set suite.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            def _free():
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            classifier_details = run_binary_set_metric(real, fake, seed=seed, use_value=True, **network)
            _free()
            pattern_fidelity = run_binary_set_metric(real, fake, seed=seed + 3, use_value=False, **network)
            _free()
            conditional = run_conditional_predictive_metric(
                real, fake, seed=seed + 5, mask_ratio=cps_mask_ratio, **network)
            _free()
        learned = {"set_discriminative": classifier_details, "pattern_fidelity": pattern_fidelity,
                   "conditional_predictive": conditional}
        metrics.update({
            "Set-Discriminative": _finite(classifier_details["score"]),
            "Set-Discriminative-Acc": _finite(classifier_details["accuracy"]),
            "Set-Discriminative-AUC": _finite(classifier_details["auc"]),
            "Pattern-Fidelity": _finite(pattern_fidelity["score"]),
            "Pattern-Fidelity-Acc": _finite(pattern_fidelity["accuracy"]),
            "Pattern-Fidelity-AUC": _finite(pattern_fidelity["auc"]),
            "Conditional-Predictive": _finite(conditional["score"]),
        })
    return {
        "metrics": metrics,
        "support": {
            "real_patients": len(real_mask), "fake_patients": len(fake_mask),
            "real_value_counts": real_count.sum(0).astype(int).tolist(),
            "fake_value_counts": fake_count.sum(0).astype(int).tolist(),
            "real_transition_counts": real_gaps.astype(int).tolist(),
            "fake_transition_counts": fake_gaps.astype(int).tolist(),
            "missing_value_features": missing_value,
            "missing_transition_features": missing_transition,
            "missing_time_gap_features": missing_gap,
            "value_w1_per_feature": value_scores,
            "transition_mmd2_per_feature": transition_scores,
        },
        "coob_diagnostics": {
            key: _finite(value) if isinstance(value, (float, np.floating)) else value
            for key, value in coob.items()
        },
        "classifier": classifier_details,
        "learned": learned,
        "set_correlational_diagnostics": {
            key: _finite(value) if isinstance(value, (float, np.floating)) else value
            for key, value in correlation.items()},
        "direct_metric_health": {
            "version": "reference-support-guard-v1",
            "Set-Correlational": {key: _finite(value) if isinstance(value, (float, np.floating)) else value
                                  for key, value in correlation.items()},
            "Feature-Persistence": {key: _finite(value) if isinstance(value, (float, np.floating)) else value
                                    for key, value in persistence.items()},
            "Value-Local": {key: _finite(value) if isinstance(value, (float, np.floating)) else value
                            for key, value in local.items()},
            "legacy_scores": {"Set-Correlational": _finite(correlation["score"]),
                              "Feature-Persistence": _finite(persistence["score"]),
                              "Value-Local": _finite(local["score"])},
        },
        "mmd_diagnostics": {
            "pattern_signed_u": pattern_raw,
            "transition_signed_u_per_feature": transition_raw,
            "transition_macro_signed_u": _macro(transition_raw, calibration["transition_features"]),
            "reported_transition_aggregation": "macro mean of per-feature zero-clipped U estimates",
        },
        "protocol": {
            "version": VERSION, "evaluation_revision": EVALUATION_REVISION,
            "learned_metric_rng": "independent_per_metric",
            "calibration_sha256": calibration_hash(calibration),
            "excluded_metrics": list(EXCLUDED_METRICS),
            "metric_seed": int(seed), "mmd_estimator": "zero-clipped Gaussian U estimate of MMD squared; clipping makes reported values biased",
            "direct_metric_guard_version": "reference-support-guard-v1",
            "temporal_neighborhood_singletons": "included as events with zero neighbors",
            "pattern_unit": "patient; feature-marked time Fourier embedding",
            "transition_unit": "per-feature log1p grid gap, current value, next value",
            "support_policy": "train-fixed features for W1/MMD/Time-Gap; common-real fixed support for Set-Corr/slopes; missing required support invalidates aggregate",
            "coob": "main occupied-occasion upper-triangle Frobenius; no extra normalization",
            "coob_time_bin_size": int(coob_time_bin_size),
            "evaluation": "full_suite_with_learned_metrics" if include_discriminative else "cheap_diagnostics",
            "energy_score": "separate conditional ensemble evaluation; never random-pair full-joint patterns",
        },
    }
