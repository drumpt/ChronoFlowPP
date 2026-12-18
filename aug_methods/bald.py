#!/usr/bin/env python
"""Create epistemic-uncertainty synthetic subsets using a real-only ensemble."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch

from aug_methods.filter import _save_subset, _score_fake, _unique_concat
from aug_methods.eval import (
    SetMulticlassClassifier,
    _load_dataset_split,
    _normalize_grid,
    _set_array_to_dict,
    _train_classifier,
)
from utils.io_utils import load_yaml_config, seed_everything
from utils.set_metrics import eventize_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", default="output")
    parser.add_argument("--fake_data_path", required=True)
    parser.add_argument("--labels_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seeds", default="12345,12346,12347,12348,12349")
    parser.add_argument("--classifier_steps", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_events", type=int, default=512)
    parser.add_argument("--encoder_dim", type=int, default=128)
    parser.add_argument("--bald_invfreq_n", default="32,64,128,512,2048")
    parser.add_argument("--bald_invfreq_mode", choices=("sample", "top"), default="sample")
    parser.add_argument("--bald_invfreq_seed", type=int, default=12345)
    parser.add_argument("--bald_thresh_n", default="32,64,128")
    parser.add_argument("--bald_thresh_top_pct", type=float, default=10.0)
    parser.add_argument("--bald_clean_n", default="32,64,128")
    parser.add_argument("--bald_clean_top_epi_pct", type=float, default=10.0)
    parser.add_argument("--bald_clean_bot_aleo_pct", type=float, default=50.0)
    parser.add_argument("--bald_priority_n", default="32,64,128,256,512,1024,2048,4096")
    parser.add_argument("--bald_priority_top_pct", type=float, default=10.0)
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")
    config = load_yaml_config(args.config_file)
    args.save_dir = os.path.join(args.output, args.name)

    train_ds = _load_dataset_split(config, args, "train")
    val_ds = _load_dataset_split(config, args, "val")
    real_train = train_ds.rawdata.astype(np.float32)
    real_train_labels = train_ds.labels.astype(np.int64)
    real_val = val_ds.rawdata.astype(np.float32)
    real_val_labels = val_ds.labels.astype(np.int64)
    var_num = real_train.shape[-1]
    num_classes = int(np.unique(real_train_labels).size)

    real_train_norm = _normalize_grid(real_train, train_ds)
    real_val_norm = _normalize_grid(real_val, train_ds)
    keep = ("values", "times", "types", "mask")
    real_train_set = eventize_dataset(train_ds, real_train_norm, args.max_events, keep)
    val_set = eventize_dataset(val_ds, real_val_norm, args.max_events, keep)

    fake_arr = np.load(args.fake_data_path).astype(np.float32)
    fake_labels = np.load(args.labels_path).astype(np.int64)
    fake_set = _set_array_to_dict(fake_arr, var_num)
    T = real_train.shape[1]
    fake_set["times"] = np.round(fake_set["times"] * (T - 1)) / (T - 1)

    all_p1 = []
    for seed in seeds:
        print(f"[uncertainty] train selector seed={seed}", flush=True)
        seed_everything(seed)
        model = SetMulticlassClassifier(
            num_classes=num_classes,
            num_types=var_num,
            d_model=args.encoder_dim,
            n_heads=4,
            n_layers=2,
            dropout=0.1,
        ).to(device)
        _train_classifier(
            model,
            real_train_set,
            real_train_labels,
            val_set,
            real_val_labels,
            args.classifier_steps,
            args.batch_size,
            device,
            seed,
        )
        probs = _score_fake(model, fake_set, args.batch_size, device)
        all_p1.append(probs[:, 1])

    p1 = np.stack(all_p1, axis=0)
    mean_p1 = p1.mean(axis=0)
    var_p1 = p1.var(axis=0)
    pseudo_probs = np.stack([1.0 - mean_p1, mean_p1], axis=1).astype(np.float32)

    eps = 1e-12
    p1_clip = np.clip(p1, eps, 1.0 - eps)
    mean_p1_clip = np.clip(mean_p1, eps, 1.0 - eps)
    predictive_H = -(mean_p1_clip * np.log(mean_p1_clip) + (1.0 - mean_p1_clip) * np.log(1.0 - mean_p1_clip))
    per_model_H = -(p1_clip * np.log(p1_clip) + (1.0 - p1_clip) * np.log(1.0 - p1_clip))
    aleatoric = per_model_H.mean(axis=0)
    bald = predictive_H - aleatoric

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    pos_idx = np.where(fake_labels == 1)[0]
    pos_conf = pos_idx[np.argsort(-mean_p1[pos_idx])]
    pos_uncertain = pos_idx[np.argsort(np.abs(mean_p1[pos_idx] - 0.5))]
    pos_disagree = pos_idx[np.argsort(-var_p1[pos_idx])]
    pos_epistemic = pos_idx[np.argsort(-bald[pos_idx])]
    neg_idx = np.where(fake_labels == 0)[0]
    neg_conf = neg_idx[np.argsort(mean_p1[neg_idx])]
    neg_uncertain = neg_idx[np.argsort(np.abs(mean_p1[neg_idx] - 0.5))]
    neg_disagree = neg_idx[np.argsort(-var_p1[neg_idx])]
    all_uncertain = np.argsort(np.abs(mean_p1 - 0.5))
    all_disagree = np.argsort(-var_p1)
    balanced_parts = []
    for cls in (0, 1):
        cls_idx = np.where(fake_labels == cls)[0]
        balanced_parts.append(cls_idx[np.argsort(-var_p1[cls_idx])[:64]])

    for k in (32, 64, 128):
        if len(pos_epistemic):
            _save_subset(out_dir, f"pos_epistemic{k}", fake_arr, fake_labels, pos_epistemic[: min(k, len(pos_epistemic))], rows, pseudo_probs, aleatoric_arr=aleatoric)
        if len(pos_disagree):
            _save_subset(out_dir, f"pos_disagree{k}", fake_arr, fake_labels, pos_disagree[: min(k, len(pos_disagree))], rows, pseudo_probs, aleatoric_arr=aleatoric)
        if len(neg_disagree):
            _save_subset(out_dir, f"neg_disagree{k}", fake_arr, fake_labels, neg_disagree[: min(k, len(neg_disagree))], rows, pseudo_probs, aleatoric_arr=aleatoric)
        if len(neg_uncertain):
            _save_subset(out_dir, f"neg_uncertain{k}", fake_arr, fake_labels, neg_uncertain[: min(k, len(neg_uncertain))], rows, pseudo_probs, aleatoric_arr=aleatoric)
        if len(neg_conf):
            _save_subset(out_dir, f"neg_conf{k}", fake_arr, fake_labels, neg_conf[: min(k, len(neg_conf))], rows, pseudo_probs, aleatoric_arr=aleatoric)
        _save_subset(out_dir, f"all_uncertain{k}", fake_arr, fake_labels, all_uncertain[:k], rows, pseudo_probs, aleatoric_arr=aleatoric)
        _save_subset(out_dir, f"all_disagree{k}", fake_arr, fake_labels, all_disagree[:k], rows, pseudo_probs, aleatoric_arr=aleatoric)

    _save_subset(out_dir, "balanced_disagree128", fake_arr, fake_labels, _unique_concat(balanced_parts), rows, pseudo_probs, aleatoric_arr=aleatoric)

    real_class_counts = np.bincount(real_train_labels, minlength=num_classes).astype(np.float64)
    inv_class = 1.0 / np.maximum(real_class_counts, 1.0)
    inv_class /= inv_class.mean()
    inv_freq_per_sample = inv_class[fake_labels]
    bald_pos = np.clip(bald, 0.0, None)
    weights = inv_freq_per_sample * bald_pos
    if weights.sum() <= 0:
        weights = inv_freq_per_sample
    probs_weighted = weights / weights.sum()
    bald_invfreq_ns = [int(x.strip()) for x in str(args.bald_invfreq_n).split(",") if x.strip()]
    rng_sample = np.random.default_rng(args.bald_invfreq_seed)
    rng_invfreq = np.random.default_rng(args.bald_invfreq_seed + 17)
    inv_probs = inv_freq_per_sample / inv_freq_per_sample.sum()
    bald_invfreq_order = np.argsort(-weights)
    for n in bald_invfreq_ns:
        if n > len(fake_labels):
            raise SystemExit(
                f"bald_invfreq n={n} > pool size {len(fake_labels)}; "
                "increase sampling.n_samples_total in the config or lower --bald_invfreq_n"
            )
        inv_idx = rng_invfreq.choice(len(fake_labels), size=n, replace=False, p=inv_probs)
        _save_subset(out_dir, f"invfreq{n}", fake_arr, fake_labels, inv_idx, rows, pseudo_probs, aleatoric_arr=aleatoric)
        if args.bald_invfreq_mode == "top":
            sampled_idx = bald_invfreq_order[:n]
        else:
            sampled_idx = rng_sample.choice(len(fake_labels), size=n, replace=False, p=probs_weighted)
        _save_subset(out_dir, f"bald_invfreq{n}", fake_arr, fake_labels, sampled_idx, rows, pseudo_probs, aleatoric_arr=aleatoric)

    bald_thresh_ns = [int(x.strip()) for x in str(args.bald_thresh_n).split(",") if x.strip()]
    n_keep = max(1, int(len(bald) * args.bald_thresh_top_pct / 100.0))
    top_idx = np.argsort(-bald)[:n_keep]
    filtered_labels = fake_labels[top_idx]
    filtered_inv_freq = inv_class[filtered_labels]
    if filtered_inv_freq.sum() <= 0:
        filtered_probs = np.full(len(top_idx), 1.0 / len(top_idx))
    else:
        filtered_probs = filtered_inv_freq / filtered_inv_freq.sum()
    rng_thresh = np.random.default_rng(args.bald_invfreq_seed)
    for n in bald_thresh_ns:
        if n > len(top_idx):
            print(
                f"[threshold] n={n} > filtered pool {len(top_idx)} "
                f"(top {args.bald_thresh_top_pct}% of {len(fake_labels)}); capping",
                flush=True,
            )
        sample_n = min(n, len(top_idx))
        local_idx = rng_thresh.choice(len(top_idx), size=sample_n, replace=False, p=filtered_probs)
        sampled_idx = top_idx[local_idx]
        _save_subset(out_dir, f"bald_thresh_invfreq{n}", fake_arr, fake_labels, sampled_idx, rows, pseudo_probs, aleatoric_arr=aleatoric)

    bald_priority_ns = [int(x.strip()) for x in str(args.bald_priority_n).split(",") if x.strip()]
    n_keep_prio = max(1, int(len(bald) * args.bald_priority_top_pct / 100.0))
    prio_pool_idx = np.argsort(-bald)[:n_keep_prio]
    prio_labels = fake_labels[prio_pool_idx]
    prio_bald = bald[prio_pool_idx]
    # Compound sort: positives first (label==0 -> 1, label==1 -> 0; sorted ascending), then BALD desc.
    # np.lexsort: last key is primary.
    prio_class_key = (prio_labels == 0).astype(np.int64)
    prio_sort_local = np.lexsort((-prio_bald, prio_class_key))
    prio_sorted_idx = prio_pool_idx[prio_sort_local]
    n_pos_eligible = int((prio_labels == 1).sum())
    n_neg_eligible = int((prio_labels == 0).sum())
    print(f"[priority] eligible pool size={len(prio_pool_idx)} (top {args.bald_priority_top_pct}% by BALD); "
          f"positives={n_pos_eligible}, negatives={n_neg_eligible}", flush=True)
    for n in bald_priority_ns:
        if n > len(prio_sorted_idx):
            print(f"[priority] n={n} > eligible pool {len(prio_sorted_idx)}; capping", flush=True)
            sampled_idx = prio_sorted_idx
        else:
            sampled_idx = prio_sorted_idx[:n]
        _save_subset(out_dir, f"bald_priority{n}", fake_arr, fake_labels, sampled_idx, rows, pseudo_probs, aleatoric_arr=aleatoric)

    bald_clean_ns = [int(x.strip()) for x in str(args.bald_clean_n).split(",") if x.strip()]
    n_keep_epi = max(1, int(len(bald) * args.bald_clean_top_epi_pct / 100.0))
    top_epi_idx = np.argsort(-bald)[:n_keep_epi]
    aleo_in_top = aleatoric[top_epi_idx]
    n_keep_clean = max(1, int(len(top_epi_idx) * args.bald_clean_bot_aleo_pct / 100.0))
    local_clean_order = np.argsort(aleo_in_top)[:n_keep_clean]
    clean_idx = top_epi_idx[local_clean_order]
    clean_labels = fake_labels[clean_idx]
    clean_inv_freq = inv_class[clean_labels]
    if clean_inv_freq.sum() <= 0:
        clean_probs = np.full(len(clean_idx), 1.0 / len(clean_idx))
    else:
        clean_probs = clean_inv_freq / clean_inv_freq.sum()
    rng_clean = np.random.default_rng(args.bald_invfreq_seed)
    for n in bald_clean_ns:
        if n > len(clean_idx):
            print(
                f"[clean] n={n} > clean pool {len(clean_idx)} "
                f"(top {args.bald_clean_top_epi_pct}% by epi, then bottom {args.bald_clean_bot_aleo_pct}% by aleo); capping",
                flush=True,
            )
        sample_n = min(n, len(clean_idx))
        local_idx = rng_clean.choice(len(clean_idx), size=sample_n, replace=False, p=clean_probs)
        sampled_idx = clean_idx[local_idx]
        _save_subset(out_dir, f"bald_clean_invfreq{n}", fake_arr, fake_labels, sampled_idx, rows, pseudo_probs, aleatoric_arr=aleatoric)

    for conf_k, unc_k, dis_k in ((64, 32, 32), (64, 0, 64), (96, 0, 32)):
        parts = [pos_conf[:conf_k]]
        if unc_k:
            parts.append(pos_uncertain[:unc_k])
        if dis_k:
            parts.append(pos_disagree[:dis_k])
        idx = _unique_concat(parts)
        _save_subset(out_dir, f"hybrid_conf{conf_k}_unc{unc_k}_dis{dis_k}", fake_arr, fake_labels, idx, rows, pseudo_probs, aleatoric_arr=aleatoric)

    with (out_dir / "candidates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[uncertainty] wrote {len(rows)} candidates to {out_dir}", flush=True)
    for row in rows:
        print(
            f"[uncertainty] {row['candidate']}: n={row['n']} n1={row['n1']} "
            f"mean_p1={row['mean_p1']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
