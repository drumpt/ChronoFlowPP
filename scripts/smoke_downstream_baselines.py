#!/usr/bin/env python
"""Fast smoke checks for downstream baseline implementations.

The checks intentionally use tiny synthetic tensors. They verify that the new
baseline code paths instantiate, run generation helpers, and complete at least
one optimization step without depending on the full eICU training set.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aug_methods.SyntheticData.sampler import generate_ts2ts
from aug_methods.SyntheticData.trainer import train_fsl, train_zsl
from aug_methods.eval import SetMulticlassClassifier
from models.hierarchical_rectified_flow_final_conditional import (
    HierarchicalRectifiedFlowFinalConditional,
)
from utils.bsgal_trainer import BSGALTrainer
from utils.io_utils import seed_everything


def make_set(n: int, max_events: int, num_types: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, max_events)).astype(np.float32)
    times = np.sort(rng.uniform(-1.0, 1.0, size=(n, max_events)).astype(np.float32), axis=1)
    types = rng.integers(0, num_types, size=(n, max_events), dtype=np.int64)
    mask = rng.uniform(size=(n, max_events)) > 0.25
    mask[:, 0] = True
    labels = rng.integers(0, 2, size=n, dtype=np.int64)
    return {"values": values, "times": times, "types": types, "mask": mask}, labels


def build_model(seq_length: int, feature_size: int, max_events: int) -> HierarchicalRectifiedFlowFinalConditional:
    return HierarchicalRectifiedFlowFinalConditional(
        seq_length=seq_length,
        feature_size=feature_size,
        max_events=max_events,
        d_model=16,
        n_heads=2,
        pattern_n_layer_enc=1,
        value_n_layer_enc=1,
        n_layer_dec=1,
        count_n_layer_dec=1,
        value_n_layer_dec=1,
        count_mlp_hidden=16,
        value_velocity_dim=2,
        condition_dim=1,
        num_classes=2,
    )


def check_bsgal(device: torch.device) -> None:
    rng = np.random.default_rng(1)
    trainer = BSGALTrainer(
        real_train=rng.normal(size=(12, 16, 3)).astype(np.float32),
        real_labels=rng.integers(0, 2, size=12, dtype=np.int64),
        syn_data=rng.normal(size=(8, 16, 3)).astype(np.float32),
        syn_labels=rng.integers(0, 2, size=8, dtype=np.int64),
        val_data=rng.normal(size=(6, 16, 3)).astype(np.float32),
        val_labels=rng.integers(0, 2, size=6, dtype=np.int64),
        test_data=rng.normal(size=(6, 16, 3)).astype(np.float32),
        test_labels=rng.integers(0, 2, size=6, dtype=np.int64),
        seq_length=16,
        feature_size=3,
        batch_size=4,
        syn_batch_size=2,
        total_steps=1,
        timesnet_kwargs={"n_blocks": 1, "d_model": 8, "d_ff": 8, "top_k": 1},
        device=device,
        save_dir="/tmp/bsgal_smoke",
        seed=123,
    )
    result = trainer.train()
    print(f"[smoke] BSGAL ok: keys={sorted(result.keys())}")


def check_syntheticdata(device: torch.device) -> None:
    real_set, real_labels = make_set(8, 6, 3, 2)
    syn_set, syn_labels = make_set(8, 6, 3, 3)
    val_set, val_labels = make_set(6, 6, 3, 4)

    model = SetMulticlassClassifier(num_classes=2, num_types=3, d_model=8, n_heads=2, n_layers=1).to(device)
    train_zsl(
        model,
        syn_set,
        syn_labels,
        val_set,
        val_labels,
        steps=1,
        batch_size=4,
        device=device,
        patience=2,
    )

    model = SetMulticlassClassifier(num_classes=2, num_types=3, d_model=8, n_heads=2, n_layers=1).to(device)
    train_fsl(
        model,
        real_set,
        real_labels,
        syn_set,
        syn_labels,
        val_set,
        val_labels,
        steps=1,
        batch_size_real=4,
        batch_size_syn=4,
        device=device,
        patience=2,
    )

    gen_model = build_model(seq_length=16, feature_size=3, max_events=6).to(device)
    gen_set, gen_labels = generate_ts2ts(
        gen_model,
        real_set,
        real_labels,
        t_start=0.8,
        n_variants_per_sample=1,
        device=device,
        batch_size=4,
        steps=1,
    )
    assert gen_set["values"].shape == real_set["values"].shape
    assert gen_labels.shape == real_labels.shape
    print("[smoke] SyntheticData ok")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=-1)
    args = parser.parse_args()
    seed_everything(12345)
    use_cuda = args.gpu is not None and args.gpu >= 0 and torch.cuda.is_available()
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    Path("/tmp/bsgal_smoke").mkdir(parents=True, exist_ok=True)

    check_bsgal(device)
    check_syntheticdata(device)
    print("[smoke] all downstream baselines passed")


if __name__ == "__main__":
    main()
