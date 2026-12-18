"""Final algorithm = BALD candidate selection × latent_mixup training ×
weight-space EMA × multi-model ensemble.

Single entry point chaining the four components:

  1. BALD selection — train ``--bald_seeds`` real-only classifiers, score
     synthetic samples, compute epistemic uncertainty (BALD), and pick a
     subset (default: ``bald_priority<n>``: top-X% by BALD, sorted with
     positives first).
  2. latent_mixup — auxiliary loss mixing real × synthetic in latent space
     during downstream classifier training (configurable pair-mode + α).
  3. EMA — exponential moving average of classifier weights, loaded at end
     of training.
  4. Final ensemble — train ``--final_n_models`` independently seeded
     classifiers with steps 2+3, average their test-time probabilities.

Steps 2-4 are forwarded to ``aug_methods.eval.aug_evaluate``; step 1
re-uses ``aug_methods.bald``.

Example::

    python -m aug_methods.final \
        --config_file config/eicu/final_conditional.yaml \
        --name myrun --output output \
        --fake_data_path output/myrun/samples/generated_myrun_set_norm.npy \
        --labels_path  output/myrun/samples/generated_myrun_labels.npy \
        --gpu 0 --seed 12345 \
        --bald_priority_n 256 \
        --latent_mixup_lambda 1.0 --latent_mixup_alpha 0.4 \
        --final_n_models 5
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from aug_methods.bald import main as _bald_main
from aug_methods.eval import aug_evaluate
from utils.io_utils import load_yaml_config, seed_everything


def _build_bald_argv(args, bald_out_dir: Path) -> list[str]:
    """Translate our combined CLI into a bald.py-style argv."""
    return [
        "--config_file", args.config_file,
        "--name", args.name,
        "--output", args.output,
        "--fake_data_path", args.fake_data_path,
        "--labels_path", args.labels_path,
        "--out_dir", str(bald_out_dir),
        "--gpu", str(args.gpu),
        "--seeds", args.bald_seeds,
        "--classifier_steps", str(args.bald_classifier_steps),
        "--encoder_dim", str(args.bald_encoder_dim),
        "--bald_priority_n", str(args.bald_priority_n),
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    # Shared
    p.add_argument("--config_file", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--output", default="output")
    p.add_argument("--fake_data_path", required=True,
                   help="Generator-produced fake set (.npy, dense grid).")
    p.add_argument("--labels_path", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=12345)
    # Stage 1: BALD selection
    p.add_argument("--bald_seeds", default="12345,12346,12347,12348,12349",
                   help="Comma-separated seeds for the real-only ensemble.")
    p.add_argument("--bald_classifier_steps", type=int, default=300)
    p.add_argument("--bald_encoder_dim", type=int, default=128)
    p.add_argument("--bald_priority_n", type=int, default=256,
                   help="Subset size to keep (top-X%% by BALD, positives first).")
    p.add_argument("--bald_out_dir", default=None,
                   help="Where to write candidate npys (default: <save_dir>/bald_candidates).")
    # Stage 2-4: aug_evaluate config
    p.add_argument("--aug_method", default="append",
                   help="Set-construction strategy (see AUG_METHODS).")
    p.add_argument("--latent_mixup_lambda", type=float, default=1.0)
    p.add_argument("--latent_mixup_alpha", type=float, default=0.4)
    p.add_argument("--latent_mixup_pair_mode", default="pos_pos",
                   choices=["pos_pos", "any_any", "same_class"])
    p.add_argument("--use_ema", action="store_true", default=True)
    p.add_argument("--no_ema", action="store_false", dest="use_ema")
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--final_n_models", type=int, default=5)
    args = p.parse_args()

    args.save_dir = os.path.join(args.output, args.name)
    os.makedirs(args.save_dir, exist_ok=True)
    config = load_yaml_config(args.config_file)

    # ---------------------------------------------------------------- BALD
    bald_out_dir = Path(args.bald_out_dir or os.path.join(args.save_dir, "bald_candidates"))
    print(f"[final] stage 1/2: BALD selection → {bald_out_dir}", flush=True)
    bald_argv = _build_bald_argv(args, bald_out_dir)
    saved_argv = sys.argv
    sys.argv = ["aug_methods.bald"] + bald_argv
    try:
        _bald_main()
    finally:
        sys.argv = saved_argv

    # The candidate name picked by --bald_priority_n.
    candidate_name = f"bald_priority{args.bald_priority_n}"
    selected_set_path = bald_out_dir / f"{candidate_name}_set.npy"
    selected_labels_path = bald_out_dir / f"{candidate_name}_labels.npy"
    if not selected_set_path.exists():
        # bald.py saves with extension-less name + standard suffixes; fall back.
        candidate_files = list(bald_out_dir.glob(f"{candidate_name}*.npy"))
        if not candidate_files:
            raise SystemExit(
                f"BALD did not produce candidate '{candidate_name}'. "
                f"Files: {[f.name for f in bald_out_dir.glob('*.npy')]}"
            )
        selected_set_path = candidate_files[0]

    # ----------------------------------------------- aug_evaluate (mixup+EMA+ensemble)
    print(
        f"[final] stage 2/2: aug_evaluate(method={args.aug_method}, "
        f"mixup_lambda={args.latent_mixup_lambda}, ema={args.use_ema}, "
        f"n_models={args.final_n_models})",
        flush=True,
    )
    eval_args = SimpleNamespace(
        seed=args.seed,
        gpu=args.gpu,
        save_dir=args.save_dir,
        # set_metric_options forwarded as defaults; callers tune via env if needed.
        set_metric_max_events=512,
        set_metric_change_quantile=0.10,
        set_metric_change_eps=1e-6,
        set_metric_batch_size=64,
        set_metric_encoder_dim=args.bald_encoder_dim,
        set_metric_classifier_steps=args.bald_classifier_steps,
        set_metric_classifier_epochs=None,
        set_metric_patience_epochs=None,
        set_metric_set_corr_kernel_bandwidth=0.05,
        set_metric_coob_time_bin_size=1.0,
    )
    seed_everything(args.seed)
    aug_evaluate(
        config=config,
        args=eval_args,
        save_dir=args.save_dir,
        aug_method=args.aug_method,
        fake_data_path=str(selected_set_path),
        labels_path=str(selected_labels_path),
        soft_labels_path=None,
        aleatoric_path=None,
        soft_alpha=0.0,
        final_n_models=args.final_n_models,
        distill_lambda=0.0,
        distill_temperature=2.0,
        weight_mode="aleatoric",
        pretrained_ensemble_dir=None,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        latent_mixup_lambda=args.latent_mixup_lambda,
        latent_mixup_alpha=args.latent_mixup_alpha,
        latent_mixup_pair_mode=args.latent_mixup_pair_mode,
        curriculum_synth_decay=False,
        seed=args.seed,
        gpu=args.gpu,
        set_metric_options={
            "max_events": eval_args.set_metric_max_events,
            "change_quantile": eval_args.set_metric_change_quantile,
            "change_eps": eval_args.set_metric_change_eps,
            "batch_size": eval_args.set_metric_batch_size,
            "encoder_dim": eval_args.set_metric_encoder_dim,
            "classifier_steps": eval_args.set_metric_classifier_steps,
            "classifier_epochs": eval_args.set_metric_classifier_epochs,
            "patience_epochs": eval_args.set_metric_patience_epochs,
            "set_corr_kernel_bandwidth": eval_args.set_metric_set_corr_kernel_bandwidth,
            "coob_time_bin_size": eval_args.set_metric_coob_time_bin_size,
        },
    )
    print(f"[final] done; metrics in {args.save_dir}", flush=True)


if __name__ == "__main__":
    main()
