"""Lightweight trainer for baseline models.

Separated from ``utils.solver.Trainer`` because baselines (GAN, VAE, TarDiff)
don't fit the single-loss autograd pattern that ``Trainer`` assumes. This
class owns:

- training loop (calls ``model.training_step``, logs losses)
- checkpoint save/load with ``checkpoint-last.pt`` auto-resume
- sampling via ``model.sample``
- grid saving for fidelity metrics plus grid→set conversion for set metrics
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from tqdm.auto import tqdm

from utils.set_metrics import eventize_dense_grid_by_change, eventize_grid_with_mask, derive_change_thresholds


class BaselineTrainer:
    def __init__(self, config, args, model, dataloader, logger=None):
        self.config = config
        self.args = args
        self.model = model
        self.dataloader = dataloader["dataloader"]
        self.dataset = dataloader["dataset"]
        self.logger = logger
        self.device = next(model.parameters()).device

        solver_cfg = config["solver"]
        self.steps_per_epoch = len(self.dataloader)
        max_steps = solver_cfg.get("max_steps")
        if max_steps is None:
            max_epochs = solver_cfg.get("max_epochs")
            if max_epochs is None:
                raise ValueError("solver.max_epochs or solver.max_steps required")
            max_steps = max_epochs * self.steps_per_epoch
        self.train_num_steps = max_steps

        ckpt_cfg = solver_cfg.get("checkpoint", {})
        save_interval_steps = ckpt_cfg.get("interval_steps")
        save_interval_epochs = ckpt_cfg.get("interval_epochs")
        if save_interval_steps is not None:
            self.save_cycle = max(1, save_interval_steps)
        elif save_interval_epochs is not None:
            self.save_cycle = max(1, save_interval_epochs * self.steps_per_epoch)
        else:
            self.save_cycle = max(1, solver_cfg.get("save_cycle", self.steps_per_epoch))

        self.results_folder = Path(args.save_dir) / "checkpoints"
        os.makedirs(self.results_folder, exist_ok=True)

        self.optimizers = model.configure_optimizers()
        self.step = 0

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def save(self, milestone: str | int) -> None:
        data = {
            "step": self.step,
            "model": self.model.state_dict(),
            "opt": [opt.state_dict() for opt in self.optimizers],
        }
        ckpt_path = self.results_folder / f"checkpoint-{milestone}.pt"
        torch.save(data, str(ckpt_path))

    def load(self, milestone: str | int) -> None:
        ckpt_path = self.results_folder / f"checkpoint-{milestone}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        data = torch.load(str(ckpt_path), map_location=self.device)
        self.model.load_state_dict(data["model"])
        self.step = data["step"]
        for opt, state in zip(self.optimizers, data["opt"]):
            opt.load_state_dict(state)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def _iter_batches(self):
        while True:
            for batch in self.dataloader:
                yield batch

    @staticmethod
    def _unpack_batch(batch, device):
        """(x, y[, obs_mask]) — the mask is present when the dataset ships one."""
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            mask = batch[2].to(device) if len(batch) > 2 else None
            return batch[0].to(device), batch[1].to(device).long(), mask
        raise TypeError(
            f"Baseline training requires (data, label) batches. Got {type(batch)}. "
            "Set ``period: test`` on train_dataset in the baseline config."
        )

    def train(self) -> None:
        last_ckpt = self.results_folder / "checkpoint-last.pt"
        if last_ckpt.exists():
            self.load("last")
            print(f"[baseline] Resumed from step {self.step}")

        it = self._iter_batches()
        tic = time.time()
        with tqdm(initial=self.step, total=self.train_num_steps) as pbar:
            while self.step < self.train_num_steps:
                batch = next(it)
                data, labels, obs_mask = self._unpack_batch(batch, self.device)

                # Only models declaring `wants_obs_mask` receive it, so every
                # other baseline keeps its original training_step signature.
                if obs_mask is not None and getattr(self.model, "wants_obs_mask", False):
                    losses = self.model.training_step(
                        data, labels, self.optimizers, self.step, obs_mask=obs_mask
                    )
                else:
                    losses = self.model.training_step(
                        data, labels, self.optimizers, self.step
                    )
                self.step += 1

                if self.step % self.save_cycle == 0:
                    self.save(self.step // self.save_cycle)
                    self.save("last")

                if self.logger is not None and self.step % 100 == 0:
                    for k, v in losses.items():
                        self.logger.add_scalar(
                            tag=f"train/{k}", scalar_value=v, global_step=self.step
                        )
                pbar.set_postfix(losses)
                pbar.update(1)

        self.save("last")
        if self.logger is not None:
            self.logger.log_info(f"[baseline] Training done, time={time.time()-tic:.1f}s")

    # ------------------------------------------------------------------
    # Sampling & set conversion
    # ------------------------------------------------------------------
    def _resolve_samples_per_class(self) -> Dict[int, int]:
        sampling_cfg = self.config.get("sampling", {})
        explicit = sampling_cfg.get("n_samples_per_class")
        if explicit is not None:
            return {int(k): int(v) for k, v in explicit.items()}

        labels = np.asarray(self.dataset.labels)
        classes, counts = np.unique(labels, return_counts=True)
        total = sampling_cfg.get("n_samples_total")
        if total is not None:
            probs = counts / counts.sum()
            per_class = np.floor(probs * int(total)).astype(np.int64)
            # Distribute leftovers to largest class
            leftover = int(total) - int(per_class.sum())
            if leftover > 0:
                per_class[np.argmax(counts)] += leftover
            return {int(c): int(n) for c, n in zip(classes, per_class)}

        return {int(c): int(n) for c, n in zip(classes, counts)}

    def sample(self, milestone: str | int = "last") -> None:
        self.load(milestone)
        self.model.eval()

        n_per_class = self._resolve_samples_per_class()
        if self.logger is not None:
            self.logger.log_info(f"[baseline] Sampling n_per_class={n_per_class}")

        sampling_cfg = self.config.get("sampling", {})
        sample_kwargs = {}
        if "sample_batch_size" in sampling_cfg:
            sample_kwargs["sample_batch_size"] = int(sampling_cfg["sample_batch_size"])
        if "ddim_steps" in sampling_cfg:
            sample_kwargs["ddim_steps"] = int(sampling_cfg["ddim_steps"])
        base_dir = os.path.join(self.args.save_dir, "samples")
        os.makedirs(base_dir, exist_ok=True)
        # Include seed to avoid race conditions when multiple seeds sample the
        # same model/dataset in parallel into the shared samples/ directory.
        partial_path = os.path.join(
            base_dir, f"_{self.args.name}_sample_partial_seed{self.args.seed}.pt"
        )
        sample_kwargs["partial_save_path"] = partial_path

        import inspect
        model_sample_params = inspect.signature(self.model.sample).parameters
        sample_kwargs = {k: v for k, v in sample_kwargs.items() if k in model_sample_params}

        fake_grid, fake_labels = self.model.sample(n_per_class, self.device, **sample_kwargs)
        fake_grid_np = fake_grid.detach().cpu().numpy().astype(np.float32)
        # Sanitize NaN/Inf produced by unstable baselines (e.g., TimeVAE with
        # over-trained KL collapse): replace NaN with 0, Inf with bounded extremes.
        # Follow with z-space clip so eval downstream gets sane values.
        fake_grid_np = np.nan_to_num(fake_grid_np, nan=0.0, posinf=1.0, neginf=-1.0)
        fake_labels_np = fake_labels.detach().cpu().numpy().astype(np.int64)

        fake_grid_raw = self.dataset.unnormalize(fake_grid_np).astype(np.float32)
        T = getattr(self.dataset, "window", fake_grid_raw.shape[1])
        if T >= 60 and T % 60 == 0:
            fake_grid_1min = fake_grid_raw
            fake_grid_1hour = fake_grid_raw[:, ::60, :]
        else:
            fake_grid_1hour = fake_grid_raw
            fake_grid_1min = np.repeat(fake_grid_raw, 60, axis=1)

        # Convert grid -> set. A model that generates its own observation mask
        # (TFM) is eventized with it, like real data. Otherwise fall back to
        # change detection. For native-hour baselines (T=48), expand the
        # normalized grid before eventization so set times live on the same
        # minute-index support as the saved 1min grid.
        fake_obs_mask = getattr(self.model, "last_sample_obs_mask", None)
        if fake_obs_mask is not None:
            ev = eventize_grid_with_mask(fake_grid_np, fake_obs_mask.numpy(), max_events=512)
        else:
            if T < 60:
                fake_grid_for_set = np.repeat(fake_grid_np, 60, axis=1)
                real_train_norm = np.repeat(self.dataset.samples.astype(np.float32), 60, axis=1)
            else:
                fake_grid_for_set = fake_grid_np
                real_train_norm = self.dataset.samples.astype(np.float32)
            thresholds = derive_change_thresholds(real_train_norm, change_quantile=0.10, change_eps=1e-6)
            ev = eventize_dense_grid_by_change(fake_grid_for_set, thresholds, max_events=512)

        # Pack into (B, N, 3) [value, feat_id, time] — same layout solver.py uses.
        B, N = ev["values"].shape
        set_norm = np.zeros((B, N, 3), dtype=np.float32)
        set_norm[:, :, 0] = ev["values"]
        set_norm[:, :, 1] = ev["types"].astype(np.float32)
        set_norm[:, :, 2] = ev["times"]
        # Padded rows stay all-zero; aug_eval's _set_array_to_dict derives mask via
        # ``np.any(set_arr != 0, axis=-1)``, so this is consistent.

        base_dir = os.path.join(self.args.save_dir, "samples")
        os.makedirs(base_dir, exist_ok=True)
        seed_tag = f"_seed{int(self.args.seed)}"
        grid_path = os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}.npy")
        grid_1min_path = os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}_1min.npy")
        grid_1hour_path = os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}_1hour.npy")
        set_path = os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}_set_norm.npy")
        labels_path = os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}_labels.npy")
        np.save(grid_path, fake_grid_1min)
        np.save(grid_1min_path, fake_grid_1min)
        np.save(grid_1hour_path, fake_grid_1hour)
        np.save(set_path, set_norm)
        np.save(labels_path, fake_labels_np)

        if self.logger is not None:
            self.logger.log_info(
                f"[baseline] Saved {grid_1min_path} shape={fake_grid_1min.shape}, "
                f"{set_path} shape={set_norm.shape}, and {labels_path} shape={fake_labels_np.shape}"
            )
        self.model.train()
