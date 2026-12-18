"""Main-pipeline adapter for native event and real-pattern value generators.

Internal methods use main's unchanged Trainer directly. External baselines use
an additive native-policy loop over the exact dataloader supplied by main.
Sampling retains event masks and an explicit time coordinate convention; values
equal to zero must never decide whether an observation exists.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from ema_pytorch import EMA
from tqdm.auto import tqdm

from utils.io_utils import instantiate_from_config
from utils.native_training import TrainingPolicy, training_contract
from utils.numerical_stability import clip_grad_norm_fp64_
from utils.solver import Trainer, build_grad_scaler, cycle, pad_and_concat_set_batches


def events_to_metric_set(events, mask, window):
    """All imported samplers use sample-std standardized grid indices."""
    events, mask = np.asarray(events), np.asarray(mask, dtype=bool)
    if events.shape[:2] != mask.shape:
        raise ValueError("Event mask shape does not match samples")
    grid = np.arange(window, dtype=np.float64)
    indices = np.rint(events[..., 2] * grid.std(ddof=1) + grid.mean())
    indices = indices.clip(0, window - 1).astype(np.int64)
    return dict(values=events[..., 0].astype(np.float32),
                types=np.rint(events[..., 1]).astype(np.int64),
                times=(indices / (window - 1)).astype(np.float32),
                time_index=indices, mask=mask, counts=mask.sum(1))


def events_to_grid(events, mask, window, feature_size):
    """Project explicit events, averaging duplicate (time, feature) values.

    Padded coordinates are never inspected. In particular an observed zero
    remains observed even if all three stored coordinates are zero.
    """
    events = np.asarray(events)
    mask = np.asarray(mask, dtype=bool)
    if events.ndim != 3 or events.shape[-1] != 3 or events.shape[:2] != mask.shape:
        raise ValueError("Expected events [B, N, 3] and matching explicit mask")
    if window < 2 or feature_size < 1:
        raise ValueError("Invalid event coordinate dimensions")
    grid = np.zeros((len(events), window, feature_size), dtype=np.float32)
    counts = np.zeros(grid.shape, dtype=np.int32)
    ticks = np.arange(window, dtype=np.float64)
    for patient, (rows, live) in enumerate(zip(events, mask)):
        rows = rows[live]
        if not np.isfinite(rows).all():
            raise FloatingPointError("Non-finite observed event")
        features = np.rint(rows[:, 1]).astype(np.int64)
        if (np.any(features < 0) or np.any(features >= feature_size) or
                not np.allclose(features, rows[:, 1], atol=1e-5, rtol=0)):
            raise ValueError("Event feature identifiers are outside the configured support")
        times = np.rint(rows[:, 2].astype(np.float64) * ticks.std(ddof=1) + ticks.mean())
        times = times.clip(0, window - 1).astype(np.int64)
        np.add.at(grid[patient], (times, features), rows[:, 0])
        np.add.at(counts[patient], (times, features), 1)
    observed = counts > 0
    np.divide(grid, counts, out=grid, where=observed)
    return grid, observed


def project_observations(values, observed, max_occasions, max_events):
    """One canonical M/N policy for real data, fake events, and metric training."""
    from models.baselines.irregular_vae import gather_occasions
    from models.occasion_joint import occasions_to_sparse

    batches, masks = [], []
    for offset in range(0, len(values), 32):
        x = torch.as_tensor(values[offset:offset + 32], dtype=torch.float32)
        obs = torch.as_tensor(observed[offset:offset + 32], dtype=torch.bool)
        val, tau, panel, valid = gather_occasions(x, obs, max_occasions, max_events=max_events)
        events, event_mask = occasions_to_sparse(tau, panel, valid, x.shape[1], max_events, val)
        batches.append(events.numpy())
        masks.append(event_mask.numpy()[..., None])
    if not batches:
        raise ValueError("Cannot evaluate an empty sample collection")
    return pad_and_concat_set_batches(batches), pad_and_concat_set_batches(masks)[..., 0].astype(bool)


def read_observed_rows(dataset, indices):
    """Read only selected normalized records; never materialize an entire split."""
    values, masks = [], []
    for index in indices:
        row = dataset[int(index)]
        if not isinstance(row, (tuple, list)) or len(row) < 2:
            raise ValueError("Evaluation dataset must return values and an explicit mask")
        x = np.asarray(row[0], dtype=np.float32)
        mask = np.asarray(row[-1], dtype=bool)
        if x.ndim != 2 or mask.shape != x.shape:
            raise ValueError("Dataset row must contain [time, feature] values and mask")
        values.append(x)
        masks.append(mask)
    if not values:
        raise ValueError("Evaluation indices must not be empty")
    return np.stack(values), np.stack(masks)


def read_pattern_masks(dataset, indices):
    """Conditional sampling may read masks only, never held-out value rows."""
    if hasattr(dataset, "get_masks"):
        return dataset.get_masks(indices)
    # Compatibility with canonical loaders and mask-only test doubles.
    return np.asarray(dataset.obs_mask[indices], dtype=bool)


def values_in_training_space(values, observed, source_dataset, train_dataset):
    """Map split-specific loader z-scores into the model's training space.

    This is main's existing evaluation scaler round-trip, applied only at the
    evaluator boundary. Training loaders and conditional sampling are untouched.
    """
    source = getattr(source_dataset, "scaler", None)
    target = getattr(train_dataset, "scaler", None)
    if source is None and target is None:
        return np.asarray(values, dtype=np.float32)
    if source is None or target is None:
        raise ValueError("Both evaluation and training datasets must expose their scalers")
    shape = values.shape
    raw = source.inverse_transform(np.asarray(values).reshape(-1, shape[-1]))
    normalized = target.transform(raw).reshape(shape)
    return np.where(observed, normalized, 0).astype(np.float32)


class IrregularTrainer(Trainer):
    def __init__(self, config, args, model, dataloader, logger=None):
        if not getattr(dataloader["dataset"], "return_mask", False):
            raise ValueError("Irregular models require an explicit observation mask")
        self.native_policy = "training_policy" in config["solver"]
        if not self.native_policy:
            # Pattern->Value and Joint-All keep main's optimizer, scheduler,
            # EMA, batch stream, accumulation, and checkpoint behavior exactly.
            super().__init__(config, args, model, dataloader, logger)
            return
        self.model, self.dataset = model, dataloader["dataset"]
        self.dataloader = dataloader["dataloader"]
        if not len(self.dataloader):
            raise ValueError("Dataloader has zero length; check dataset configuration")
        self.device = next(model.parameters()).device
        self.args, self.config, self.logger = args, config, logger
        solver = config["solver"]
        self.gradient_accumulate_every = int(solver["gradient_accumulate_every"])
        self.steps_per_epoch = len(self.dataloader)
        if self.gradient_accumulate_every < 1:
            raise ValueError("gradient_accumulate_every must be positive")
        # Same budget rule as main's Trainer: explicit max_steps, else
        # max_epochs passes over the supplied loader.
        if solver.get("max_steps") is not None:
            self.train_num_steps = int(solver["max_steps"])
        elif solver.get("max_epochs") is not None:
            self.train_num_steps = int(solver["max_epochs"]) * self.steps_per_epoch
        else:
            raise ValueError("solver.max_epochs or solver.max_steps must be specified.")
        self.policy = TrainingPolicy(model, config, len(self.dataset), horizon=self.train_num_steps)
        self.training_contract = training_contract(config, self.dataset)
        if hasattr(args, "seed"):
            self.training_contract["seed"] = int(args.seed)
        self.opt = self.policy.optimizer
        weights = self.policy.spec["weights"]
        if weights not in {"raw", "ema"}:
            raise ValueError("Native training weights must be raw or ema")
        ema = solver.get("ema", {})
        self.ema = (EMA(model, beta=ema.get("decay", .995),
                        update_every=ema.get("update_interval", 10)).to(self.device)
                    if weights == "ema" else None)
        self.use_amp = bool(solver.get("use_amp", False))
        self.amp_dtype = (torch.bfloat16 if str(solver.get("amp_dtype", "fp16")).lower()
                          in {"bf16", "bfloat16"} else torch.float16)
        self.scaler = build_grad_scaler(enabled=(self.use_amp and self.device.type == "cuda"
                                                 and self.amp_dtype == torch.float16))
        self.clip_grad = self.policy.spec.get("clip_grad_norm")
        checkpoint = solver.get("checkpoint", {})
        self.save_cycle = max(1, int(checkpoint.get("interval_steps",
                            checkpoint.get("interval_epochs", 1) * self.steps_per_epoch)))
        self.results_folder = Path(args.save_dir) / "checkpoints"
        self.results_folder.mkdir(parents=True, exist_ok=True)
        self.step, self.milestone = 0, 0
        # Use the supplied loader verbatim: never rebuild/rebatch/reweight it.
        self.dl = cycle(self.dataloader)

    def save(self, milestone, verbose=False):
        if not self.native_policy:
            return super().save(milestone, verbose=verbose)
        state = {"step": self.step, "model": self.model.state_dict(),
                 "opt": self.opt.state_dict(),
                 "ema": None if self.ema is None else self.ema.state_dict(),
                 "scaler": self.scaler.state_dict(),
                 "training_contract": self.training_contract}
        path = self.results_folder / f"checkpoint-{milestone}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    def load(self, milestone, verbose=False, restore_training_state=False):
        if not self.native_policy:
            return super().load(milestone, verbose=verbose,
                                restore_training_state=restore_training_state)
        path = self.results_folder / f"checkpoint-{milestone}.pt"
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state.get("training_contract") != self.training_contract:
            raise ValueError("Checkpoint model/data/training policy differs from this run; use a new output directory")
        self.model.load_state_dict(state["model"], strict=True)
        self.opt.load_state_dict(state["opt"])
        if self.ema is not None:
            if state.get("ema") is None:
                raise ValueError("EMA checkpoint is required by this training policy")
            self.ema.load_state_dict(state["ema"])
        if state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        self.step = int(state["step"])
        self.milestone = self.step // self.save_cycle

    def train(self):
        if not self.native_policy:
            return super().train()
        if (self.results_folder / "checkpoint-last.pt").exists():
            self.load("last")
        with tqdm(initial=self.step, total=self.train_num_steps) as progress:
            while self.step < self.train_num_steps:
                self.model.train()
                kwargs = self.policy.before_step(self.step)
                self.opt.zero_grad(set_to_none=True)
                total = 0.
                for _ in range(self.gradient_accumulate_every):
                    batch = next(self.dl)
                    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                        raise ValueError("Native models require values and an explicit observation mask")
                    x, obs_mask = batch[0].to(self.device), batch[-1].to(self.device)
                    model_kwargs = dict(kwargs, obs_mask=obs_mask)
                    if len(batch) > 2:
                        model_kwargs["condition"] = batch[1].to(self.device)
                    with torch.autocast(self.device.type, dtype=self.amp_dtype,
                                        enabled=self.use_amp and self.device.type == "cuda"):
                        loss = self.model(x, target=x, **model_kwargs)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite training loss at step {self.step}")
                    loss = loss / self.gradient_accumulate_every
                    self.scaler.scale(loss).backward()
                    total += float(loss.detach())
                self.scaler.unscale_(self.opt)
                if self.clip_grad is not None:
                    clip = (clip_grad_norm_fp64_ if getattr(self.model, 'stable_grad_clip', False)
                            else torch.nn.utils.clip_grad_norm_)
                    clip(self.model.parameters(), self.clip_grad, error_if_nonfinite=True)
                elif any(p.grad is not None and not torch.isfinite(p.grad).all()
                         for p in self.model.parameters()):
                    raise FloatingPointError(f"Nonfinite training gradient at step {self.step}")
                self.scaler.step(self.opt)
                self.scaler.update()
                self.step += 1
                if self.ema is not None:
                    self.ema.update()
                if self.step % self.save_cycle == 0:
                    self.milestone += 1
                    self.save(self.milestone)
                    self.save("last")
                if self.logger is not None and self.step % 100 == 0:
                    self.logger.add_scalar(tag="train/loss", scalar_value=total, global_step=self.step)
                progress.set_postfix(loss=f"{total:.6f}")
                progress.update(1)
        self.save("last")

    def _test_dataset(self):
        cfg = copy.deepcopy(self.config["dataloader"]["test_dataset"])
        cfg["params"]["output_dir"] = self.args.save_dir
        return instantiate_from_config(cfg)

    def _sample_path(self):
        return Path(self.args.save_dir) / "samples" / (
            f"generated_{self.args.name}_seed{self.args.seed}_events.npz")

    @torch.no_grad()
    def sample(self, milestone="last"):
        from models.baselines.irregular_vae import gather_occasions
        from models.occasion_joint import occasions_to_sparse

        self.load(milestone)
        model = self.ema.ema_model if self.ema is not None else self.model
        model.eval()
        cfg = self.config.get("sampling", {})
        mode = cfg.get("mode", "full_joint")
        if mode not in {"full_joint", "value_given_pattern"}:
            raise ValueError(f"Unknown sampling mode: {mode}")
        batch_size = int(cfg.get("sample_batch_size", self.config["dataloader"]["sample_size"]))
        steps = int(cfg.get("sampling_steps", 100))
        # Irregular models always generate exactly one sample per held-out test
        # record, so every baseline is evaluated on the same sample count as
        # the test split. `sampling.n_samples_total` is deliberately ignored.
        test = self._test_dataset()
        total = len(test)
        if "n_samples_total" in cfg:
            print(f"sampling.n_samples_total={cfg['n_samples_total']} is ignored; "
                  f"generating len(test)={total} samples")
        if min(batch_size, total) < 1:
            raise ValueError("Sampling sizes must be positive")
        tfm = getattr(model, "tfm", None) if mode == "full_joint" else model
        requested_inner_steps = cfg.get("inner_steps")
        if requested_inner_steps is not None:
            if tfm is None or not hasattr(tfm, "inner_steps"):
                raise ValueError("sampling.inner_steps is supported only for TFM value sampling")
            requested_inner_steps = int(requested_inner_steps)
            if requested_inner_steps < 1:
                raise ValueError("sampling.inner_steps must be positive")
        reported_inner_steps = (requested_inner_steps if requested_inner_steps is not None
                                else getattr(tfm, "inner_steps", -1))
        conditional = mode == "value_given_pattern"
        selected = np.empty(0, dtype=np.int64)
        if conditional:
            selected = np.random.default_rng(self.args.seed).choice(len(test), total, replace=False)
        batches, masks = [], []
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        for offset in range(0, total, batch_size):
            size = min(batch_size, total - offset)
            if not conditional:
                if requested_inner_steps is None:
                    details = model.sample(size, sampling_steps=steps, return_details=True)
                else:
                    previous_inner_steps = tfm.inner_steps
                    try:
                        tfm.inner_steps = requested_inner_steps
                        details = model.sample(size, sampling_steps=steps, return_details=True)
                    finally:
                        tfm.inner_steps = previous_inner_steps
                if details.get("has_values") is False:
                    raise ValueError("A pattern-only model cannot be evaluated as a full generator")
                events, mask = details["events"], details["event_mask"]
            else:
                # Only test timestamps/masks enter the model; test values are
                # deliberately not passed to a posterior encoder or context.
                observed = torch.as_tensor(read_pattern_masks(test, selected[offset:offset + size]),
                                           device=self.device, dtype=torch.bool)
                zeros = torch.zeros(observed.shape, device=self.device)
                _, tau, panel, valid = gather_occasions(
                    zeros, observed, model.max_occasions, max_events=model.max_events)
                value_kwargs = {}
                if requested_inner_steps is not None:
                    value_kwargs["inner_steps"] = requested_inner_steps
                values = model.sample_values(tau, panel, valid, **value_kwargs)
                events, mask = occasions_to_sparse(
                    tau, panel, valid, model.seq_length, model.max_events, values)
            if not torch.isfinite(events[mask]).all():
                raise FloatingPointError("Generated observations contain NaN or infinity")
            batches.append(events.cpu().numpy())
            masks.append(mask.cpu().numpy()[..., None])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        events = pad_and_concat_set_batches(batches)
        mask = pad_and_concat_set_batches(masks)[..., 0].astype(bool)
        path = self._sample_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, events=events, event_mask=mask,
                            time_convention="standardized_index_ddof1",
                            window=model.seq_length, feature_size=model.feature_size,
                            mode=mode, test_indices=selected,
                            sampling_seconds=elapsed, checkpoint_step=self.step,
                            sampling_steps=steps,
                            tfm_inner_steps=reported_inner_steps)
        print(f"Saved {total} {mode} samples to {path} ({elapsed:.2f}s)")
        return path

    def evaluate(self):
        """Run main's existing set suite directly on normalized native events.

        This adapter does not rename the legacy suite as the paper's final six
        metrics. It avoids the dense-grid re-normalization/change-detection path.
        """
        from utils.set_metrics import evaluate_set_metrics

        path = Path(self.args.fake_data_path) if self.args.fake_data_path else self._sample_path()
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["time_convention"]) != "standardized_index_ddof1":
                raise ValueError("Unexpected sample time convention")
            if (int(saved["window"]) != self.model.seq_length or
                    int(saved["feature_size"]) != self.model.feature_size):
                raise ValueError("Generated data dimensions do not match the evaluation config")
            mode = str(saved["mode"])
            events, mask = saved["events"], saved["event_mask"]
            indices = saved["test_indices"]
        test = self._test_dataset()
        count = min(len(events), len(test), int(self.args.max_eval_samples))
        if count < 1:
            raise ValueError("No samples available for evaluation")
        if mode == "full_joint":
            indices = np.random.default_rng(self.args.seed).choice(len(test), count, replace=False)
        elif mode != "value_given_pattern":
            raise ValueError(f"Unknown sampling mode: {mode}")
        elif len(indices) != len(events):
            raise ValueError("Conditional samples must retain their corresponding test indices")
        indices = indices[:count]
        if np.asarray(indices).dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(test)):
            raise ValueError("Saved test indices are invalid for the requested test split")
        window, features = self.model.seq_length, self.model.feature_size
        real_grid, real_observed = read_observed_rows(test, indices)
        real_grid = values_in_training_space(real_grid, real_observed, test, self.dataset)
        real_events, real_mask = project_observations(
            real_grid, real_observed, self.model.max_occasions, self.model.max_events)
        # AR generators may emit more distinct occasions or duplicate cells.
        # Decode and apply exactly the same M/N policy as the reference side.
        fake_grid, fake_observed = events_to_grid(events[:count], mask[:count], window, features)
        fake_events, fake_mask = project_observations(
            fake_grid, fake_observed, self.model.max_occasions, self.model.max_events)
        real = events_to_metric_set(real_events, real_mask, window)
        fake = events_to_metric_set(fake_events, fake_mask, window)
        # Bound train materialization *before* touching dataset rows/properties.
        train_count = min(len(self.dataset), int(self.args.set_metric_max_train_samples))
        train_indices = np.random.default_rng(self.args.seed + 7).choice(
            len(self.dataset), train_count, replace=False)
        train_grid, train_observed = read_observed_rows(self.dataset, train_indices)
        train_events, train_mask = project_observations(
            train_grid, train_observed, self.model.max_occasions, self.model.max_events)
        train_grid, train_observed = events_to_grid(train_events, train_mask, window, features)
        results = evaluate_set_metrics(
            train_grid=train_grid, real_grid=real_grid,
            fake_grid=fake_grid, device=self.device, seed=self.args.seed,
            real_event_set=real, fake_event_set=fake,
            train_obs_mask=train_observed, max_events=self.model.max_events,
            max_eval_samples=count, batch_size=self.args.set_metric_batch_size,
            encoder_dim=self.args.set_metric_encoder_dim,
            classifier_steps=self.args.set_metric_classifier_steps,
            classifier_epochs=getattr(self.args, "set_metric_classifier_epochs", None),
            metric_epochs=getattr(self.args, "set_metric_epochs", None),
            predictor_steps=self.args.set_metric_predictor_steps,
            contrastive_steps=self.args.set_metric_contrastive_steps,
            max_train_samples=train_count,
            min_support=getattr(self.args, "set_metric_min_support", 32),
            set_corr_kernel_bandwidth=getattr(self.args, "set_metric_set_corr_kernel_bandwidth", 0.05),
            coob_time_bin_size=self.args.set_metric_coob_time_bin_size)
        output = Path(self.args.save_dir) / "logs" / f"native_{mode}_metrics_seed{self.args.seed}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(mode=mode, metrics=results), indent=2) + "\n")
        print(f"Saved {mode} evaluation to {output}")
        return results
