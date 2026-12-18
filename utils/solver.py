import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../"))
import json
import time
from pathlib import Path
from tqdm.auto import tqdm

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam
from ema_pytorch import EMA

from utils.io_utils import instantiate_from_config, get_model_parameters_info

try:
    from torch.amp import GradScaler as TorchGradScaler
    from torch.amp import autocast as torch_autocast

    _TORCH_AMP_USES_DEVICE_TYPE = True
except ImportError:
    from torch.cuda.amp import GradScaler as TorchGradScaler
    from torch.cuda.amp import autocast as torch_autocast

    _TORCH_AMP_USES_DEVICE_TYPE = False


def cycle(dl):
    while True:
        for data in dl:
            yield data


def build_grad_scaler(*, enabled: bool):
    if _TORCH_AMP_USES_DEVICE_TYPE:
        return TorchGradScaler("cuda", enabled=enabled)
    return TorchGradScaler(enabled=enabled)


def cuda_autocast(*, enabled: bool, dtype):
    if _TORCH_AMP_USES_DEVICE_TYPE:
        return torch_autocast(device_type="cuda", enabled=enabled, dtype=dtype)
    return torch_autocast(enabled=enabled, dtype=dtype)


def quantize_time_axis(
    samples: np.ndarray,
    base_interval: float,
    bin_size: float,
) -> np.ndarray:
    """
    Quantize along the time axis using real-valued time intervals.

    Args:
        samples:
            Array of shape (B, T, F).
        base_interval:
            Physical interval between adjacent time indices in `samples`
            (e.g., 1.0 for 1-minute resolution).
        bin_size:
            Target bin size in the same units as `base_interval`
            (e.g., 60.0 for 1-hour bins if base_interval=1.0 minute).

    Returns:
        Quantized array of shape (B, T_q, F), where T_q is the number
        of non-negative bins that contain at least one original time index.
        Aggregation is by simple mean over all points that fall into each bin.
    """
    if samples.ndim != 3:
        raise ValueError(f"Expected samples with shape (B, T, F), got {samples.shape}")

    B, T, F = samples.shape

    # Real-valued times for each index
    t = np.arange(T, dtype=np.float64) * float(base_interval)
    bin_idx = np.floor(t / float(bin_size)).astype(int)

    # Consider only non-negative bins
    valid_mask = bin_idx >= 0
    if not valid_mask.any():
        raise ValueError("No valid time indices after applying offset/bin_size.")

    max_bin = bin_idx[valid_mask].max()
    T_q = int(max_bin) + 1

    quantized = np.zeros((B, T_q, F), dtype=samples.dtype)
    counts = np.zeros(T_q, dtype=np.int64)

    for t_idx in range(T):
        b = bin_idx[t_idx]
        if b < 0 or b >= T_q:
            continue
        quantized[:, b, :] += samples[:, t_idx, :]
        counts[b] += 1

    # Avoid division by zero; bins with zero count remain zero
    for b in range(T_q):
        if counts[b] > 0:
            quantized[:, b, :] /= counts[b]

    return quantized


def set_to_grid_mean_ffill(
    set_samples: np.ndarray,
    window: int,
    var_num: int,
    *,
    time_is_standardized_index: bool = True,
    do_ffill: bool = True,
    event_mask: np.ndarray | None = None,
    return_mask: bool = False,
) -> np.ndarray:
    """
    Convert set representation (B, N, 3) = [value, feature_id, time] into a dense grid (B, T, F).

    - **Duplicates** at the same (t, f) are averaged (sum/count), matching the logic in
      `hierarchical_rectified_flow_enhanced.py` (sum_grid/count_grid).
    - **time**:
        - If `time_is_standardized_index=True`, interpret `time` as standardized index:
          time = (t_idx - mean(arange(T))) / std(arange(T)).
          We invert it with: t_idx = round(time * std + mean).
        - Otherwise, interpret `time` as normalized in [0, 1] and map with:
          t_idx = round(time * (T-1)).
    - **Forward fill** (optional): per (batch, feature) along time, NaNs forward-filled then NaNs -> 0.
    """
    if set_samples.ndim != 3 or set_samples.shape[-1] != 3:
        raise ValueError(
            f"Expected set_samples with shape (B, N, 3), got {set_samples.shape}"
        )

    B, N, _ = set_samples.shape
    T, F = int(window), int(var_num)

    vals = set_samples[:, :, 0]
    fids = set_samples[:, :, 1]
    times = set_samples[:, :, 2]

    if event_mask is not None:
        valid = np.asarray(event_mask, dtype=bool)
        if valid.shape != (B, N):
            raise ValueError(f"event_mask shape {valid.shape} does not match set {(B, N)}")
    else:
        # legacy fallback: an all-zero row is padding
        valid = np.any(set_samples != 0, axis=-1)
    if not valid.any():
        empty = np.zeros((B, T, F), dtype=set_samples.dtype)
        return (empty, np.zeros((B, T, F), dtype=bool)) if return_mask else empty

    # feature indices
    f_idx = np.clip(np.round(fids).astype(np.int64), 0, F - 1)

    # time indices
    if time_is_standardized_index:
        t_range = np.arange(T, dtype=np.float64)
        t_mean = t_range.mean()
        t_std = t_range.std() + 1e-8
        unnorm_time = times.astype(np.float64) * t_std + t_mean
        t_idx = np.clip(np.round(unnorm_time).astype(np.int64), 0, T - 1)
    else:
        t_idx = np.clip(
            np.round(times.astype(np.float64) * (T - 1)).astype(np.int64), 0, T - 1
        )

    # flatten indices for sum/count accumulation
    b_idx = np.broadcast_to(np.arange(B)[:, None], (B, N))[valid]
    t_idx_v = t_idx[valid]
    f_idx_v = f_idx[valid]
    v_vals = vals[valid]

    flat = (b_idx * (T * F) + t_idx_v * F + f_idx_v).astype(np.int64)
    sum_flat = np.zeros(B * T * F, dtype=np.float64)
    cnt_flat = np.zeros(B * T * F, dtype=np.float64)
    np.add.at(sum_flat, flat, v_vals.astype(np.float64))
    np.add.at(cnt_flat, flat, 1.0)

    sum_grid = sum_flat.reshape(B, T, F)
    cnt_grid = cnt_flat.reshape(B, T, F)

    grid = np.full((B, T, F), np.nan, dtype=np.float64)
    has = cnt_grid > 0
    grid[has] = sum_grid[has] / cnt_grid[has]

    if do_ffill:
        # Forward fill along time per (B,F)
        x = grid.transpose(0, 2, 1).reshape(-1, T)  # (B*F, T)
        mask = ~np.isnan(x)
        idx = np.where(mask, np.arange(T), 0)
        idx = np.maximum.accumulate(idx, axis=1)
        rows = np.arange(x.shape[0])[:, None]
        x_ffill = x[rows, idx]
        x_ffill = np.nan_to_num(x_ffill, nan=0.0)
        grid = x_ffill.reshape(B, F, T).transpose(0, 2, 1)
    else:
        grid = np.nan_to_num(grid, nan=0.0)

    grid = grid.astype(set_samples.dtype, copy=False)
    return (grid, has) if return_mask else grid


def pad_and_concat_set_batches(set_batches: list[np.ndarray]) -> np.ndarray:
    """
    Pad variable-length set batches (B, N_i, C) to (sum_B, max_N, C) with zeros, then concat.
    Assumes last dim C is consistent across batches.
    """
    if len(set_batches) == 0:
        raise ValueError("set_batches is empty")

    # Validate and get shapes
    Cs = {b.shape[2] for b in set_batches if b.ndim == 3}
    if len(Cs) != 1:
        raise ValueError(f"Inconsistent set channel dims across batches: {sorted(Cs)}")
    C = next(iter(Cs))

    max_N = max(b.shape[1] for b in set_batches)
    total_B = sum(b.shape[0] for b in set_batches)

    out = np.zeros((total_B, max_N, C), dtype=set_batches[0].dtype)
    pos = 0
    for b in set_batches:
        if b.ndim != 3 or b.shape[2] != C:
            raise ValueError(f"Expected (B,N,{C}) batch, got {b.shape}")
        B_i, N_i, _ = b.shape
        out[pos : pos + B_i, :N_i, :] = b
        pos += B_i
    return out


def unnormalize_set_values(
    set_samples: np.ndarray,
    *,
    scaler,
    var_num: int,
    event_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Inverse-transform ONLY the value channel of set samples (B, N, 3) using a per-feature scaler.

    Assumes `scaler` is compatible with sklearn StandardScaler interface:
      - scaler.mean_: (F,)
      - scaler.scale_: (F,)  (std)

    set_samples[..., 0] is treated as normalized value.
    set_samples[..., 1] is feature id (float/int), used to pick mean/std.
    Padding rows (all zeros) are left as zeros.
    """
    if set_samples.ndim != 3 or set_samples.shape[-1] != 3:
        raise ValueError(
            f"Expected set_samples with shape (B, N, 3), got {set_samples.shape}"
        )
    if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
        raise ValueError("scaler must have mean_ and scale_ attributes")

    mean = np.asarray(scaler.mean_, dtype=np.float64)
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    if mean.shape[0] != var_num or scale.shape[0] != var_num:
        raise ValueError(f"scaler dimensions do not match var_num={var_num}")

    out = set_samples.copy()
    if event_mask is not None:
        valid = np.asarray(event_mask, dtype=bool)  # (B, N)
    else:
        valid = np.any(out != 0, axis=-1)  # legacy fallback: all-zero row = padding
    if not valid.any():
        return out

    f_idx = np.clip(np.round(out[:, :, 1]).astype(np.int64), 0, var_num - 1)
    vals = out[:, :, 0].astype(np.float64)

    # Only unnormalize valid events; keep padded rows as zeros.
    rows, cols = np.where(valid)
    f = f_idx[rows, cols]
    vals_unnorm = vals[rows, cols] * scale[f] + mean[f]
    out[rows, cols, 0] = vals_unnorm.astype(out.dtype, copy=False)
    return out


class Trainer(object):
    def __init__(self, config, args, model, dataloader, logger=None):
        super().__init__()
        self.model = model
        self.device = next(self.model.parameters()).device
        self.dataloader = dataloader["dataloader"]
        self.dataset = dataloader.get("dataset", None)
        if len(self.dataloader) == 0:
            raise ValueError("Dataloader has zero length; check dataset configuration.")
        self.steps_per_epoch = len(self.dataloader)

        solver_cfg = config["solver"]

        # Allow either explicit max_steps or epoch-based scheduling
        self.train_num_steps = solver_cfg.get("max_steps")
        if self.train_num_steps is None:
            max_epochs = solver_cfg.get("max_epochs")
            if max_epochs is None:
                raise ValueError(
                    "solver.max_epochs or solver.max_steps must be specified."
                )
            self.train_num_steps = max_epochs * self.steps_per_epoch

        self.gradient_accumulate_every = solver_cfg["gradient_accumulate_every"]

        ckpt_cfg = solver_cfg.get("checkpoint", {})
        self.max_keep_ckpt = ckpt_cfg.get("max_keep", float("inf"))
        self.max_keep_classifier_ckpt = ckpt_cfg.get(
            "max_keep_classifier", float("inf")
        )

        save_interval_steps = ckpt_cfg.get("interval_steps")
        save_interval_epochs = ckpt_cfg.get("interval_epochs")
        if save_interval_steps is not None:
            self.save_cycle = max(1, save_interval_steps)
        elif save_interval_epochs is not None:
            self.save_cycle = max(1, save_interval_epochs * self.steps_per_epoch)
        else:
            self.save_cycle = max(1, solver_cfg.get("save_cycle", self.steps_per_epoch))

        print(f"{self.save_cycle=}")

        self.dl = cycle(self.dataloader)
        self.step = 0
        self.milestone = 0
        self.args, self.config = args, config
        self.logger = logger

        # self.results_folder = Path(solver_cfg["results_folder"] + f"_{model.seq_length}")
        self.results_folder = Path(self.args.save_dir) / "checkpoints"
        os.makedirs(self.results_folder, exist_ok=True)

        start_lr = solver_cfg.get("base_lr", 1.0e-4)
        ema_decay = solver_cfg["ema"]["decay"]
        ema_update_every = solver_cfg["ema"]["update_interval"]

        # solver.param_groups (optional): [{"prefix": "intensity_flow.", "warmup_lr": 0.01}, ...] gives the parameters
        # whose names start with a prefix their own peak LR (the scheduler's warmup_lr becomes a per-group list)
        group_cfg = solver_cfg.get("param_groups") or []
        if group_cfg:
            named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
            special = [[p for n, p in named if n.startswith(g["prefix"])] for g in group_cfg]
            taken = {id(p) for ps in special for p in ps}
            groups = [{"params": [p for _, p in named if id(p) not in taken]}] + [{"params": ps} for ps in special]
            self.opt = Adam(groups, lr=start_lr, betas=[0.9, 0.96])
        else:
            self.opt = Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=start_lr,
                betas=[0.9, 0.96],
            )
        self.ema = EMA(self.model, beta=ema_decay, update_every=ema_update_every).to(
            self.device
        )

        sc_cfg = solver_cfg["scheduler"]
        if group_cfg:
            sc_cfg["params"]["warmup_lr"] = [sc_cfg["params"]["warmup_lr"]] + [g["warmup_lr"] for g in group_cfg]
        sc_cfg["params"]["optimizer"] = self.opt
        self.sch = instantiate_from_config(sc_cfg)
        # Disable AMP by default; can be re-enabled via solver.use_amp: true in config.
        self.use_amp = solver_cfg.get("use_amp", False)
        amp_dtype_str = str(solver_cfg.get("amp_dtype", "fp16")).lower()
        self.amp_dtype = (
            torch.bfloat16 if amp_dtype_str in {"bf16", "bfloat16"} else torch.float16
        )
        # GradScaler is not needed for bf16, but keeping it disabled automatically is safer.
        self.scaler = build_grad_scaler(
            enabled=self.use_amp and self.amp_dtype == torch.float16
        )

        if self.logger is not None:
            self.logger.log_info(str(get_model_parameters_info(self.model)))
        self.log_frequency = 100
        self.checkpoints = self._load_checkpoint_cache(
            "checkpoint-*.pt", self.max_keep_ckpt
        )
        self.classifier_checkpoints = self._load_checkpoint_cache(
            "ckpt_classfier-*.pt", self.max_keep_classifier_ckpt
        )

    def save(self, milestone, verbose=False):
        if self.logger is not None and verbose:
            self.logger.log_info(
                f'Save current model to {str(self.results_folder / f"checkpoint-{milestone}.pt")}'
            )
        data = {
            "step": self.step,
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "opt": self.opt.state_dict(),
            # Full training state so that auto-resume continues the *same* run
            # (LR schedule position, AMP scale, and RNG streams), not a fresh
            # warmup on top of old weights.
            "scheduler": self.sch.state_dict() if self.sch is not None else None,
            "scaler": self.scaler.state_dict(),
            "rng": self._rng_state(),
        }
        ckpt_path = self.results_folder / f"checkpoint-{milestone}.pt"
        torch.save(data, str(ckpt_path))
        # Only add to checkpoints list if it's not the 'last' checkpoint
        if milestone != "last":
            self.checkpoints.append(ckpt_path)
            # self._prune_checkpoints(self.checkpoints, self.max_keep_ckpt)

    def save_classifier(self, milestone, verbose=False):
        if self.logger is not None and verbose:
            self.logger.log_info(
                f'Save current classifer to {str(self.results_folder / f"ckpt_classfier-{milestone}.pt")}'
            )
        data = {
            "step": self.step_classifier,
            "classifier": self.classifier.state_dict(),
        }
        ckpt_path = self.results_folder / f"ckpt_classfier-{milestone}.pt"
        torch.save(data, str(ckpt_path))
        # Only add to checkpoints list if it's not the 'last' checkpoint
        if milestone != "last":
            self.classifier_checkpoints.append(ckpt_path)
            # self._prune_checkpoints(self.classifier_checkpoints, self.max_keep_classifier_ckpt)

    @staticmethod
    def _rng_state():
        import random

        # numpy's MT19937 key is an ndarray; store it as a tensor so the
        # checkpoint stays loadable under torch.load(weights_only=True).
        np_name, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
        return {
            "python": random.getstate(),
            "numpy": (np_name, torch.from_numpy(np_keys.copy()), int(np_pos),
                      int(np_has_gauss), float(np_cached)),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    @staticmethod
    def _restore_rng_state(state):
        import random

        random.setstate(state["python"])
        np_name, np_keys, np_pos, np_has_gauss, np_cached = state["numpy"]
        np.random.set_state((np_name, np_keys.cpu().numpy(), np_pos, np_has_gauss, np_cached))
        torch.set_rng_state(state["torch"].cpu().to(torch.uint8))
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu().to(torch.uint8) for x in state["cuda"]])

    def load(self, milestone, verbose=False, restore_training_state=False):
        """Load a checkpoint.

        ``restore_training_state=True`` additionally restores the LR scheduler,
        GradScaler and RNG streams. Only ``train()`` uses this; ``sample()`` and
        evaluation keep the RNG seeded by ``seed_everything`` instead.
        """
        ckpt_path = self.results_folder / f"checkpoint-{milestone}.pt"

        # Check if checkpoint file exists
        if not ckpt_path.exists():
            # List available checkpoints
            available_ckpts = sorted(
                self.results_folder.glob("checkpoint-*.pt"),
                key=self._extract_milestone,
            )
            available_names = [f.stem.split("-")[-1] for f in available_ckpts]

            error_msg = (
                f"Checkpoint file not found: {ckpt_path}\n"
                f"Available checkpoints: {available_names if available_names else 'None'}\n"
                f"Results folder: {self.results_folder}"
            )
            raise FileNotFoundError(error_msg)

        if self.logger is not None and verbose:
            self.logger.log_info(f"Resume from {str(ckpt_path)}")

        device = self.device
        data = torch.load(str(ckpt_path), map_location=device)
        self._adapt_binary_condition_encoder_state(data)
        self.model.load_state_dict(data["model"])
        self.step = data["step"]
        try:
            self.opt.load_state_dict(data["opt"])
        except ValueError as exc:
            if self.logger is not None:
                self.logger.log_info(f"Skipping optimizer state load: {exc}")
        self.ema.load_state_dict(data["ema"])
        self.milestone = milestone

        if restore_training_state:
            missing = [k for k in ("scheduler", "scaler", "rng") if data.get(k) is None]
            if self.sch is not None and data.get("scheduler") is not None:
                self.sch.load_state_dict(data["scheduler"])
            if data.get("scaler") is not None:
                self.scaler.load_state_dict(data["scaler"])
            if data.get("rng") is not None:
                self._restore_rng_state(data["rng"])
            if missing and self.logger is not None:
                self.logger.log_info(
                    f"Checkpoint {ckpt_path.name} predates full training-state saving; "
                    f"not restored: {missing} (scheduler/scaler restart from their initial state)."
                )

    def _adapt_binary_condition_encoder_state(self, data):
        """Map old scalar binary condition weights to new two-class one-hot weights."""
        target_state = self.model.state_dict()

        def adapt_state_dict(state_dict, prefix=""):
            for key, value in list(state_dict.items()):
                bare_key = key[len(prefix):] if prefix and key.startswith(prefix) else key
                target = target_state.get(bare_key)
                if target is None:
                    continue
                if (
                    bare_key.endswith("condition_encoder.encoder.0.weight")
                    and tuple(value.shape) == (target.shape[0], 1)
                    and tuple(target.shape) == (target.shape[0], 2)
                ):
                    adapted = torch.zeros_like(target, device=value.device)
                    adapted[:, 1] = value[:, 0]
                    state_dict[key] = adapted

        adapt_state_dict(data.get("model", {}))
        ema_state = data.get("ema", {})
        adapt_state_dict(ema_state, prefix="online_model.")
        adapt_state_dict(ema_state, prefix="ema_model.")

    def load_classifier(self, milestone, verbose=False):
        ckpt_path = self.results_folder / f"ckpt_classfier-{milestone}.pt"

        # Check if checkpoint file exists
        if not ckpt_path.exists():
            # List available classifier checkpoints
            available_ckpts = sorted(
                self.results_folder.glob("ckpt_classfier-*.pt"),
                key=self._extract_milestone,
            )
            available_names = [f.stem.split("-")[-1] for f in available_ckpts]

            error_msg = (
                f"Classifier checkpoint file not found: {ckpt_path}\n"
                f"Available classifier checkpoints: {available_names if available_names else 'None'}\n"
                f"Results folder: {self.results_folder}"
            )
            raise FileNotFoundError(error_msg)

        if self.logger is not None and verbose:
            self.logger.log_info(f"Resume from {str(ckpt_path)}")

        device = self.device
        data = torch.load(str(ckpt_path), map_location=device)
        self.classifier.load_state_dict(data["classifier"])
        self.step_classifier = data["step"]
        self.milestone_classifier = milestone

    def train(self):
        device = self.device
        # Resume from checkpoint-last.pt if it exists. Opt out with
        # `solver.auto_resume: false` when a run directory must be retrained
        # from scratch (e.g. after changing the config under the same --name).
        last_ckpt = self.results_folder / "checkpoint-last.pt"
        auto_resume = bool(self.config["solver"].get("auto_resume", True))
        if last_ckpt.exists() and auto_resume:
            self.load("last", restore_training_state=True)
            self.milestone = self.step // self.save_cycle
            print(f"Resumed training from step {self.step} (milestone {self.milestone})")
        elif last_ckpt.exists():
            print(f"solver.auto_resume is false; ignoring existing {last_ckpt} and training from scratch")
        step = self.step
        self.opt.zero_grad(set_to_none=True)
        if self.logger is not None:
            tic = time.time()
            self.logger.log_info(
                f"{self.args.name}: start training (from step {step})...", check_primary=False
            )

        with tqdm(initial=step, total=self.train_num_steps) as pbar:
            while step < self.train_num_steps:

                start_time = time.time()

                total_loss = 0.0
                for _ in range(self.gradient_accumulate_every):
                    batch = next(self.dl)
                    condition = None
                    obs_mask = None
                    if isinstance(batch, (tuple, list)):
                        data = batch[0].to(device)
                        rest = list(batch[1:])
                        # Datasets with a real observation mask append it last
                        # (see `return_mask`); everything else stays positional.
                        # __getitem__ only appends the mask when the dataset
                        # actually has one, so test for that too -- on a cache
                        # without mask files (e.g. the old eicu/min) the last
                        # element is the label, which must not be popped here.
                        if (getattr(self.dataset, "return_mask", False)
                                and getattr(self.dataset, "obs_mask", None) is not None
                                and rest):
                            obs_mask = rest.pop().to(device)
                        condition = rest[0].to(device) if rest else None
                    else:
                        data = batch.to(device)
                    model_kwargs = {}
                    if condition is not None:
                        model_kwargs["condition"] = condition
                    if obs_mask is not None:
                        model_kwargs["obs_mask"] = obs_mask
                    with cuda_autocast(
                        enabled=self.use_amp and device.type == "cuda",
                        dtype=self.amp_dtype,
                    ):
                        loss = self.model(data, target=data, **model_kwargs)
                    loss = loss / self.gradient_accumulate_every
                    if self.scaler.is_enabled():
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    total_loss += loss.item()
                if self.scaler.is_enabled():
                    self.scaler.unscale_(self.opt)
                clip_grad_norm_(self.model.parameters(), 1.0)
                if self.scaler.is_enabled():
                    self.scaler.step(self.opt)
                    self.scaler.update()
                else:
                    self.opt.step()
                self.sch.step(total_loss)
                self.opt.zero_grad(set_to_none=True)
                self.step += 1
                step += 1
                self.ema.update()

                if self.step % self.save_cycle == 0:
                    self.milestone += 1
                    self.save(self.milestone)
                    self.save("last")
                if self.logger is not None and self.step % self.log_frequency == 0:
                    self.logger.add_scalar(
                        tag="train/loss",
                        scalar_value=total_loss,
                        global_step=self.step,
                    )

                pbar.set_postfix({"loss": f"{total_loss:.6f}"})
                pbar.update(1)

        print("training complete")
        if self.logger is not None:
            self.logger.log_info(f"Training done, time: {time.time() - tic:.2f}")

    def _evaluation_split_size(self):
        """Number of records in the split --evaluate compares against (test)."""
        import copy
        from utils.io_utils import instantiate_from_config
        spec = copy.deepcopy(self.config["dataloader"]["test_dataset"])
        spec.setdefault("params", {})["output_dir"] = self.args.save_dir
        return len(instantiate_from_config(spec))

    def _resolve_samples_per_class(self):
        """Return {class: count} for class-conditional models, else None.

        Activates when the model declares ``num_classes`` and the dataset
        exposes ``labels``. Resolution order mirrors BaselineTrainer:
        sampling.n_samples_per_class > sampling.n_samples_total (proportional
        to real class counts) > real class counts (1:1 with dataset).
        """
        model_params = self.config.get("model", {}).get("params", {})
        num_classes = model_params.get("num_classes")
        labels = getattr(self.dataset, "labels", None)
        if num_classes is None or labels is None:
            return None

        sampling_cfg = self.config.get("sampling", {}) or {}
        explicit = sampling_cfg.get("n_samples_per_class")
        if explicit is not None:
            return {int(k): int(v) for k, v in explicit.items()}

        unique, counts = np.unique(labels, return_counts=True)
        n_total = sampling_cfg.get("n_samples_total")
        if n_total is not None:
            total_real = counts.sum()
            return {int(c): int(round(int(n_total) * counts[i] / total_real))
                    for i, c in enumerate(unique)}
        return {int(c): int(n) for c, n in zip(unique, counts)}

    def sample(self, milestone="last", model_kwargs=None, cond_fn=None):
        """
        Run the complete sampling pipeline: load checkpoint, sample, unnormalize, and save.

        The model generates normalized samples, which are then unnormalized to original scale
        before saving. This allows evaluation code to normalize them again with the same scaler.

        Args:
            milestone: Checkpoint milestone to load before sampling (default: 'last')
            model_kwargs: Optional model kwargs
            cond_fn: Optional conditioning function

        Returns:
            Generated samples as numpy array (unnormalized, original scale)
        """
        # Load checkpoint
        self.load(milestone)

        # Get dataset info
        if self.dataset is None:
            raise ValueError(
                "Dataset not available. Ensure dataloader_info contains 'dataset' key."
            )

        # Get sample size from config
        sample_size = self.config["dataloader"].get("sample_size", 1024)

        # Generate samples
        if self.logger is not None:
            tic = time.time()
            self.logger.log_info("Begin to sample...")

        # Collect raw model outputs first (can be grid (B,T,F) or set (B,N,3))
        samples_list = []
        labels_list = []  # only populated for class-conditional models
        n_per_class = self._resolve_samples_per_class()

        # Inference cost. max_memory_allocated is a high-water mark that survives
        # the per-batch empty_cache() below, so reset it once here and read it
        # after the loop. Timing needs an explicit sync because generate_mts is
        # async on CUDA.
        _sample_dev = next(self.ema.ema_model.parameters()).device
        _cuda = _sample_dev.type == "cuda"
        if _cuda:
            torch.cuda.reset_peak_memory_stats(_sample_dev)
            torch.cuda.synchronize(_sample_dev)
        _t_sample0 = time.time()

        masks_list = []  # explicit per-event validity from models that provide it

        def _generate(bs, **kw):
            # Prefer the explicit event mask (dict output); models without the
            # keyword fall back to the plain set, and their padding is then
            # detected the legacy way (all-zero rows) downstream.
            try:
                out = self.ema.ema_model.generate_mts(batch_size=bs, return_details=True, **kw)
            except TypeError:
                out = self.ema.ema_model.generate_mts(batch_size=bs, **kw)
            if isinstance(out, dict):
                masks_list.append(out["event_mask"].detach().cpu().numpy().astype(bool))
                return out["events"]
            return out

        # For a pure evaluation run generate exactly one synthetic record per
        # evaluation-split record. The train-sized synthetic set is only needed
        # by the augmentation / TSTR consumers.
        eval_only = bool(getattr(self.args, "evaluate", False)) and not any(
            getattr(self.args, k, False)
            for k in ("aug_evaluate", "aug_evaluate_tstr", "synthetic_data_evaluate", "bsgal"))
        n_total = self._evaluation_split_size() if eval_only else len(self.dataset)

        if n_per_class is not None:
            device = next(self.ema.ema_model.parameters()).device
            for cls, n in n_per_class.items():
                if n <= 0:
                    continue
                remaining = n
                while remaining > 0:
                    bs = min(sample_size, remaining)
                    cond = torch.full((bs,), int(cls), dtype=torch.long, device=device)
                    sample = _generate(bs, condition=cond, model_kwargs=model_kwargs, cond_fn=cond_fn)
                    samples_list.append(sample.detach().cpu().numpy())
                    labels_list.append(np.full(bs, int(cls), dtype=np.int64))
                    remaining -= bs
                    torch.cuda.empty_cache()
        else:
            remaining = int(n_total)
            while remaining > 0:
                bs = min(sample_size, remaining)
                sample = _generate(bs, model_kwargs=model_kwargs, cond_fn=cond_fn)
                samples_list.append(sample.detach().cpu().numpy())
                remaining -= bs
                torch.cuda.empty_cache()

        if _cuda:
            torch.cuda.synchronize(_sample_dev)
        _sample_elapsed = time.time() - _t_sample0
        _n_generated = int(sum(a.shape[0] for a in samples_list)) if samples_list else 0
        self.last_sample_perf = {
            "Sample-Seconds": float(_sample_elapsed),
            "Sample-Count": _n_generated,
            "Sample-ms-per-sample": (float(_sample_elapsed) * 1000.0 / _n_generated)
                                     if _n_generated else float("nan"),
            "Sample-Peak-Mem-MiB": (torch.cuda.max_memory_allocated(_sample_dev) / 2**20)
                                    if _cuda else float("nan"),
            "Sample-Peak-Reserved-MiB": (torch.cuda.max_memory_reserved(_sample_dev) / 2**20)
                                         if _cuda else float("nan"),
            "Sample-Batch-Size": int(sample_size),
            "Sample-Steps": int(getattr(self.ema.ema_model, "sampling_timesteps",
                                        getattr(self.ema.ema_model, "num_timesteps", 0)) or 0),
        }
        if self.logger is not None:
            self.logger.log_info(
                "sampling: {:.1f}s for {} samples ({:.1f} ms/sample), "
                "peak GPU {:.0f} MiB allocated / {:.0f} MiB reserved".format(
                    _sample_elapsed, _n_generated,
                    self.last_sample_perf["Sample-ms-per-sample"],
                    self.last_sample_perf["Sample-Peak-Mem-MiB"],
                    self.last_sample_perf["Sample-Peak-Reserved-MiB"]))

        if not samples_list:
            samples = None
        else:
            # If set output (B, N, C) with variable N across batches, pad to max N before concat
            if samples_list[0].ndim == 3 and samples_list[0].shape[-1] == 3:
                samples = pad_and_concat_set_batches(samples_list)
            else:
                samples = np.concatenate(samples_list, axis=0)
        # Explicit event mask aligned with the padded set (None when the model
        # did not provide one for every batch).
        event_mask = None
        if masks_list and len(masks_list) == len(samples_list):
            event_mask = pad_and_concat_set_batches(
                [m[..., None].astype(np.float32) for m in masks_list])[..., 0] > 0.5

        if self.logger is not None:
            self.logger.log_info(f"Sampling done, time: {time.time() - tic:.2f}")

        if samples is None:
            raise RuntimeError("No samples were generated.")

        # Debug: Check statistics before unnormalize
        if self.logger is not None:
            self.logger.log_info(
                f"Before unnormalize - Mean: {samples.mean():.4f}, Std: {samples.std():.4f}, Min: {samples.min():.4f}, Max: {samples.max():.4f}"
            )

        # If model output is set (B,N,3), first reconstruct a minute-grid (normalized),
        # then unnormalize the grid via dataset scaler.
        set_samples = None
        set_samples_to_save = None
        grid_mask = None
        if samples.ndim == 3 and samples.shape[-1] == 3:
            set_samples = samples
            # do_ffill=False: the real grids are sparse (0 where unobserved,
            # mask-authoritative), so the generated grid must be too. With
            # forward-fill the saved _1min grid was 100% dense against a real
            # grid that is ~1% dense, and every consumer of that file -- the
            # dense-grid metrics and the downstream augmentation classifiers --
            # was comparing/mixing the two. Set metrics read _set.npy directly
            # and were never affected.
            grid_norm, grid_mask = set_to_grid_mean_ffill(
                set_samples,
                window=self.dataset.window,
                var_num=self.dataset.var_num,
                time_is_standardized_index=True,
                do_ffill=False,
                event_mask=event_mask,
                return_mask=True,
            )
            samples = self.dataset.unnormalize(grid_norm)
            # unnormalize() is a plain z-score inverse, which sends the
            # missing sentinel 0 to the train mean; put it back so the saved
            # raw grid uses 0 = unobserved exactly like the dataset files.
            samples = np.where(grid_mask, samples, 0.0).astype(samples.dtype, copy=False)

            if hasattr(self.dataset, "scaler"):
                set_samples_to_save = unnormalize_set_values(
                    set_samples,
                    scaler=self.dataset.scaler,
                    var_num=self.dataset.var_num,
                    event_mask=event_mask,
                )
            else:
                set_samples_to_save = set_samples
        else:
            samples = self.dataset.unnormalize(samples)

        # Debug: Check statistics after unnormalize
        if self.logger is not None:
            self.logger.log_info(
                f"After unnormalize - Mean: {samples.mean():.4f}, Std: {samples.std():.4f}, Min: {samples.min():.4f}, Max: {samples.max():.4f}"
            )

        # Numerical safety: a few datasets (notably mimic3) trigger out-of-distribution
        # extreme values during unnormalize when the model occasionally lands in
        # latent regions outside the training tail. Those extreme values are
        # bit-valid float32 but cause NaN/Inf during downstream eval, manifesting
        # as SIGSEGV / OOM-killer on the eval process. Clip to the per-feature
        # range observed in the training set (with a small margin) so the saved
        # samples remain finite and within plausible ranges.
        try:
            train_arr = np.asarray(getattr(self.dataset, "raw_train_grid", None))
        except Exception:
            train_arr = None
        if train_arr is None or train_arr.size == 0:
            train_arr = self.dataset.unnormalize(np.asarray(self.dataset.samples))
        # Reduce per feature; treat samples as (N, T, F) and clip per F.
        if train_arr.ndim == 3 and samples.ndim == 3 and train_arr.shape[-1] == samples.shape[-1]:
            tr_min = train_arr.min(axis=(0, 1)).astype(np.float32)
            tr_max = train_arr.max(axis=(0, 1)).astype(np.float32)
            margin = (tr_max - tr_min) * 0.10  # 10% headroom on each side
            lo = (tr_min - margin)[None, None, :]
            hi = (tr_max + margin)[None, None, :]
            n_clipped = int(((samples < lo) | (samples > hi)).sum())
            if n_clipped > 0:
                samples = np.clip(samples, lo, hi).astype(np.float32)
                if self.logger is not None:
                    self.logger.log_info(
                        f"Clipped {n_clipped} OOD elements per train range; "
                        f"new Min: {samples.min():.4f}, Max: {samples.max():.4f}"
                    )

        # 1min = (N, 1440, F), 1hour = (N, 24, F) for evaluation consistency
        T = getattr(self.dataset, "window", samples.shape[1])
        if T >= 60 and T % 60 == 0:
            # e.g. hierarchical: T=1440 -> 1min=1440, 1hour=24. The grid is
            # sparse, so the hourly summary is the mean of the observed cells
            # in each 60-min block (0 if none) -- not the value at the block
            # boundary, which would be 0 for ~98% of occasions.
            samples_min_quant = samples
            blk = samples.reshape(samples.shape[0], T // 60, 60, samples.shape[-1])
            obs = (grid_mask.reshape(blk.shape) if grid_mask is not None else blk != 0)
            cnt = obs.sum(axis=2)
            samples_hour_quant = np.where(cnt > 0, blk.sum(axis=2) / np.maximum(cnt, 1), 0.0).astype(samples.dtype)
        else:
            # e.g. RectifiedFlow: T=24 -> 1min=repeat to 1440, 1hour=24
            samples_hour_quant = samples
            samples_min_quant = np.repeat(samples, 60, axis=1)

        base_dir = os.path.join(self.args.save_dir, "samples")
        os.makedirs(base_dir, exist_ok=True)
        seed_tag = f"_seed{int(self.args.seed)}"

        if set_samples is not None:
            save_path_set = os.path.join(
                base_dir, f"generated_{self.args.name}{seed_tag}_set.npy"
            )
            np.save(
                save_path_set,
                set_samples_to_save if set_samples_to_save is not None else set_samples,
            )
            save_path_set_norm = os.path.join(
                base_dir, f"generated_{self.args.name}{seed_tag}_set_norm.npy"
            )
            np.save(save_path_set_norm, set_samples)
            if event_mask is not None:
                # explicit validity per event row; consumers must prefer this
                # over the legacy "all-zero row = padding" heuristic
                np.save(os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}_set_mask.npy"),
                        event_mask.astype(bool))

        if labels_list:
            labels_arr = np.concatenate(labels_list, axis=0)
            save_path_labels = os.path.join(
                base_dir, f"generated_{self.args.name}{seed_tag}_labels.npy"
            )
            np.save(save_path_labels, labels_arr)

        save_path_min = os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}_1min.npy")
        save_path_hour = os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}_1hour.npy")
        # Inference cost, written beside the samples so --evaluate can pick it up
        # in a separate process (sampling and evaluation are not always one run).
        perf = getattr(self, "last_sample_perf", None)
        if perf:
            with open(os.path.join(
                    base_dir, f"generated_{self.args.name}{seed_tag}_perf.json"), "w") as fh:
                json.dump(perf, fh, indent=2)
        save_path = save_path_min  # default path for backward compatibility
        np.save(save_path_min, samples_min_quant)
        if grid_mask is not None:
            # dense observation mask for the _1min grid (0 is a legitimate value)
            np.save(os.path.join(base_dir, f"generated_{self.args.name}{seed_tag}_1min_mask.npy"),
                    grid_mask.astype(bool))
        np.save(save_path_hour, samples_hour_quant)

        fake_file = self.config.get("evaluation", {}).get("fake_file", "1min")
        if fake_file == "1hour":
            verify_path = save_path_hour
        else:
            verify_path = save_path_min  # '1min' or 'default'
        if self.logger is not None:
            # Memory-map and read only a strided subset for fast verification (no full load)
            arr = np.load(verify_path, mmap_mode="r")
            n = arr.shape[0]
            max_verify = 2000
            if n > max_verify:
                step = max(1, n // max_verify)
                subset = np.array(arr[::step], dtype=np.float64)
            else:
                subset = np.array(arr, dtype=np.float64)
            self.logger.log_info(
                f"Saved file verification (n={subset.shape[0]}/{n}) - Mean: {subset.mean():.4f}, Std: {subset.std():.4f}, Min: {subset.min():.4f}, Max: {subset.max():.4f}"
            )
            self.logger.log_info(f"Samples saved to {verify_path}")
        else:
            print(f"Samples saved to {verify_path}")

        return samples

    def restore(
        self, raw_dataloader, shape=None, coef=1e-1, stepsize=1e-1, sampling_steps=50
    ):
        if self.logger is not None:
            tic = time.time()
            self.logger.log_info("Begin to restore...")
        model_kwargs = {}
        model_kwargs["coef"] = coef
        model_kwargs["learning_rate"] = stepsize
        samples = np.empty([0, shape[0], shape[1]])
        reals = np.empty([0, shape[0], shape[1]])
        masks = np.empty([0, shape[0], shape[1]])

        for idx, batch_data in enumerate(raw_dataloader):
            if len(batch_data) == 3:
                x, y, t_m = batch_data
            elif len(batch_data) == 2:
                x, y = batch_data
                t_m = torch.ones_like(x, dtype=torch.bool)
            else:
                x = batch_data[0]
                t_m = torch.ones_like(x, dtype=torch.bool)

            x, t_m = x.to(self.device), t_m.to(self.device)

            if x.dim() == 2:
                x = x.unsqueeze(0)
                if t_m.dim() == 2:
                    t_m = t_m.unsqueeze(0)

            if t_m.dtype != torch.bool:
                t_m = t_m.bool()

            if t_m.shape != x.shape:
                if t_m.numel() == x.numel():
                    t_m = t_m.reshape(x.shape)
                elif t_m.dim() == 2 and x.dim() == 3:
                    t_m = t_m.unsqueeze(0).expand(x.shape[0], -1, -1)
                elif t_m.dim() == 3 and t_m.shape[0] == 1 and x.shape[0] > 1:
                    t_m = t_m.expand(x.shape[0], -1, -1)
                else:
                    try:
                        t_m = t_m.expand_as(x)
                    except RuntimeError:
                        t_m = torch.ones_like(x, dtype=torch.bool)

            target = x * t_m.float()

            assert (
                x.shape == target.shape == t_m.shape
            ), f"Shape mismatch: x={x.shape}, target={target.shape}, t_m={t_m.shape}"

            expected_shape = (
                x.shape[0],
                x.shape[1],
                x.shape[2],
            )

            if idx == 0:
                print(
                    f"Debug: x.shape={x.shape}, target.shape={target.shape}, t_m.shape={t_m.shape}, expected_shape={expected_shape}"
                )

            model_type = type(self.ema.ema_model).__name__

            if model_type == "Diffusion_TS":
                if sampling_steps == self.model.num_timesteps:
                    sample = self.ema.ema_model.sample_infill(
                        shape=expected_shape,
                        target=target,
                        partial_mask=t_m,
                        model_kwargs=model_kwargs,
                    )
                else:
                    sample = self.ema.ema_model.fast_sample_infill(
                        shape=expected_shape,
                        target=target,
                        partial_mask=t_m,
                        model_kwargs=model_kwargs,
                        sampling_timesteps=sampling_steps,
                    )
            else:
                if hasattr(
                    self.ema.ema_model, "sample_infill"
                ) and sampling_steps == getattr(self.model, "num_timesteps", None):
                    sample = self.ema.ema_model.sample_infill(
                        shape=expected_shape, target=target, partial_mask=t_m
                    )
                else:
                    sample = self.ema.ema_model.fast_sample_infill(
                        shape=expected_shape, target=target, partial_mask=t_m
                    )

            samples = np.row_stack([samples, sample.detach().cpu().numpy()])
            reals = np.row_stack([reals, x.detach().cpu().numpy()])
            masks = np.row_stack([masks, t_m.detach().cpu().numpy()])

        if self.logger is not None:
            self.logger.log_info(f"Imputation done, time: {time.time() - tic:.2f}")
        return samples, reals, masks

    def forward_sample(self, x_start):
        b, c, h = x_start.shape
        noise = torch.randn_like(x_start, device=self.device)
        t = torch.randint(0, self.model.num_timesteps, (b,), device=self.device).long()
        x_t = self.model.q_sample(x_start=x_start, t=t, noise=noise).detach()
        return x_t, t

    def train_classfier(self, classifier):
        device = self.device
        step = 0
        self.milestone_classifier = 0
        self.step_classifier = 0
        dataloader = self.dataloader
        dataloader.dataset.shift_period("test")
        dataloader = cycle(dataloader)

        self.classifier = classifier
        self.opt_classifier = Adam(
            filter(lambda p: p.requires_grad, self.classifier.parameters()), lr=5.0e-4
        )

        if self.logger is not None:
            tic = time.time()
            self.logger.log_info(
                f"{self.args.name}: start training classifier...", check_primary=False
            )

        # # TODO: debug this (what is why)
        # raise NotImplementedError
        with tqdm(initial=step, total=self.train_num_steps) as pbar:
            while step < self.train_num_steps:
                total_loss = 0.0
                for _ in range(self.gradient_accumulate_every):
                    x, y = next(dataloader)
                    x, y = x.to(device), y.to(device)
                    x_t, t = self.forward_sample(x)
                    logits = classifier(x_t, t)
                    loss = F.cross_entropy(logits, y)
                    loss = loss / self.gradient_accumulate_every
                    loss.backward()
                    total_loss += loss.item()

                # Calculate accuracy, AUROC, AUPRC, and F1
                from sklearn.metrics import (
                    roc_auc_score,
                    average_precision_score,
                    f1_score,
                )

                preds = torch.argmax(logits, dim=1)
                correct = (preds == y).sum().item()
                accuracy = correct / y.size(0)

                y_true = y.detach().cpu().numpy()
                y_pred = preds.detach().cpu().numpy()
                logits_np = logits.detach().cpu().numpy()

                try:
                    if logits_np.shape[1] == 2:
                        # Binary classification
                        probas = (
                            torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                        )
                        auroc = roc_auc_score(y_true, probas)
                        auprc = average_precision_score(y_true, probas)
                    else:
                        # Multi-class
                        probas = torch.softmax(logits, dim=1).detach().cpu().numpy()
                        auroc = roc_auc_score(y_true, probas, multi_class="ovr")
                        auprc = average_precision_score(y_true, probas, average="macro")
                except Exception as e:
                    auroc = float("nan")
                    auprc = float("nan")

                f1 = f1_score(y_true, y_pred, average="macro")

                pbar.set_description(
                    f"loss: {total_loss:.6f} | acc: {accuracy:.4f} | auroc: {auroc:.4f} | auprc: {auprc:.4f} | f1: {f1:.4f}"
                )

                self.opt_classifier.step()
                self.opt_classifier.zero_grad()
                self.step_classifier += 1
                step += 1

                with torch.no_grad():
                    # Save final checkpoint with name 'ckpt_classfier-last'
                    self.save_classifier("last", verbose=True)

                    if self.step_classifier % self.save_cycle == 0:
                        self.milestone_classifier += 1
                        self.save_classifier(self.milestone_classifier)

                    if (
                        self.logger is not None
                        and self.step_classifier % self.log_frequency == 0
                    ):
                        self.logger.add_scalar(
                            tag="train/loss",
                            scalar_value=total_loss,
                            global_step=self.step,
                        )

                pbar.update(1)

        print("training complete")
        if self.logger is not None:
            self.logger.log_info(f"Training done, time: {time.time() - tic:.2f}")

    def _load_checkpoint_cache(self, pattern, max_keep):
        files = sorted(self.results_folder.glob(pattern), key=self._extract_milestone)
        # Separate 'last' checkpoint from numbered checkpoints
        last_ckpt = None
        numbered_files = []
        for f in files:
            if f.stem.split("-")[-1] == "last":
                last_ckpt = f
            else:
                numbered_files.append(f)

        # Only prune numbered checkpoints, never delete 'last'
        if max_keep is not None and max_keep > 0 and len(numbered_files) > max_keep:
            for stale in numbered_files[:-max_keep]:
                try:
                    stale.unlink()
                except FileNotFoundError:
                    pass
            numbered_files = numbered_files[-max_keep:]

        # Return numbered files plus 'last' if it exists
        result = numbered_files
        if last_ckpt is not None:
            result.append(last_ckpt)
        return result

    @staticmethod
    def _extract_milestone(path):
        stem = path.stem.split("-")[-1]
        try:
            return int(stem)
        except ValueError:
            return -1

    def _prune_checkpoints(self, cache, max_keep):
        if max_keep is None or max_keep <= 0:
            return
        while len(cache) > max_keep:
            stale = cache.pop(0)
            try:
                stale.unlink()
            except FileNotFoundError:
                pass
