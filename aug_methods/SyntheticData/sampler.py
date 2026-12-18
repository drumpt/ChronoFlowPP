"""
ts2ts sampler: time-series-to-time-series generation via SDEdit on Rectified Flow.

Analogous to GLIDE FSL's img2img (noise=real_img, flag_refer_img_iters=N).
The ValueFlow ODE starts from a noisy interpolation of real values instead of
pure Gaussian noise, preserving the temporal structure (times, types) of each
real sample while varying the values.

t_start mapping to GLIDE's refer_img_iters:
    t_start = 1 - refer_img_iters / total_steps
    e.g. 1-shot  → refer_img_iters=50/100 → t_start=0.50  (diverse)
         8-shot  → refer_img_iters=20/100 → t_start=0.80
         16-shot → refer_img_iters=15/100 → t_start=0.85  (faithful)
"""

from __future__ import annotations

import numpy as np
import torch


def generate_ts2ts(
    model,
    real_set: dict[str, np.ndarray],
    real_labels: np.ndarray,
    t_start: float = 0.8,
    n_variants_per_sample: int = 5,
    device: torch.device | None = None,
    batch_size: int = 32,
    steps: int = 20,
    condition_from_labels: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Generate ts2ts augmented samples from real set data.

    Args:
        model:                  HierarchicalRectifiedFlowFinalConditional (pre-trained).
        real_set:               {"values", "times", "types", "mask"} numpy dict.
        real_labels:            (B,) integer class labels for real samples.
        t_start:                SDEdit noise level. Higher = closer to real data.
        n_variants_per_sample:  Synthetic variants to generate per real sample.
        device:                 Torch device. Defaults to model's device.
        batch_size:             Inference batch size (in original samples, before variants).
        steps:                  ValueFlow ODE integration steps.
        condition_from_labels:  Pass class labels as condition to the generative model.

    Returns:
        (syn_set dict, syn_labels) where syn_set has shape B*n_variants for each key.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    values_np = real_set["values"]     # (B, N)
    times_np  = real_set["times"]      # (B, N)
    types_np  = real_set["types"]      # (B, N)
    mask_np   = real_set["mask"]       # (B, N) bool

    B_real, N = values_np.shape

    all_out = []
    all_labels = []

    for start in range(0, B_real, batch_size):
        end = min(start + batch_size, B_real)
        bv = values_np[start:end]    # (bs, N)
        bt = times_np[start:end]
        bty = types_np[start:end]
        bm = mask_np[start:end]
        bl = real_labels[start:end]

        # Build (bs, N, 3) set tensor [value, feat_id, time]
        bs = bv.shape[0]
        real_set_t = np.zeros((bs, N, 3), dtype=np.float32)
        real_set_t[:, :, 0] = bv
        real_set_t[:, :, 1] = bty.astype(np.float32)
        real_set_t[:, :, 2] = bt
        # Zero out padding positions so the model can detect them
        real_set_t[~bm] = 0.0

        real_set_tensor = torch.from_numpy(real_set_t).to(device)

        condition = None
        if condition_from_labels and hasattr(model, "num_classes") and model.num_classes is not None:
            condition = torch.from_numpy(bl.astype(np.int64)).to(device)

        gen = model.generate_mts_from_real(
            real_set=real_set_tensor,
            t_start=t_start,
            n_variants=n_variants_per_sample,
            condition=condition,
            steps=steps,
        )  # (bs * n_variants, N, 3)

        all_out.append(gen.cpu().numpy())
        repeated_labels = np.repeat(bl, n_variants_per_sample)
        all_labels.append(repeated_labels)

    gen_arr = np.concatenate(all_out, axis=0).astype(np.float32)    # (B_total, N, 3)
    gen_labels = np.concatenate(all_labels, axis=0).astype(np.int64)

    # Convert (B, N, 3) → set dict
    mask_out = np.any(gen_arr != 0, axis=-1)
    syn_types = np.clip(np.round(gen_arr[:, :, 1]), 0, None).astype(np.int64)
    syn_set = {
        "values": gen_arr[:, :, 0].astype(np.float32),
        "times":  gen_arr[:, :, 2].astype(np.float32),
        "types":  syn_types,
        "mask":   mask_out,
    }
    return syn_set, gen_labels
