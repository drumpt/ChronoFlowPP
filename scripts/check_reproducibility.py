"""Cross-server reproducibility check.

Builds a small OccasionFlow with a fixed seed, runs 5 training steps and one
sampling pass, and prints hashes of the loss trajectory, final parameters and
the generated sample. Run it on two machines and compare the hashes.

    python scripts/check_reproducibility.py            # uses seed_everything (pinned backends)
    python scripts/check_reproducibility.py --legacy   # old behaviour: torch picks attention backends

What to expect:
  - Same machine, same mode, run twice        -> identical hashes.
  - --legacy vs default on the same machine   -> DIFFERENT (backend choice
    changes the arithmetic). This is what happens across GPUs of different
    generations under the old settings: sm_61 (Titan Xp) cannot run Flash
    attention, sm_80+ (A100/4090) can, so they silently run different kernels.
  - default mode across two machines          -> identical, or differing only
    at ~1e-6 relative (cuBLAS picks per-architecture GEMM kernels; that is
    rounding-order noise, not a different algorithm, and is the floor of what
    PyTorch can guarantee across GPU generations). A large difference here
    means something else is off (torch version, data files, CUDA version).
"""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--legacy", action="store_true", help="seed only; let torch pick attention backends")
ap.add_argument("--seed", type=int, default=12345)
args = ap.parse_args()

if args.legacy:
    import random
    import numpy as np
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
else:
    from utils.io_utils import seed_everything
    seed_everything(args.seed)

from models.occasion_flow import OccasionFlow


def make_batch(B=16, T=64, F=5):
    g = torch.Generator().manual_seed(999)
    obs_mask = torch.zeros(B, T, F, dtype=torch.bool)
    x = torch.randn(B, T, F, generator=g)
    for b in range(B):
        n_occ = torch.randint(3, 12, (1,), generator=g).item()
        for t in torch.randperm(T, generator=g)[:n_occ].tolist():
            k = torch.randint(1, F + 1, (1,), generator=g).item()
            obs_mask[b, t, torch.randperm(F, generator=g)[:k]] = True
    return x.cuda(), obs_mask.cuda()


torch.manual_seed(args.seed)
model = OccasionFlow(
    seq_length=64, feature_size=5, max_events=64, max_occasions=16,
    d_model=64, n_heads=4, sampling_timesteps=10,
    panel_head="joint_tm", value_backbone="register_transformer",
    value_n_registers=4, value_n_layer_enc=2, value_n_layer_dec=1,
    value_d_model=64, time_n_layer=2, intensity_hidden=64,
).cuda()
x, obs_mask = make_batch()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

losses = []
model.train()
for _ in range(5):
    opt.zero_grad()
    loss = model(x, obs_mask=obs_mask)
    loss.backward()
    opt.step()
    losses.append(loss.item())

model.eval()
torch.manual_seed(args.seed + 1)
with torch.no_grad():
    sample = model.generate_mts(batch_size=8)

param_bytes = b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
print("torch      ", torch.__version__, "| gpu:", torch.cuda.get_device_name(0))
print("sdpa flash/mem/math:", torch.backends.cuda.flash_sdp_enabled(),
      torch.backends.cuda.mem_efficient_sdp_enabled(), torch.backends.cuda.math_sdp_enabled(),
      "| mha fastpath:", torch.backends.mha.get_fastpath_enabled())
print("LOSSES     ", " ".join(f"{l:.10f}" for l in losses))
print("PARAM_SHA  ", hashlib.sha256(param_bytes).hexdigest()[:16])
print("SAMPLE_SHA ", hashlib.sha256(sample.cpu().numpy().tobytes()).hexdigest()[:16])
print("SAMPLE_SUM ", f"{sample.sum().item():.10f}")
