# Cross-server reproducibility fix — handoff instructions

For a Claude Code session on the *other* training server. Written 2026-09-15
from the Titan Xp server after diagnosing and fixing the issue there.

## Background

Same code / seed / config / data gives different training and inference
results on different servers, but reproduces on the same server.

Root cause: PyTorch picks the `F.scaled_dot_product_attention` backend
(Flash / Memory-Efficient / Math) per GPU architecture. Titan Xp (sm_61)
cannot run Flash, so it gets Memory-Efficient; A100 / RTX 4090 (sm_80+) get
Flash. Same math, different accumulation order → ~1e-6 difference per
forward pass, which training then amplifies into completely different
trajectories. Every attention module in this repo goes through SDPA:

- `models/set_transformer.py` `FullAttention` calls
  `F.scaled_dot_product_attention` directly (this is ValueFlow's backbone).
- `nn.TransformerEncoderLayer` → `nn.MultiheadAttention(need_weights=False)`
  → SDPA internally (`torch/nn/functional.py`, `multi_head_attention_forward`).
  This is `OccasionTimeFlow` / `OccasionTimeMaskFlow` /
  `OccasionTimeMaskValueFlow` in `occasion_flow.py`.

`utils/io_utils.py::seed_everything()` already pins TF32, cuDNN determinism
and `CUBLAS_WORKSPACE_CONFIG`, but never touched the attention backend.

Verified on the Titan Xp server: with backend pinned, two runs are
bit-identical; changing only the backend (default vs pinned) changes the
step-2 loss in the 6th significant digit and the final parameter hash.

## Rules

- **Do not stop, restart, or otherwise touch any training process that is
  already running.** The fix only affects runs started after it is applied.
- Do not commit or push unless the user asks.

## Steps

### 1. Report the environment first

```bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

If torch is not `2.7.1` — especially if it is `1.11.x` — report that before
doing anything else. A torch version mismatch defeats the fix below
(`nn.TransformerEncoderLayer` changed its computation between 1.x and 2.x by
more than rounding; a layer-isolated comparison measured max diff 1.175).

### 2. Patch `utils/io_utils.py::seed_everything()`

Insert the following immediately after the line
`torch.backends.cudnn.allow_tf32 = False` and before the comment
`# Additional settings for cross-server reproducibility`:

```python
    # Pin scaled_dot_product_attention to the math backend. Left to itself,
    # PyTorch picks Flash / Memory-Efficient / Math per GPU architecture
    # (Flash needs sm_80+, so a Titan Xp and an RTX 4090 run different
    # kernels for the same code), and the Memory-Efficient backward is
    # non-deterministic (atomic adds). Every attention module here goes
    # through SDPA -- set_transformer.FullAttention calls it directly, and
    # nn.TransformerEncoderLayer -> nn.MultiheadAttention(need_weights=False)
    # calls it internally -- so without this the choice of server changes the
    # arithmetic, not just its rounding. Math is slower but is the same
    # computation everywhere.
    cuda_backends = getattr(torch.backends, "cuda", None)
    for name, val in (("enable_flash_sdp", False),
                      ("enable_mem_efficient_sdp", False),
                      ("enable_math_sdp", True)):
        fn = getattr(cuda_backends, name, None)
        if callable(fn):
            fn(val)

    # nn.TransformerEncoderLayer routes eval-mode forward through a fused
    # C++ kernel (_transformer_encoder_layer_fwd) that the training-mode
    # Python path does not use. Measured ~1e-6 apart on the same torch
    # version, but it is a different code path from training and from older
    # torch releases; disable so train and inference run the same code.
    mha_backends = getattr(torch.backends, "mha", None)
    set_fastpath = getattr(mha_backends, "set_fastpath_enabled", None)
    if callable(set_fastpath):
        set_fastpath(False)
```

### 3. Patch `models/occasion_flow.py` (unrelated bug, for code parity)

In `OccasionFlow.forward()` and `OccasionFlow.sample()` there are three
lines of the form

```python
torch.round(tau... * (self.seq_length - 1)).long()
```

(one assigning `t_idx` in the `joint_tmv` branch, two assigning `t_grid`).
Append `.clamp(0, self.seq_length - 1)` to each. The same computation in
`_to_sparse_set` is already clamped; these three were not, so a tau that
drifts past 1.0 indexes out of bounds and crashes training.

### 4. Run the reproducibility check

`scripts/check_reproducibility.py` should be transferred alongside this
file. If it is missing, ask for it rather than rewriting it — the reference
hashes below only mean something for that exact script.

```bash
CUDA_VISIBLE_DEVICES=<an idle GPU> python scripts/check_reproducibility.py
CUDA_VISIBLE_DEVICES=<an idle GPU> python scripts/check_reproducibility.py --legacy
```

Reference output from the Titan Xp server (torch 2.7.1+cu126), default mode:

```
sdpa flash/mem/math: False False True | mha fastpath: False
LOSSES      6.1215691566 5.8024168015 5.8179807663 5.3664455414 6.0166749954
PARAM_SHA   5fcb13f665355422
SAMPLE_SHA  e5be4169241bfdd9
SAMPLE_SUM  335.0767822266
```

Interpretation of the default-mode result:

| Observation | Meaning |
|---|---|
| All hashes match | Fixed. Cross-server reproduction is bit-exact. |
| LOSSES differ only from the ~6th–7th significant digit; hashes differ | cuBLAS picks per-architecture GEMM kernels; PyTorch cannot control this. This is the floor. Expect training to reproduce *statistically* (within seed variance) and inference from a fixed checkpoint to agree to ~1e-5. |
| LOSSES differ from the first digits | Something else is wrong. Check, in order: torch version, the data files under `/nfs/thena/shared/andy_to_tom/ChronoFlow/data/datasets/eicu/min`, CUDA version. |

`--legacy` reproduces the old behaviour (torch free to choose backends). If
its output differs from default mode on this server, that confirms backend
selection was changing results here too.

### 5. Report back

- torch version and GPU model
- full output of both `check_reproducibility.py` runs
- which row of the table above applies
- whether `--legacy` differed from default
