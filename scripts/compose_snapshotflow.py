"""compose_snapshotflow.py BAG_CKPT MINUTE_CKPT VALUEFLOW_CKPT OUT

Builds the evaluated Snapshot Flow checkpoint from one training run (EMA weights):
  stage 1 (record size M and the bag of snapshot contents: intensity_flow.*, time_mask_flow.bag_*, time_mask_flow.pf.*)
      from BAG_CKPT, the checkpoint with the lowest validation loss of the bag stage;
  stage 2 (the minutes: the rest of time_mask_flow.*) from MINUTE_CKPT, the checkpoint with the lowest validation loss of the minute stage;
  stage 3 (value_flow.*) from VALUEFLOW_CKPT, the original ChronoFlow checkpoint of the same training seed (same architecture and keys).
"""
import sys
import torch

bag, minute, value, out = sys.argv[1:5]
A = torch.load(minute, map_location="cpu", weights_only=False)
B = torch.load(bag, map_location="cpu", weights_only=False)["ema"]
V = torch.load(value, map_location="cpu", weights_only=False)["ema"]
ema = dict(A["ema"])
for k in ema:
    if k.startswith("ema_model.intensity_flow.") or k.startswith("ema_model.time_mask_flow.bag_") or k.startswith("ema_model.time_mask_flow.pf."):
        ema[k] = B[k]
    if ".value_flow." in k:
        ema[k] = V[k]
A["ema"] = ema
torch.save(A, out)
print("saved", out)
