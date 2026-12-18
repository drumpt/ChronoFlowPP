"""Total held-out (val) training loss of the EMA weights of every checkpoint of a run; writes select.json with the best.
    python scripts/u1_select.py CONFIG RUN_DIR N [DEVICE]
N stays per split (train is scored too, as a reference), fixed subsets and fixed seeds, so checkpoints are compared
on the same records and the same noise. No selection on test."""
import glob, json, os, re, sys
import numpy as np, torch, yaml
sys.path.insert(0, os.getcwd())
from utils.io_utils import instantiate_from_config

cfg = yaml.safe_load(open(sys.argv[1])); run = sys.argv[2]; N = int(sys.argv[3]); dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"
spec = cfg["dataloader"]["train_dataset"]; torch.set_grad_enabled(False)
def load(split):
    s = {"target": spec["target"], "params": dict(spec["params"], period=split, split=split, save2npy=False)}
    s["params"].pop("return_labels", None)
    ds = instantiate_from_config(s); idx = np.random.default_rng(0).permutation(len(ds))[:N]
    xs, ms = zip(*[(ds[i][0], ds[i][-1]) for i in idx])
    return torch.as_tensor(np.stack(xs)).float(), torch.as_tensor(np.stack(ms)).bool()
data = {sp: load(sp) for sp in ("train", "val")}
out = {}
for p in sorted(glob.glob(f"{run}/checkpoints/checkpoint-*.pt"), key=lambda q: (not re.search(r"-(\d+)\.pt$", q), int((re.search(r"-(\d+)\.pt$", q) or [0, 10 ** 9])[1]))):
    if p.endswith("checkpoint-last.pt"): continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = instantiate_from_config(cfg["model"])
    m.load_state_dict({k[len("ema_model."):]: v for k, v in ck["ema"].items() if k.startswith("ema_model.")}, strict=True)
    m.to(dev).train(); row = {"step": int(ck["step"])}
    for sp, (x, mk) in data.items():
        acc = {}; nb = (len(mk) + 63) // 64
        for i in range(0, len(mk), 64):
            torch.manual_seed(1000 + i)
            m(x[i:i + 64].to(dev), obs_mask=mk[i:i + 64].to(dev))
            for k, v in m.last_losses.items(): acc[k] = acc.get(k, 0.0) + v / nb
        row[sp] = acc; row[sp + "_total"] = float(sum(acc.values()))
    out[os.path.basename(p)] = row
    print(os.path.basename(p), row["step"], f"train {row['train_total']:.4f} val {row['val_total']:.4f}", flush=True)
best = min(out, key=lambda k: out[k]["val_total"])
json.dump({"best": best, "best_step": out[best]["step"], "n": N, "checkpoints": out}, open(f"{run}/select.json", "w"), indent=1)
print("best", best, out[best]["step"])
