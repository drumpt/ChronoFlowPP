import sys, warnings; sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import yaml, importlib
p = sys.argv[1]; cfg = yaml.safe_load(open(p)); dl = cfg.get("dataloader", {})
fs = cfg.get("model", {}).get("params", {}).get("feature_size")
for name in ("train_dataset", "val_dataset", "test_dataset"):
    if name not in dl: continue
    c = dl[name]
    try:
        mod, cls = c["target"].rsplit(".", 1)
        ds = getattr(importlib.import_module(mod), cls)(**c["params"])
        F = ds.samples.shape[2]
        r = f"OK N={len(ds)} T={ds.samples.shape[1]} F={F} mask={ds.obs_mask is not None}" + ("" if fs in (None, F) else f"  <-- feature_size {fs} != {F}")
        del ds
    except Exception as e:
        r = f"FAIL {type(e).__name__}: {str(e)[:150]}"
    print(f"{p:50s} {name:13s} {r}", flush=True)
