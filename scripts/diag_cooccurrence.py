"""Co-occurrence diagnostics: real vs generated, across datasets.

Reuses the eval pipeline's event-set construction (canonical eventization for
real, set-native samples for fake) and runs only the CoOb metric, so this is
cheap enough to run on every dataset without retraining any encoder.

Usage:
    python scripts/diag_cooccurrence.py \
        --spec eicu:config/eicu/final.yaml:output/monotone_20260824/eicu_monotone \
        --spec p12:output/monotone_20260824/p12_final_bs128.yaml:output/monotone_20260824/p12_monotone \
        --out output/diag_cooccurrence.csv
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.evaluate import _set_array_to_metric_dict
from utils.io_utils import instantiate_from_config
from utils.set_metrics import eventize_dataset, run_coob_metric


def build_event_sets(config_path, run_dir, max_events, change_quantile, change_eps):
    with open(config_path) as fh:
        config = yaml.safe_load(fh)

    set_paths = sorted(glob.glob(os.path.join(run_dir, "samples", "*_set.npy")))
    if not set_paths:
        raise FileNotFoundError(f"no *_set.npy under {run_dir}/samples")
    fake_set_arr = np.load(set_paths[0]).astype(np.float32)

    train_dataset = instantiate_from_config(config["dataloader"]["train_dataset"])
    test_dataset = instantiate_from_config(config["dataloader"]["test_dataset"])

    # Real: test z-space -> raw -> train z-space (same alignment as utils.evaluate).
    real = np.asarray(test_dataset.samples)
    F_real = test_dataset.var_num
    real_raw = test_dataset.scaler.inverse_transform(real.reshape(-1, F_real))
    real = train_dataset.scaler.transform(real_raw).reshape(real.shape)
    real = np.clip(real, -20.0, 20.0).astype(np.float32)
    num_types = F_real

    real_set = eventize_dataset(test_dataset, real, max_events=max_events)
    fake_set = _set_array_to_metric_dict(
        fake_set_arr, var_num=num_types, window=train_dataset.window
    )
    return real_set, fake_set, num_types, os.path.basename(set_paths[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", required=True,
                    help="name:config_path:run_dir")
    ap.add_argument("--out", default="output/diag_cooccurrence.csv")
    ap.add_argument("--max_events", type=int, default=512)
    ap.add_argument("--change_quantile", type=float, default=0.10)
    ap.add_argument("--change_eps", type=float, default=1e-6)
    ap.add_argument("--time_bin_size", type=int, default=1)
    ap.add_argument("--panel_top_k", type=int, default=20)
    args = ap.parse_args()

    rows = []
    for spec in args.spec:
        name, config_path, run_dir = spec.split(":", 2)
        print(f"[{name}] {config_path} | {run_dir}", flush=True)
        try:
            real_set, fake_set, num_types, sample_file = build_event_sets(
                config_path, run_dir, args.max_events,
                args.change_quantile, args.change_eps,
            )
        except Exception as exc:  # dataset/config may be missing on this machine
            print(f"[{name}] SKIP: {type(exc).__name__}: {exc}", flush=True)
            continue

        coob = run_coob_metric(
            real_set, fake_set, num_types=num_types,
            time_bin_size=args.time_bin_size, panel_top_k=args.panel_top_k,
        )
        occ_r = coob["occasions_per_sample_real"]
        occ_f = coob["occasions_per_sample_fake"]
        rows.append({
            "dataset": name,
            "features": num_types,
            "events/sample real": float(real_set["counts"].mean()),
            "events/sample fake": float(fake_set["counts"].mean()),
            "occasions/sample real": occ_r,
            "occasions/sample fake": occ_f,
            "occasion ratio": occ_f / occ_r if occ_r else float("nan"),
            "occasion size real": coob["occasion_size_real"],
            "occasion size fake": coob["occasion_size_fake"],
            "size TV": coob["occasion_size_tv"],
            "singleton real": coob["occasion_singleton_real"],
            "singleton fake": coob["occasion_singleton_fake"],
            "panel top-K corr": coob["panel_topk_corr"],
            "CoOb": coob["score"],
            "sample_file": sample_file,
        })
        print(f"[{name}] " + ", ".join(
            f"{k}={v:.4g}" for k, v in rows[-1].items()
            if isinstance(v, float)), flush=True)

    if not rows:
        print("no rows produced")
        return
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nsaved -> {args.out}\n")
    print(df.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
