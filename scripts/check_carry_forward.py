"""Is a sparse cache secretly carry-forwarded? Numbers + a value-trace figure.

For each feature: among consecutive *observed* values of the same patient,
the share that repeats the previous value exactly. A forward-filled source
(re-sparsified or not) shows ~100%; genuinely re-measured vitals show a
modest natural repeat rate (integer readings like HR=80 twice in a row).
Also reports adjacent-minute identical nonzero cells (the ffill signature).

    python scripts/check_carry_forward.py --root <dir> --prefix mimic3 --split train \
        --out logs/visualizations/dataset_mimic3
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_split_arrays(root, prefix, split, kind):
    """Concatenate all class files of one split: ``{prefix}_{split}_{kind}_{c}.npy``
    (eICU/MIMIC-III/P12 layout) or ``{prefix}_{split}_<tag>_{class|mask}{c}.npy``
    (Activity layout, 7 classes). Returns None if nothing matches."""
    files = sorted(glob.glob(os.path.join(root, f"{prefix}_{split}_{kind}_*.npy")))
    if not files:
        alt = "class" if kind == "data" else kind
        files = sorted(glob.glob(os.path.join(root, f"{prefix}_{split}_{alt}[0-9]*.npy")))
    if not files:
        return None
    return np.concatenate([np.load(f, mmap_mode="r") for f in files])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--prefix", required=True)
    ap.add_argument("--split", default="train"); ap.add_argument("--out", required=True)
    ap.add_argument("--n_trace", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d = load_split_arrays(args.root, args.prefix, args.split, "data")
    m = load_split_arrays(args.root, args.prefix, args.split, "mask").astype(bool)
    N, T, F = d.shape
    meta_path = f"{args.root}/meta.json"; meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    feats = meta.get("features", [f"f{i}" for i in range(F)])

    d = np.asarray(d)
    adj = (d[:, 1:] == d[:, :-1]) & (d[:, 1:] != 0) & (d[:, :-1] != 0)
    print(f"[{args.prefix}/{args.split}] adjacent-minute identical nonzero cells: {adj.sum() / max((d[:, 1:] != 0).sum(), 1) * 100:.2f}% of nonzero cells (ffill signature; ~0 expected)")
    print(f"{'#':>2} {'feature':22s} {'n_pairs':>9} {'repeat%':>8}  {'median gap(min)':>15}")
    rows = ["feature,n_consecutive_pairs,repeat_pct,median_gap_min"]
    for f in range(F):
        rep = tot = 0; gaps = []
        col = d[:, :, f]; mk = m[:, :, f]
        for i in np.where(mk.any(1))[0]:
            t = np.where(mk[i])[0]
            if len(t) < 2: continue
            v = col[i, t]
            rep += int((v[1:] == v[:-1]).sum()); tot += len(v) - 1; gaps.append(np.diff(t))
        g = np.concatenate(gaps) if gaps else np.array([np.nan])
        pct = rep / tot * 100 if tot else float("nan")
        print(f"{f:2d} {feats[f][:22]:22s} {tot:9d} {pct:8.1f}  {np.median(g):15.0f}")
        rows.append(f"{feats[f]},{tot},{pct:.2f},{np.median(g):.0f}")
    with open(f"{args.out}/{args.prefix}_{args.split}_carry_forward.csv", "w") as fh:
        fh.write("\n".join(rows) + "\n")

    # value traces: a few dense vitals for a few patients, observed points only
    dense = np.argsort(-m.sum((0, 1)))[:3]
    rng = np.random.default_rng(0); ev = m.sum((1, 2))
    cand = np.where((ev > np.percentile(ev, 40)) & (ev < np.percentile(ev, 90)))[0]
    if cand.size < args.n_trace:   # e.g. Activity: every window has the same event count
        cand = np.arange(N)
    pick = rng.choice(cand, args.n_trace, replace=False)
    fig, axes = plt.subplots(args.n_trace, 1, figsize=(16, 2.1 * args.n_trace), sharex=True)
    for ax, i in zip(axes, pick):
        for f, c in zip(dense, ("#C44E52", "#4C72B0", "#55A868")):
            t = np.where(m[i, :, f])[0]
            ax.plot(t, d[i, t, f], "-o", ms=2.5, lw=0.6, color=c, label=feats[f])
        ax.set_ylabel(f"pt {i}", fontsize=8); ax.set_ylim(-1.05, 1.05); ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, ncol=3, loc="upper right"); axes[-1].set_xlabel("timestep (minute)")
    fig.suptitle(f"{args.prefix}/{args.split}: observed values of the 3 densest features — flat runs would mean carry-forward", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out = f"{args.out}/{args.prefix}_{args.split}_value_traces.png"; fig.savefig(out, dpi=100, bbox_inches="tight"); print("saved", out)


if __name__ == "__main__":
    main()
