"""Before/after figure for a dataset rebuild: rasters, per-patient counts, gap histogram.

    python scripts/viz_before_after.py --before <root> --before_split <split-with-tag> \
        --after <root> --after_split <split> --prefix mimic4 --out <png> [--grid_every 60]
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(root, prefix, split, kind):
    files = sorted(glob.glob(os.path.join(root, f"{prefix}_{split}_{kind}_*.npy")))
    if not files:
        alt = "class" if kind == "data" else kind
        files = sorted(glob.glob(os.path.join(root, f"{prefix}_{split}_{alt}[0-9]*.npy")))
    return np.concatenate([np.load(f, mmap_mode="r") for f in files])


def feats_of(root, F):
    p = os.path.join(root, "meta.json")
    return json.load(open(p)).get("features", [f"f{i}" for i in range(F)]) if os.path.exists(p) else [f"f{i}" for i in range(F)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True); ap.add_argument("--before_split", required=True); ap.add_argument("--before_label", default="before")
    ap.add_argument("--after", required=True); ap.add_argument("--after_split", required=True); ap.add_argument("--after_label", default="after")
    ap.add_argument("--prefix", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_raster", type=int, default=4); ap.add_argument("--grid_every", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    for root, split, label in ((args.before, args.before_split, args.before_label), (args.after, args.after_split, args.after_label)):
        d = load(root, args.prefix, split, "data"); m = load(root, args.prefix, split, "mask").astype(bool)
        rows.append((label, d, m, feats_of(root, d.shape[2])))

    fig = plt.figure(figsize=(4.2 * args.n_raster + 9, 4.4 * 2))
    gs = fig.add_gridspec(2, args.n_raster + 2, width_ratios=[1] * args.n_raster + [1.1, 1.1], hspace=0.55, wspace=0.35)
    for r, (label, d, m, feats) in enumerate(rows):
        N, T, F = d.shape
        occ = m.any(-1); n_occ = occ.sum(1); n_ev = m.sum((1, 2))
        pick = rng.choice(np.where(n_ev > 0)[0], min(args.n_raster, N), replace=False)
        vmax = float(np.abs(d[m]).max()) if m.any() else 1.0
        for k, i in enumerate(pick):
            ax = fig.add_subplot(gs[r, k])
            t, f = np.where(m[i])
            ax.scatter(t, f, c=d[i][m[i]], cmap="coolwarm", vmin=-vmax, vmax=vmax, s=6, marker="s", linewidths=0)
            if args.grid_every:
                for g in range(0, T, args.grid_every):
                    ax.axvline(g, color="0.85", lw=0.5, zorder=0)
            ax.set_xlim(0, T); ax.set_ylim(-0.5, F - 0.5); ax.set_yticks(range(F)); ax.set_yticklabels([s[:9] for s in feats], fontsize=5)
            ax.tick_params(axis="x", labelsize=7); ax.grid(False)
            ax.set_title(f"{label} #{i}: {int(n_ev[i])} obs / {int(n_occ[i])} times", fontsize=8)
        ax = fig.add_subplot(gs[r, args.n_raster])
        ax.hist(n_occ, bins=60, color="#55A868", alpha=0.7, label=f"occasions/pt (mean {n_occ.mean():.0f}, max {n_occ.max()})")
        ax.hist(n_ev, bins=60, color="#C44E52", alpha=0.5, label=f"events/pt (mean {n_ev.mean():.0f}, max {n_ev.max()})")
        ax.set_yscale("log"); ax.legend(fontsize=6); ax.set_title(f"{label}: per-patient counts (N={N})", fontsize=8); ax.tick_params(labelsize=7); ax.grid(False)
        ax = fig.add_subplot(gs[r, args.n_raster + 1])
        gaps = np.concatenate([np.diff(np.where(occ[i])[0]) for i in range(N) if occ[i].sum() > 1])
        hi = int(np.percentile(gaps, 99)) + 1
        ax.hist(gaps, bins=np.arange(0.5, hi + 0.5), color="#4C72B0")
        ax.set_yscale("log"); ax.set_title(f"{label}: gap between consecutive occasions (median {np.median(gaps):.0f})", fontsize=8); ax.tick_params(labelsize=7); ax.grid(False)
        psize = m.sum(-1)[occ]
        ax.text(0.98, 0.95, f"features/occasion {psize.mean():.2f}\nsingleton {(psize == 1).mean() * 100:.0f}%", transform=ax.transAxes, ha="right", va="top", fontsize=7)
    fig.suptitle(f"{args.prefix}: {args.before_label} vs {args.after_label}", fontsize=12)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=110, bbox_inches="tight"); print("saved", args.out)


if __name__ == "__main__":
    main()
