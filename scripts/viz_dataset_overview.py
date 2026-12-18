"""Overview figure for a preprocessed sparse-grid dataset (data + mask files).

Shows what the loader will actually train on: per-feature value histograms
in the stored scale (observed cells only), observation rasters for a few
patients, observation rate over the window, per-patient count histograms and
the co-occurrence (panel size) distribution.

    python scripts/viz_dataset_overview.py \
        --root /nfs/thena/shared/andy_to_tom/ChronoFlow/data/datasets/eicu/min \
        --prefix eicu --split train \
        --out logs/visualizations/dataset_eicu_min_true

Expects ``{prefix}_{split}_{data,mask}_{0,1}.npy`` and, optionally,
``meta.json`` with ``features`` / ``minmax_lo`` / ``minmax_hi``.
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
    ap.add_argument("--root", required=True)
    ap.add_argument("--prefix", default="eicu")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--n_raster", type=int, default=6, help="patients in the overview raster row")
    ap.add_argument("--n_raster_all", type=int, default=50, help="patients in the separate cross-split raster figure (spread evenly over train/val/test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid_every", type=int, default=60, help="vertical guide every N timesteps on the rasters/rate plot (0 = off); with 1-min grids, 60 shows whether observations sit on hour boundaries (quantized) or in between (not)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = load_split_arrays(args.root, args.prefix, args.split, "data")
    m = load_split_arrays(args.root, args.prefix, args.split, "mask").astype(bool)
    N, T, F = d.shape
    meta_path = f"{args.root}/meta.json"
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    feats = meta.get("features", [f"f{i}" for i in range(F)])
    lo, hi = meta.get("minmax_lo"), meta.get("minmax_hi")
    short = [f[:8] for f in feats]
    vmin, vmax = float(d[m].min()), float(d[m].max())

    ncol = 6
    nrow_hist = int(np.ceil((F + 1) / ncol))
    fig = plt.figure(figsize=(3 * ncol, 3.6 * (nrow_hist + 2)))
    gs = fig.add_gridspec(nrow_hist + 2, ncol, height_ratios=[1.0] * nrow_hist + [1.15, 1.0], hspace=0.6, wspace=0.35)

    # --- per-feature value histograms (observed cells only) ---
    for f in range(F):
        ax = fig.add_subplot(gs[f // ncol, f % ncol])
        v = d[:, :, f][m[:, :, f]]
        if v.size == 0:
            ax.set_title(f"{short[f]}  (never observed)", fontsize=9); ax.axis("off"); continue
        ax.hist(v, bins=80, range=(vmin, vmax), color="#4C72B0")
        ax.set_yscale("log")
        title = f"{short[f]}  n={v.size // 1000}k"
        if lo is not None and hi is not None:
            title += f"\nraw {lo[f]:.3g}..{hi[f]:.3g} → [{vmin:.0f},{vmax:.0f}]"
        ax.set_title(title, fontsize=9)
        a_hi = (v == vmax).mean() * 100; a_lo = (v == vmin).mean() * 100
        ax.text(0.02, 0.95, f"@max: {a_hi:.1f}%\n@min: {a_lo:.1f}%", transform=ax.transAxes, va="top", fontsize=7.5,
                color="crimson" if max(a_hi, a_lo) > 5 else "gray")
        ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[F // ncol, F % ncol]); ax.axis("off")
    ax.text(0, 0.9, f"stored range [{vmin:.2f}, {vmax:.2f}]\nobserved cells only; unobserved = 0\n(not shown).\n\n"
            "Red = >5% of values sitting exactly\nat a boundary (real ceiling or clip).",
            fontsize=9, va="top")

    # --- observation rasters ---
    rng = np.random.default_rng(args.seed)
    ev = m.sum((1, 2))
    q1, q3 = np.percentile(ev, [25, 90])
    cand = np.where((ev >= q1) & (ev <= q3))[0]
    pick = rng.choice(cand, min(args.n_raster, len(cand)), replace=False)
    sc = None
    for j, i in enumerate(pick):
        ax = fig.add_subplot(gs[nrow_hist, j])
        t_idx, f_idx = np.where(m[i])
        sc = ax.scatter(t_idx, f_idx, c=d[i][m[i]], cmap="coolwarm", vmin=vmin, vmax=vmax, s=9, marker="s", linewidths=0)
        title = f"patient {i}: {len(t_idx)} obs at {len(np.unique(t_idx))} times"
        if args.grid_every > 0:
            for g in range(0, T, args.grid_every):
                ax.axvline(g, color="k", lw=0.4, alpha=0.25, zorder=0)
            on_grid = (np.unique(t_idx) % args.grid_every == 0).mean() * 100
            title += f"\n{on_grid:.0f}% of times on a {args.grid_every}-step boundary"
        ax.set_title(title, fontsize=9)
        ax.set_yticks(range(F)); ax.set_yticklabels(short, fontsize=6.5)
        ax.set_xlim(-T * 0.01, T * 1.01); ax.set_ylim(-0.7, F - 0.3)
        ax.set_xlabel("timestep", fontsize=8); ax.tick_params(axis="x", labelsize=7)
    if sc is not None:
        fig.colorbar(sc, ax=fig.axes[-len(pick):], fraction=0.008, pad=0.01).set_label("stored value", fontsize=8)

    # --- observation rate over the window / per-patient counts / panel size ---
    ax = fig.add_subplot(gs[nrow_hist + 1, 0:2])
    rate = m.mean(0)
    k = max(1, T // 100)
    for f in range(F):
        ax.plot(np.convolve(rate[:, f], np.ones(k) / k, mode="same") * 100, lw=1, label=short[f])
    ax.set_yscale("log"); ax.set_xlabel("timestep"); ax.set_ylabel(f"P(observed) %  ({k}-step smoothed)")
    rate_title = f"observation rate over the window (overall {m.mean() * 100:.2f}%)"
    if args.grid_every > 0:
        for g in range(0, T, args.grid_every):
            ax.axvline(g, color="k", lw=0.4, alpha=0.25, zorder=0)
        occ_t = np.where(m.any(-1))[1]
        on_b = (occ_t % args.grid_every == 0).mean() * 100
        rate_title += f"\n{on_b:.1f}% of all occasions on a {args.grid_every}-step boundary (uniform would be {100 / args.grid_every:.1f}%)"
    ax.set_title(rate_title, fontsize=9)
    ax.legend(fontsize=6, ncol=4); ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[nrow_hist + 1, 2:4])
    occ_pt = m.any(-1).sum(1)
    ax.hist(occ_pt, bins=60, color="#55A868", alpha=0.8, label=f"occasions/pt (mean {occ_pt.mean():.1f}, max {occ_pt.max()})")
    ax.hist(ev, bins=60, color="#C44E52", alpha=0.6, label=f"events/pt (mean {ev.mean():.0f}, max {ev.max()})")
    ax.set_yscale("log"); ax.legend(fontsize=7); ax.set_title("per-patient counts", fontsize=9); ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[nrow_hist + 1, 4:6])
    psize = m.sum(-1)[m.any(-1)]
    ax.hist(psize, bins=np.arange(0.5, F + 1.5), color="#8172B2")
    ax.set_xlabel("features measured at the same timestep (panel size)")
    ax.set_title(f"co-occurrence: mean {psize.mean():.2f}, singleton {(psize == 1).mean() * 100:.0f}%", fontsize=9)
    ax.set_xticks(range(1, F + 1)); ax.tick_params(labelsize=7)

    fig.suptitle(f"{args.prefix} / {os.path.basename(args.root.rstrip('/'))} / {args.split}: N={N}, T={T}, F={F}", fontsize=13, y=0.995)
    out = os.path.join(args.out, f"{args.prefix}_{args.split}_overview.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")

    # per-feature summary table next to the figure
    rows = ["feature,n_observed,obs_rate_%,mean,std,frac_at_min_%,frac_at_max_%"]
    for f in range(F):
        v = d[:, :, f][m[:, :, f]]
        if v.size:
            rows.append(f"{feats[f]},{v.size},{m[:, :, f].mean() * 100:.4f},{v.mean():.4f},{v.std():.4f},{(v == vmin).mean() * 100:.2f},{(v == vmax).mean() * 100:.2f}")
    with open(os.path.join(args.out, f"{args.prefix}_{args.split}_feature_summary.csv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print("saved", out)

    # --- separate figure: rasters for many patients, spread over train/val/test ---
    if args.n_raster_all <= 0:
        return
    tag = args.split.split("_", 1)[1] if "_" in args.split else ""   # e.g. "train_qnone_w228" -> keep the tag
    splits = [f"{sp}_{tag}" if tag else sp for sp in ("train", "val", "test")
              if load_split_arrays(args.root, args.prefix, f"{sp}_{tag}" if tag else sp, "mask") is not None]
    per = [args.n_raster_all // len(splits) + (1 if i < args.n_raster_all % len(splits) else 0) for i in range(len(splits))]
    picks = []
    for sp, n_sp in zip(splits, per):
        dd = load_split_arrays(args.root, args.prefix, sp, "data")
        mm = load_split_arrays(args.root, args.prefix, sp, "mask")
        idx = rng.choice(len(mm), min(n_sp, len(mm)), replace=False)
        for i in sorted(idx):
            picks.append((sp, int(i), np.asarray(dd[i]), np.asarray(mm[i]).astype(bool)))
    ncols = 5
    nrows = int(np.ceil(len(picks) / ncols))
    fig2, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.6 * nrows), squeeze=False)
    for k, (sp, i, di, mi) in enumerate(picks):
        ax = axes[k // ncols, k % ncols]
        t_idx, f_idx = np.where(mi)
        ax.scatter(t_idx, f_idx, c=di[mi], cmap="coolwarm", vmin=vmin, vmax=vmax, s=7, marker="s", linewidths=0)
        title = f"{sp} #{i}: {len(t_idx)} obs / {len(np.unique(t_idx))} times"
        if args.grid_every > 0:
            for g in range(0, T, args.grid_every):
                ax.axvline(g, color="k", lw=0.35, alpha=0.3, zorder=0)
            title += f" / {(np.unique(t_idx) % args.grid_every == 0).mean() * 100:.0f}% on {args.grid_every}-boundary"
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-T * 0.01, T * 1.01); ax.set_ylim(-0.7, F - 0.3)
        ax.set_yticks(range(F)); ax.set_yticklabels(short if k % ncols == 0 else [], fontsize=6)
        ax.tick_params(axis="x", labelsize=6)
    for k in range(len(picks), nrows * ncols):
        axes[k // ncols, k % ncols].axis("off")
    fig2.suptitle(f"{args.prefix} / {os.path.basename(args.root.rstrip('/'))}: observation rasters, {len(picks)} patients "
                  f"({', '.join(f'{sp} {n}' for sp, n in zip(splits, per))}); vertical lines every {args.grid_every} steps", fontsize=12, y=0.995)
    fig2.tight_layout(rect=(0, 0, 1, 0.985))
    out2 = os.path.join(args.out, f"{args.prefix}_rasters_{len(picks)}.png")
    fig2.savefig(out2, dpi=100, bbox_inches="tight")
    print("saved", out2)


if __name__ == "__main__":
    main()
