"""Integrity audit for a preprocessed sparse-grid dataset cache (data + mask).

Runs the checks used on eICU min_true (2026-09-16) so every dataset gets the
same scrutiny: split sizes and label alignment, cross-split duplicates,
mask value set / NaN, mask<->data consistency (leaks and observed-zero cells),
zero-observation and monitor-stream patients, per-feature ranges and
boundary atoms, grid-quantization (phase within the hour) vs periodicity
(exact gap spikes), truncation coverage for given caps, co-occurrence stats.

    python scripts/audit_sparse_dataset.py --root <dir> --prefix mimic3 \
        --max_occasions 256 --max_events 1024 [--grid_every 60]
"""
import argparse
import glob
import json
import os

import numpy as np


def load_split(root, prefix, sp, kind):
    files = sorted(glob.glob(os.path.join(root, f"{prefix}_{sp}_{kind}_*.npy")))
    if not files:   # Activity layout: ..._class{c}.npy / ..._mask{c}.npy, 7 classes
        alt = "class" if kind == "data" else kind
        files = sorted(glob.glob(os.path.join(root, f"{prefix}_{sp}_{alt}[0-9]*.npy")))
    if not files:
        return None
    return np.concatenate([np.load(f, mmap_mode="r") for f in files])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--max_occasions", type=int, default=None)
    ap.add_argument("--max_events", type=int, default=None)
    ap.add_argument("--grid_every", type=int, default=60)
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()
    splits = args.splits.split(",")

    meta_path = os.path.join(args.root, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    # ---------- A. files / structure ----------
    print("== A. files ==")
    hashes = {}
    D, M = {}, {}
    for sp in splits:
        d = load_split(args.root, args.prefix, sp, "data"); m = load_split(args.root, args.prefix, sp, "mask")
        l = load_split(args.root, args.prefix, sp, "label")
        if d is None:
            print(f"  [{sp}] missing"); continue
        m = m.astype(bool) if m is not None else None
        D[sp], M[sp] = d, m
        n0 = len(np.load(os.path.join(args.root, f"{args.prefix}_{sp}_label_0.npy"))) if l is not None else None
        lab_ok = None if l is None else bool((np.asarray(l[:n0]) == 0).all() and (np.asarray(l[n0:]) == 1).all())
        print(f"  [{sp}] N={len(d)} T={d.shape[1]} F={d.shape[2]} dtype={d.dtype} | mask: {'none' if m is None else f'{m.dtype} shape ok={m.shape == d.shape}'} "
              f"| label pos rate={None if l is None else round(float(np.mean(l)), 3)} label/_0_1 order ok={lab_ok} | NaN={int(np.isnan(np.asarray(d)).sum())}")
        hashes[sp] = set(hash(np.asarray(x).tobytes()) for x in d)
    for a in splits:
        for b in splits:
            if a < b and a in hashes and b in hashes:
                print(f"  duplicate rows {a}∩{b}: {len(hashes[a] & hashes[b])}")

    ref = next((sp for sp in splits if sp in D and M.get(sp) is not None), None)
    if ref is None:
        print("no split with a mask; stopping"); return
    d, m = np.asarray(D[ref]), M[ref]
    N, T, F = d.shape
    feats = meta.get("features", [f"f{i}" for i in range(F)])

    # ---------- B. mask <-> data ----------
    print(f"== B. mask <-> data ({ref}) ==")
    for sp in splits:
        if sp in M and M[sp] is not None:
            mm = M[sp]; dd = np.asarray(D[sp])
            print(f"  [{sp}] mask values={np.unique(mm[:200]).tolist()} | mask0&data!=0 (leak/ffill)={int((~mm & (dd != 0)).sum())} | mask1&data==0 (observed zeros)={int((mm & (dd == 0)).sum())} "
                  f"({(mm & (dd == 0)).sum() / max(mm.sum(), 1) * 100:.2f}% of observed)")
    ev = m.sum((1, 2)); occ = m.any(-1).sum(1)
    print(f"  zero-observation patients: {int((ev == 0).sum())} | monitor-stream (occasions > T/2={T // 2}): {int((occ > T // 2).sum())}")
    pz = (m & (d == 0)).sum((0, 1)); po = m.sum((0, 1))
    worst = np.argsort(-np.where(po > 0, pz / np.maximum(po, 1), 0))[:3]
    print("  observed-zero share, worst features: " + ", ".join(f"{feats[i]}={pz[i] / max(po[i], 1) * 100:.1f}%" for i in worst))

    # ---------- C. values / scale ----------
    print(f"== C. values ({ref}, observed cells) ==")
    obs_vals = d[m]
    print(f"  stored range [{obs_vals.min():.3f}, {obs_vals.max():.3f}]  ({'MinMax(-1,1)' if obs_vals.min() >= -1.001 and obs_vals.max() <= 1.001 else 'raw/other units'})")
    lo, hi = meta.get("minmax_lo"), meta.get("minmax_hi")
    print(f"  {'#':>2} {'feature':22s} {'n_obs':>8} {'obs%':>6} {'mean':>7} {'std':>6} {'@min%':>6} {'@max%':>6}" + ("  raw lo..hi" if lo else ""))
    vmin, vmax = obs_vals.min(), obs_vals.max()
    flags = []
    for f in range(F):
        v = d[:, :, f][m[:, :, f]]
        if v.size == 0:
            print(f"  {f:2d} {feats[f][:22]:22s} {'never observed':>8}"); continue
        a_lo, a_hi = (v == vmin).mean() * 100, (v == vmax).mean() * 100
        line = f"  {f:2d} {feats[f][:22]:22s} {v.size:8d} {m[:, :, f].mean() * 100:6.3f} {v.mean():7.3f} {v.std():6.3f} {a_lo:6.2f} {a_hi:6.2f}"
        if lo:
            line += f"  {lo[f]:.3g}..{hi[f]:.3g}"
        print(line)
        if v.std() < 0.05: flags.append(f"{feats[f]}: tiny std {v.std():.3f} (compressed band / unit mixing?)")
        if max(a_lo, a_hi) > 5: flags.append(f"{feats[f]}: {max(a_lo, a_hi):.0f}% at a boundary (ceiling or clip)")
    for s in flags: print("  ! " + s)
    if "test" in D and M.get("test") is not None:
        tv = np.asarray(D["test"])[M["test"]]
        print(f"  test observed values outside train stored range: {int(((tv < vmin) | (tv > vmax)).sum())}")

    # ---------- D. time axis ----------
    print(f"== D. time axis ({ref}) ==")
    occupied = m.any(-1); b_idx, t_idx = np.where(occupied)
    g = args.grid_every
    print(f"  obs rate overall {m.mean() * 100:.3f}% | at t=0 {m[:, 0].mean() * 100:.3f}% | at t=1 {m[:, 1].mean() * 100:.3f}% | at t=T-1 {m[:, -1].mean() * 100:.3f}% | patients with obs at t=0: {occupied[:, 0].mean() * 100:.1f}%")
    for q in (g, 30, 15, 10, 5):
        if q <= T:
            print(f"  occasion times on multiples of {q:3d}: {(t_idx % q == 0).mean() * 100:6.2f}%  (uniform {100 / q:.2f}%)")
    gaps = np.concatenate([np.diff(np.where(occupied[i])[0]) for i in range(N) if occupied[i].sum() > 1])
    print(f"  consecutive-occasion gaps: median {np.median(gaps):.0f} | exactly {g}: {(gaps == g).mean() * 100:.1f}% | in [{g - 5},{g + 5}]: {((gaps >= g - 5) & (gaps <= g + 5)).mean() * 100:.1f}% | exactly 15/30/120: "
          f"{(gaps == 15).mean() * 100:.1f}/{(gaps == 30).mean() * 100:.1f}/{(gaps == 120).mean() * 100:.1f}% | multiples of {g}: {(gaps % g == 0).mean() * 100:.1f}%")

    # ---------- E. counts / truncation / co-occurrence ----------
    print(f"== E. counts ({ref}) ==")
    print(f"  occasions/pt mean {occ.mean():.1f} p99 {np.percentile(occ, 99):.0f} p99.9 {np.percentile(occ, 99.9):.0f} max {occ.max()}")
    print(f"  events/pt    mean {ev.mean():.1f} p99 {np.percentile(ev, 99):.0f} p99.9 {np.percentile(ev, 99.9):.0f} max {ev.max()}")
    if args.max_occasions:
        print(f"  cap max_occasions={args.max_occasions}: {(occ > args.max_occasions).sum()} pts over ({(occ > args.max_occasions).mean() * 100:.2f}%), {np.clip(occ - args.max_occasions, 0, None).sum() / occ.sum() * 100:.2f}% of occasions beyond cap")
    if args.max_events:
        print(f"  cap max_events={args.max_events}: {(ev > args.max_events).sum()} pts over ({(ev > args.max_events).mean() * 100:.2f}%), {np.clip(ev - args.max_events, 0, None).sum() / ev.sum() * 100:.2f}% of events beyond cap")
    psize = m.sum(-1)[occupied]
    print(f"  co-occurrence: features/occasion mean {psize.mean():.2f}, singleton {(psize == 1).mean() * 100:.1f}%, distinct panels {len(np.unique(np.packbits(m[occupied], axis=1), axis=0))}")


if __name__ == "__main__":
    main()
