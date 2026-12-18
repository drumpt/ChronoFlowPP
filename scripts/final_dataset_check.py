"""One-shot A-E checklist over every canonical cache (min + hour) -> markdown report.

    python scripts/final_dataset_check.py > logs/final_dataset_check.md
"""
import glob, json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
STATIC_NAMES = {"age", "gender", "height", "weight", "icutype", "sex"}
DS = [("eicu", "data/datasets/eicu", "eicu", 384, 672), ("mimic3", "data/datasets/mimic3", "mimic3", 256, 1024),
      ("mimic4", "data/datasets/mimic4", "mimic4", 256, 1024), ("physionet12", "data/datasets/physionet12", "physionet12", 256, 1024)]

def load(root, pre, sp, kind):
    fs = sorted(glob.glob(f"{root}/{pre}_{sp}_{kind}_*.npy")) or sorted(glob.glob(f"{root}/{pre}_{sp}_{'class' if kind=='data' else kind}[0-9]*.npy"))
    return np.concatenate([np.load(f, mmap_mode="r") for f in fs]) if fs else None

def check(name, root, pre, cap_occ, cap_ev, grid=60):
    meta = json.load(open(f"{root}/meta.json")) if os.path.exists(f"{root}/meta.json") else {}
    feats = meta.get("features", [])
    out = [f"## {name}  (`{root}`)"]
    D, M, L = {}, {}, {}
    for sp in ("train", "val", "test"):
        D[sp] = np.asarray(load(root, pre, sp, "data")); M[sp] = np.asarray(load(root, pre, sp, "mask")); L[sp] = load(root, pre, sp, "label")
    hashes = {sp: set(hash(np.asarray(x).tobytes()) for x in D[sp]) for sp in D}
    # A
    rows = []
    for sp in D:
        d, m, l = D[sp], M[sp], L[sp]
        n0 = len(np.load(f"{root}/{pre}_{sp}_label_0.npy")) if l is not None else None
        lab_ok = None if l is None else bool((np.asarray(l[:n0]) == 0).all() and (np.asarray(l[n0:]) == 1).all())
        rows.append(f"| {sp} | {len(d)} | {d.shape[1]}x{d.shape[2]} | {d.dtype} | {m.dtype} {sorted(np.unique(m[:100]).tolist())} shape_ok={m.shape==d.shape} | {None if l is None else round(float(np.mean(l)),3)} order_ok={lab_ok} | NaN={int(np.isnan(d).sum())} inf={int(np.isinf(d).sum())} |")
    out += ["**A. files**", "| split | N | T x F | data | mask dtype/values | label rate / _0_1 order | NaN/inf |", "|---|---|---|---|---|---|---|"] + rows
    out.append(f"- A3 cross-split duplicate rows: train∩val={len(hashes['train']&hashes['val'])}, train∩test={len(hashes['train']&hashes['test'])}, val∩test={len(hashes['val']&hashes['test'])}")
    out.append(f"- A7 static-looking names among features: {[f for f in feats if f.lower() in STATIC_NAMES] or 'none'}; static file: {meta.get('static_columns','n/a')}")
    d, m = D["train"], M["train"].astype(bool); N, T, F = d.shape
    # B
    for sp in D:
        mm = M[sp].astype(bool); dd = D[sp]
        out.append(f"- B7/B8 [{sp}] leak (mask0&data≠0) = {int((~mm & (dd != 0)).sum())}; observed zeros = {int((mm & (dd == 0)).sum())} ({(mm & (dd == 0)).sum()/max(mm.sum(),1)*100:.2f}% of observed); B9 zero-obs patients = {int((mm.reshape(len(mm),-1).sum(1)==0).sum())}")
    # C
    obs = d[m]; vmin, vmax = obs.min(), obs.max()
    tv = D["test"][M["test"].astype(bool)]
    out.append(f"- C11 stored range [{vmin:.3f}, {vmax:.3f}] (MinMax lo/hi in meta: {'yes' if 'minmax_lo' in meta else 'no'}); C16 test values outside train range: {int(((tv<vmin)|(tv>vmax)).sum())}; outlier filter in meta: {'plausible_ranges' in meta or 'cohort' in meta}")
    atoms = []; tiny = []
    for j in range(F):
        v = d[:, :, j][m[:, :, j]]
        if v.size == 0: continue
        a = max((v == vmin).mean(), (v == vmax).mean()) * 100
        if a > 5: atoms.append(f"{feats[j] if feats else j}={a:.0f}%")
        if v.std() < 0.05: tiny.append(feats[j] if feats else j)
    out.append(f"- C13/C14 features with >5% at a boundary (real ceilings): {atoms or 'none'}; tiny-std features: {tiny or 'none'}")
    # D
    occ = m.any(-1); b, t = np.where(occ)
    first = m[:, :grid].mean() * 100; rest = m[:, grid:].mean() * 100
    gaps = np.concatenate([np.diff(np.where(occ[i])[0]) for i in range(N) if occ[i].sum() > 1])
    out.append(f"- D17 obs rate first {grid} steps {first:.3f}% vs rest {rest:.3f}%; D20 patients with obs at t=0: {occ[:,0].mean()*100:.1f}%")
    out.append(f"- D18 occasion times on multiples of {grid}: {(t % grid == 0).mean()*100:.2f}% (uniform {100/grid:.2f}%), of 5: {(t % 5 == 0).mean()*100:.1f}% (uniform 20%) → {'NO grid quantization' if (t % grid == 0).mean() < 3/grid else 'QUANTIZED?'}")
    out.append(f"- D19 gaps: median {np.median(gaps):.0f}, exactly {grid}: {(gaps==grid).mean()*100:.1f}%, 15/30/120: {(gaps==15).mean()*100:.1f}/{(gaps==30).mean()*100:.1f}/{(gaps==120).mean()*100:.1f}%")
    # carry-forward
    adj = (d[:, 1:] == d[:, :-1]) & m[:, 1:] & m[:, :-1]
    adj_first = adj[:, :grid].sum() / max((m[:, 1:grid+1]).sum(), 1) * 100
    rep = []
    for j in range(F):
        r = tot = 0
        for i in np.where(m[:, :, j].any(1))[0][:3000]:
            tt = np.where(m[i, :, j])[0]
            if len(tt) < 2: continue
            v = d[i, tt, j]; r += int((v[1:] == v[:-1]).sum()); tot += len(v) - 1
        rep.append((r / tot * 100) if tot else 0)
    worst = np.argsort(rep)[::-1][:3]
    out.append(f"- carry-forward: adjacent-step identical observed cells overall {adj.sum()/max(m[:,1:].sum(),1)*100:.2f}%, within first {grid} steps {adj_first:.2f}%; highest per-feature repeat rate: " + ", ".join(f"{feats[j] if feats else j}={rep[j]:.0f}%" for j in worst))
    # E
    n_occ = occ.sum(1); n_ev = m.sum((1, 2)); ps = m.sum(-1)[occ]
    out.append(f"- E22 occasions/pt mean {n_occ.mean():.1f} p99 {np.percentile(n_occ,99):.0f} max {n_occ.max()}; events/pt mean {n_ev.mean():.1f} p99 {np.percentile(n_ev,99):.0f} max {n_ev.max()}")
    out.append(f"- E23 cap {cap_occ}/{cap_ev}: {(n_occ>cap_occ).mean()*100:.2f}% / {(n_ev>cap_ev).mean()*100:.2f}% of patients over; E24 monitor streams (occ > T/2): {int((n_occ > T//2).sum())}; E25 features/occasion {ps.mean():.2f}, singleton {(ps==1).mean()*100:.1f}%")
    # hourly
    hroot = os.path.join(os.path.dirname(root), "hour")
    if os.path.isdir(hroot):
        hm = np.asarray(load(hroot, pre, "train", "mask")).astype(bool); hd = np.asarray(load(hroot, pre, "train", "data"))
        H = hd.shape[1]; blk = m[:, :H*60].reshape(N, H, 60, F).any(2)
        out.append(f"- hour cache: T={H}, mask == any(minute mask in block): {np.array_equal(blk, hm)}, leak: {int((~hm & (hd != 0)).sum())}, empty hour-cells {(~hm).mean()*100:.1f}% (no ffill), N={len(hd)}")
    return "\n".join(out)

def main():
    print("# Final dataset checklist (train split unless noted)\n")
    for name, base, pre, co, ce in DS:
        print(check(name, f"{base}/min", pre, co, ce)); print()
    # activity (7 classes, no labels files, grid 10 ticks)
    root = "data/datasets/activity"
    D = {sp: np.concatenate([np.load(f) for f in sorted(glob.glob(f"{root}/activity_{sp}_class*.npy"))]) for sp in ("train","val","test")}
    M = {sp: np.concatenate([np.load(f) for f in sorted(glob.glob(f"{root}/activity_{sp}_mask*.npy"))]).astype(bool) for sp in D}
    print("## activity  (`data/datasets/activity`)")
    for sp in D:
        d, m = D[sp], M[sp]
        print(f"- [{sp}] N={len(d)} T={d.shape[1]} F={d.shape[2]} NaN={int(np.isnan(d).sum())} mask values={sorted(np.unique(m).astype(int).tolist())} leak={int((~m&(d!=0)).sum())} observed zeros={int((m&(d==0)).sum())} empty windows={int((m.reshape(len(m),-1).sum(1)==0).sum())} occasions/window {m.any(-1).sum(1).mean():.1f} [{m.any(-1).sum(1).min()},{m.any(-1).sum(1).max()}] events {m.sum((1,2)).mean():.0f}")
    h = {sp: set(hash(x.tobytes()) for x in D[sp]) for sp in D}
    print(f"- A3 duplicate rows: train∩val={len(h['train']&h['val'])} train∩test={len(h['train']&h['test'])} val∩test={len(h['val']&h['test'])}")
    W = {}
    for sp in D:
        for i in range(len(D[sp])):
            t = np.where(M[sp][i].any(1))[0]; seq = tuple(tuple(np.round(D[sp][i, tj][M[sp][i, tj]], 4)) for tj in t); W[(sp, i)] = seq
    idx = {}
    for k, seq in W.items():
        for s in range(0, max(len(seq) - 20, 0) + 1, 5): idx.setdefault(seq[s:s+20], set()).add(k[0])
    print(f"- window-overlap leak (20-occasion value subsequences in >1 split): {sum(1 for v in idx.values() if len(v) > 1)} of {len(idx)}")
    d, m = D["train"], M["train"]; adj = (d[:, 1:] == d[:, :-1]) & m[:, 1:] & m[:, :-1]
    print(f"- carry-forward: adjacent-tick identical observed cells {adj.sum()/max(m[:,1:].sum(),1)*100:.2f}%; values raw metres range [{d[m].min():.2f}, {d[m].max():.2f}]; hour cache: n/a (10 ms ticks)")


if __name__ == "__main__":
    main()
