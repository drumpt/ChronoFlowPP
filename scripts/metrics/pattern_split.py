"""pattern_split.py OUT.json label=GLOB ... : the two parts of the old Pattern-MMD², scored on saved evaluations (events.npz), no sampling.

Placement-MMD² ("when"), per feature: for feature f, the records that measure f at least once; each such record's
    f-mask is projected on the 32 calibrated low time frequencies and divided by the record's own count n_f (so it is the shape of
    WHEN f is measured, not how often); generated records are weighted by p_real(n_f) / p_gen(n_f) at their own integer n_f (no bins);
    Gaussian MMD² with the train-control median bandwidth of that feature; the score is the mean over features. "How many" and
    "which together" are left to Count-W1 and CoOb-MMD².
Count-W1 ("how many"): W1 between real and generated per-record sizes M (occasions), and the mean over features of W1 between real and
    generated per-record feature totals, both divided by the real test mean of M (scale-free).
Every label: mean ± SD over its files; also the train control of the first file ("floor")."""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance as W
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.paper_metrics import mmd_squared, _median_distance

def embed(mask, cal):
    t = np.linspace(0., 1., mask.shape[1]); f = np.asarray(cal["time_frequencies"]); ph = t[:, None] * f
    basis = np.concatenate((np.cos(ph), np.sin(ph)), 1) / np.sqrt(len(f))
    e = np.einsum("btf,tr->bfr", mask.astype(np.float32), basis, optimize=True)
    return (e / np.maximum(mask.sum((1, 2)), 1)[:, None, None]).reshape(len(mask), -1)

def score(real, fake, er, bw):
    Mr, Mf = real.any(2).sum(1), fake.any(2).sum(1); tr, tf = real.sum(1), fake.sum(1); s = Mr.mean()
    parts, lost = [], []
    for j in range(real.shape[2]):
        rr, ff, cc = real[:, :, j], fake[:, :, j], CTRL[:, :, j]
        nr, nf = rr.sum(1), ff.sum(1); kr, kf = nr > 0, nf > 0
        if kr.sum() < 2 or kf.sum() < 2: continue
        e = lambda m: embed(m[:, :, None], CAL)
        bwj = _median_distance(e(cc[cc.sum(1) > 0]))
        hr = np.bincount(nr[kr], minlength=max(nr.max(), nf.max()) + 1) / kr.sum(); hf = np.bincount(nf[kf], minlength=len(hr)) / kf.sum()
        w = hr[nf[kf]] / hf[nf[kf]]; lost.append(float(hr[hf == 0].sum()))
        if w.sum() <= 0: continue
        parts.append(wmmd(e(rr[kr]), e(ff[kf]), w, bwj) * 1e4)
    place = float(np.mean(parts)); lost = float(np.mean(lost))
    return dict(placement=place, lost_mass=lost, count_M=W(Mr, Mf) / s,
                count_feat=float(np.mean([W(tr[:, j], tf[:, j]) for j in range(tr.shape[1])])) / s, M=float(Mf.mean()))

def wmmd(a, b, w, bw, blk=512):
    """Unbiased-style MMD^2 between a (unit weights) and b with weights w: within-set sums exclude i == j, weights renormalised."""
    from scipy.spatial.distance import cdist
    def ksum(x, y, wx, wy, same):
        t = 0.
        for o in range(0, len(x), blk):
            K = np.exp(-cdist(x[o:o + blk], y, "sqeuclidean") / (2 * bw ** 2)); t += float(wx[o:o + blk] @ K @ wy)
        if same: t -= float((wx * wy).sum())
        return t
    wa = np.ones(len(a))
    kaa = ksum(a, a, wa, wa, True) / (len(a) ** 2 - len(a))
    kbb = ksum(b, b, w, w, True) / (w.sum() ** 2 - (w ** 2).sum())
    kab = ksum(a, b, wa, w, False) / (len(a) * w.sum())
    return max(0., kaa + kbb - 2 * kab)

out, CAL = {}, None
for arg in sys.argv[2:]:
    lab, pat = arg.split("=", 1); files = sorted(glob.glob(pat)); rows = []
    for p in files:
        z = np.load(p); cp = p.replace("events.npz", "calibration.json"); import os; cal = json.load(open(cp if os.path.exists(cp) else os.environ["CAL_FILE"]))
        if CAL is None:
            CAL = cal; R = z["real_mask"]; C = z["control_mask"]; CTRL = C; er = embed(R, CAL); bw = _median_distance(embed(C, CAL))
            out["floor"] = score(R, C, er, bw); print("floor (train control):", {k: round(v, 4) for k, v in out["floor"].items()}, "bandwidth", round(bw, 4), flush=True)
        rows.append(score(R, z["generated_mask"], er, bw))
    if not rows: print(lab, "no files"); continue
    agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.) for k in rows[0]}
    out[lab] = dict(agg, n=len(rows), per_file=rows)
    print(f"{lab}: n={len(rows)} " + " | ".join(f"{k} {m:.4f}±{s:.4f}" for k, (m, s) in agg.items()), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
