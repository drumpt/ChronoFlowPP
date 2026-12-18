"""CoOb-MMD²: a per-stay replacement for the pooled CoOb, scored on saved evaluations (events.npz), no sampling.

Per stay i, over its occupied time bins O_i (bins of 1 grid step, as CoOb), the co-observation vector
    v_i[f<g] = |{t in O_i : f and g both observed at t}| / |O_i|.
CoOb-MMD² = Gaussian-kernel MMD² (utils.paper_metrics.mmd_squared, the Pattern-MMD² estimator) between the real
reference's {v_i} and the generated {v_i}. The bandwidth is the median distance on training stays only (disjoint
from every floor subsample), fixed per dataset. Unlike the pooled CoOb, it compares the distribution of stays,
so per-stay consistency and diversity count.

Also printed, with the pooled CoOb beside it (same reference):
  * floor: K disjoint train subsamples of the reference size vs the reference (real-vs-real);
  * pooled-panel shuffle: the reference's occupied bins keep their times but take panels drawn from the pooled
    train panels (pooled pair rates kept, per-stay structure destroyed; what an occasion-iid generator does);
  * collapse: 50 train stays repeated to the reference size (no diversity).

    OBSFLOW_DATASET=eicu python scripts/metrics/coob_mmd.py K OUT.json label=GLOB [label=GLOB ...]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import os  # noqa: E402
DATASET = os.environ.get("OBSFLOW_DATASET", "eicu")  # the dataset whose train split sets the bandwidth
CONFIG = HERE.parents[1] / f"config/snapshotflow/{DATASET}.yaml"
from utils.io_utils import instantiate_from_config  # noqa: E402
from utils.irregular_trainer import read_pattern_masks  # noqa: E402
from utils.paper_metrics import mmd_squared, _median_distance  # noqa: E402
from utils.set_metrics import eventize_grid_with_mask, run_coob_metric  # noqa: E402


def pair_vectors(mask, batch=256):
    mask = np.asarray(mask, dtype=bool)
    n, _, f = mask.shape
    iu = np.triu_indices(f, k=1)
    out = np.zeros((n, len(iu[0])), dtype=np.float64)
    for s in range(0, n, batch):
        m = mask[s:s + batch].astype(np.float32)
        occ = (m.sum(-1) > 0).sum(1).astype(np.float64)
        co = np.einsum("btf,btg->bfg", m, m, optimize=True)[:, iu[0], iu[1]]
        out[s:s + batch] = co / np.maximum(occ, 1.)[:, None]
    return out


def pooled_coob(ref_mask, mask):
    z = lambda m: eventize_grid_with_mask(np.zeros(m.shape, dtype=np.float32), m, max_events=None)
    return float(run_coob_metric(z(ref_mask), z(mask), num_types=ref_mask.shape[-1], time_bin_size=1)["score"])


def stored_coob(npz):
    d = json.load(open(Path(npz).parent / "metrics.json"))
    m = d.get("metrics", {})
    m = m.get("metrics", m)
    return m.get("CoOb")


def main(K, out_path, groups):
    groups = [g.split("=", 1) for g in groups]
    files = {label: sorted(glob.glob(pat)) for label, pat in groups}
    first = next(f for fs in files.values() for f in fs)
    z0 = np.load(first)
    ref = z0["real_mask"].astype(bool)
    ref_ids = z0["reference_ids"]
    n = len(ref)

    cfg = yaml.safe_load(CONFIG.read_text())
    spec = cfg["dataloader"]["train_dataset"]
    spec["params"].update(split="train", period="train", output_dir=str(HERE / "scratch"))
    spec["params"]["data_root"] = str(HERE.parents[1] / spec["params"]["data_root"])
    data = instantiate_from_config(spec)
    perm = np.random.default_rng(777).permutation(len(data))
    n_cal = min(2048, len(data) // 4)
    cal_mask = read_pattern_masks(data, np.sort(perm[:n_cal])).astype(bool)
    bw = _median_distance(pair_vectors(cal_mask))
    K = min(K, (len(data) - n_cal) // n)

    vr = pair_vectors(ref)
    res = {"dataset": DATASET, "reference_stays": n, "bandwidth": bw, "train_stays": len(data),
           "calibration_stays": n_cal, "floor": [], "sanity": {}, "runs": {}}

    for k in range(K):
        ids = np.sort(perm[n_cal + k * n:n_cal + (k + 1) * n])
        m = read_pattern_masks(data, ids).astype(bool)
        row = {"coob_mmd": mmd_squared(vr, pair_vectors(m), bw), "coob": pooled_coob(ref, m)}
        res["floor"].append(row)
        print(f"floor {k}: CoOb-MMD² {row['coob_mmd']:.3e}  CoOb {row['coob']:.4f}", flush=True)

    rng = np.random.default_rng(778)
    panels = cal_mask[cal_mask.any(-1)]
    occ = ref.any(-1)
    shuf = np.zeros_like(ref)
    shuf[occ] = panels[rng.integers(len(panels), size=int(occ.sum()))]
    few = cal_mask[rng.choice(len(cal_mask), 50, replace=False)]
    coll = few[np.arange(n) % 50]
    for name, m in (("pooled_panel_shuffle", shuf), ("collapse_50", coll)):
        row = {"coob_mmd": mmd_squared(vr, pair_vectors(m), bw), "coob": pooled_coob(ref, m)}
        res["sanity"][name] = row
        print(f"{name}: CoOb-MMD² {row['coob_mmd']:.3e}  CoOb {row['coob']:.4f}", flush=True)

    for label, fs in files.items():
        res["runs"][label] = []
        for f in fs:
            z = np.load(f)
            if not np.array_equal(z["reference_ids"], ref_ids):
                print(f"SKIP (other reference): {f}", flush=True)
                continue
            row = {"file": f, "coob_mmd": mmd_squared(vr, pair_vectors(z["generated_mask"]), bw),
                   "coob": stored_coob(f)}
            res["runs"][label].append(row)
            print(f"{label}: CoOb-MMD² {row['coob_mmd']:.3e}  CoOb {row['coob']}  {f}", flush=True)
        json.dump(res, open(out_path, "w"), indent=1)

    print("\nsummary (mean ± SD over runs):")
    fl = np.array([r["coob_mmd"] for r in res["floor"]])
    print(f"floor        CoOb-MMD² {fl.mean():.3e} ± {fl.std(ddof=1) if len(fl) > 1 else 0:.3e}")
    for label, rows in res["runs"].items():
        a = np.array([r["coob_mmd"] for r in rows])
        if len(a):
            print(f"{label:24s} CoOb-MMD² {a.mean():.3e} ± {a.std(ddof=1) if len(a) > 1 else 0:.3e} (n={len(a)})")
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3:])
