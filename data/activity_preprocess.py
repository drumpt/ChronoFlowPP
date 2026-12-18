"""Rebuild UCI Person Activity (Localization) windows with a leak-free split.

The shipped ``activity_*_qnone_w228_raw_rand_*`` cache came from SPAM's ``data.pt``:
50-step windows cut every 25 steps (half overlap) and then split *by window*
at random, so 91% of test windows share 25 of their 50 steps with a train
window. This script reads the raw ``ConfLongDemo_JSI.txt`` and keeps SPAM's
conventions for everything except the split:

  * time is quantized to 10 ms ticks (``round((t - t0) / 1e5)``, t in 100 ns);
    readings of the same tag in the same tick are averaged, readings of
    different tags in the same tick share the timestep (that is what makes
    a "panel");
  * a window = a fixed span of T = 228 ticks (2.28 s), NOT "50 timesteps":
    with a fixed span the number of observations per window is data
    (69 occasions / 207 events median, varying with sensor dropout) instead
    of a constant, and the grid has no structurally empty tail. Windows are
    cut from each recording's start; a window keeps its own tick offsets;
  * per-window label = majority vote over the 7 merged classes;
  * split is by RECORDING: each of the 5 subjects has 5 recordings, of which
    3 go to train, 1 to val, 1 to test (chosen with --seed), so no window
    shares raw samples across splits and every split has all 5 subjects;
  * train windows use stride T/2 (overlap only within train = augmentation);
    val/test windows use stride T (non-overlapping).

Also fixes SPAM's label typo: the raw file says "standing up from sitting on
the ground" (2,848 rows) but SPAM looks for "standing up from sit on grnd",
so those rows were unlabeled (class 4 here).

Output (same layout the loader already reads, 7 classes):
  activity_{split}_class{c}.npy  (N, 228, 12) float32, raw metres, 0 = unobserved
  activity_{split}_mask{c}.npy   (N, 228, 12) uint8
  meta.json                      window / record ids / class counts per split
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

TAG_IDS = ["010-000-024-033", "010-000-030-096", "020-000-033-111", "020-000-032-221"]  # ankle L/R, chest, belt
TAG_IDX = {t: i for i, t in enumerate(TAG_IDS)}
LABEL_DICT = {
    "walking": 0, "falling": 1, "lying": 2, "lying down": 2, "sitting": 3, "sitting down": 3,
    "standing up from lying": 4, "standing up from sitting": 4, "standing up from sitting on the ground": 4,
    "on all fours": 5, "sitting on the ground": 6,
}
N_CLASSES, F = 7, 12


def read_recordings(path):
    """record_id -> sorted list of (tick, tag, xyz, class)."""
    recs = defaultdict(list)
    with open(path) as fh:
        for line in fh:
            rid, tag, t, _date, x, y, z, label = line.strip().split(",")
            recs[rid].append((int(t), TAG_IDX[tag], (float(x), float(y), float(z)), LABEL_DICT[label]))
    out = {}
    for rid, rows in recs.items():
        rows.sort(key=lambda r: r[0])
        t0 = rows[0][0]
        out[rid] = [(int(round((t - t0) / 1e5)), tag, xyz, c) for t, tag, xyz, c in rows]
    return out


def to_timesteps(rows):
    """Collapse rows to distinct ticks: list of (tick, vals[12], mask[12], label_counts[7])."""
    steps = []
    for tick, tag, xyz, c in rows:
        if not steps or steps[-1][0] != tick:
            steps.append([tick, np.zeros(F, np.float32), np.zeros(F, np.uint8), np.zeros(N_CLASSES, np.int64), np.zeros(4, np.int64)])
        s = steps[-1]
        n = s[4][tag]
        s[1][tag * 3:(tag + 1) * 3] = (s[1][tag * 3:(tag + 1) * 3] * n + np.asarray(xyz, np.float32)) / (n + 1)  # same-tick same-tag -> mean
        s[2][tag * 3:(tag + 1) * 3] = 1
        s[3][c] += 1
        s[4][tag] += 1
    return steps


def windows(steps, T, stride):
    """Yield (grid vals, grid mask, label) per fixed-span window [start, start + T) ticks."""
    ticks = np.array([s[0] for s in steps])
    for start in range(0, int(ticks[-1]) - T + 1, stride):
        lo, hi = np.searchsorted(ticks, start), np.searchsorted(ticks, start + T)
        vals = np.zeros((T, F), np.float32); mask = np.zeros((T, F), np.uint8); lab = np.zeros(N_CLASSES, np.int64)
        for tick, v, m, lc, _ in steps[lo:hi]:
            vals[tick - start] = v; mask[tick - start] = m; lab += lc
        if lab.sum() == 0:
            continue
        yield vals, mask, int(lab.argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.expanduser("~/hdd/SPAM/data/PersonActivity/PersonActivity/raw/ConfLongDemo_JSI.txt"))
    ap.add_argument("--out", default="data/datasets/activity")
    ap.add_argument("--window", type=int, default=228)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    recs = read_recordings(args.raw)
    persons = sorted({r[0] for r in recs})
    rng = np.random.default_rng(args.seed)
    split_of = {}
    for p in persons:
        ids = sorted(r for r in recs if r[0] == p); rng.shuffle(ids)
        split_of[ids[0]] = "test"; split_of[ids[1]] = "val"
        for r in ids[2:]:
            split_of[r] = "train"
    print("recordings:", {sp: sorted(r for r, s in split_of.items() if s == sp) for sp in ("train", "val", "test")}, flush=True)

    per = {sp: {c: [] for c in range(N_CLASSES)} for sp in ("train", "val", "test")}
    meta = {sp: {"records": [], "n_windows": 0} for sp in per}
    for rid, rows in sorted(recs.items()):
        sp = split_of[rid]
        steps = to_timesteps(rows)
        stride = args.window // 2 if sp == "train" else args.window
        for vals, mask, c in windows(steps, args.window, stride):
            per[sp][c].append((vals, mask)); meta[sp]["n_windows"] += 1
        meta[sp]["records"].append(rid)

    os.makedirs(args.out, exist_ok=True)
    for sp in per:
        counts = []
        for c in range(N_CLASSES):
            items = per[sp][c]
            vals = np.stack([v for v, _ in items]) if items else np.zeros((0, args.window, F), np.float32)
            mask = np.stack([m for _, m in items]) if items else np.zeros((0, args.window, F), np.uint8)
            np.save(f"{args.out}/activity_{sp}_class{c}.npy", vals)
            np.save(f"{args.out}/activity_{sp}_mask{c}.npy", mask)
            counts.append(len(items))
        meta[sp]["class_counts"] = counts
        print(f"  {sp}: {meta[sp]['n_windows']} windows, classes {counts}, records {meta[sp]['records']}", flush=True)
    meta["note"] = ("split by recording (3/1/1 per subject); fixed-span windows of T ticks, train stride T/2, val/test stride T; ticks = 10 ms; "
                    "values raw metres, 0 = unobserved; label = per-window majority of 7 merged classes")
    meta["seed"] = args.seed; meta["window"] = args.window
    json.dump(meta, open(f"{args.out}/meta.json", "w"), indent=2)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
