#!/usr/bin/env python3
"""Aggregate set_metrics_summary_seed*.csv into a per-dataset main table markdown.

Reads from output/neurips_final/<ds>_<model>/logs/set_metrics_summary_seed<N>.csv
and emits one markdown table per dataset, mean±std over completed seeds, with
the best (lowest) mean per column bolded.
"""
import csv, os, sys, glob, statistics, argparse, datetime

DATASETS = ["activity", "eicu", "mimic3", "mimic4", "p12"]
DATASET_DISPLAY = {
    "activity": "Activity", "eicu": "eICU",
    "mimic3": "MIMIC-III", "mimic4": "MIMIC-IV", "p12": "P12",
}

# (config_name, display_name) — order matters for table rows
MODELS = [
    ("timegan",                       "TimeGAN"),
    ("timevae",                       "TimeVAE"),
    ("timevqvae",                     "TimeVQVAE"),
    ("diffusionts",                   "Diffusion-TS"),
    ("flowts",                        "FlowTS"),
    ("tfm",                           "TFM"),
    ("final",                         "ChronoFlow"),
    ("final_conditional",             "ChronoFlow-C"),
]

# (csv_column, header_label) — all lower-is-better
METRICS = [
    ("Set-Discriminative",     "Set-Disc.↓"),
    ("Set-Correlational",      "Set-Corr.↓"),
    ("Pattern-Fidelity",       "Pat-Fid↓"),
    ("CoOb",                   "CoOb↓"),
    ("Time-Gap",               "Time-Gap↓"),
    ("Temporal-Neighborhood",  "T-Neigh↓"),
    ("Value-Local",            "V-Local↓"),
]

N_SEEDS = 5

def fmt(v):
    if v is None: return "—"
    if v == 0: return "0.0000"
    if abs(v) >= 100: return f"{v:.4f}"
    return f"{v:.4f}"

def aggregate(out_root, ds, model_cfg):
    """Return dict {metric: (mean, std, n_seeds)} or None if no seeds done."""
    rows = []
    for s in range(N_SEEDS):
        path = f"{out_root}/{ds}_{model_cfg}/logs/set_metrics_summary_seed{s}.csv"
        if not os.path.exists(path): continue
        with open(path) as f:
            r = list(csv.DictReader(f))
            if r: rows.append(r[0])
    if not rows:
        return None, 0
    out = {}
    for col, _ in METRICS:
        vals = []
        for r in rows:
            v = r.get(col, "")
            try:
                vals.append(float(v))
            except (ValueError, TypeError):
                pass
        if not vals:
            out[col] = (None, None)
        elif len(vals) == 1:
            out[col] = (vals[0], None)
        else:
            out[col] = (statistics.mean(vals), statistics.stdev(vals))
    return out, len(rows)

def render_cell(stats, is_best):
    if stats is None or stats[0] is None:
        return "—"
    mean, std = stats
    if std is None:
        s = fmt(mean)
    else:
        s = f"{fmt(mean)}±{fmt(std)}"
    if is_best:
        s = f"**{s}**"
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="output/neurips_final")
    ap.add_argument("--output", default="output/neurips_final/main_table_set_metrics.md")
    args = ap.parse_args()

    # Aggregate all (dataset, model) cells
    table = {}  # (ds, model_cfg) -> (stats_dict, n_seeds)
    for ds in DATASETS:
        for model_cfg, _ in MODELS:
            table[(ds, model_cfg)] = aggregate(args.out_root, ds, model_cfg)

    # Compute per-dataset totals and best-per-column
    lines = []
    title = "# ChronoFlow Main Table (Set-based Metrics)"
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    total_done = sum(n for (_, n) in table.values())
    total_cells = len(DATASETS) * len(MODELS) * N_SEEDS
    lines.append(title)
    lines.append("")
    lines.append(f"_Generated: {now}  ·  Progress: {total_done}/{total_cells} seed-cells completed_")
    lines.append("")
    lines.append("All 8 metrics are **lower-is-better (↓)**. Bold = best per column. "
                 "Cells reported as mean±std over completed seeds (out of 5). `—` = not yet completed.")
    lines.append("")

    for ds in DATASETS:
        # Per-dataset done count = sum of seeds across all models for this ds
        done = sum(table[(ds, mc)][1] for mc, _ in MODELS)
        cells = len(MODELS) * N_SEEDS
        lines.append(f"## {DATASET_DISPLAY[ds]} ({done}/{cells})")
        lines.append("")

        # Determine best (min mean) per column for this dataset
        best_per_col = {}
        for col, _ in METRICS:
            best_val = None
            best_keys = []
            for mc, _ in MODELS:
                stats, n = table[(ds, mc)]
                if not stats: continue
                m = stats.get(col, (None, None))[0]
                if m is None: continue
                if best_val is None or m < best_val:
                    best_val = m
                    best_keys = [mc]
                elif m == best_val:
                    best_keys.append(mc)
            best_per_col[col] = set(best_keys)

        # Header
        header = ["Method", "seeds"] + [label for _, label in METRICS]
        sep = ["---"] * len(header)
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(sep) + "|")

        # Rows
        for mc, disp in MODELS:
            stats, n = table[(ds, mc)]
            seeds_str = f"{n}/5" if n else "0/5"
            cells_row = [disp, seeds_str]
            for col, _ in METRICS:
                if stats is None:
                    cells_row.append("—")
                else:
                    is_best = mc in best_per_col[col]
                    cells_row.append(render_cell(stats[col], is_best))
            lines.append("| " + " | ".join(cells_row) + " |")
        lines.append("")

    out_md = "\n".join(lines)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        f.write(out_md)
    print(f"wrote {args.output}  ({len(lines)} lines, {total_done}/{total_cells} cells)")

if __name__ == "__main__":
    main()
