#!/usr/bin/env python
"""Summarize downstream-suite runs into CSV and LaTeX table rows."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path


DATASETS = ("eicu", "p12", "mimic3", "mimic4")
METHOD_ORDER = (
    ("Real", "real"),
    ("Append", "append"),
    ("BSGAL", "bsgal"),
    ("FSL", "fsl"),
    ("TarDiff", "tardiff"),
    ("GenMix", "genmix"),
    ("SemAug", "semaug"),
    ("Entropy", "entropy"),
    ("w/o Inv. Class Samp.", "wo_inv"),
    ("w/o BALD", "wo_bald"),
    ("w/o Latent Mixup", "wo_mixup"),
    ("ChronoBoost", "chronoboost"),
    ("ChronoBoost + Ensemble", "chronoboost_ensemble"),
)


def _parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    if math.isnan(parsed):
        return None
    return parsed


def _fmt(vals: list[float], digits: int = 3) -> str:
    if not vals:
        return r"--{\scriptsize$\pm$--}"
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return rf"{mean:.{digits}f}{{\scriptsize$\pm${std:.{digits}f}}}"


def _bold(cell: str) -> str:
    return rf"\textbf{{{cell}}}" if not cell.startswith("--") else cell


def load_groups(results_csv: Path) -> dict[tuple[str, str], dict[str, list[float]]]:
    groups: dict[tuple[str, str], dict[str, list[float]]] = {}
    with results_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status", row.get("exit_code", "")) not in ("ok", "0"):
                continue
            auroc = _parse_float(row.get("auroc"))
            auprc = _parse_float(row.get("auprc"))
            if auroc is None or auprc is None:
                continue
            key = (row["dataset"], row["method"])
            groups.setdefault(key, {"auroc": [], "auprc": []})
            groups[key]["auroc"].append(auroc)
            groups[key]["auprc"].append(auprc)
    return groups


def write_summary(groups: dict[tuple[str, str], dict[str, list[float]]], out_csv: Path) -> None:
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "method", "n", "auroc_mean", "auroc_std", "auprc_mean", "auprc_std"])
        for dataset in DATASETS:
            for _, method in METHOD_ORDER:
                vals = groups.get((dataset, method), {"auroc": [], "auprc": []})
                aurocs = vals["auroc"]
                auprcs = vals["auprc"]
                if not aurocs:
                    writer.writerow([dataset, method, 0, "", "", "", ""])
                    continue
                writer.writerow(
                    [
                        dataset,
                        method,
                        len(aurocs),
                        f"{statistics.mean(aurocs):.6f}",
                        f"{statistics.stdev(aurocs):.6f}" if len(aurocs) > 1 else "0.000000",
                        f"{statistics.mean(auprcs):.6f}",
                        f"{statistics.stdev(auprcs):.6f}" if len(auprcs) > 1 else "0.000000",
                    ]
                )


def write_latex(groups: dict[tuple[str, str], dict[str, list[float]]], out_tex: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main downstream utility results. Higher is better for all metrics. We compare real-only training, representative augmentation baselines, and ChronoBoost across four datasets.}",
        r"\label{tab:main-downstream}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"& \multicolumn{2}{c}{eICU} & \multicolumn{2}{c}{P12} & \multicolumn{2}{c}{MIMIC-III} & \multicolumn{2}{c}{MIMIC-IV} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Method & AUROC $\uparrow$ & AUPRC $\uparrow$ & AUROC $\uparrow$ & AUPRC $\uparrow$ & AUROC $\uparrow$ & AUPRC $\uparrow$ & AUROC $\uparrow$ & AUPRC $\uparrow$ \\",
        r"\midrule",
    ]
    for label, method in METHOD_ORDER:
        if method == "wo_inv":
            lines.append(r"\midrule")
        cells: list[str] = []
        for dataset in DATASETS:
            vals = groups.get((dataset, method), {"auroc": [], "auprc": []})
            auroc = _fmt(vals["auroc"])
            auprc = _fmt(vals["auprc"])
            if method in ("chronoboost", "chronoboost_ensemble"):
                auroc = _bold(auroc)
                auprc = _bold(auprc)
            cells.extend([auroc, auprc])
        row = f"{label} & " + " & ".join(cells) + r" \\"
        if method in ("chronoboost", "chronoboost_ensemble"):
            row = r"\rowcolor{gray!20}" + "\n" + row
        lines.append(row)
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    out_tex.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("--summary_csv", type=Path)
    parser.add_argument("--latex", type=Path)
    args = parser.parse_args()

    results_csv = args.results_csv
    summary_csv = args.summary_csv or results_csv.with_name("summary_mean_std.csv")
    latex = args.latex or results_csv.with_name("main_downstream_table.tex")

    groups = load_groups(results_csv)
    write_summary(groups, summary_csv)
    write_latex(groups, latex)
    print(f"summary_csv={summary_csv}")
    print(f"latex={latex}")


if __name__ == "__main__":
    main()
