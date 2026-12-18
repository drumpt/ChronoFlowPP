#!/usr/bin/env python
"""Print the latest AUROC/AUPRC row from a downstream result CSV."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: read_downstream_result.py CSV [CSV ...]")
    for raw in sys.argv[1:]:
        path = Path(raw)
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open(newline="")))
        if not rows:
            continue
        row = rows[-1]
        print(
            ",".join(
                [
                    row.get("auroc", ""),
                    row.get("auprc", ""),
                    row.get("train_real", ""),
                    row.get("train_fake", row.get("train_syn", "")),
                    row.get("train_total", ""),
                    row.get("test_size", ""),
                ]
            )
        )
        return
    print(",,,,,")


if __name__ == "__main__":
    main()
