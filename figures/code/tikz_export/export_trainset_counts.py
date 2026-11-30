"""Data tables for the TikZ version of fig:trainset-counts (figures/tikz/trainset_counts.tex).

Reads paper/data/fig_trainset_counts.json, which fig_trainset_counts.py wrote and which holds exactly the
clips and fish per count bucket that its four pies draw. Nothing is recomputed from the splits.

  trainset_counts_wedges.dat   one row per drawn wedge: pie (0 = CVe-574 clips, 1 = ADFG-11k clips,
                               2 = CVe-574 fish, 3 = ADFG-11k fish), bucket, start and end angle (degrees,
                               clockwise from 12 o'clock), share, rounded percent, label placement
  trainset_counts_pies.dat     the total under each pie's title

    python figures/code/tikz_export/export_trainset_counts.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pie_tables import HEADER, wedge_rows  # noqa: E402

SRC = Path(f"{LADS_REPO}/paper/data/fig_trainset_counts.json")
OUT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "trainset_counts"
SETS = ["CVe-574", "ADFG-11k"]


def main() -> int:
    data = json.loads(SRC.read_text())
    pies = [(0, SETS[0], "clips"), (1, SETS[1], "clips"), (2, SETS[0], "fish"), (3, SETS[1], "fish")]
    rows, tot = [], []
    for p, name, what in pies:
        d = data[name]
        assert sum(d[what]) == d[f"n_{what}"], (name, what)
        rows += wedge_rows(p, d[what], skip_below=0.35, inside_min=7, r_in=0.62, r_out=1.16)
        tot.append(f"{p} {name} {what} {d[f'n_{what}']}")
    (OUT / f"{STEM}_wedges.dat").write_text(HEADER + "\n" + "\n".join(rows) + "\n")
    (OUT / f"{STEM}_pies.dat").write_text("pie set what n\n" + "\n".join(tot) + "\n")
    print(f"wrote {OUT}/{STEM}_wedges.dat ({len(rows)} wedges) and {STEM}_pies.dat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
