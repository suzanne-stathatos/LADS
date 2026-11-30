"""Data tables for the TikZ version of fig:testset-composition (figures/tikz/testset_composition.tex).

Reads paper/data/fig_testset_composition.json, which fig_testset_composition.py wrote. The figure draws the
"small" test set only (the 597 CVe-counted clips) by count bucket, by clips and by fish; that is the
small.bucket entry of the JSON.

  testset_composition_wedges.dat   one row per drawn wedge: pie (0 = clips, 1 = fish), bucket, angles, label
  testset_composition_pies.dat     the total in each pie's title

    python figures/code/tikz_export/export_testset_composition.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pie_tables import HEADER, wedge_rows  # noqa: E402

SRC = Path(f"{LADS_REPO}/paper/data/fig_testset_composition.json")
OUT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "testset_composition"


def main() -> int:
    sm = json.loads(SRC.read_text())["small"]
    rows, tot = [], []
    for p, what in enumerate(("clips", "fish")):
        assert sum(sm["bucket"][what]) == sm[f"n_{what}"], what
        rows += wedge_rows(p, sm["bucket"][what], skip_below=1.2, inside_min=8, r_in=0.6, r_out=1.14)
        tot.append(f"{p} {what} {sm[f'n_{what}']}")
    (OUT / f"{STEM}_wedges.dat").write_text(HEADER + "\n" + "\n".join(rows) + "\n")
    (OUT / f"{STEM}_pies.dat").write_text("pie what n\n" + "\n".join(tot) + "\n")
    print(f"wrote {OUT}/{STEM}_wedges.dat ({len(rows)} wedges) and {STEM}_pies.dat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
