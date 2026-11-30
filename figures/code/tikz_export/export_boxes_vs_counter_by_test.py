"""Numbers behind fig:box_budget for its TikZ version (paper repo: figures/tikz/boxes_vs_counter_by_test.tex).

Same data preparation as draft_boxes_vs_counter_by_test.py's main(): the landed rows of
paper/data/2018_to_2021_season.csv, per box rung and test season the mean and seed s.d. (ddof 1) of nMNE
(upstream), nMANE and nMAE, and per test season the count model trained on 2018 (rung "kymograph") as the reference.
Rungs, buckets, metrics and the training box totals come from draft_boxes_vs_counter.py.
(Checked 2026-11-11: the matplotlib script re-rendered from the current CSV is pixel-identical to the paper's PDF.)

Writes to figures/tikz/data/ of the paper repo, <test> = id (tested 2018, S-ID) / ood (tested 2021, S-OOD):
  boxes_vs_counter_by_test_<test>.dat        one row per rung: x (0..6), boxes per track, training boxes, n seeds,
                                                nmne / nmane / nmae and their _sd
  boxes_vs_counter_by_test_ref_<test>.dat    the reference's mean at the panel's two x limits (dashed line)
  boxes_vs_counter_by_test_refband_<test>.dat  its mean +- s.d. as a closed rectangle (four corners)
  boxes_vs_counter_by_test_meta.tex          \boxbudgetXTickLabels: "boxes per track / training boxes" per rung

Run:
  python figures/code/tikz_export/export_boxes_vs_counter_by_test.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER

import argparse
import sys
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from draft_boxes_vs_counter import B18, B21, METRICS, RUNGS, train_boxes  # noqa: E402
from draft_boxes_vs_counter_by_test import REF  # noqa: E402
from paper_style import DATA_DIR  # noqa: E402

STEM = "boxes_vs_counter_by_test"
OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
COL = {"nMNE_up": "nmne", "nMANE": "nmane", "nMAE": "nmae"}
XLIM = (-0.5, len(RUNGS) - 0.5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    t = pd.read_csv(Path(DATA_DIR) / "2018_to_2021_season.csv")
    t = t[t["status"] == "landed"]
    nb = train_boxes()
    for b, tag in ((B18, "id"), (B21, "ood")):
        rows = []
        for i, (r, lab) in enumerate(RUNGS):
            g = t[(t.rung == r) & (t.bucket == b)]
            row = dict(x=i, rung=r, per_track=lab, train_boxes=nb[r], n=len(g))
            for m, _title, _signed in METRICS:
                row[COL[m]] = g[m].mean()
                row[COL[m] + "_sd"] = g[m].std() if len(g) > 1 else 0.0
            rows.append(row)
        d = pd.DataFrame(rows)
        d.to_csv(args.out / f"{STEM}_{tag}.dat", sep=" ", index=False, float_format="%.6g")
        ref = t[(t.rung == REF[b][0]) & (t.bucket == b)]
        line = pd.DataFrame({"x": XLIM})
        band = pd.DataFrame({"x": [XLIM[0], XLIM[1], XLIM[1], XLIM[0]]})
        for m, _title, _signed in METRICS:
            rm, rs = ref[m].mean(), ref[m].std()
            line[COL[m]] = rm
            band[COL[m]] = [rm - rs, rm - rs, rm + rs, rm + rs]
        line.to_csv(args.out / f"{STEM}_ref_{tag}.dat", sep=" ", index=False, float_format="%.6g")
        band.to_csv(args.out / f"{STEM}_refband_{tag}.dat", sep=" ", index=False, float_format="%.6g")
        print(f"  {STEM}_{tag}.dat: {len(d)} rungs, seeds per rung {sorted(set(d.n))}; reference {len(ref)} seeds")
    ticks = ",".join("{%s\\\\%s}" % (lab, f"{nb[r] / 1000:.0f}k" if nb[r] >= 10000 else f"{nb[r] / 1000:.1f}k")
                     for r, lab in RUNGS)
    (args.out / f"{STEM}_meta.tex").write_text(
        "% written by export_boxes_vs_counter_by_test.py: x tick labels of fig:box_budget (boxes per track, total training boxes)\n"
        f"\\def\\boxbudgetXTickLabels{{{ticks}}}%\n")
    print(f"  {STEM}_meta.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
