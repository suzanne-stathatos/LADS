"""Numbers behind fig:calibration_budget for its TikZ version (paper repo: figures/tikz/calibration_budget.tex).

The paper figure is fig_calibration_budget.py --paper (default panels nMNE_up, nMAE, cov95, scored on the 76
cap-hit test clips; no --label-band, no --draws). This reads what that call wrote to paper/data/
(calibration_budget.csv: one row per run; calibration_budget_coverage.csv: band coverage per calibration
size), or, with --from-loader, calls the script's load() / label_raw() / paper_coverage() (same numbers; checked
2026-11-11). As in the figure, collapsed seeds are left out of the means and are not drawn, the T/t_F control
(adfg11k_count_ttf) is not drawn, and panel (c) keeps the six sizes of (a) and (b).
x positions on the log axis are the script's: xpos(0) = X0_POS, xpos(1752) = PAPER_POS (the main-text fit).

Writes to figures/tikz/data/ of the paper repo, <series> = mean / interval / paper:
  calibration_budget_<series>.dat          one row per calibration size: x, xpos, n seeds, nmne, nmae and _sd (ddof 1)
  calibration_budget_seeds_<series>.dat    one row per kept run: x, xpos, seed, nmne, nmae
  calibration_budget_coverage.dat          panel (c): x, xpos, median coverage over the draws in %
  calibration_budget_coverage_paper.dat    the main text's bands on the same clips (one row)

Run:
  python figures/code/tikz_export/export_calibration_budget.py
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
import fig_calibration_budget as C  # noqa: E402  (constants + loaders; main() is never called)
from paper_style import DATA_DIR  # noqa: E402

STEM = "calibration_budget"
OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
COL = {"nMNE_up_caphit": "nmne", "nMAE_caphit": "nmae"}


def write(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, sep=" ", index=False, float_format="%.6g")
    print(f"  {path.name}: {len(df)} rows")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--from-loader", action="store_true", help="score the run directories instead of reading paper/data")
    args = ap.parse_args()
    if args.from_loader:
        stems = C.caphit_test_stems()
        tab = C.load(stems)
        med = C.label_raw().groupby("x")["cov95"].median()
        paper_cov = C.paper_coverage(stems)
    else:
        tab = pd.read_csv(Path(DATA_DIR) / f"{STEM}.csv")
        cov = pd.read_csv(Path(DATA_DIR) / f"{STEM}_coverage.csv").set_index("x")
        paper_cov = float(cov.loc[C.PAPER_X, "median"])
        med = cov.drop(index=C.PAPER_X)["median"]
    for key in list(C.SERIES) + ["paper"]:
        g = tab[(tab["series"] == key) & ~tab["collapsed"].astype(bool)].copy()
        g["xpos"] = [C.xpos(x) for x in g["x"]]
        seeds = g[["x", "xpos", "seed"] + list(COL)].rename(columns=COL).sort_values(["x", "seed"])
        seeds["x"] = seeds["x"].astype(int)
        write(seeds, args.out / f"{STEM}_seeds_{key}.dat")
        a = seeds.groupby(["x", "xpos"])
        agg = a.size().rename("n").reset_index()
        for c in COL.values():
            agg[c] = a[c].mean().values
            agg[c + "_sd"] = a[c].std().fillna(0.0).values
        write(agg.sort_values("x"), args.out / f"{STEM}_{key}.dat")
    m = med[med.index.isin(C.SIZES)].sort_index()
    write(pd.DataFrame({"x": m.index.astype(int), "xpos": [C.xpos(x) for x in m.index], "cov_pct": 100 * m.values}),
          args.out / f"{STEM}_coverage.dat")
    write(pd.DataFrame({"x": [C.PAPER_X], "xpos": [C.PAPER_POS], "cov_pct": [100 * paper_cov]}),
          args.out / f"{STEM}_coverage_paper.dat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
