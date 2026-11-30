"""Numbers behind fig:label_budget for its TikZ version (paper repo: figures/tikz/label_budget_pair.tex).

The supplement figure is fig_label_budget.py --pair --stem label_budget_pair --no-cfc26 (no --log-y): three
panels nMAE (both directions) | nMNE | nMANE (upstream-oriented), LADS rungs only. This reads the run table that
call wrote to paper/data/label_budget_pair.csv, or, with --from-loader, calls the script's load() (same numbers;
checked 2026-11-11), and keeps the LADS rows (the CSV also carries the 2018 counter, which --no-cfc26 does not draw).
The 574 rung's arm key is cve574_count, but since 2026-11-11 load() resolves it to the prior-init rerun
(cve574_count_prior), and that is what the CSV holds.

Writes to figures/tikz/data/ of the paper repo:
  label_budget_pair_seeds.dat   one row per run: n_train, seed, nmae, nmne, nmane
  label_budget_pair_rungs.dat   one row per rung: n_train, n seeds, mean and s.d. (ddof 1) of the three metrics

Run:
  python figures/code/tikz_export/export_label_budget_pair.py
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
from paper_style import DATA_DIR  # noqa: E402

STEM = "label_budget_pair"
OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
LADS = "LADS 2021"                                             # fig_label_budget.LADS
COL = {"nMAE": "nmae", "nMNE_up": "nmne", "nMANE": "nmane"}    # fig_label_budget.PAIR_METRICS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--from-loader", action="store_true", help="score the run directories instead of reading paper/data")
    args = ap.parse_args()
    if args.from_loader:
        import fig_label_budget as L
        assert L.LADS == LADS and tuple(L.PAIR_METRICS) == tuple(COL)
        tab, pending = L.load()
        if pending:
            print(f"  pending rungs (no landed seed): {pending}")
    else:
        tab = pd.read_csv(Path(DATA_DIR) / f"{STEM}.csv")
    t = tab[tab["series"] == LADS].sort_values(["n_train", "seed"])
    seeds = t[["n_train", "arm", "seed"] + list(COL)].rename(columns=COL)
    seeds.to_csv(args.out / f"{STEM}_seeds.dat", sep=" ", index=False, float_format="%.6g")
    print(f"  {STEM}_seeds.dat: {len(seeds)} runs")
    g = t.groupby("n_train")
    rungs = pd.DataFrame({"n_train": sorted(t["n_train"].unique())}).set_index("n_train")
    rungs["arm"] = g["arm"].first()
    rungs["n"] = g.size()
    for m, c in COL.items():
        rungs[c] = g[m].mean()
        rungs[c + "_sd"] = g[m].std().fillna(0.0)
    rungs.reset_index().to_csv(args.out / f"{STEM}_rungs.dat", sep=" ", index=False, float_format="%.6g")
    print(f"  {STEM}_rungs.dat: {len(rungs)} rungs, seeds per rung {sorted(set(rungs.n))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
