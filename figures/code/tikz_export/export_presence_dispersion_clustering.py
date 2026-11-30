"""Export the numbers of Supp. fig:dispersion (pair correlation of CVe click times + Thomas fit) for its TikZ version.

Replaces the "Figure 2" block at the end of latex/fish_stats/paper_figures.py. That script cannot
be imported (it fits and saves figures at module level), so its few lines of data prep are repeated here. Everything
is read from latex/fish_stats/data/results_temporal.json:
  d_pcf.tau_mid_s, d_pcf.g_pooled_pairweighted          the dots
  f_thomas.pooled_raw  (A, sigma_s, tau_min_s)           the curve g = 1 + A exp(-tau^2 / (4 sigma^2)), tau >= tau_min

Writes to figures/tikz/data/ of the paper repo:
  presence_dispersion_clustering_pcf.dat   tau, g          (the dots inside the drawn x range 0.45-125 s)
  presence_dispersion_clustering_fit.dat   tau, g          (the Thomas fit, 80 points log-spaced from tau_min to 125 s)

Run (instant):
  python figures/code/tikz_export/export_presence_dispersion_clustering.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(f"{LADS_REPO}/latex/fish_stats/data/results_temporal.json")
OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "presence_dispersion_clustering"
XLIM = (0.45, 125.0)      # paper_figures.py: ax.set_xlim(0.45, 125)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    Tm = json.loads(SRC.read_text())
    p = Tm["d_pcf"]
    tau, g = np.array(p["tau_mid_s"], float), np.array(p["g_pooled_pairweighted"], float)
    th = Tm["f_thomas"]["pooled_raw"]
    keep = (tau >= XLIM[0]) & (tau <= XLIM[1]) & np.isfinite(g)
    dots = pd.DataFrame(dict(tau=tau[keep], g=g[keep]))
    path = out / f"{STEM}_pcf.dat"
    dots.to_csv(path, sep=" ", index=False, float_format="%.6g")
    print(f"  {path.name}: {len(dots)} rows ({len(tau) - int(keep.sum())} of {len(tau)} bins fall outside the x range)")
    # the matplotlib figure samples the curve at 400 linear steps; log spacing draws the same curve with 80 on a log axis
    tt = np.geomspace(th["tau_min_s"], XLIM[1], 80)
    fit = pd.DataFrame(dict(tau=tt, g=1 + th["A"] * np.exp(-tt ** 2 / (4 * th["sigma_s"] ** 2))))
    path = out / f"{STEM}_fit.dat"
    fit.to_csv(path, sep=" ", index=False, float_format="%.6g")
    print(f"  {path.name}: {len(fit)} rows  (A = {th['A']:.4g}, sigma = {th['sigma_s']:.4g} s, tau_min = {th['tau_min_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
