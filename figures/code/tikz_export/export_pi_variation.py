"""Data tables for the TikZ version of fig:pi-variation (figures/tikz/pi_variation.tex).

Replaces the drawing of fig_pi_variation.py (figures/pi_variation.pdf). Everything that figure draws is in the
JSON it wrote, paper/data/fig_pi_variation.json (simulated curves, observed shares, pooled fit and interval, the
per-count-range fits and their bin medians), so this exporter only reshapes that file.

Writes (paper repo, figures/tikz/data/):
  pi_variation_curves.dat   w, the share (%) at pi = 0 / 0.5 / pi_hat / 1 (s0, s05, sfit, s1) and observed (obs)
  pi_variation_bins.dat     one row per count range: x = median count, y = pi at sigma 3.25 s,
                            xm/xp = distance to the range limits, ym/yp = distance to the sigma 2-5 s fits
  pi_variation_meta.tex     \\def's: pi_hat, its bootstrap interval, the fit window

Run:  python figures/code/tikz_export/export_pi_variation.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(f"{LADS_REPO}/paper/data/fig_pi_variation.json")
OUT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "pi_variation"
BINS = [("2-9", 2, 9), ("10-49", 10, 49), ("50+", 50, None)]      # as in fig_pi_variation.py


def main() -> int:
    cur = json.loads(SRC.read_text())
    S = 100 * np.array(cur["S"])
    assert cur["pis"][0] == 0.0 and cur["pis"][1] == 0.5 and cur["pis"][3] == 1.0
    curves = pd.DataFrame(dict(w=cur["W"], s0=S[0], s05=S[1], sfit=S[2], s1=S[3], obs=100 * np.array(cur["obs"])))
    p = OUT / f"{STEM}_curves.dat"
    curves.to_csv(p, sep=" ", index=False, float_format="%.4f")
    print(f"wrote {p}  ({len(curves)} rows)")

    rows = []
    for name, lo, hi in BINS:
        x = cur["bin_median_n"][name]
        hi_ = hi if hi else cur["n_max"]
        v = cur["by_density"][name]
        rows.append(dict(range=name, x=x, y=v["main"], xm=x - lo, xp=hi_ - x,
                         ym=v["main"] - min(v.values()), yp=max(v.values()) - v["main"]))
    bins = pd.DataFrame(rows)
    p = OUT / f"{STEM}_bins.dat"
    bins.to_csv(p, sep=" ", index=False, float_format="%.4f")
    print(f"wrote {p}  ({len(bins)} rows)")

    meta = OUT / f"{STEM}_meta.tex"
    meta.write_text(
        "%% written by figures/code/tikz_export/export_pi_variation.py\n"
        f"\\def\\pivPiHat{{{cur['pi_hat']:.4f}}}%\n"
        f"\\def\\pivPiHatLabel{{{cur['pi_hat']:.2f}}}%\n"
        f"\\def\\pivCiLo{{{cur['pi_boot_ci'][0]}}}%\n"
        f"\\def\\pivCiHi{{{cur['pi_boot_ci'][1]}}}%\n"
        f"\\def\\pivFitLo{{{cur['W_FIT'][0]}}}%\n"
        f"\\def\\pivFitHi{{{cur['W_FIT'][-1]}}}%\n")
    print(f"wrote {meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
