"""Export the numbers of Supp. fig:uniformity (histogram of per-clip KS p-values) for its TikZ version.

Replaces the drawing half of ../fig_uniformity.py. That script stores what it draws in
paper/data/fig_uniformity.json (hist.bin_share_pct: the share of clips, in %, in each of the twenty 0.05-wide
p-value bins, rounded to 0.01), so this exporter reads that file. Nothing is recomputed and nothing is drawn.

Writes to figures/tikz/data/ of the paper repo:
  uniformity_ks_hist.dat   lo, hi, mid = bin edges and centre; share = % of the 587 clips in the bin

Run (instant):
  python figures/code/tikz_export/export_uniformity_ks.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(f"{LADS_REPO}/paper/data/fig_uniformity.json")
OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "uniformity_ks"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    nums = json.loads(SRC.read_text())
    share = np.array(nums["hist"]["bin_share_pct"], float)
    assert len(share) == 20 and abs(share.sum() - 100) < 0.2, share.sum()
    assert abs(share[0] - nums["ks_reject_pct"]) < 0.1          # first bin = the clips with p < 0.05
    edges = np.linspace(0, 1, 21)
    t = pd.DataFrame(dict(lo=edges[:-1], hi=edges[1:], mid=0.5 * (edges[:-1] + edges[1:]), share=share))
    path = out / f"{STEM}_hist.dat"
    t.to_csv(path, sep=" ", index=False, float_format="%.4f")
    print(f"  {path.name}: {len(t)} rows  ({nums['n_clips']} clips, {nums['ks_reject_pct']}% below {nums['alpha']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
