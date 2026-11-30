"""Export the numbers of fig:per_frame_sup (figures/per_frame_sup.pdf) for its TikZ version.

The matplotlib figure is fig_per_frame_sup.py. It writes the per-bin fish sums it draws to
paper/data/per_frame_sup.csv. This exporter reads those CSVs (the numbers the current PDF
shows) and writes the bar heights, predicted minus true fish per true-count bin, by direction:

  per_frame_sup_<set>.dat     one file per panel column, one row per bin (0 | 1-5 | 6-25 | 26-100 | 100+).
                         Columns: x (0..4), bin, clips, count_up, frame_up, count_dn, frame_dn
                         (count = count loss, frame = count + click loss (count+time); each is predicted - true fish summed over
                         the bin's clips, clip-wise mean over the kept seeds).
  per_frame_sup_meta.json     run ids, seeds, the sum over bins per bar series

--check recomputes the tables from the runs with the matplotlib script's own loader (its CSV output is redirected
to a temporary directory, so nothing in paper/data is touched and nothing is drawn) and prints the largest
difference to the CSVs.

Run:
  python figures/code/tikz_export/export_per_frame_sup.py [--check]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent.parent
DATA = Path(f"{LADS_REPO}/paper/data")
OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "per_frame_sup"
ALT = "frame"
# panel column -> (CSV file, trainset value in it, count-loss column prefix, count + click loss (count+time) column prefix)
SETS = {"cve574": ("per_frame_sup.csv", "CVe-574-trained", "count", "frame"),
        "adfg574": ("per_frame_sup.csv", "ADFG-574-trained", "count", "frame"),
        "adfg11k": ("per_frame_sup.csv", "ADFG-11k-trained", "count", "frame")}
BINS = ["0", "1-5", "6-25", "26-100", "100+"]                     # arms.DENSITY_BINS labels
NUM = ["clips", "truth_up", "truth_dn", "c_up", "c_dn", "a_up", "a_dn"]


def from_csv(root: Path) -> dict[str, pd.DataFrame]:
    """Per panel column: bin, clips, truth and the two counters' fish by direction, plus the run ids and seeds."""
    out = {}
    for short, (fname, trainset, cpre, apre) in SETS.items():
        df = pd.read_csv(root / fname, dtype={"bin": str})
        g = df[df["trainset"] == trainset].set_index("bin").loc[BINS].reset_index()
        t = pd.DataFrame(dict(bin=g["bin"], clips=g["clips"].astype(int), truth_up=g["truth_up"], truth_dn=g["truth_dn"],
                              c_up=g[f"{cpre}_up"], c_dn=g[f"{cpre}_dn"], a_up=g[f"{apre}_up"], a_dn=g[f"{apre}_dn"]))
        t.attrs = dict(count_arm=g["count_arm"][0], alt_arm=g[f"{ALT}_arm"][0], seeds_count=str(g["seeds_count"][0]),
                       seeds_alt=str(g[f"seeds_{ALT}"][0]))
        out[short] = t
    return out


def recompute(tmp: Path) -> dict[str, pd.DataFrame]:
    """Run the matplotlib script's data step with its CSVs redirected to tmp, then read them like the real ones."""
    sys.path.insert(0, str(CODE))
    import fig_per_frame_sup as F
    F.DATA_DIR = str(tmp)
    F.tables(F.split_totals())
    return from_csv(tmp)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--check", action="store_true", help="recompute from the runs and compare with the CSVs")
    a = ap.parse_args()
    tabs = from_csv(DATA)
    if a.check:
        with tempfile.TemporaryDirectory() as tmp:
            new = recompute(Path(tmp))
        for short, t in tabs.items():
            diff = float(np.abs(new[short][NUM].to_numpy(float) - t[NUM].to_numpy(float)).max())
            print(f"check {short}: max |runs - CSV| = {diff:.3g} fish, runs {new[short].attrs == t.attrs}")
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(source=sorted({str(DATA / v[0]) for v in SETS.values()}), sets={})
    for short, t in tabs.items():
        d = pd.DataFrame({"x": np.arange(len(t)), "bin": t["bin"], "clips": t["clips"],
                          "count_up": t["c_up"] - t["truth_up"], f"{ALT}_up": t["a_up"] - t["truth_up"],
                          "count_dn": t["c_dn"] - t["truth_dn"], f"{ALT}_dn": t["a_dn"] - t["truth_dn"]})
        p = a.out / f"{STEM}_{short}.dat"
        d.to_csv(p, sep=" ", index=False, float_format="%.6g")
        print(f"  {p.name}: {len(d)} rows")
        meta["sets"][short] = dict(**t.attrs, clips=[int(c) for c in t["clips"]],
                                   sum_over_bins={c: round(float(d[c].sum()), 1) for c in d.columns[3:]},
                                   range_up=[round(float(d.iloc[:, 3:5].min().min()), 1), round(float(d.iloc[:, 3:5].max().max()), 1)],
                                   range_dn=[round(float(d.iloc[:, 5:7].min().min()), 1), round(float(d.iloc[:, 5:7].max().max()), 1)])
    (a.out / f"{STEM}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
