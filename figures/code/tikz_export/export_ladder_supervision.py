"""Export the numbers of fig:ladder-supervision (figures/ladder_supervision.pdf) for its TikZ version.

The matplotlib figure is fig_ladder_supervision.py. Its main() scores every seed of the 11 (training set,
supervision) cells at five aggregation scales and writes one row per seed to paper/data/ladder_supervision.csv
before it draws. This exporter reads that CSV (the numbers the current PDF shows) and writes what is drawn, the
mean and the s.d. (ddof 1) over seeds of nMANE and nMAE per scale:

  ladder_supervision_<set>.dat     <set> = cve574 / adfg574 / adfg11k, one row per scale (clip, day, week, month,
                                      season). Columns: x (0..4), xd (x plus the matplotlib dodge, -0.078 / 0 / +0.078),
                                      then <metric>_<sup> and <metric>_<sup>_sd for metric = nmane / nmae and
                                      sup = count / time / xyt / interval. nan = the cell does not exist
                                      (CVe-574 has no interval arm).
  ladder_supervision_meta.json     run ids, seeds, groups per scale

--check recomputes the per-seed table from the runs exactly as the matplotlib main() does
(arms.load(prior_init_574=True), fig_ladder.ladder) and prints the largest difference to the CSV. It writes
nothing to paper/data and never calls the matplotlib script's main() or save().

Run:
  python figures/code/tikz_export/export_ladder_supervision.py [--check]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent.parent
CSV = Path(f"{LADS_REPO}/paper/data/ladder_supervision.csv")
OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "ladder_supervision"
SCALES = ["clip", "day", "week", "month", "season"]                     # fig_ladder.SCALES
SETS = {"CVe-574": "cve574", "ADFG-574": "adfg574", "ADFG-11k": "adfg11k"}
SUPS = {"count": "count", "count+time": "time", "count+$xyt$": "xyt", "count+interval": "interval"}
DODGE = {"cve574": -0.13 * 0.6, "adfg574": 0.0, "adfg11k": 0.13 * 0.6}  # SI.DX[ts] * 0.6 in the matplotlib figure


def recompute() -> pd.DataFrame:
    """The per-seed table as fig_ladder_supervision.main() builds it (nothing is written)."""
    sys.path.insert(0, str(CODE))
    import arms as V
    import fig_ladder as LD
    import fig_supervision_interaction as SI
    L = V.load(prior_init_574=True)
    rows = []
    for ts, cells in SI.CELLS.items():
        for sup, arm in cells.items():
            run = L.run_arm.get(arm, arm)
            for r in L.reg[L.reg["arm"] == run].itertuples():
                P = pd.read_csv(Path(r.dir) / "test_predictions_final.csv")
                rows.append(dict(train_set=ts, supervision=sup, arm=arm, run=run, seed=r.seed, **LD.ladder(P)))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--check", action="store_true", help="recompute from the runs and compare with the CSV")
    a = ap.parse_args()
    lad = pd.read_csv(CSV)
    meta = dict(source=str(CSV), scales=SCALES, groups={s: int(lad[f"groups_{s}"].iloc[0]) for s in SCALES}, cells={})
    if a.check:
        new = recompute()
        key = ["arm", "seed"]
        x, y = new.sort_values(key).reset_index(drop=True), lad.sort_values(key).reset_index(drop=True)
        num = [c for c in lad.columns if c.startswith(("nM", "groups"))]
        same_rows = len(x) == len(y) and (x[key].values == y[key].values).all()
        diff = float(np.abs(x[num].values - y[num].values).max()) if same_rows else float("nan")
        print(f"check: same (arm, seed) rows {same_rows}, max |runs - CSV| = {diff:.3g}")
        meta["runs"] = {f"{r.train_set} | {r.supervision}": r.run for r in new.drop_duplicates(["train_set", "supervision"]).itertuples()}
    a.out.mkdir(parents=True, exist_ok=True)
    for ts, short in SETS.items():
        d = pd.DataFrame(dict(x=np.arange(len(SCALES)), xd=np.arange(len(SCALES)) + DODGE[short], scale=SCALES))
        for sup, slug in SUPS.items():
            g = lad[(lad["train_set"] == ts) & (lad["supervision"] == sup)]
            for m in ("nMANE", "nMAE"):
                d[f"{m.lower()}_{slug}"] = [g[f"{m}_{s}"].mean() if len(g) else np.nan for s in SCALES]
                d[f"{m.lower()}_{slug}_sd"] = [(g[f"{m}_{s}"].std() if len(g) > 1 else 0.0) if len(g) else np.nan
                                               for s in SCALES]
            if len(g):
                meta["cells"][f"{ts} | {sup}"] = dict(arm=str(g["arm"].iloc[0]), seeds=sorted(int(s) for s in g["seed"]))
        p = a.out / f"{STEM}_{short}.dat"
        d.to_csv(p, sep=" ", index=False, float_format="%.6g", na_rep="nan")
        print(f"  {p.name}: {len(d)} rows")
    (a.out / f"{STEM}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
