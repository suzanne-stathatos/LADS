"""Numbers behind fig:cfc26_density_match for its TikZ version (paper repo: figures/tikz/cfc26_density_match.tex).

Reads paper/data/cfc26_density_match.json, which fig_cfc26_density_match.py wrote when it drew the figure (its
density_by_bin block is summarise(load()[1]); checked 2026-11-11 against a fresh load(): identical). Arms, their order,
the x dodge, the dot-area rule and the minimum bin size are imported from that script, so the tables hold exactly
what draw_panel() draws:
    x          = true fish per minute of the bin * DODGE_STEP ** (i - (n - 1) / 2)   (i = arm index in the panel)
    pred_rate  = predicted fish per minute, mean over seeds; lo / hi = mean -+ 1 s.d. (lo floored for the log axis)
    r_pt       = dot radius in pt: matplotlib scatter area s = SIZE_MIN + SIZE_PER_CLIP * clips (pt^2, diameter
                 sqrt(s)), times PRINT_SCALE (the matplotlib figure was drawn 9 in wide and printed at 0.81x)
Bins with fewer than MIN_CLIPS clips are left out, as in the figure.

Writes to figures/tikz/data/ of the paper repo:
  cfc26_density_match_<test>_<arm>.dat   test = lads (2021) / cfc26 (2018); arm = uniform / mass / density, and
                                         cfc26 (the CFC26 counter trained on 2018, both tests)    (8 files)

Run:
  python figures/code/tikz_export/export_cfc26_density_match.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import fig_cfc26_density_match as E  # noqa: E402  (constants only; main() and load() are never called)
from paper_style import DATA_DIR  # noqa: E402

OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
PRINT_SCALE = 0.81          # 496.85 pt text width / 611.2 pt matplotlib page
LO_FLOOR = 1e-3             # fish per minute; a whisker cannot reach zero on a log axis


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    J = json.loads((Path(DATA_DIR) / f"{E.STEM}.json").read_text())
    rows = []
    for k, v in J["density_by_bin"].items():
        test, arm, b = k.split("/")
        rows.append(dict(test=test, arm=arm, bin=b.replace("–", "-"), **v))
    S = pd.DataFrame(rows)
    present = set(S.arm)
    for test, _title in E.TESTS:
        arms = [k for k, *_ in E.ARMS if k in present]
        if E.REF_KEY in set(S[S.test == test].arm):
            arms.append(E.REF_KEY)
        n = len(arms)
        for i, key in enumerate(arms):
            a = S[(S.test == test) & (S.arm == key) & (S.clips >= E.MIN_CLIPS)].sort_values("true_rate")
            if not len(a):
                continue
            sd = a.pred_rate_sd.fillna(0.0).astype(float)
            d = pd.DataFrame({
                "bin": a.bin, "clips": a.clips, "true_rate": a.true_rate,
                "x": a.true_rate * E.DODGE_STEP ** (i - (n - 1) / 2),
                "pred_rate": a.pred_rate, "pred_rate_sd": sd,
                "lo": np.maximum(a.pred_rate - sd, LO_FLOOR), "hi": a.pred_rate + sd,
                "ratio": a.ratio, "n_seeds": a.n_seeds,
                "r_pt": PRINT_SCALE * np.sqrt(E.SIZE_MIN + E.SIZE_PER_CLIP * a.clips) / 2})
            d["em"], d["ep"] = d.pred_rate - d.lo, d.hi - d.pred_rate
            d.to_csv(args.out / f"{E.STEM}_{test}_{key}.dat", sep=" ", index=False, float_format="%.6g")
            print(f"  {E.STEM}_{test}_{key}.dat: {len(d)} bins")
    print("  size legend radii (pt): " + ", ".join(
        f"{c} clips = {PRINT_SCALE * np.sqrt(E.SIZE_MIN + E.SIZE_PER_CLIP * c) / 2:.2f}" for c in E.SIZE_LEGEND))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
