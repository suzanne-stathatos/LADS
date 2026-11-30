"""Export the numbers of fig:hungarian (figures/hungarian-matching.pdf) for its TikZ version.

Source of truth: fig_hungarian_matching.py. This exporter calls that script's collect() and pick_example()
(the same matching, the same automatic example clip) and replicates the drawing-side arithmetic of its three
panel functions (vertical fanning of coincident events, the busiest 45 s window, pairing rates, the 0.5 s
histogram). It never calls main() or save(), so no PDF is touched.

Writes to <paper repo>/figures/tikz/data/:
  hungarian_matching_events.dat   (a) events inside the drawn window: t, fanned y, class (cveup/adfgdn/unup/...)
  hungarian_matching_links.dat    (a) one two-point segment per matched pair, blank line between segments
  hungarian_matching_rate.dat     (b) tolerance, % of ADFG marks paired, % of CVe clicks paired
  hungarian_matching_hist.dat     (c) 0.5 s bins of the signed offset: left edge, pairs with dt < 0, pairs with dt >= 0
  hungarian_matching_meta.tex     axis limits of (a), the mean offset, the legend percentages, the (b) annotations

Run (~1 min, parses the ADFG text files):
  python figures/code/tikz_export/export_hungarian_matching.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fig_hungarian_matching as M  # noqa: E402

OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "hungarian_matching"


def stack(evts, y0):
    """fig_hungarian_matching.panel_example's nested stack(): fan events within 0.3 s of each other vertically."""
    ys, i = [0.0] * len(evts), 0
    order = sorted(range(len(evts)), key=lambda k: evts[k].t_s)
    while i < len(order):
        j = i
        while j + 1 < len(order) and evts[order[j + 1]].t_s - evts[order[i]].t_s < 0.3:
            j += 1
        grp = order[i:j + 1]
        for r, k in enumerate(grp):
            ys[k] = y0 + (r - (len(grp) - 1) / 2) * M.FAN_DY
        i = j + 1
    return ys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    clips, sweep = M.collect()
    dt = np.concatenate([c["dt"] for c in clips if len(c["dt"])])
    ex = M.pick_example(clips, float(dt.mean()))

    # ---- (a) as panel_example
    res, cve, adfg = ex["res"], ex["cve"], ex["adfg"]
    matched_a = {i for i, _, _ in res.tp}
    matched_b = {j for _, j, _ in res.tp}
    y_cve, y_adfg = stack(cve, 0.0), stack(adfg, 1.0)
    centres = np.array([0.5 * (cve[i].t_s + adfg[j].t_s) for i, j, _ in res.tp])
    best = max(centres, key=lambda c0: int(np.sum(np.abs(centres - c0) <= M.WINDOW_S / 2)))
    lo, hi = best - M.WINDOW_S / 2, best + M.WINDOW_S / 2
    seen = [e.t_s for e in list(cve) + list(adfg) if lo <= e.t_s <= hi]
    pad = max(0.08 * (max(seen) - min(seen)), 1.0)
    xmin, xmax = min(seen) - pad, max(seen) + pad

    rows = []
    for name, evts, ys, keep in (("adfg", adfg, y_adfg, matched_b), ("cve", cve, y_cve, matched_a)):
        for k, e in enumerate(evts):
            if not (xmin <= e.t_s <= xmax):
                continue
            d = "up" if e.direction == "up" else "dn"
            rows.append(dict(t=e.t_s, y=ys[k], cls=(name if k in keep else "un") + d))
    ev = pd.DataFrame(rows)
    ev.to_csv(out / f"{STEM}_events.dat", sep=" ", index=False, float_format="%.6g")
    print(f"  {STEM}_events.dat: {len(ev)} rows  ({ev['cls'].value_counts().to_dict()})")

    lines, n_seg = ["t y"], 0
    for i, j, _ in res.tp:
        if max(cve[i].t_s, adfg[j].t_s) < xmin or min(cve[i].t_s, adfg[j].t_s) > xmax:
            continue
        lines += [f"{cve[i].t_s:.6g} {y_cve[i]:.6g}", f"{adfg[j].t_s:.6g} {y_adfg[j]:.6g}", ""]
        n_seg += 1
    (out / f"{STEM}_links.dat").write_text("\n".join(lines) + "\n")
    print(f"  {STEM}_links.dat: {n_seg} segments")

    # ---- (b) as panel_rate
    rate = pd.DataFrame(dict(tol=M.TOL_SWEEP,
                             pct_adfg=[100 * sweep[k]["tp"] / sweep[k]["n_adfg"] for k in M.TOL_SWEEP],
                             pct_cve=[100 * sweep[k]["tp"] / sweep[k]["n_cve"] for k in M.TOL_SWEEP]))
    rate.to_csv(out / f"{STEM}_rate.dat", sep=" ", index=False, float_format="%.6g")
    print(f"  {STEM}_rate.dat: {len(rate)} rows")
    main_row = rate[rate["tol"] == int(M.TOL_MAIN)].iloc[0]

    # ---- (c) as panel_offsets
    bins = np.arange(-M.TOL_MAIN, M.TOL_MAIN + 0.5, 0.5)
    n_neg, _ = np.histogram(dt[dt < 0], bins=bins)
    n_pos, _ = np.histogram(dt[dt >= 0], bins=bins)
    hist = pd.DataFrame(dict(left=bins[:-1], centre=bins[:-1] + 0.25, n_cve_first=n_neg, n_adfg_first=n_pos))
    hist.to_csv(out / f"{STEM}_hist.dat", sep=" ", index=False, float_format="%.6g")
    print(f"  {STEM}_hist.dat: {len(hist)} rows, tallest bar {max(n_neg.max(), n_pos.max())}")
    ymax = 2.9 * max(n_neg.max(), n_pos.max())      # matplotlib: 2.0; a little more headroom for the legend

    meta = (f"% written by figures/code/tikz_export/export_{STEM}.py\n"
            f"% example clip {ex['clip']} ({ex['camera']}); {len(clips)} clips, {len(dt)} pairs\n"
            f"\\def\\hmXmin{{{xmin:.4f}}}\\def\\hmXmax{{{xmax:.4f}}}\n"
            f"\\def\\hmWindow{{{M.WINDOW_S:.0f}}}\\def\\hmTol{{{M.TOL_MAIN:g}}}\n"
            f"\\def\\hmPctADFG{{{main_row['pct_adfg']:.0f}}}\\def\\hmPctCVe{{{main_row['pct_cve']:.0f}}}\n"
            f"\\def\\hmPctADFGy{{{main_row['pct_adfg']:.4f}}}\\def\\hmPctCVey{{{main_row['pct_cve']:.4f}}}\n"
            f"\\def\\hmMean{{{dt.mean():.4f}}}\\def\\hmMeanTxt{{${'-' if dt.mean() < 0 else '+'}${abs(dt.mean()):.2f}}}\n"
            f"\\def\\hmCVeFirst{{{100 * (dt < 0).mean():.0f}}}\\def\\hmADFGFirst{{{100 * (dt >= 0).mean():.0f}}}\n"
            f"\\def\\hmHistYmax{{{ymax:.0f}}}\n")
    (out / f"{STEM}_meta.tex").write_text(meta)
    print(meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
