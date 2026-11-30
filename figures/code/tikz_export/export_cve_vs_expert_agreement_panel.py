"""Export the numbers of fig:acceptable_variance (figures/cve_vs_expert_agreement_panel.pdf) for its TikZ version.

Source of truth: fig9_cve_vs_expert_agreement.py. Its load() is imported (paired clips, TailFill mean and 95 % band
on cap-hit clips); the cap-hit subset of its main() and the group-by / axis-limit arithmetic of panel_a, panel_b
and panel_agg (which draw while they compute) are replicated here. Checked against paper/data/fig9_stats.json,
which the matplotlib script wrote.

Writes to <paper repo>/figures/tikz/data/ (x = CVe, y = ADFG with TailFill on cap-hit clips, raw counts on log axes):
  cve_vs_expert_agreement_panel_a_in.dat    (a) cap-hit clips whose CVe count is inside the 95 % band
  cve_vs_expert_agreement_panel_a_out.dat   (a) the clips outside it
  cve_vs_expert_agreement_panel_a_bars.dat  (a) the 95 % band of every cap-hit clip as two-point segments
  cve_vs_expert_agreement_panel_b.dat       (b) 10-fish bins of CVe - TailFill mean (clipped to +-200): inside / outside
  cve_vs_expert_agreement_panel_{c,d,e,f}.dat       one row per (period, camera): sums, clips, marker radius in pt
  cve_vs_expert_agreement_panel_{c,d,e,f}_bars.dat  approx. 95 % band of the points that have one, as segments
  cve_vs_expert_agreement_panel_meta.tex    axis limits of every panel and the median of (b)

Marker radius: matplotlib's scatter area is s = 8 + 0.6 * clips (pt^2) and the old figure printed at 0.9x, so
r = 0.9 * sqrt(s / pi). Segments whose lower end falls below the axis are cut at the axis floor (as the old axes
clipped them). No aggregation of points was needed: the figure has 259 + 336 + 68 + 20 + 5 markers.

Run:
  python figures/code/tikz_export/export_cve_vs_expert_agreement_panel.py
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fig9_cve_vs_expert_agreement as F  # noqa: E402
import paper_style as ps  # noqa: E402

OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "cve_vs_expert_agreement_panel"
PRINT_SCALE = 0.9
CAM_SLUG = {"LeftNear": "ln", "LeftFar": "lo", "Channel": "ch", "RightNear": "rn", "RightFar": "ro"}


def write(df, path):
    df.to_csv(path, sep=" ", index=False, float_format="%.6g")
    print(f"  {path.name}: {len(df)} rows")


def segments(x, lo, hi, path, floor):
    lines = ["x y"]
    for a, b, c in zip(x, lo, hi):
        lines += [f"{a:.6g} {max(b, floor):.6g}", f"{a:.6g} {c:.6g}", ""]
    path.write_text("\n".join(lines) + "\n")
    print(f"  {path.name}: {len(x)} segments")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads(F.STATS_JSON.read_text())

    paired = F.load()
    cap = paired[paired["cap_hit"] & (paired["cve_total"] > 0) & (paired["expert_total"] > 0)].copy()
    cap["in_band"] = (cap["cve_total"] >= cap["lo95"]) & (cap["cve_total"] <= cap["hi95"])
    cap["diff"] = cap["cve_total"] - cap["expert_total"]
    assert len(paired) == ref["paired"] and len(cap) == ref["cap_hit"] and int(cap["in_band"].sum()) == ref["cap_hit_in_band"]
    meta = [f"% written by figures/code/tikz_export/export_{STEM}.py",
            f"% {len(paired)} paired clips, {len(cap)} cap-hit, {int(cap['in_band'].sum())} inside their 95 % band"]

    # ---- (a) as panel_a
    lo = max(1.0, min(cap["cve_total"].min(), cap["lo95"].min())) * 0.75
    hi = max(cap["cve_total"].max(), cap["hi95"].max()) * 2.0
    a = cap[["cve_total", "expert_total", "lo95", "hi95", "in_band"]].rename(
        columns=dict(cve_total="cve", expert_total="adfg")).sort_values(["cve", "adfg"])
    write(a.loc[a["in_band"], ["cve", "adfg"]], out / f"{STEM}_a_in.dat")
    write(a.loc[~a["in_band"], ["cve", "adfg"]], out / f"{STEM}_a_out.dat")
    segments(a["cve"], a["lo95"], a["hi95"], out / f"{STEM}_a_bars.dat", lo * 0.5)
    meta.append(f"\\def\\svLoA{{{lo:.6g}}}\\def\\svHiA{{{hi:.6g}}}")

    # ---- (b) as panel_b
    lim = 200.0
    bins = np.arange(-lim, lim + 10, 10)
    n_in, _ = np.histogram(cap.loc[cap["in_band"], "diff"].clip(-lim, lim), bins=bins)
    n_out, _ = np.histogram(cap.loc[~cap["in_band"], "diff"].clip(-lim, lim), bins=bins)
    assert list(n_in + n_out) == ref["b"]["hist_total_counts"]
    write(pd.DataFrame(dict(left=bins[:-1], centre=bins[:-1] + 5, inside=n_in, outside=n_out)), out / f"{STEM}_b.dat")
    med = float(cap["diff"].median())
    meta.append(f"\\def\\svMedB{{{med:.4f}}}\\def\\svYmaxB{{{(n_in + n_out).max() * 1.06:.2f}}}")

    # ---- (c)-(f) as panel_agg
    for key, col in (("c", "day"), ("d", "iso_year_week"), ("e", "year_month"), ("f", "season")):
        agg = (paired.assign(var=paired["sigma"] ** 2)
               .groupby([col, "camera"])
               .agg(cve_total=("cve_total", "sum"), expert_total=("expert_total", "sum"), var=("var", "sum"),
                    n_clips=("cve_total", "size"), n_cap=("cap_hit", "sum"))
               .reset_index())
        agg = agg[(agg["cve_total"] > 0) & (agg["expert_total"] > 0)].copy()
        agg["err95"] = 1.96 * np.sqrt(agg["var"])
        lo = max(1.0, min(agg["cve_total"].min(), (agg["expert_total"] - agg["err95"]).clip(lower=1).min())) * 0.7
        hi = max(agg["cve_total"].max(), (agg["expert_total"] + agg["err95"]).max()) * 1.4
        assert len(agg) == ref[key]["points"] and abs(agg["cve_total"].sum() - ref[key]["cve_sum"]) < 1e-6 \
            and abs(agg["expert_total"].sum() - ref[key]["expert_sum"]) < 1e-6, key
        # drawn in the matplotlib order: camera by camera (CAMERA_ORDER), so later cameras sit on top
        agg["order"] = agg["camera"].map({c: i for i, c in enumerate(ps.CAMERA_ORDER)})
        agg = agg.sort_values(["order", col])
        t = pd.DataFrame(dict(cve=agg["cve_total"], adfg=agg["expert_total"], err95=agg["err95"],
                              clips=agg["n_clips"], r=PRINT_SCALE * np.sqrt((8 + 0.6 * agg["n_clips"]) / np.pi),
                              cam=agg["camera"].map(CAM_SLUG)))
        write(t, out / f"{STEM}_{key}.dat")
        e = agg[agg["err95"] > 0]
        segments(e["cve_total"], e["expert_total"] - e["err95"], e["expert_total"] + e["err95"],
                 out / f"{STEM}_{key}_bars.dat", lo * 0.5)
        meta.append(f"\\def\\svLo{key.upper()}{{{lo:.6g}}}"
                    f"\\def\\svHi{key.upper()}{{{hi:.6g}}}")
    (out / f"{STEM}_meta.tex").write_text("\n".join(meta) + "\n")
    print("\n".join(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
