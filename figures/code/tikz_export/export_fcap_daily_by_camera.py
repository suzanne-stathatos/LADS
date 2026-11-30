"""Export the numbers of Supp. fig:fcap-daily-by-camera (daily ADFG counts per camera, raw and TailFill) for TikZ.

Replaces panel_ab() of ../fig8_fcap_effect.py (the supplement pair it saves as fcap_daily_by_camera.pdf). The data
come from that script's own load() / daily() / reindex_days(), per camera over all ADFG-annotated clips, exactly as
panel_ab() calls them. Its main()/save are never called.

The y axis of the matplotlib panels is symlog with linthresh 10 (linear below 10 fish/day, log above). pgfplots has
no symlog axis, so every count is also written transformed (columns ending in _t, in units where the ticks
0 / 10 / 100 / 1,000 / 10,000 sit at 0 / 1.1111 / 2.1111 / 3.1111 / 4.1111).

Writes to figures/tikz/data/ of the paper repo, one pair of files per camera <cam> in ln / lo / ch / rn / ro:
  fcap_daily_by_camera_<cam>.dat        day (days since May 1), date, raw, corr (TailFill mean), lo_band, hi_band and
                                        the *_t columns. nan rows = days the camera has no annotated clip (line breaks).
  fcap_daily_by_camera_<cam>_band.dat   the approx. 95 % band of the daily TailFill total as closed polygons (day, y_t),
                                        one per run of consecutive days, blank line between
  fcap_daily_by_camera_meta.tex         \def's: season totals, y-axis top, x range, number of clips

Run (about 10 s, reads the season CSV on $LADS_SCRATCH):
  python figures/code/tikz_export/export_fcap_daily_by_camera.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
import paper_style as ps  # noqa: E402
import fig8_fcap_effect as F  # noqa: E402  (import only: nothing is drawn or saved)

OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "fcap_daily_by_camera"
DAY0 = pd.Timestamp("2021-05-01")
LINTHRESH = 10.0
ADJ = 1.0 / (1.0 - 1.0 / 10.0)        # matplotlib SymmetricalLogTransform: linscale / (1 - 1 / base)


def symlog(v):
    """matplotlib's symlog (linthresh 10, base 10, linscale 1) for v >= 0, in units of linthresh."""
    v = np.asarray(v, float) / LINTHRESH
    return np.where(v <= 1.0, v * ADJ, ADJ + np.log10(np.maximum(v, 1.0)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    e = F.load()
    totals = dict(raw=0.0, corr=0.0)
    n_pts = 0
    for cam in ps.CAMERA_ORDER:
        short = ps.CAMERA_SHORT[cam].lower()
        d = F.reindex_days(F.daily(e[e["camera"] == cam]))          # as panel_ab()
        d["hi_band"] = d["corr"] + d["err"]
        totals["raw"] += float(d["raw"].sum())
        totals["corr"] += float(d["corr"].sum())
        d["day"] = (d.index - DAY0).days
        d["date"] = d.index.strftime("%Y-%m-%d")
        for c in ("raw", "corr", "lo_band", "hi_band"):
            d[f"{c}_t"] = symlog(d[c])
            d.loc[d[c].isna(), f"{c}_t"] = np.nan
        cols = ["day", "date", "raw", "corr", "lo_band", "hi_band", "raw_t", "corr_t", "lo_band_t", "hi_band_t"]
        path = out / f"{STEM}_{short}.dat"
        d[cols].to_csv(path, sep=" ", index=False, float_format="%.6g", na_rep="nan")
        n_pts += int(d["raw"].notna().sum())

        ok = d["corr"].notna().values
        lines, n_poly, i = ["day y_t"], 0, 0
        while i < len(d):
            if not ok[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(d) and ok[j + 1]:
                j += 1
            seg = d.iloc[i:j + 1]
            pts = list(zip(seg["day"], seg["hi_band_t"])) + list(zip(seg["day"][::-1], seg["lo_band_t"][::-1]))
            pts.append(pts[0])
            lines += [f"{x:d} {y:.5g}" for x, y in pts] + [""]
            n_poly += 1
            i = j + 1
        (out / f"{STEM}_{short}_band.dat").write_text("\n".join(lines) + "\n")
        print(f"  {path.name}: {len(d)} rows ({int(ok.sum())} days with clips), band {n_poly} polygons")

    dc = F.daily(e, by=("date", "camera"))
    ylim = float(max(dc["raw"].max(), (dc["corr"] + dc["err"]).max())) * 6.0     # main(): ylim_ab
    x0 = int((e["date"].min() - pd.Timedelta(days=1) - DAY0).days)               # panel_ab(): set_xlim
    x1 = int((e["date"].max() + pd.Timedelta(days=1) - DAY0).days)
    meta = [f"%% written by {Path(__file__).name}",
            f"\\def\\fcapcamclips{{{len(e):,}}}".replace(",", "{,}"),
            f"\\def\\fcapcamrawtotal{{{totals['raw']:,.0f}}}".replace(",", "{,}"),
            f"\\def\\fcapcamcorrtotal{{{totals['corr']:,.0f}}}".replace(",", "{,}"),
            f"\\def\\fcapcamymaxmpl{{{float(symlog(ylim)):.4f}}}  % matplotlib y-axis top ({ylim:,.0f} fish/day), symlog units",
            f"\\def\\fcapcamdatamax{{{float(symlog(max(dc['raw'].max(), (dc['corr'] + dc['err']).max()))):.4f}}}  % highest band edge, symlog units",
            f"\\def\\fcapcamxmin{{{x0}}}",
            f"\\def\\fcapcamxmax{{{x1}}}"]
    (out / f"{STEM}_meta.tex").write_text("\n".join(meta) + "\n")
    print(f"  {STEM}_meta.tex: {len(e):,} clips, season total raw {totals['raw']:,.0f}, TailFill {totals['corr']:,.0f}; "
          f"{n_pts} camera-days; x {x0}..{x1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
