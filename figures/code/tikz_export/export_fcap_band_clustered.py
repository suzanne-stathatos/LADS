"""Data tables for the TikZ version of fig:fcap-error-bars-calibration (figures/tikz/fcap_band_clustered.tex).

Replaces the drawing of fig7_fcap_bands.draw_time_axis (figures/fcap-band-clustered.pdf). The numbers are the ones
that function draws: fig7_fcap_bands.load() (the 259 F-cap-hit clips with a CVe count, clustered_bands.csv merged
with fcap_bernoulli_ci.csv), x = tau / 60, and y_max from paper/data/fig7_fcap_bands.json (it is the maximum over
all four band models, which fig7_fcap_bands.main() takes a minute to rebuild).

The y axis of the figure is log10(count + 1). pgfplots has no such axis, so every *_t column is already
log10(count + 1) and the figure places its ticks by hand.

Writes (paper repo, figures/tikz/data/):
  fcap_band_clustered_clips.dat   one row per clip: min_left, mean_t, the two bands as error-bar lengths around
                                  mean_t (p95/m95, p4/m4), the CVe count cve_t and plain-count columns for reference
  fcap_band_clustered_band95.dat  the 95 % bands as one path: two rows (min_left, lower edge / upper edge) per
  fcap_band_clustered_band4.dat   clip and a blank line between clips (pgfplots `empty line=jump`), likewise
                                  99.99 %. One jumped path builds about 2.5 s faster than 518 pgfplots error bars.
  fcap_band_clustered_in95.dat    CVe counts inside the 95 % band (min_left, cve_t)
  fcap_band_clustered_mid.dat     CVe counts outside 95 %, inside 99.99 %
  fcap_band_clustered_out.dat     CVe counts outside 99.99 %
  fcap_band_clustered_meta.tex    \\def's for the y limits

Run:  python figures/code/tikz_export/export_fcap_band_clustered.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, f"{LADS_REPO}")

import fig7_fcap_bands as F7  # noqa: E402  (importing draws nothing; main() is never called)

OUT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "fcap_band_clustered"


def t(v):
    """The figure's y transform: log10(count + 1)."""
    return np.log10(np.maximum(np.asarray(v, float), 0) + 1)


def write(name: str, df: pd.DataFrame) -> None:
    path = OUT / f"{STEM}_{name}.dat"
    df.to_csv(path, sep=" ", index=False, float_format="%.5f")
    print(f"wrote {path}  ({len(df)} rows)")


def main() -> int:
    df = F7.load()
    assert len(df) == 259
    y = df.cve.to_numpy(float)
    x = df.tau.to_numpy(float) / 60.0
    mean = df.clust_mean.to_numpy(float)
    lo95, hi95 = df.clust_lo95.to_numpy(float), df.clust_hi95.to_numpy(float)
    lo4, hi4 = df.clust_lo9999.to_numpy(float), df.clust_hi9999.to_numpy(float)
    in95 = (lo95 <= y) & (y <= hi95)
    in4 = (lo4 <= y) & (y <= hi4)
    mid, out = (~in95 & in4), ~in4

    numbers = json.loads((Path(F7.DATA_DIR) / "fig7_fcap_bands.json").read_text())
    s = numbers["fcap-band-clustered"]
    assert (int(in95.sum()), int(in4.sum())) == (s["n95"], s["n9999"]), "coverage differs from fig7_fcap_bands.json"
    ymax = float(numbers["y_max"])

    clips = pd.DataFrame(dict(
        min_left=x, mean_t=t(mean),
        p95=t(hi95) - t(mean), m95=t(mean) - t(lo95), p4=t(hi4) - t(mean), m4=t(mean) - t(lo4),
        cve_t=t(y), mean=mean, lo95=lo95, hi95=hi95, lo4=lo4, hi4=hi4, cve=y))
    assert (clips[["p95", "m95", "p4", "m4"]].to_numpy() >= 0).all()
    write("clips", clips)
    for name, lo, hi in (("band95", lo95, hi95), ("band4", lo4, hi4)):
        path = OUT / f"{STEM}_{name}.dat"
        path.write_text("min_left y_t\n" + "\n".join(
            f"{a:.5f} {b:.5f}\n{a:.5f} {c:.5f}\n" for a, b, c in zip(x, t(lo), t(hi))))
        print(f"wrote {path}  ({len(x)} segments)")
    for name, m in (("in95", in95), ("mid", mid), ("out", out)):
        write(name, pd.DataFrame(dict(min_left=x[m], cve_t=t(y[m]))))

    meta = OUT / f"{STEM}_meta.tex"
    meta.write_text(
        "%% written by figures/code/tikz_export/export_fcap_band_clustered.py\n"
        f"\\def\\fbcYmin{{{t(2.5):.5f}}}%  log10(2.5 + 1)\n"
        f"\\def\\fbcYmax{{{t(ymax):.5f}}}%  log10({ymax} + 1)\n"
        f"\\def\\fbcNclips{{{len(df)}}}%\n")
    print(f"wrote {meta}")
    print(f"inside 95 %: {in95.sum()}, between: {mid.sum()}, outside 99.99 %: {out.sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
