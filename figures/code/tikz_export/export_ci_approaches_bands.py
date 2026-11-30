"""Data tables for the TikZ version of fig:ci_approaches_bands (figures/tikz/ci_approaches_bands.tex).

Replaces the drawing of fig_ci_approaches.draw_bands (figures/ci-approaches-bands.pdf). The numbers come from the
same functions: fig7_fcap_bands.load(), the clip order of fig_ci_approaches.main() (tau ascending, ties by the
flat-prior mean), fig_ci_approaches.band_models() (which rebuilds the Bernoulli grid predictives, about a minute)
and fig7_fcap_bands_orderings.minute_ticks(). Nothing is saved by those scripts here: main() / save() are not called.
The coverage counts are asserted against paper/data/fig_ci_approaches.json.

The y axis of the figure is log10(count + 1); every *_t column is already transformed.

Writes (paper repo, figures/tikz/data/), <key> = none / bernoulli / conformal / clustered (panels a-d):
  ci_approaches_bands_clips.dat        one row per clip in x order: rank, tau_s, cve_t, mean_<key>_t (the stepped
                                       line of each panel), and the band edges lo_<key>_t / hi_<key>_t
  ci_approaches_bands_band_<key>.dat   the stepped 95 % band as ONE closed polygon (rank, y_t), steps centred on
                                       the clip rank (matplotlib fill_between(step="mid")); not for `none`
  ci_approaches_bands_in_<key>.dat     CVe counts inside the band (rank, cve_t); for `none` every clip
  ci_approaches_bands_out_<key>.dat    CVe counts outside the band
  ci_approaches_bands_meta.tex         y limits, clip count, the minute boundaries (x ticks)

Run:  python figures/code/tikz_export/export_ci_approaches_bands.py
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

import fig_ci_approaches as C  # noqa: E402  (importing draws nothing; main() is never called)

F7 = C.F7
OUT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "ci_approaches_bands"


def t(v):
    return np.log10(np.maximum(np.asarray(v, float), 0) + 1)


def write(name: str, df: pd.DataFrame) -> None:
    path = OUT / f"{STEM}_{name}.dat"
    df.to_csv(path, sep=" ", index=False, float_format="%.5f")
    print(f"wrote {path}  ({len(df)} rows)")


def step_polygon(lo: np.ndarray, hi: np.ndarray) -> pd.DataFrame:
    """Outline of fill_between(x, lo, hi, step='mid') for x = 0..n-1: along the top left to right, back along the
    bottom. Consecutive clips with the same edge share one step."""
    n = len(lo)

    def edge(v):
        xs, ys = [], []
        for i in range(n):
            if i and v[i] == v[i - 1]:
                xs[-1] = i + 0.5
            else:
                xs += [i - 0.5, i + 0.5]
                ys += [v[i], v[i]]
        return xs, ys

    xt, yt = edge(hi)
    xb, yb = edge(lo)
    return pd.DataFrame(dict(rank=xt + xb[::-1], y_t=yt + yb[::-1]))


def main() -> int:
    split = json.loads(C.SPLIT.read_text())
    qhat = float(split["label_qhat"])
    df = F7.load()
    assert (df.tau == (df["T"] - df.n_trials).clip(lower=0)).all()
    df = df.sort_values(["tau", "N_mean"], kind="stable").reset_index(drop=True)     # as fig_ci_approaches.main()
    models, y = C.band_models(df, qhat)
    tau = df.tau.to_numpy(float)
    n = len(y)
    x = np.arange(n)
    ref = json.loads(C.NUMBERS_OUT.read_text())
    assert ref["n_clips"] == n == 259

    clips = dict(rank=x, tau_s=tau, cve_t=t(y))
    for m in models:
        k = m["key"]
        clips[f"mean_{k}_t"] = t(m["mean"])
        if m["lo"] is not None:
            clips[f"lo_{k}_t"], clips[f"hi_{k}_t"] = t(m["lo"]), t(m["hi"])
            inb = (m["lo"] <= y) & (y <= m["hi"])
            assert int(inb.sum()) == ref["bands"][k]["n95"], k
            write(f"band_{k}", step_polygon(t(m["lo"]), t(m["hi"])))
        else:
            inb = np.ones(n, bool)
        write(f"in_{k}", pd.DataFrame(dict(rank=x[inb], cve_t=t(y[inb]))))
        if (~inb).any():
            write(f"out_{k}", pd.DataFrame(dict(rank=x[~inb], cve_t=t(y[~inb]))))
        print(f"  {k}: {inb.sum()} inside, {(~inb).sum()} outside")
    write("clips", pd.DataFrame(clips))

    pos, labels, ranks = C.minute_ticks(tau)
    assert {str(k): v for k, v in ranks.items()} == ref["bands_minute_rank"]
    bounds = pos - 0.5
    ymax = 1.25 * max(float(np.max(m["hi"])) for m in models if m["hi"] is not None)
    meta = OUT / f"{STEM}_meta.tex"
    meta.write_text(
        "%% written by figures/code/tikz_export/export_ci_approaches_bands.py\n"
        f"\\def\\cibYmin{{{t(2.5):.5f}}}%  log10(2.5 + 1)\n"
        f"\\def\\cibYmax{{{t(ymax):.5f}}}%  log10({ymax:.1f} + 1)\n"
        f"\\def\\cibNclips{{{n}}}%\n"
        f"\\def\\cibXmax{{{n + 0.5}}}%\n"
        f"\\def\\cibFirstBound{{{bounds[0]}}}%  left edge of the first clip (0 minutes left)\n"
        f"\\def\\cibMinuteBounds{{{','.join(str(b) for b in bounds[1:])}}}%  first clip with >= 1, 2, ... minutes left\n"
        f"\\def\\cibMinuteLabels{{{','.join(labels[1:])}}}%\n")
    print(f"wrote {meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
