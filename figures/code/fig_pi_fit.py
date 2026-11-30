"""How the single clustering share pi is fitted, and how well one value does.

pi is the share of fish that arrive with at least one cluster-mate. It is fitted by matching one statistic
across a range of windows w: the share of fish whose nearest other fish in the same clip falls within w
seconds. Each clip is simulated with its own fish count and length, so pi measures clustering separately
from density.

  (a) that statistic against w, for the clips and for three simulated models on the same clips: the fitted
      geometric-cluster model, the same machinery with pi = 0 (independent arrivals), and an alternative in
      which fish arrive only alone or in pairs. The fitted curve is the one the main text quotes at w = 2 s.
  (b) the residual of each model, fitted minus observed, in percentage points. Geometric cluster sizes track
      the data about twice as closely as the alone-or-in-pairs alternative; independent arrivals miss by up
      to 20 points at the short windows where clustering shows.

The fit windows are w in {2, 3, 5, 7, 10} s. The figure draws the wider range the fit file stores so the
reader can see where each model departs, and marks the fitted range.

Input    latex/fish_stats/data/one_param_fit_s3.25.json  (fit_one_param.py)
Outputs  figures/paper/pi-fit.pdf / .png
         paper/data/fig_pi_fit.json

Run:
  python figures/code/fig_pi_fit.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter  # noqa: E402

from paper_style import (  # noqa: E402
    DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save,
)

STEM = "pi-fit"
NUMBERS_OUT = Path(DATA_DIR) / "fig_pi_fit.json"
FIT = Path(f"{LADS_REPO}/latex/fish_stats/data/one_param_fit_s3.25.json")

W_FIT = (2.0, 3.0, 5.0, 7.0, 10.0)      # the windows pi is actually fitted on
W_QUOTED = 2.0                          # the window the main text quotes
TICKS = [0.5, 1, 2, 5, 10, 20, 60]

C_FIT = MODEL_COLORS["chosen"]          # the geometric-cluster model we adopt
C_PAIRS = MODEL_COLORS["alternative"]   # fish alone or in pairs
C_INDEP = MODEL_COLORS["null"]          # independent arrivals, pi = 0
INK = "#000000"


def panel_curves(ax, d: dict) -> dict:
    w = np.array(d["W_ALL"], dtype=float)
    obs = np.array(d["obs_S"]) * 100
    geom, pairs = np.array(d["models"]["geom"]["fit_S"]) * 100, np.array(d["models"]["pairs"]["fit_S"]) * 100
    indep = np.array(d["models"]["geom"]["indep_S"]) * 100
    ax.axvspan(min(W_FIT), max(W_FIT), color="#b0b0b0", alpha=0.16, lw=0, zorder=0)
    for y, c, lab, ls in ((geom, C_FIT, f"fitted, $\\pi$ = {d['models']['geom']['pi_hat']:.2f}", "-"),
                          (pairs, C_PAIRS, "alone or in pairs", "--"),
                          (indep, C_INDEP, "independent ($\\pi$ = 0)", "-")):
        ax.plot(w, y, color=c, lw=1.5, ls=ls, zorder=3, label=lab)
    ax.plot(w, obs, ls="none", marker="o", ms=4, color=INK, zorder=4, label="the clips themselves")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_ylim(20, 102)
    paper_frame(ax, xlab="window $w$ (s)", ylab="fish with another fish within $w$")
    panel_title(ax, "(a) One value of $\\pi$ across the windows")
    leg = ax.legend(loc="lower right", fontsize=FONT["legend"], handlelength=1.6, borderpad=0.35,
                    framealpha=0.95)
    leg.get_frame().set_edgecolor("#b0b0b0")
    i = list(w).index(W_QUOTED)
    return dict(w=list(w), observed_pct=[round(float(v), 1) for v in obs],
                fitted_pct=[round(float(v), 1) for v in geom],
                independent_pct=[round(float(v), 1) for v in indep],
                at_w2=dict(observed=round(float(obs[i]), 1), fitted=round(float(geom[i]), 1),
                           independent=round(float(indep[i]), 1)))


def panel_resid(ax, d: dict) -> dict:
    w = np.array(d["W_ALL"], dtype=float)
    obs = np.array(d["obs_S"]) * 100
    out = {}
    ax.axvspan(min(W_FIT), max(W_FIT), color="#b0b0b0", alpha=0.16, lw=0, zorder=0)
    ax.axhline(0, color="#606060", lw=0.9, zorder=1)
    for key, c, lab, ls in (("geom", C_FIT, "fitted", "-"), ("pairs", C_PAIRS, "alone or in pairs", "--")):
        r = np.array(d["models"][key]["fit_S"]) * 100 - obs
        ax.plot(w, r, color=c, lw=1.5, ls=ls, marker="o", ms=3, mew=0, zorder=3,
                label=f"{lab} (RMSE {d['models'][key]['rmse_fit_pp']:.1f} pt)")
        out[key] = dict(residual_pt=[round(float(v), 1) for v in r],
                        rmse_pt=round(float(d["models"][key]["rmse_fit_pp"]), 2))
    r = np.array(d["models"]["geom"]["indep_S"]) * 100 - obs
    ax.plot(w, r, color=C_INDEP, lw=1.5, marker="o", ms=3, mew=0, zorder=2, label="independent")
    out["independent"] = dict(residual_pt=[round(float(v), 1) for v in r])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    paper_frame(ax, xlab="window $w$ (s)", ylab="model $-$ clips (percentage points)")
    panel_title(ax, "(b) What each model misses by")
    # upper left: every curve is far below zero at the short windows, so that corner is the empty one
    leg = ax.legend(loc="upper left", fontsize=FONT["legend"], handlelength=1.6, borderpad=0.35,
                    framealpha=0.95)
    leg.get_frame().set_edgecolor("#b0b0b0")
    return out


def main() -> int:
    d = json.loads(FIT.read_text())
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN + 0.02, 2.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05)
    nums = {"n_clips": int(d["n_clips"]), "n_fish": int(d["n_fish"]), "sigma_s": d["sigma"],
            "pi_hat": round(float(d["models"]["geom"]["pi_hat"]), 3),
            "pi_boot_ci": d["models"]["geom"]["pi_boot_ci"],
            "mean_cluster_size": round(float(d["models"]["geom"]["mean_cluster_size"]), 2),
            "fit_windows_s": list(W_FIT)}
    nums["curves"] = panel_curves(ax_a, d)
    nums["residuals"] = panel_resid(ax_b, d)
    scale = save(fig, STEM, FULL_WIDTH_IN)
    plt.close(fig)
    nums["print_scale"] = round(float(scale), 3)
    NUMBERS_OUT.write_text(json.dumps(nums, indent=2))
    print(f"wrote {NUMBERS_OUT}\n")
    a = nums["curves"]["at_w2"]
    print(f"{nums['n_clips']} clips, {nums['n_fish']:,} fish, sigma {nums['sigma_s']} s")
    print(f"  pi = {nums['pi_hat']}, mean cluster size {nums['mean_cluster_size']}")
    print(f"  at w = {W_QUOTED:g} s: clips {a['observed']}%, fitted {a['fitted']}%, "
          f"independent {a['independent']}%")
    print(f"  RMSE over the fit windows: geometric {nums['residuals']['geom']['rmse_pt']} pt, "
          f"alone-or-in-pairs {nums['residuals']['pairs']['rmse_pt']} pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
