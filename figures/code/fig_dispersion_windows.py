"""Why the bunching within a clip is not just a rate that drifts: the index of dispersion, by window length.

Each clip is cut into equal windows and the fish in each window counted; the index of dispersion is the
variance of those counts over their mean. It is near 1 when fish arrive independently at a constant rate,
and above 1 when they bunch. The main text quotes the three values at a 60 s window, and this figure shows
where they come from and that the ordering holds at every window length.

  (a) the index against window length, for the 420 CVe clips with at least ten clicked fish and for two
      simulated nulls on the same clips: fish placed independently and uniformly, and fish placed
      independently but following a 60 s smoothed rate curve fitted to the clip itself, which is what a rate
      that drifts through the clip looks like. Both nulls are simulated conditional on each clip's observed
      fish count, so the constant-rate null sits slightly below 1 rather than exactly at it.
  (b) the gap at the 60 s window, split into the part a drifting rate accounts for and the part left over.

Numbers come from latex/fish_stats/analysis_temporal.py's stored results (c_fano), not from a refit.

Input    latex/fish_stats/data/results_temporal.json
Outputs  figures/paper/dispersion-windows.pdf / .png
         paper/data/fig_dispersion_windows.json

Run:
  python figures/code/fig_dispersion_windows.py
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
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

from paper_style import (  # noqa: E402
    DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save,
)

STEM = "dispersion-windows"
NUMBERS_OUT = Path(DATA_DIR) / "fig_dispersion_windows.json"
RESULTS = Path(f"{LADS_REPO}/latex/fish_stats/data/results_temporal.json")

W_MAIN = "60"            # the window the main text quotes
# 300 s leaves two windows per clip, one degree of freedom, so every curve collapses there; it is not drawn.
W_DRAWN = ["5", "10", "20", "30", "60", "120"]

C_OBS = MODEL_COLORS["chosen"]          # the clips themselves
C_DRIFT = MODEL_COLORS["alternative"]   # independent arrivals following the clip's own smoothed rate
C_FLAT = MODEL_COLORS["null"]           # independent arrivals at a constant rate

SERIES = [("data", C_OBS, "the clips themselves"),
          ("null_ihpp_bw60", C_DRIFT, "independent, drifting rate"),
          ("null_hpp", C_FLAT, "independent, constant rate")]


def panel_windows(ax, f: dict) -> dict:
    ws = [w for w in f["n_windows_median"] if w in W_DRAWN]
    idx = [list(f["n_windows_median"]).index(w) for w in ws]
    x = np.array([float(w) for w in ws])
    out = {}
    for key, c, lab in SERIES:
        med = np.array([f[key]["median"][i] for i in idx])
        lo = np.array([f[key]["q25"][i] for i in idx])
        hi = np.array([f[key]["q75"][i] for i in idx])
        ax.fill_between(x, lo, hi, color=c, alpha=0.16, linewidth=0)
        ax.plot(x, med, color=c, lw=1.5, marker="o", ms=3.5, mew=0, label=lab)
        out[key] = dict(window_s=[float(w) for w in ws], median=[round(v, 2) for v in med])
    ax.axhline(1.0, color="#606060", lw=0.9, zorder=1)
    ax.axvline(float(W_MAIN), color="#606060", lw=0.9, ls="--", zorder=1)
    ax.annotate(f"{W_MAIN} s", (float(W_MAIN), ax.get_ylim()[1]), xytext=(3, -9),
                textcoords="offset points", fontsize=FONT["annot"], color="#404040", va="top")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(x))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    paper_frame(ax, xlab="window length (s)", ylab="index of dispersion")
    panel_title(ax, "(a) Bunching at every window length")
    leg = ax.legend(loc="upper left", fontsize=FONT["legend"], handlelength=1.5, borderpad=0.35,
                    framealpha=0.95)
    leg.get_frame().set_edgecolor("#b0b0b0")
    return out


def panel_split(ax, f: dict) -> dict:
    i = list(f["n_windows_median"]).index(W_MAIN)
    flat = f["null_hpp"]["median"][i]
    drift = f["null_ihpp_bw60"]["median"][i]
    obs = f["data"]["median"][i]
    excess = obs - flat
    d_share, c_share = (drift - flat) / excess, (obs - drift) / excess

    ax.barh(0, flat, color=C_FLAT, height=0.5, label=f"independent, constant rate ({flat:.2f})")
    ax.barh(0, drift - flat, left=flat, color=C_DRIFT, height=0.5,
            label=f"a drifting rate adds {drift - flat:.2f} ({100 * d_share:.0f}% of the gap)")
    ax.barh(0, obs - drift, left=drift, color=C_OBS, height=0.5,
            label=f"fish arriving together add {obs - drift:.2f} ({100 * c_share:.0f}%)")
    for v, lab in ((flat, f"{flat:.2f}"), (drift, f"{drift:.2f}"), (obs, f"{obs:.2f}")):
        ax.plot([v, v], [-0.32, 0.32], color="white", lw=1.0, zorder=4)
        ax.annotate(lab, (v, -0.36), ha="center", va="top", fontsize=FONT["annot"], color="black")
    ax.set_ylim(-0.95, 0.6)
    ax.set_yticks([])
    ax.set_xlim(0, obs * 1.06)
    # plain matplotlib text, not mathtext: a literal "\," would print
    paper_frame(ax, xlab=f"index of dispersion at the {W_MAIN}\u2009s window", grid_axis="x")
    panel_title(ax, "(b) What the gap above independence is made of")
    leg = ax.legend(loc="lower left", fontsize=FONT["legend"], handlelength=1.1, borderpad=0.35,
                    labelspacing=0.3, framealpha=0.95)
    leg.get_frame().set_edgecolor("#b0b0b0")
    return dict(window_s=float(W_MAIN), flat=round(flat, 3), drift=round(drift, 3), observed=round(obs, 3),
                excess=round(excess, 3), drift_share_pct=round(100 * d_share, 1),
                clustering_share_pct=round(100 * c_share, 1))


def main() -> int:
    f = json.loads(RESULTS.read_text())["c_fano"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN + 0.02, 2.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05)
    nums = {"n_clips": int(f["n_clips"]), "windows": panel_windows(ax_a, f), "split": panel_split(ax_b, f)}
    scale = save(fig, STEM, FULL_WIDTH_IN)
    plt.close(fig)
    nums["print_scale"] = round(float(scale), 3)
    NUMBERS_OUT.write_text(json.dumps(nums, indent=2))
    print(f"wrote {NUMBERS_OUT}\n")
    s = nums["split"]
    print(f"{nums['n_clips']} clips, {W_MAIN} s windows:")
    print(f"  independent constant rate {s['flat']}, independent drifting rate {s['drift']}, "
          f"observed {s['observed']}")
    print(f"  gap above independence {s['excess']:.2f}: drift {s['drift_share_pct']:.0f}%, "
          f"fish arriving together {s['clustering_share_pct']:.0f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
