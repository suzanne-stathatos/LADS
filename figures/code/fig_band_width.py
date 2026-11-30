"""What sets the width of an F-cap clip's error bar: how much of the clip went unwatched, and clustering.

The F-cap correction extrapolates a count from the watched part of a clip to the whole clip. Two things
decide how wide the interval on that count has to be, and this figure separates them over the cap-hit clips
that carry both a clustered band and an independent-arrival band.

  (a) median 95 % band width against the share of the clip left unwatched, for both models. This is the
      dominant effect: the width climbs about two orders of magnitude across the range, whichever model is
      used, because a reviewer who reaches the fifth small fish late leaves little to extrapolate over.
  (b) the ratio of the two widths, i.e. what clustering costs on top of that. It is above 1 everywhere and
      grows with the unwatched share, because a longer unwatched stretch gives clusters more room to land.

The unwatched share is tau / T: the seconds after the fifth small fish was marked, over the clip length.
Curves are medians in 10 equal-count bins; ribbons are the interquartile range within each bin. The text
quotes the two end QUINTILES, which are printed by this script and written to the JSON alongside the
deciles drawn here.

Inputs   paper/data/clustered_bands_all_caphit.csv   (clustered 95 % band per clip)
         latex/bands/data/fcap_bernoulli_ci.csv      (independent band, tau, T)
Outputs  figures/paper/fcap-band-width.pdf / .png
         paper/data/fig_band_width.json

Run:
  python figures/code/fig_band_width.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from paper_style import (  # noqa: E402
    DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save,
)

STEM = "fcap-band-width"
NUMBERS_OUT = Path(DATA_DIR) / "fig_band_width.json"
CLUSTERED = Path(DATA_DIR) / "clustered_bands_all_caphit.csv"
BERNOULLI = Path(f"{LADS_REPO}/latex/bands/data/fcap_bernoulli_ci.csv")

C_CLU = MODEL_COLORS["chosen"]          # the clustered band, purple as everywhere else in the paper
C_IND = MODEL_COLORS["null"]            # independent Bernoulli arrivals: the null this is measured against
N_BINS = 10


def load() -> pd.DataFrame:
    c = pd.read_csv(CLUSTERED)
    b = pd.read_csv(BERNOULLI, low_memory=False)[["clip", "T", "tau", "exact_lo", "exact_hi"]]
    d = c.merge(b, on="clip", how="inner", validate="one_to_one")
    d["w_clu"] = d["clust_hi95"] - d["clust_lo95"]
    d["w_ind"] = d["exact_hi"] - d["exact_lo"]
    d["unwatched"] = d["tau"] / d["T_y"] if "T_y" in d else d["tau"] / d["T"]
    d = d[(d["w_ind"] > 0) & d["unwatched"].between(0, 1)].copy()
    d["ratio"] = d["w_clu"] / d["w_ind"]
    return d


def binned(d: pd.DataFrame, col: str, n: int) -> pd.DataFrame:
    """Median and interquartile range of `col` in n equal-count bins of the unwatched share."""
    g = d.groupby(pd.qcut(d["unwatched"], n, duplicates="drop"), observed=True)
    out = g.agg(x=("unwatched", "median"), med=(col, "median"),
                lo=(col, lambda v: v.quantile(0.25)), hi=(col, lambda v: v.quantile(0.75)),
                n=(col, "size"))
    return out.reset_index(drop=True)


def panel_width(ax, d: pd.DataFrame) -> dict:
    out = {}
    for col, c, lab in (("w_ind", C_IND, "independent arrivals"), ("w_clu", C_CLU, "clustered arrivals")):
        b = binned(d, col, N_BINS)
        ax.fill_between(b["x"], b["lo"], b["hi"], color=c, alpha=0.18, linewidth=0)
        ax.plot(b["x"], b["med"], color=c, lw=1.5, marker="o", ms=3, mew=0, label=lab)
        out[col] = b.round(2).to_dict("list")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    paper_frame(ax, xlab="share of the clip left unwatched", ylab="95% band width (fish)")
    panel_title(ax, "(a) How much is left to extrapolate")
    leg = ax.legend(loc="upper left", fontsize=FONT["legend"], handlelength=1.5, borderpad=0.35,
                    framealpha=0.95)
    leg.get_frame().set_edgecolor("#b0b0b0")
    return out


def panel_ratio(ax, d: pd.DataFrame) -> dict:
    b = binned(d, "ratio", N_BINS)
    ax.fill_between(b["x"], b["lo"], b["hi"], color=C_CLU, alpha=0.18, linewidth=0)
    ax.plot(b["x"], b["med"], color=C_CLU, lw=1.5, marker="o", ms=3, mew=0, label="per clip, median")
    med = float(d["ratio"].median())
    ax.axhline(med, color="black", lw=1.0, ls=":", label=f"pooled median {med:.2f}×")
    ax.axhline(1.0, color="#606060", lw=0.9, zorder=1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    paper_frame(ax, xlab="share of the clip left unwatched",
                ylab="clustered width / independent width")
    panel_title(ax, "(b) What clustering adds on top")
    leg = ax.legend(loc="upper left", fontsize=FONT["legend"], handlelength=1.5, borderpad=0.35,
                    framealpha=0.95)
    leg.get_frame().set_edgecolor("#b0b0b0")
    return dict(deciles=b.round(3).to_dict("list"), pooled_median=round(med, 3))


def main() -> int:
    d = load()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN + 0.02, 2.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05)
    nums = {"n_clips": int(len(d))}
    nums["width"] = panel_width(ax_a, d)
    nums["ratio"] = panel_ratio(ax_b, d)

    # the quintiles the text quotes
    q = d.groupby(pd.qcut(d["unwatched"], 5, duplicates="drop"), observed=True).agg(
        n=("clip", "size"), unwatched=("unwatched", "median"),
        w_ind=("w_ind", "median"), w_clu=("w_clu", "median"), ratio=("ratio", "median"))
    nums["quintiles"] = q.round(3).reset_index(drop=True).to_dict("list")

    scale = save(fig, STEM, FULL_WIDTH_IN)
    plt.close(fig)
    nums["print_scale"] = round(float(scale), 3)
    NUMBERS_OUT.write_text(json.dumps(nums, indent=2))
    print(f"wrote {NUMBERS_OUT}\n")
    print(f"{len(d):,} cap-hit clips with both bands")
    print("quintiles of the unwatched share (what the text quotes):")
    print(q.round(2).to_string())
    print(f"\npooled median width ratio: {nums['ratio']['pooled_median']:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
