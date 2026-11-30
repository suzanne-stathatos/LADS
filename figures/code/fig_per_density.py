"""Error against clip density on the v3 test bucket, and the one place nMNE must not be read.

Panel (a): nMANE per true-fish band. This is where the arms separate. Fourteen clips hold 40 % of
the test fish, and every arm undercounts them; the interval arms undercount them worst. A pooled
number averages that against 223 empty clips and 201 clips holding one to five fish, so the band
split is the difference between "these models are within 0.15" and "these models lose a third of
the fish where the fish are".

Panel (b): the same split read as nMNE, with the warning built into the figure rather than left to
the caption. A density band pools all five cameras, and the two whose upstream is image-left enter
the signed denominator against the three whose upstream is image-right.

Panel (c): why that matters, as the conditioning of each band's denominator,
(sum of net movement) / (sum of |net movement|). At 1 the group does not cancel at all and panel
(b) is a bias; at 0 the denominator is entirely cancellation and the ratio above it is arithmetic.
On this bucket the 1-5 band sits at 0.05 and the 6-25 band at 0.18, so their nMNE swings by whole
units between arms while nothing in panel (a) moves. Those bands are shaded in panel (b), and the
0 band, whose net movement is exactly zero and whose nMNE is undefined, is shaded too.

The pairing is the argument: where the conditioning is good (the 100+ band, at 1.00) panels (a)
and (b) agree, and where it is bad they do not.

Every arm carries its own colour (green and blue for the two 574-clip label regimes, a warm hue
per ADFG-11k arm), since nine lines on one axis need colour as well as marker to be told apart.

Inputs   results/training_runs/*_v3_*_seed*/  via figures/code/arms.py
Outputs  figures/paper/per_density.pdf / .png
         paper/data/per_density.csv

Run:
  python figures/code/fig_per_density.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import arms as V  # noqa: E402
from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, paper_frame, panel_title, save  # noqa: E402

ILL_CONDITIONED = 0.35          # |net ratio| below this: the band's nMNE is not a bias


def main() -> None:
    L = V.load()
    drawn = V.line_figure_arms(L)          # the shared five-arm subset (see arms)
    order = V.DENSITY_BINS[1]
    size = V.group_sizes(L, "band").reindex(order)
    per = {a.key: V.group_metrics(L.preds[a.key], "band").reindex(order) for a in drawn}

    rows = []
    for a in drawn:
        for b in order:
            r = per[a.key].loc[b]
            rows.append(dict(supervision=a.supervision, train_set=a.trainset,
                             name=V.display_name(a, drawn), tag=a.tag,
                             arm=a.key, seeds=len(L.seeds[a.key]), band=b,
                             clips=int(size.loc[b, "clips"]), fish=int(size.loc[b, "fish"]),
                             fish_share=size.loc[b, "fish_share"], net_up=size.loc[b, "net_up"],
                             net_up_ratio=size.loc[b, "net_up_ratio"],
                             nMNE_up=r["nMNE_up"], nMANE=r["nMANE"], abs_err=r["abs_err"]))
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(DATA_DIR) / "per_density.csv", index=False)

    ticks = [f"{b} fish\n{int(size.loc[b, 'clips'])} clips, "
             f"{size.loc[b, 'fish_share']:.0%} of fish" for b in order]
    ratios = [size.loc[b, "net_up_ratio"] for b in order]   # upstream-oriented conditioning
    bad = [j for j, r in enumerate(ratios) if not np.isfinite(r) or abs(r) < ILL_CONDITIONED]

    fig, axes = plt.subplots(3, 1, figsize=(FULL_WIDTH_IN, 6.1), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.0, 1.0, 0.34]))
    for ax, metric, ylab, title in (
            (axes[0], "nMANE", "test nMANE", "(a) nMANE by clip density"),
            (axes[1], "nMNE_up", "test nMNE (upstream)",
             "(b) nMNE (upstream) by density")):
        if metric == "nMNE_up":
            for j in bad:
                ax.axvspan(j - 0.45, j + 0.45, color="#fdf1ef", zorder=0)
        for a in drawn:
            ax.plot(range(len(order)), per[a.key][metric].values, **V.series_kw(L, a, distinct=True, among=drawn))
        ax.axhline(0, color="black", linewidth=0.8)
        paper_frame(ax, ylab=ylab, grid_axis="y")
        panel_title(ax, title)

    # (c) the conditioning of each band's nMNE denominator
    ax = axes[2]
    ax.bar(range(len(order)), [abs(r) if np.isfinite(r) else 0.0 for r in ratios], width=0.55,
           color=["#e8a6a0" if j in bad else "#9aa3b0" for j in range(len(order))],
           edgecolor="black", linewidth=0.6)
    ax.axhline(ILL_CONDITIONED, color="#b3322a", lw=0.9, ls=(0, (3, 2)))
    ax.text(len(order) - 0.55, ILL_CONDITIONED + 0.04, f"{ILL_CONDITIONED:g}", ha="right",
            va="bottom", fontsize=FONT["tick"] - 1.5, color="#b3322a")
    for j, r in enumerate(ratios):
        ax.text(j, 0.04, "undefined" if not np.isfinite(r) else f"{abs(r):.2f}", ha="center",
                va="bottom", fontsize=FONT["tick"] - 1.0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1])
    paper_frame(ax, ylab="|net| ratio", grid_axis="y")
    panel_title(ax, "(c) conditioning of panel (b)'s denominator — 1 = no cancellation, 0 = all of it")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(ticks, fontsize=FONT["tick"] - 0.5)
    ax.set_xlim(-0.55, len(order) - 0.45)

    V.legend_below(fig, axes[-1], ncol=3, y=-1.25, source=axes[0])
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.30)
    # (status footer removed from the figure on request 2026-09-28; V.inflight_report still prints it)
    save(fig, "per_density")
    print("  band net-movement ratios: "
          + "  ".join(f"{b} {r:+.2f}" if np.isfinite(r) else f"{b} undefined"
                      for b, r in zip(order, ratios)))
    print(f"  ill-conditioned for nMNE (|ratio| < {ILL_CONDITIONED}): "
          f"{[order[j] for j in bad]}")


if __name__ == "__main__":
    main()
