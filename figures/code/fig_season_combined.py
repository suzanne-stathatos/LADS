"""The season story in one figure: the 2018 box-budget ladder over the in-season / cross-season
counter, two rows of three panels sharing the metric columns.

  row 1   draft variant D (fig_2018_to_2021_season + draft_2018_to_2021_season_variants): detectors
          trained on CFC26-Kenai 2018 with the box budget on the x-axis, tested in-season and on LADS 2021
  row 2   fig_cross_season: the kymograph counter trained on each season, tested on both
  columns (a/d) nMNE (upstream), (b/e) nMANE, (c/f) nMAE -- the same y-quantity down each column

Each row is drawn by its own module's drawer into these axes, so the combined figure and the two
single-row figures cannot drift apart.

Outputs figures/paper/season_combined.pdf / .png

  python figures/code/fig_season_combined.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import fig_2018_to_2021_season as F  # noqa: E402
import draft_2018_to_2021_season_variants as D  # noqa: E402
import fig_cross_season as C  # noqa: E402
from paper_style import FONT, FULL_WIDTH_IN, save  # noqa: E402

STEM = "season_combined"
ROW2_TITLES = {m: t.replace("(a)", "(d)").replace("(b)", "(e)").replace("(c)", "(f)") for m, t in F.PANELS}


def main() -> int:
    tab, status = F.load()
    ctab = C.load()
    # two sub-figures, one per row, so each row's legend sits under that row without squeezing the
    # panel columns (a legend attached to one axis made the layout engine narrow all three)
    fig = plt.figure(figsize=(FULL_WIDTH_IN + 0.02, 6.4), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1.12, 1.0], hspace=0.02)
    ax_top = top.subplots(1, 3)
    ax_bot = bot.subplots(1, 3)
    for sf in (top, bot):
        sf.get_layout_engine() if hasattr(sf, "get_layout_engine") else None
    h1, l1 = D.draw("D", tab, status, axes=list(ax_top))
    top.legend(h1, l1, loc="outside lower center", ncol=1, fontsize=FONT["legend"] - 1.5,
               frameon=False, handlelength=1.8, handletextpad=0.5)
    h2 = C.draw_panels(list(ax_bot), ctab, titles=ROW2_TITLES)
    bot.legend(handles=h2, loc="outside lower center", ncol=4, fontsize=FONT["legend"] - 1.5,
               frameon=False, handlelength=1.3, columnspacing=1.0, handletextpad=0.4)
    save(fig, STEM, FULL_WIDTH_IN)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
