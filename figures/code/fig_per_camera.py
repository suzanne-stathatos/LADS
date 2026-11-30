"""Where each arm's error lives: nMANE and nMNE per camera, on the v3 test bucket.

The pooled numbers in fig_arm_overview hide two facts that the results discussion needs:

  * the fish are not spread evenly. LeftNear and Channel hold three quarters of the test fish in
    158 of the 597 clips, and the two far cameras hold 4 % of the fish in 278 clips. A pooled
    metric is therefore a statement about LeftNear and Channel with a rounding error attached.
  * the arms disagree most exactly where the fish are not. On the far cameras the point arms
    overpredict net movement by more than a factor of two while the interval arms do not, and
    that difference is worth a couple of hundredths of the pooled number.

Panel (b) is the honest place to read nMNE. Within one camera every clip shares an upstream
direction, so the signed denominator is that camera's whole net movement and nothing inside the
group cancels; the ratio printed under each camera confirms it (|ratio| 0.57 to 1.00). That is not
true of any grouping that pools cameras, which is why the pooled nMNE panel of the overview figure
carries a warning and why fig_per_density.py shades the bands whose denominator collapses.

The panels are stacked rather than set side by side: five cameras each need three lines of tick
label (name, clips, share of fish), which do not fit in a half-width axis without colliding.
Cameras are ordered by their share of the test fish, so weight falls from left to right. Every
arm carries its own colour here (green and blue for the two 574-clip label regimes, a warm hue per
ADFG-11k arm) because nine series share one axis and the bar figures' three-colour training-set
scheme would collapse seven of them onto one orange. Marker shape is the same in every figure.

Inputs   results/training_runs/*_v3_*_seed*/  via figures/code/arms.py
Outputs  figures/paper/per_camera.pdf / .png
         paper/data/per_camera.csv

Run:
  python figures/code/fig_per_camera.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import arms as V  # noqa: E402
from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, paper_frame, panel_title, save  # noqa: E402

PANELS = [("nMANE", "test nMANE", "(a) nMANE per camera"),
          ("nMNE_up", "test nMNE (upstream)",
           "(b) nMNE (upstream) per camera")]


def main() -> None:
    L = V.load()
    drawn = V.line_figure_arms(L)          # the shared five-arm subset (see arms)
    size = V.group_sizes(L, "camera")
    order = list(size.sort_values("fish", ascending=False).index)
    size = size.reindex(order)

    per = {a.key: V.group_metrics(L.preds[a.key], "camera").reindex(order) for a in drawn}
    rows = []
    for a in drawn:
        for cam in order:
            r = per[a.key].loc[cam]
            rows.append(dict(supervision=a.supervision, train_set=a.trainset,
                             name=V.display_name(a, drawn), tag=a.tag,
                             arm=a.key, seeds=len(L.seeds[a.key]), camera=cam,
                             clips=int(size.loc[cam, "clips"]), fish=int(size.loc[cam, "fish"]),
                             net_up=size.loc[cam, "net_up"], net_up_ratio=size.loc[cam, "net_up_ratio"],
                             nMNE_up=r["nMNE_up"], nMANE=r["nMANE"], abs_err=r["abs_err"]))
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(DATA_DIR) / "per_camera.csv", index=False)

    ticks = [f"{c}\n{int(size.loc[c, 'clips'])} clips, {size.loc[c, 'fish_share']:.0%} of fish\n"
             f"net upstream {size.loc[c, 'net_up']:+.0f} fish" for c in order]

    fig, axes = plt.subplots(2, 1, figsize=(FULL_WIDTH_IN, 5.3), sharex=True)
    for ax, (metric, ylab, title) in zip(axes, PANELS):
        for a in drawn:
            ax.plot(range(len(order)), per[a.key][metric].values, **V.series_kw(L, a, distinct=True, among=drawn))
        ax.axhline(0, color="black", linewidth=0.8)
        paper_frame(ax, ylab=ylab, grid_axis="y")
        panel_title(ax, title)
    axes[-1].set_xticks(range(len(order)))
    axes[-1].set_xticklabels(ticks, fontsize=FONT["tick"] - 0.5)
    axes[-1].set_xlim(-0.35, len(order) - 0.65)

    V.legend_below(fig, axes[-1], ncol=3, y=-0.44)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.25)
    # (status footer removed from the figure on request 2026-09-28; V.inflight_report still prints it)
    save(fig, "per_camera")
    print("  camera net-movement ratios (|1| = no cancellation): "
          + "  ".join(f"{c} {size.loc[c, 'net_up_ratio']:+.2f}" for c in order))


if __name__ == "__main__":
    main()
