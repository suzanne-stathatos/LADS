"""Results on the v3 test bucket: every arm on nMNE, nMANE and nMAE, grouped by what the
supervision is built from and by which training set it saw.

This is the headline results figure of the results discussion. It answers two questions at once,
which is why the arms are grouped on two axes rather than ranked in one list:

  ACROSS blocks   what does the FORM of the annotation buy? point targets, point plus a per-frame
                  click loss, point plus an interval hinge on the F-capped clips, or a signed
                  net-flow objective in place of the count loss.
  WITHIN a block  what does the TRAINING SET buy? the 574 CVe clips with exact counts, the same
                  574 clips with ADFG labels, or the 10,568-clip weak-label corpus.

Colour carries the training set so it can be tracked across blocks and across every other figure
in the set; the block is carried by position and by the label above it.

Three panels because the three metrics disagree and the paper needs to say so:
  nMNE   signed, so it cancels. Pooled over this bucket its denominator is a difference between
         camera groups of opposite image orientation, and an arm can sit near zero while every one
         of its per-camera values is far from it. Shown because the benchmark defines it, with the
         warning in the panel title; fig_per_camera.py is where it can be read honestly.
  nMANE  the magnitude-aware version, which cannot cancel. The primary read.
  nMAE   absolute count error: |up error| + |down error| summed over clips, over the true total.

An arm that has not landed keeps its slot as a grey column, so the axis does not move as results
arrive and the figure can go into the paper before the last seed finishes. The column says WHAT it
is waiting on -- queued, running, or a job that failed -- from the cluster snapshot arms reads,
because "pending" and "failed" ask different things of the reader. Arms that have landed but are
short of three seeds carry the same news in the note under the figure.

Inputs   results/training_runs/*_v3_*_seed*/  via figures/code/arms.py
Outputs  figures/paper/arm_overview.pdf / .png
         paper/data/arm_overview.csv   (the numbers behind every bar)

Run:
  python figures/code/fig_arm_overview.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import arms as V  # noqa: E402
from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, paper_frame, panel_title, save  # noqa: E402

BLOCK_NOTE = {V.INTERVAL: "narrowest band first"}
METRICS = [("nMNE_up", "test nMNE (upstream)", "(a) nMNE (upstream) — signed net error, oriented by the river"),
           ("nMANE", "test nMANE", "(b) nMANE — magnitude-aware net error"),
           ("nMAE", "test nMAE", "(c) nMAE — absolute count error (lower is better)")]


def main(arms=None, stem: str = "arm_overview", L=None, height_in: float = 7.8,
         block_notes: bool = True, width_in: float = FULL_WIDTH_IN, titles: bool = True,
         ylabels: "dict[str, str] | None" = None, legend_long: bool = True,
         xticklabels: bool = True, metrics: "list[str] | None" = None,
         block_headers_bottom: bool = False) -> None:
    """Draw `arms` (default: every live arm) grouped into supervision blocks. fig_arm_subset.py
    calls this with a chosen subset and its own stem, so the two figures share one layout.
    `titles=False` drops the per-panel titles (the block header band then sits closer to panel (a));
    `ylabels` maps a metric key to the y-axis label to use instead of METRICS' default;
    `legend_long=False` labels the legend swatches with the training-set names alone ("CVe-574",
    "ADFG-574", "ADFG-11k") in one row, instead of name plus TRAINSET_LONG description in two;
    `xticklabels=False` drops the arm names under the bars (and the tick marks) when the block header
    and the training-set colour already identify every bar, as in fig_arm_subset since 2026-10-30;
    `metrics` picks the panels (METRICS keys, in METRICS order; default all three);
    `block_headers_bottom=True` repeats the block names (with their rules) UNDER the last panel, mirroring
    the band above panel (a), so the bottom panel can be read without looking up (fig_arm_subset,
    user request 2026-11-02; it only makes sense with xticklabels=False, which frees that space)."""
    ylabels = ylabels or {}
    # the band of block names under the bottom panel (rule 8 pt down, 3 pt gap, up to two 10 pt lines):
    # added to the height so tight_layout reserves it without shrinking the panels
    BOTTOM_BAND_IN = 0.47
    if block_headers_bottom:
        height_in += BOTTOM_BAND_IN
    L = L if L is not None else V.load()
    arms = V.ARMS if arms is None else arms
    tab = V.summary_table(L)
    tab = tab[tab["arm"].isin([a.key for a in arms])]
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    tab.to_csv(Path(DATA_DIR) / f"{stem}.csv", index=False)

    # lay the arms out: one slot per arm, a gap between supervision blocks
    slots, xticks, labels, block_spans = [], [], [], []
    x = 0.0
    for sup, group in V.blocks(arms):
        start = x
        for a in group:
            slots.append((x, a))
            xticks.append(x)
            labels.append(V.display_name(a))
            x += 1.0
        block_spans.append((sup, start, x - 1.0))
        x += 0.8                                   # the gap between blocks

    panels = [m for m in METRICS if metrics is None or m[0] in metrics]
    assert panels, metrics
    fig, axes = plt.subplots(len(panels), 1, figsize=(width_in, height_in), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, (metric, ylab, title) in zip(axes, panels):
        for xi, a in slots:
            st = V.arm_stats(L, a.key)
            if st["n"] == 0:                       # placeholder
                ax.axvspan(xi - 0.45, xi + 0.45, color=V.placeholder_style(L, a.key)[0], zorder=0)
                continue
            col = V.TRAINSET_COLORS[a.trainset]
            ax.bar(xi, st[metric], width=0.78, color=col, alpha=0.5, edgecolor=col,
                   linewidth=0.9, zorder=2)
            if st["n"] < 3:                    # hatch as its own full-opacity overlay: drawn in the bar's
                ax.bar(xi, st[metric], width=0.78, facecolor="none", edgecolor="black",   # own colour at
                       linewidth=0, hatch="///", zorder=2.5)                               # alpha 0.5 it vanished
            if st["n"] > 1:
                ax.errorbar(xi, st[metric], yerr=st[f"{metric}_sd"], fmt="none",
                            ecolor="black", elinewidth=0.9, capsize=2.5, zorder=3)
            g = L.per_seed[L.per_seed["arm"] == a.key]
            ax.scatter([xi] * len(g), g[metric], s=9, color=col, edgecolor="black",
                       linewidth=0.3, zorder=4)
        ax.axhline(0, color="black", linewidth=0.8, zorder=1)
        for ref in (-0.1, 0.1):                    # +-0.1 reference marks on every panel
            ax.axhline(ref, color="#5b6270", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        paper_frame(ax, ylab=ylabels.get(metric, ylab), grid_axis="y")
        if titles:
            panel_title(ax, title)
        # the pending label, once the limits are known
        lo, hi = ax.get_ylim()
        for xi, a in slots:
            if V.arm_stats(L, a.key)["n"] == 0:
                ax.text(xi, 0.5 * (lo + hi), V.pending_phrase(L, a.key), rotation=90,
                        ha="center", va="center",
                        color=V.placeholder_style(L, a.key)[1])
        for _, s0, s1 in block_spans[:-1]:         # divider after each block but the last
            ax.axvline(s1 + 0.9, color="#8a919d", lw=0.8, ls=":", zorder=1)

    # block names in their own band above the panels, with a rule under each so the reader sees
    # how far the block reaches; panel (a)'s title sits below them. The interval block carries a
    # note because its arms are ordered by the width of the band their hinge reads, and the names
    # give the band's two edges rather than that width.
    top = axes[0]
    # header positions in points above panel (a)'s top edge, so they clear its (default-size) title
    from matplotlib.transforms import blended_transform_factory, offset_copy
    rule_pt = (30 if titles else 8) + (14 if block_notes else 0)

    def at(dy_pt):
        return offset_copy(blended_transform_factory(top.transData, top.transAxes), fig=fig, y=dy_pt, units="points")
    for sup, s0, s1 in block_spans:
        # a block only one or two arms wide cannot hold a long name on one line
        # ("count+frame" ran into "spt"): break it at the "+" instead
        name = sup.replace("+", "+\n", 1) if (s1 - s0) < 1.5 and "+" in sup else sup
        top.text(0.5 * (s0 + s1), 1.0, name, transform=at(rule_pt + 3),
                 ha="center", va="bottom",
                 linespacing=0.95, clip_on=False)
        # an optional note goes UNDER the block's rule, not beside its name: set in mathtext the
        # names grow wide enough that "point + frame" runs into "point + interval".
        note = BLOCK_NOTE.get(sup)
        if block_notes and note and (s1 - s0) >= 1.0:   # an ordering note needs 2+ arms
            top.text(0.5 * (s0 + s1), 1.0, note, transform=at(rule_pt - 3),
                     ha="center", va="top", color="#4a4a4a",
                     clip_on=False)
        top.plot([s0 - 0.42, s1 + 0.42], [1.0, 1.0], transform=at(rule_pt),
                 color="black", lw=1.0, clip_on=False)

    bottom_texts = []                              # handed to save() so the crop keeps them (paper_style.save)
    if block_headers_bottom:
        # the same names and rules under the bottom panel, mirrored: rule first, name hanging below it
        assert not xticklabels, "the bottom block names share the space of the x tick labels"
        bot = axes[-1]

        def below(dy_pt):
            return offset_copy(blended_transform_factory(bot.transData, bot.transAxes), fig=fig, y=-dy_pt,
                               units="points")
        rule_bot = 8
        for sup, s0, s1 in block_spans:
            name = sup.replace("+", "+\n", 1) if (s1 - s0) < 1.5 and "+" in sup else sup
            bot.plot([s0 - 0.42, s1 + 0.42], [0.0, 0.0], transform=below(rule_bot),
                     color="black", lw=1.0, clip_on=False)
            bottom_texts.append(bot.text(0.5 * (s0 + s1), 0.0, name, transform=below(rule_bot + 3),
                                         ha="center", va="top", linespacing=0.95, clip_on=False))

    axes[-1].set_xticks(xticks)
    if xticklabels:
        axes[-1].set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor")
    else:
        axes[-1].set_xticklabels([])
        for ax in axes:
            ax.tick_params(axis="x", length=0)
    axes[-1].set_xlim(-0.8, x - 0.8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=V.TRAINSET_COLORS[t], alpha=0.5,
                             label=f"{t} — {V.TRAINSET_LONG[t]}" if legend_long else t)
               for t in V.TRAINSET_ORDER]
    few = [a for _, a in slots if 0 < V.arm_stats(L, a.key)["n"] < 3]
    if few:                                    # the hatch entry only when some bar is hatched
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="///",
                                     label="fewer than 3 seeds"))
        print("  hatched (fewer than 3 seeds): " + ", ".join(
            f"{V.display_name(a)} ({V.arm_stats(L, a.key)['n']})" for a in few))
    top.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0),
               ncol=2 if legend_long else len(handles),
               bbox_transform=offset_copy(top.transAxes, fig=fig, y=rule_pt + 30, units="points"))
    fig.tight_layout()
    fig.subplots_adjust(top=1 - (rule_pt + 30 + 50) / 72 / height_in, hspace=0.3)
    # (status footer removed from the figure on request 2026-09-28; V.inflight_report still prints it)
    save(fig, stem, extra_artists=bottom_texts)
    n_land = sum(1 for _, a in slots if V.arm_stats(L, a.key)["n"] > 0)
    print(f"  {n_land} of {len(slots)} arms landed; "
          f"blocks {[(s, int(b - a) + 1) for s, a, b in block_spans]}")
    for ln in V.inflight_report(L):
        print(f"  outstanding: {ln}")


if __name__ == "__main__":
    main()
