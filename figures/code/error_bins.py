"""Shared panel of the two "where does the error come from" supplement figures (fig_interval_direction.py,
fig_per_frame_sup.py): per true-count bin, (predicted - true) fish for two counters, the value printed at the end
of each bar, optionally the sum over bins in the corner and the value on each bar (both off).

Labels are placed in a second pass (place_labels) after the layout is known, so that two same-side labels in one
bin that would sit on the same line are staggered: the first series' label moves one line outward.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib as mpl

MINUS = "\u2212"
ARROW = "\u2192"


def fmt(v: float) -> str:
    return f"{v:+,.0f}".replace("-", MINUS)


def limits(frames, direction: str, series, head: float, foot: float) -> tuple[float, float]:
    """One y-range for a row of panels, with room (fractions of the data span) for labels and corner text."""
    errs = np.concatenate([(T[f"{n}_{direction}"] - T[f"truth_{direction}"]).to_numpy() for T in frames for n in series])
    hi, lo = max(errs.max(), 0.0), min(errs.min(), 0.0)
    span = hi - lo
    return lo - foot * span, hi + head * span


def error_panel(ax, T: pd.DataFrame, direction: str, series, colors: dict, ylim, label_pt=None,
                width: float = 0.36, corner: bool = False, bar_labels: bool = False) -> None:
    """Two bars per bin, (predicted - true) fish for each series.
    corner=True prints the sum over bins in the panel corner and bar_labels=True every bar's value (queued for
    place_labels()); both are off by default, the user wanted no numbers drawn on the panels (2026-10-13)."""
    x = np.arange(len(T))
    truth = T[f"truth_{direction}"].to_numpy()
    specs, sums = [], []
    for i, name in enumerate(series):
        err = T[f"{name}_{direction}"].to_numpy() - truth
        xi = x + (i - 0.5) * width
        ax.bar(xi, err, width * 0.9, color=colors[name], zorder=2)
        specs += [dict(bin=int(b), i=i, x=float(xx), y=float(e), text=fmt(e), side=1 if e >= 0 else -1)
                  for b, xx, e in zip(x, xi, err)]
        sums.append(err.sum())
    ax.axhline(0, color="black", lw=0.8, zorder=3)
    if corner:
        ax.text(0.985, 0.97, f"sum over bins  {fmt(sums[0])} {ARROW} {fmt(sums[1])}", transform=ax.transAxes,
                ha="right", va="top", fontsize=label_pt, color="#444444", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n{n}" for b, n in zip(T.bin, T.clips)])
    ax.set_ylim(*ylim)
    ax._bin_labels = (specs, label_pt) if bar_labels else None


def place_labels(fig, gap_pt: float = 2.5) -> None:
    """Print the queued bar values; in a same-side pair that would share a line, the label of the bar further
    from zero moves one line outward, so the labels step the way the bars do."""
    fig.canvas.draw()
    for ax in fig.axes:
        queued = getattr(ax, "_bin_labels", None)
        if not queued:
            continue
        specs, label_pt = queued
        label_pt = label_pt if label_pt is not None else mpl.rcParams["font.size"]
        line_px = label_pt * 1.2 / 72 * fig.dpi
        by_bin: dict[int, list] = {}
        for s in specs:
            by_bin.setdefault(s["bin"], []).append(s)
        for items in by_bin.values():
            ypx = [ax.transData.transform((s["x"], s["y"]))[1] for s in items]
            clash = len(items) == 2 and items[0]["side"] == items[1]["side"] and abs(ypx[0] - ypx[1]) < line_px
            outer = max(items, key=lambda s: abs(s["y"]))["i"] if clash else None
            for s in items:
                extra_pt = label_pt * 1.2 if s["i"] == outer else 0.0
                ax.annotate(s["text"], (s["x"], s["y"]), xytext=(0, s["side"] * (gap_pt + extra_pt)),
                            textcoords="offset points", ha="center", va="bottom" if s["side"] > 0 else "top",
                            fontsize=label_pt, color="black", zorder=4, annotation_clip=False)
        ax._bin_labels = None


def check_titles(fig) -> None:
    """Warn when a panel title is wider than its panel (titles are centred and would run into the neighbour)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        if not ax.get_title():
            continue
        tw, aw = ax.title.get_window_extent(r).width, ax.get_window_extent(r).width
        if tw > aw:
            print(f"!! title wider than its panel ({tw / aw:.2f}x): {ax.get_title()!r}")
