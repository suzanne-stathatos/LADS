"""Shared loaders, palette and figure style for every latex/fish_stats analysis.

Import from any analysis script in this directory:
    from fish_stats_common import *   (or explicit names)

Data (built by make_fish_stats_data.py):
    load_clips()   -> DataFrame, one row per CVe clip (1,752 rows; 593 with cve_total == 0)
    load_events()  -> DataFrame, one row per CVe click (27,659 rows)
        t_s   wall-clock seconds from clip start  (= t_frame / fps, fps = native ARIS rate)
        T_s   clip length in seconds               (= num_frames / fps)
        dir   'up' | 'dn'   (already mapped through the camera's upstream_direction)
        range_m  range from the sonar in metres (y axis of the video; small = near the sonar)
        x_frac   cross-range position as a fraction of frame width (clicks sit near 0.5:
                 the CVe protocol is "click when the fish crosses the centre line")

Figures: PDF + PNG into figs/, palette = dataviz reference palette (validated),
cameras carry FIXED colour slots (never cycle).  Prefer per-camera small multiples
(facets) over five overlaid series; when overlaying, direct-label the lines.

Numbers for the report: write_macros('key', {...}) writes macros_key.tex with one
\\newcommand per entry (names are letters only; digits are spelled out).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGS = HERE / "figs"
FIGS.mkdir(exist_ok=True)

CAMERA_ORDER = ["LeftNear", "LeftFar", "Channel", "RightNear", "RightFar"]
CAMERA_SHORT = {"LeftNear": "LN", "LeftFar": "LF", "Channel": "CH", "RightNear": "RN", "RightFar": "RF"}
# dataviz reference palette, categorical slots 1-5 in fixed order (validated adjacent-pairs, light)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
CAM_COLORS = dict(zip(CAMERA_ORDER, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]))
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
            "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
DIVERGING = ("#2a78d6", "#f0efec", "#e34948")     # blue - neutral - red
STATUS_RED = "#e34948"
SURFACE = "#fcfcfb"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8983"
GRID = "#e6e5e1"
MODEL_COLORS = {"poisson": BLUE, "negbin": ORANGE, "doublepoisson": AQUA, "zip": YELLOW, "zinb": MAGENTA,
                "data": INK2}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "figure.dpi": 110, "savefig.dpi": 200, "pdf.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": SURFACE,
})


def load_clips() -> pd.DataFrame:
    df = pd.read_csv(DATA / "cve_clips.csv", parse_dates=["start"])
    df["camera"] = pd.Categorical(df["camera"], CAMERA_ORDER)
    return df


def load_events() -> pd.DataFrame:
    df = pd.read_csv(DATA / "cve_clicks.csv")
    df["camera"] = pd.Categorical(df["camera"], CAMERA_ORDER)
    return df


def style(ax, xlab=None, ylab=None, title=None, grid_axis="both"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=INK2, labelsize=8.5, length=3, width=1.0)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    if xlab:
        ax.set_xlabel(xlab, color=INK2)
    if ylab:
        ax.set_ylabel(ylab, color=INK2)
    if title:
        ax.set_title(title, color=INK, loc="left", pad=8, fontweight="semibold")
    return ax


def savefig(fig, name: str, close: bool = True) -> Path:
    """Save figs/<name>.pdf and figs/<name>.png; returns the PDF path."""
    fig.tight_layout()
    pdf = FIGS / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    if close:
        plt.close(fig)
    return pdf


_DIGITS = {str(i): w for i, w in enumerate(
    ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"])}


def macro_name(key: str, name: str) -> str:
    raw = f"{key}_{name}"
    parts = re.split(r"[^A-Za-z0-9]+", raw)
    out = []
    for p in parts:
        if not p:
            continue
        p = "".join(_DIGITS.get(ch, ch) for ch in p)
        out.append(p[0].upper() + p[1:])
    return "".join(out)


def fmt(v, nd: int = 2) -> str:
    """Format for LaTeX: ints with thousands separators, floats to nd decimals."""
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "--"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.{nd}f}"
    return str(v)


def write_macros(key: str, values: dict, nd: int = 2) -> Path:
    """values: name -> number/str.  Writes macros_<key>.tex (\\newcommand{\\<Key><Name>}{...})."""
    lines = [f"% generated by analysis_{key}.py -- do not edit"]
    for name, v in values.items():
        lines.append(f"\\newcommand{{\\{macro_name(key, name)}}}{{{fmt(v, nd)}}}")
    p = HERE / f"macros_{key}.tex"
    p.write_text("\n".join(lines) + "\n")
    return p


def write_results(key: str, results: dict) -> Path:
    p = DATA / f"results_{key}.json"
    p.write_text(json.dumps(results, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    return p


def per_clip_times(events: pd.DataFrame) -> dict[str, np.ndarray]:
    """clip -> sorted array of click times in seconds (clips with >= 1 click only)."""
    return {c: np.sort(g["t_s"].to_numpy()) for c, g in events.groupby("clip", observed=True)}
