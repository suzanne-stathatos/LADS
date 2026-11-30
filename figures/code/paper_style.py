"""Shared style for the paper's figures (figures/code/*).

Rules every figure here follows:
  * Draw at the size the figure prints at -- FULL_WIDTH_IN for a figure* (\textwidth), COL_WIDTH_IN for a
    single-column figure -- and include it at width=\linewidth, so nothing is scaled down in LaTeX. Check
    with `print_scale(fig)` after saving: it should be ~1.0.
  * Type is no smaller than the paper's body text once printed (10 pt Times): FONT below. The text must stay
    readable with the whole page zoomed out, so prefer fewer, larger panels over many small ones.
  * Cameras keep the project palette (each bank's near/far pair shares a hue); series that are not cameras
    use SERIES (raw expert / F-cap-corrected / CVe) or MODEL_COLORS, never a camera colour.
  * Matplotlib's default text and style (changed 2026-10-22 at the user's request): no rcParams overrides, so
    DejaVu Sans at the default sizes (10 pt ticks/labels/legend, 12 pt titles), default frame, no grid, and a
    plain default ax.set_title("(a) ...") per panel. FONT mirrors those defaults for code that passes fontsize.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_REPO

import re

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")
plt.rcParams.update({"pdf.fonttype": 42})     # embed TrueType; not a visual setting

FULL_WIDTH_IN = 6.875          # two-column \textwidth
COL_WIDTH_IN = 3.25            # two-column \columnwidth

FONT = {"panel_title": 12, "label": 10, "tick": 10, "legend": 10, "annot": 10, "panel_letter": 12}   # matplotlib defaults

CAMERA_ORDER = ["LeftNear", "LeftFar", "Channel", "RightNear", "RightFar"]
CAMERA_SHORT = {"LeftNear": "LN", "LeftFar": "LO", "Channel": "CH", "RightNear": "RN", "RightFar": "RO"}
CAMERA_COLORS = {"LeftNear": "#1f77b4", "LeftFar": "#aec7e8", "Channel": "#2ca02c",
                 "RightNear": "#d62728", "RightFar": "#ff9896"}
PALE_CAMS = {"LeftFar", "RightFar"}     # pastel far-bank colours need more alpha / an edge on white

# Series that are not cameras (as in fcap_figure_panel.py / dataset_overview_panel.py):
SERIES = {
    "raw": "#6a3d9a",          # raw expert (ADFG) count: purple, since blue is LeftNear/LeftFar
    "fcap": "#ff7f0e",         # F-cap-corrected / extrapolated expert count
    "cve": "#8c564b",          # CVe (non-expert) count: tab10 brown since 2026-10-23 (green was the Channel camera)
    "all": "#7f7f7f",          # the whole corpus
}
# Model-role colours shared with the presence-statistics figures (latex/fish_stats/paper_style.py).
MODEL_COLORS = {"chosen": "#9467bd", "alternative": "#ff7f0e", "linear": "#17becf", "null": "#7f7f7f"}

CSV_PATH = f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv"
FIGURES_DIR = f"{LADS_REPO}/figures/paper"
DATA_DIR = f"{LADS_REPO}/paper/data"


def paper_frame(ax, xlab=None, ylab=None, grid_axis="both"):
    """Axis labels only; frame, ticks and grid stay at matplotlib's defaults (grid_axis kept for old callers)."""
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)
    return ax


_LETTER = re.compile(r"^\((\w+)\)\s*")


def panel_title(ax, text, **kw):
    """Default matplotlib panel title, e.g. "(a) ..."."""
    ax.set_title(text, **kw)


PAD_IN = 0.02                  # margin around the tight bbox; matplotlib's default 0.1 in made figures print at 0.96x


def _text_artists(fig):
    """Axis labels, titles and figure-level text.

    fig.get_tightbbox() can fall a couple of hundredths of an inch short of a wide axis label (it cut the "m"
    off figure 9's "expert clustered mean x 60/m"), so these are handed to savefig as bbox_extra_artists.
    """
    a = list(fig.texts) + list(fig.legends)
    for sf in getattr(fig, "subfigs", []):          # legends/texts of sub-figures (fig.subfigures)
        a += list(sf.texts) + list(sf.legends)
    for ax in fig.axes:
        a += [ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title, ax._right_title]
        if ax.get_legend() is not None:
            a.append(ax.get_legend())
    return [x for x in a if x is not None]


def print_scale(fig, target_in=FULL_WIDTH_IN) -> float:
    """How much LaTeX will scale this figure at width=\\linewidth (1.0 = printed at drawn size): the PDF page is
    the tight bbox plus PAD_IN on each side."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=_text_artists(fig))
    return target_in / (bb.width + 2 * PAD_IN)


def save(fig, stem, target_in=FULL_WIDTH_IN, dpi_png=200, pdf_dpi=300, extra_artists=None):
    """Write figures/paper/<stem>.pdf and .png; report the print scale so text sizes can be trusted.

    `pdf_dpi` only matters for artists marked set_rasterized(True): it is the resolution of the image they are
    embedded as (no current figure rasterizes anything; fig1_coverage_slivers.py did, at 3000, until 2026-10-23).
    `extra_artists` are added to the crop's bbox_extra_artists. Passing an explicit list to savefig makes
    matplotlib ignore the axes' own unclipped texts, so an ax.text placed OUTSIDE its axes (the block names
    under fig_arm_subset's bottom panel) is cut off unless it is handed over here.
    """
    from pathlib import Path
    out = Path(FIGURES_DIR)
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    extra = _text_artists(fig) + list(extra_artists or [])
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN, dpi=pdf_dpi, bbox_extra_artists=extra)
    fig.savefig(out / f"{stem}.png", bbox_inches="tight", pad_inches=PAD_IN, dpi=dpi_png,
                bbox_extra_artists=extra)
    s = print_scale(fig, target_in)
    print(f"wrote {out / stem}.pdf  (prints at {s:.2f}x of drawn size; smallest text {FONT['tick'] * s:.1f} pt)")
    return s
