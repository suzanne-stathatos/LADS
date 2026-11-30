"""Figure style for the paper's own figures (as opposed to the fish_stats report's).

The paper's other matplotlib figures (~/LAD/scripts/fcap_figure_panel.py, cve_vs_expert_agreement_panel.py)
use the project tab10 camera palette, with each bank's near/far pair sharing a hue, and matplotlib's default
look -- DejaVu Sans in black, a full black box, black ticks, a faint default grid, bold centred panel titles.
Their type sizes are scaled here to a figure placed at its print size.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

PAPER_SHORT = {"LeftNear": "LN", "LeftFar": "LO", "Channel": "CH", "RightNear": "RN", "RightFar": "RO"}
PAPER_CAM_COLORS = {"LeftNear": "#1f77b4", "LeftFar": "#aec7e8", "Channel": "#2ca02c",
                    "RightNear": "#d62728", "RightFar": "#ff9896"}
PALE_CAMS = {"LeftFar", "RightFar"}          # the pastel far-bank colours need more alpha to show on white
PAPER_FONT = {"panel_label": 12, "label": 10, "tick": 10, "legend": 10}   # matplotlib defaults (2026-10-22)
# Model-comparison figures (held-out ablation, candidate distributions, dispersion/clustering): one colour per role,
# kept off the camera colours above. Checked with the dataviz palette validator (light, all pairs): CVD dE >= 14.4,
# normal-vision dE >= 24.1; orange and cyan sit below 3:1 on white, so every series also differs by line style or
# marker and is named in a legend.
MODEL_COLORS = {
    "chosen": "#9467bd",        # the model the paper adopts: Eq. (3), Poisson-lognormal, NB2, Thomas
    "alternative": "#ff7f0e",   # its main competitor (negative binomial), and variants that predict worse
    "linear": "#17becf",        # double Poisson / linear-variance alternative
    "null": "#7f7f7f",          # Poisson and independent-arrival baselines, and no-difference results
}


def paper_frame(ax, xlab=None, ylab=None, grid_axis="both"):
    """Axis labels only; frame, ticks and grid stay at matplotlib's defaults (2026-10-22)."""
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)
    return ax


def panel_title(ax, text, **kw):
    ax.set_title(text, **kw)
