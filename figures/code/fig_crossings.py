"""Fig. (cross-protocol): ADFG centreline-crossing rule, redrawn in matplotlib.

Replaces the Google Slides export figures/crossings.pdf. Four sonar-beam outlines (inverted trapezoids with a
vertical centreline): top row = counted ("measure"), bottom row = not counted ("exclude", red circle+slash).
Matplotlib default text and style; only pdf.fonttype 42 is set. Included at width=0.5\\linewidth in a
single-column float (= 1.625 in), so it is drawn at that size.

Output: ~/LAD/figures/paper/crossings.{pdf,png}
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D

plt.rcParams["pdf.fonttype"] = 42

OUT = Path.home() / "LAD/figures/paper"
BEAM = "#3b5b8c"        # trapezoid outline (original slide colour)
CENTRE = "#7f9cc8"      # centreline
PATHC = "#5a7db5"       # fish path
FISH = "#7f7f7f"
RED = "#e3342a"

WIDTH_IN = 3.25 * 0.5


def beam(ax):
    ax.add_patch(Polygon([(-1, 1), (1, 1), (0.25, 0), (-0.25, 0)], closed=True, fill=False, ec=BEAM, lw=1.5))
    ax.plot([0, 0], [0, 1], color=CENTRE, lw=0.8)


def fish(ax, x, y, angle, length=0.6):
    """Simple fish glyph (body ellipse + forked tail + dorsal fin), snout pointing along `angle` (deg)."""
    tr = Affine2D().scale(length).rotate_deg(angle).translate(x, y) + ax.transData
    ax.add_patch(Ellipse((0.05, 0), 0.8, 0.2, fc=FISH, ec="none", transform=tr, zorder=4))
    ax.add_patch(Polygon([(-0.3, 0), (-0.52, 0.13), (-0.46, 0), (-0.52, -0.13)], fc=FISH, ec="none",
                         transform=tr, zorder=4))
    ax.add_patch(Polygon([(-0.05, 0.08), (0.08, 0.17), (0.12, 0.08)], fc=FISH, ec="none", transform=tr, zorder=4))


def track(ax, verts, arrow=True):
    """Dashed fish path through `verts` (smooth quadratic/cubic Bezier chain), arrowhead at the end."""
    n = len(verts)
    codes = [MPath.MOVETO] + [MPath.CURVE4] * (n - 1) if n == 4 else \
        [MPath.MOVETO] + [MPath.CURVE3] * (n - 1) if n == 3 else [MPath.MOVETO] + [MPath.LINETO] * (n - 1)
    p = FancyArrowPatch(path=MPath(verts, codes), arrowstyle="->" if arrow else "-", mutation_scale=7,
                        color=PATHC, lw=0.8, linestyle=(0, (2.5, 1.5)), zorder=3)
    ax.add_patch(p)


def no_sign(ax):
    ax.add_patch(Circle((0, 0.5), 0.72, fill=False, ec=RED, lw=1.8, zorder=5))
    d = 0.72 * 0.7071
    ax.plot([-d, d], [0.5 + d, 0.5 - d], color=RED, lw=1.8, zorder=5)


def main():
    H = 1.85                                    # inches; axes placed explicitly so labels get their own rows
    fig = plt.figure(figsize=(WIDTH_IN, H))
    w = 0.5
    h = w * WIDTH_IN * (1.6 / 2.6) / H          # axes height matching the equal-aspect data box
    rows = {0: 0.97 / H, 1: 0.0}
    axes = [[fig.add_axes([c * 0.5, rows[r], w, h]) for c in range(2)] for r in range(2)]
    import numpy as np
    axes = np.array(axes, dtype=object)
    for ax in axes.flat:
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-0.3, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
        beam(ax)

    # (top-left) fish enters from the top-left and swims across the centreline
    a = axes[0, 0]
    track(a, [(-0.6, 1.08), (0.3, 0.68)])
    fish(a, 0.55, 0.56, -25)

    # (top-right) fish wanders: loops round before crossing; second fish enters from below and crosses
    a = axes[0, 1]
    track(a, [(-0.95, 0.5), (0.9, 0.2), (0.9, 1.25), (0.32, 1.1)])
    fish(a, -0.05, 1.1, 180)
    track(a, [(0.2, -0.25), (-0.35, 0.05), (0.3, 0.42)])
    fish(a, 0.62, 0.5, 20)

    # (bottom-left) fish enters at the side and leaves at the top without reaching the centreline
    a = axes[1, 0]
    track(a, [(-1.15, 0.42), (-0.55, 0.85)])
    fish(a, -0.32, 1.0, 35)
    no_sign(a)

    # (bottom-right) fish swims past the centreline, turns back and leaves the way it came
    a = axes[1, 1]
    track(a, [(-0.75, 0.32), (0.85, 0.2), (0.85, 0.75), (-0.82, 0.68)])
    fish(a, -1.0, 0.68, 180)
    no_sign(a)

    fig.text(0.5, 0.995, "measure\n(crosses centerline)", ha="center", va="top")
    fig.text(0.5, 0.92 / H, "exclude (does not\ncross centerline)", ha="center", va="top")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"crossings.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", OUT / "crossings.pdf")


if __name__ == "__main__":
    main()
