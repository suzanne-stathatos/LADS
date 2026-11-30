"""Fig. (kenai-camera-setup): Kenai River Mile 13.7 site layout + ARIS beam schematic, in matplotlib.

Replaces the Google Slides export figures/kenai-camera-setup.pdf.
  (a) The satellite photo is the only raster embedded in the old PDF (2048x1044 JPEG, extracted with
      `pdfimages -all`). Its overlays -- sonar wedges, ~90 m / ~30 m spans, tent-site arrow, north arrow and the
      legend -- are BAKED INTO that raster, so the photo panel is cropped from it and shown as-is. Only the
      camera labels (LN, LO, RO, RN, CH), which were vector text in the slide, are redrawn here.
  (b) Beam schematic redrawn from scratch (stacked below (a) so default-size type fits the column): fan of
      radial beams, 15 deg arc, 0.3 deg beam-width inset,
      beam-number ticks, River Flow arrow, transducer box, two fish silhouettes.
Matplotlib default text and style; only pdf.fonttype 42 is set. Included at width=\\linewidth in a
single-column float (3.25 in).

Usage: python fig_kenai_camera_setup.py <path to extracted satellite JPEG>
Output: ~/LAD/figures/paper/kenai-camera-setup.{pdf,png}
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D
from PIL import Image

plt.rcParams["pdf.fonttype"] = 42

OUT = Path.home() / "LAD/figures/paper"
DEFAULT_SRC = Path.home() / "LAD/figures/assets/kenai_camera_setup_slide.jpg"   # pdfimages of the old Slides PDF
CROP = (0, 978, 0, 1434)          # rows, cols of panel (A) inside the 2048x1044 slide raster
WIDTH_IN = 3.25

# camera labels: (text, x, y, ha, va) in raster pixels (positions from the original slide's vector text)
LABELS = [("LN", 388, 352, "right", "center"), ("LO", 500, 392, "center", "top"),
          ("RO", 605, 332, "center", "top"), ("RN", 655, 300, "left", "center"),
          ("CH", 928, 742, "center", "top")]

FISH = "#808080"


def fish(ax, x, y, length, angle=180.0):
    """Elongated fish silhouette, snout along `angle` (deg); default faces left as in the original."""
    tr = Affine2D().scale(length).rotate_deg(angle).translate(x, y) + ax.transData
    ax.add_patch(Ellipse((0.12, 0), 0.62, 0.12, fc=FISH, ec="none", transform=tr, zorder=4))
    ax.add_patch(Polygon([(-0.15, 0.03), (-0.45, 0.01), (-0.5, 0.05), (-0.48, -0.04), (-0.15, -0.03)],
                         fc=FISH, ec="none", transform=tr, zorder=4))


def panel_a(ax, src):
    img = np.asarray(Image.open(src).convert("RGB"))
    r0, r1, c0, c1 = CROP
    ax.imshow(img[r0:r1, c0:c1], interpolation="none")
    for t, x, y, ha, va in LABELS:
        ax.text(x, y, t, color="white", ha=ha, va=va,
                bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none"))
    ax.set_axis_off()
    ax.set_title("(a)")


def panel_b(ax):
    deg = 32                         # schematic half-opening (exaggerated, as in the original drawing)
    R, n = 1.0, 48                   # range of the fan; number of beams
    ang = np.deg2rad(np.linspace(90 + deg, 90 - deg, n + 1))
    for a in ang:
        ax.plot([0, R * np.cos(a)], [0, R * np.sin(a)], color="black", lw=0.3)
    ax.add_patch(Arc((0, 0), 2 * R, 2 * R, theta1=90 - deg, theta2=90 + deg, color="black", lw=0.6))
    # beam-number ticks along the outer arc
    for k in (1, 10, 20, 30, 40):
        a = ang[k - 1]
        ax.text(1.08 * R * np.cos(a), 1.08 * R * np.sin(a), str(k), ha="center", va="center",
                rotation=np.rad2deg(a) - 90)
    # 15 deg field-of-view arc
    rf = 0.5 * R
    a0, a1 = np.deg2rad(90 + deg - 4), np.deg2rad(90 - deg + 4)
    ax.add_patch(FancyArrowPatch((rf * np.cos(a0), rf * np.sin(a0)), (rf * np.cos(a1), rf * np.sin(a1)),
                                 connectionstyle="arc3,rad=-0.3", arrowstyle="<->", mutation_scale=8,
                                 color="black", lw=0.8, zorder=5))
    ax.text(0, rf + 0.12, "15°", ha="center", va="bottom", zorder=6,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    # fish
    fish(ax, -0.02, 0.86, 0.45)
    fish(ax, -0.02, 0.33, 0.3)
    # transducer
    ax.add_patch(Rectangle((-0.06, -0.14), 0.12, 0.14, fc="0.75", ec="black", lw=0.6))
    # beam-width inset (top right): enlarged sector of a few beams
    cx, cy, ri, ro, w = 1.2, -0.15, 0.62, 0.9, 25
    sub = np.deg2rad(np.linspace(90 + w, 90 - w, 6))
    for a in sub:
        ax.plot([cx + ri * np.cos(a), cx + ro * np.cos(a)], [cy + ri * np.sin(a), cy + ro * np.sin(a)],
                color="black", lw=0.6)
    ax.add_patch(Arc((cx, cy), 2 * ro, 2 * ro, theta1=90 - w, theta2=90 + w, color="black", lw=0.6))
    b0, b1 = sub[2], sub[3]
    rr = ro + 0.05
    ax.add_patch(FancyArrowPatch((cx + rr * np.cos(b0), cy + rr * np.sin(b0)),
                                 (cx + rr * np.cos(b1), cy + rr * np.sin(b1)),
                                 arrowstyle="<->", mutation_scale=6, color="black", lw=0.6))
    ax.text(cx, cy + rr + 0.05, "0.3°", ha="center", va="bottom")
    ax.text(cx, cy + ri - 0.04, "beam width", ha="center", va="top")
    # river flow (top left)
    ax.add_patch(FancyArrowPatch((-1.55, 0.9), (-0.85, 0.9), arrowstyle="-|>", mutation_scale=9,
                                 color="black", lw=1.0))
    ax.text(-1.2, 0.95, "River Flow", ha="center", va="bottom")
    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-0.16, 1.16)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("(b)")


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    # stacked: at 3.25 in and default 10 pt type there is no room for (b)'s labels beside (a)
    ha = WIDTH_IN * (CROP[1] - CROP[0]) / (CROP[3] - CROP[2])
    hb = WIDTH_IN * 1.32 / 3.24
    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH_IN, ha + hb + 0.6), gridspec_kw={"height_ratios": [ha, hb]})
    panel_a(a, src)
    panel_b(b)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.95, hspace=0.12)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"kenai-camera-setup.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.02)
    print("wrote", OUT / "kenai-camera-setup.pdf")


if __name__ == "__main__":
    main()
