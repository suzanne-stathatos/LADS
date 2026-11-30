"""pi_variation_figure.py -- the paper's figure fig:pi-variation: how the cluster share pi depends on clip density,
camera, the assumed spread sigma, and burst clicking.

Reads the fit_one_param.py outputs in data/ (geometric cluster sizes, the paper's model); fits nothing.
  one_param_fit_s{2.0,3.25,5.0}.json   sigma = 2, 3.25 (main), 5 s
  one_param_fit_s3.25_merged.json      sigma = 3.25 s, clicks sharing a video frame counted as one fish
Group values (by density bucket, by camera) are best points on fit_one_param.py's 0.05 grid; pooled values are
its interpolated estimate with the 95% camera-day block-bootstrap interval.

    python pi_variation_figure.py [out_dir]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_PAPER

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fish_stats_common import CAMERA_ORDER, DATA
from paper_style import MODEL_COLORS, PAPER_CAM_COLORS, PAPER_FONT, PAPER_SHORT, paper_frame, panel_title

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(f"{LADS_PAPER}/figures")
plt.rcParams.update({"pdf.fonttype": 42})
FILES = {"s2": "one_param_fit_s2.0.json", "main": "one_param_fit_s3.25.json", "s5": "one_param_fit_s5.0.json",
         "merged": "one_param_fit_s3.25_merged.json"}
BUCKETS = ["2-9", "10-49", "50+"]
MAIN = MODEL_COLORS["chosen"]


def load():
    return {k: json.loads((DATA / f).read_text())["models"]["geom"] for k, f in FILES.items()}


def group_panel(ax, fits, key, groups, labels, colors):
    """Main fit (filled), sigma 2-5 s range (bar), merged clicks (open), for each group."""
    pooled = fits["main"]
    ax.axhspan(*pooled["pi_boot_ci"], color="#ececec", lw=0, zorder=0)
    ax.axhline(pooled["pi_hat"], color="black", lw=0.8, ls="--", zorder=1)
    for i, (g, col) in enumerate(zip(groups, colors)):
        v = {k: fits[k][key][g]["pi_best"] for k in fits}
        ax.plot([i, i], [v["s2"], v["s5"]], color=col, lw=2.2, alpha=0.45, solid_capstyle="butt", zorder=2)
        ax.plot(i + 0.18, v["merged"], "o", ms=4.2, mfc="white", mec=col, mew=1.1, zorder=3)
        ax.plot(i, v["main"], "o", ms=5.0, mfc=col, mec=col, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])


def main() -> int:
    fits = load()
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.35), gridspec_kw=dict(width_ratios=[0.85, 1.3, 1.0], wspace=0.32))

    ax = axs[0]
    labels = [f"{b.replace('-', '–')}\n({fits['main']['by_density'][b]['clips']})" for b in BUCKETS]
    group_panel(ax, fits, "by_density", BUCKETS, labels, [MAIN] * len(BUCKETS))
    paper_frame(ax, "fish clicked in the clip\n(clips)", r"$\pi$, share of fish with a cluster-mate", grid_axis="y")
    panel_title(ax, "(a) By clip density")

    ax = axs[1]
    labels = [f"{PAPER_SHORT[c]}\n({fits['main']['by_camera'][c]['clips']})" for c in CAMERA_ORDER]
    group_panel(ax, fits, "by_camera", CAMERA_ORDER, labels, [PAPER_CAM_COLORS[c] for c in CAMERA_ORDER])
    paper_frame(ax, "camera\n(clips with at least two fish)", None, grid_axis="y")
    panel_title(ax, "(b) By camera")

    ax = axs[2]
    settings = [("s2", "2 s"), ("main", "3.25 s"), ("s5", "5 s"), ("merged", "3.25 s,\nmerged")]
    for i, (k, _) in enumerate(settings):
        f = fits[k]
        lo, hi = f["pi_boot_ci"]
        main = k == "main"
        ax.plot([i, i], [lo, hi], color=MAIN if main else MODEL_COLORS["null"], lw=1.2, zorder=2)
        ax.plot(i, f["pi_hat"], "o", ms=5.0, mfc=MAIN if main else "white",
                mec=MAIN if main else MODEL_COLORS["null"], mew=1.1, zorder=3)
        ax.annotate(f"{f['pi_hat']:.2f}", (i, hi), xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", fontsize=PAPER_FONT["tick"], color="black")
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([lab for _, lab in settings])
    ax.set_xlim(-0.6, len(settings) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    paper_frame(ax, "assumed spread $\\sigma$\n(merged: same-frame clicks as one fish)", None, grid_axis="y")
    panel_title(ax, "(c) Pooled fit, by assumption")

    handles = [Line2D([], [], color="#555555", marker="o", ms=5, ls="none", label=r"main fit ($\sigma$ = 3.25 s)"),
               Line2D([], [], color="#555555", lw=2.2, alpha=0.45, label=r"range over $\sigma$ = 2–5 s"),
               Line2D([], [], color="#555555", marker="o", ms=4.2, mfc="white", mew=1.1, ls="none",
                      label="same-frame clicks merged"),
               Line2D([], [], color="black", lw=0.8, ls="--", label="pooled fit, all 899 clips"),
               Patch(facecolor="#ececec", edgecolor="none", label="its 95% interval")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=PAPER_FONT["legend"] - 0.5,
               bbox_to_anchor=(0.5, 0.97), handlelength=1.8, columnspacing=1.3)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "pi_variation.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT / "pi_variation.png", bbox_inches="tight", dpi=200)
    fig.canvas.draw()
    width = fig.get_tightbbox(fig.canvas.get_renderer()).width
    plt.close(fig)
    for k in FILES:
        f = fits[k]
        print(f"{k:7s} pooled {f['pi_hat']:.3f} {f['pi_boot_ci']}  density "
              f"{[f['by_density'][b]['pi_best'] for b in BUCKETS]}  cameras "
              f"{ {PAPER_SHORT[c]: f['by_camera'][c]['pi_best'] for c in CAMERA_ORDER} }")
    print(f"printed width {width:.2f} in -> scaled {6.875 / width:.2f}x at \\textwidth")
    print(f"wrote {OUT / 'pi_variation.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
