#!/usr/bin/env python
"""Figure 1 (figures/fig1_lads.pdf): Sparse | Dense | Inverse-Sampled, each a raw-frame stack over the clip's
xt and yt space-time images. Scripted rebuild (2026-11-10) of the Google-Slides collage of 2026-11-02.

  * Sparse  = LN_2021-05-18_130004, Dense = LN_2021-08-02_150004: same clips, frames and common-window crop as
    fig_season_density_background.py panels (a)/(b).
  * Inverse-Sampled = LN_2021-06-28_160004 (the F-cap example clip of fig_fcap_xt_example.py), raw frame 45,
    native window. Only the first five CVe clicks are drawn and everything after the fifth is greyed out.
  * CVe clicks are hollow bright-yellow rings (drawn as markers, so they stay round on the stretched space-time
    images). Frames carry the clicks within +-2 s of the shown frame, xt/yt images the clip's clicks
    (--dense-clicks frame keeps only the shown frame's clicks on the dense clip).
  * 1-minute scale bar in orange (#FF6C0C) with a black outline, top left of each yt image.
  * Green line on xt/yt = time of the shown frame. Dashed white = camera centerline.

Run with the lads_env conda python:
  python fig1_lads.py [--dense-clicks all|frame] [--ring-pt 5.5] [--no-copy] [--stem fig1_lads]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import fig_season_density_background as sdb  # noqa: E402
from paper_style import COL_WIDTH_IN, FIGURES_DIR  # noqa: E402

FCAP_CAM, FCAP_STEM, FCAP_FRAME, FCAP_N = "LeftNear", "LN_2021-06-28_160004", 45, 5
C_RING = "#ffee00"          # bright yellow
C_BAR = "#FF6C0C"           # orange
C_PLAY = "#19e619"          # green: shown-frame border and play line
BG = ["#ffffff", "#e6e6e6", "#cfe0f0"]
TITLES = ["1.) Sparse", "2.) Dense", "3.) Inverse-Sampled"]
ASPECT = 265.44 / 401.204   # page of the Slides original
KYMO_PX = 2400              # columns the space-time images are shrunk to before embedding
HALO = [pe.Stroke(linewidth=1.3, foreground="black"), pe.Normal()]


def rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def season_panels(cam: str) -> list[dict]:
    """Sparse and dense clips exactly as fig_season_density_background.py draws them (common metric window)."""
    df = sdb.load_csv()
    sparse, dense = sdb.select_clips(df, cam, None, None)
    means = sdb.pick_means(sdb.camera_clips(cam, "near"))
    metas = [sdb.aris_meta(cam, s) for s in (sparse["stem"], dense["stem"], *means.values())]
    boxes = [sdb.metric_box(m) for m in metas]
    common = (max(b[0] for b in boxes), min(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes))
    out = []
    for row, meta in zip((sparse, dense), metas):
        stem, fps = row["stem"], float(meta["frame_rate"])
        pts = json.loads(row["fish_points"]) if isinstance(row["fish_points"], str) else []
        pick = sdb.pick_frame(cam, stem, sorted(int(p["t"]) for p in pts), fps)
        frame, crop = sdb.crop_metric(sdb.raw_frame(cam, stem, pick["frame"]), meta, common)
        c0, r0 = crop["cols"][0], crop["rows"][0]
        src = sdb.paths(cam, stem)
        out.append({"stem": stem, "fps": fps, "frame": frame, "frame_idx": pick["frame"],
                    "xt": rgb(src["xt"])[c0:crop["cols"][1]], "yt": rgb(src["yt"])[r0:crop["rows"][1]],
                    "pts": [{"t": int(p["t"]), "x": p["x"] - c0, "y": p["y"] - r0} for p in pts],
                    "center": -meta["x_meter_start"] / meta["pixel_meter_size"] - c0, "grey_from": None})
    return out, df


def fcap_panel(df) -> dict:
    cam, stem = FCAP_CAM, FCAP_STEM
    row = df[(df["camera"] == cam) & (df["stem"] == stem)].iloc[0]
    meta = sdb.aris_meta(cam, stem)
    pts = sorted(json.loads(row["fish_points"]), key=lambda p: int(p["t"]))[:FCAP_N]
    src = sdb.paths(cam, stem)
    cap = cv2.VideoCapture(str(src["raw"]))            # sequential read: seeking is not frame-accurate
    for _ in range(FCAP_FRAME + 1):
        ok, f = cap.read()
    cap.release()
    assert ok
    return {"stem": stem, "fps": float(meta["frame_rate"]), "frame": f[..., 0], "frame_idx": FCAP_FRAME,
            "xt": rgb(src["xt"]), "yt": rgb(src["yt"]),
            "pts": [{"t": int(p["t"]), "x": p["x"], "y": p["y"]} for p in pts],
            "center": -meta["x_meter_start"] / meta["pixel_meter_size"], "grey_from": int(pts[-1]["t"])}


def rings(ax, xs, ys, d_pt: float, lw: float, halo: bool = True) -> None:
    """Hollow rings d_pt points across, black halo under a bright-yellow stroke."""
    if len(xs) == 0:
        return
    kw = dict(s=d_pt ** 2, facecolors="none", marker="o", clip_on=False, zorder=6)
    if halo:
        ax.scatter(xs, ys, edgecolors="black", linewidths=lw + 0.6, **kw)
    ax.scatter(xs, ys, edgecolors=C_RING, linewidths=lw, **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="LeftNear")
    ap.add_argument("--dense-clicks", choices=["all", "frame"], default="all",
                    help="clicks drawn on a clip's xt/yt images when it has more than 20: every click (small "
                         "rings) or only those of the shown frame (full-size rings)")
    ap.add_argument("--ring-pt", type=float, default=5.5, help="ring diameter in points at print size")
    ap.add_argument("--ring-lw", type=float, default=0.9)
    ap.add_argument("--dense-ring-pt", type=float, default=2.0, help="ring diameter on xt/yt of a clip with >20 clicks")
    ap.add_argument("--dense-ring-lw", type=float, default=0.3)
    ap.add_argument("--grey-label", default=None,
                    help="text on the greyed-out part of the inverse-sampled yt image, e.g. 'not annotated'")
    ap.add_argument("--stop-label", default=None,
                    help="text beside a stop line at the last annotated fish on the xt image, e.g. '5th fish'")
    ap.add_argument("--grey-alpha", type=float, default=0.82)
    ap.add_argument("--stem", default="fig1_lads")
    ap.add_argument("--no-copy", action="store_true", help="do not copy the PDF into the paper repo")
    args = ap.parse_args()

    panels, df = season_panels(args.camera)
    panels.append(fcap_panel(df))

    W = COL_WIDTH_IN
    H = W * ASPECT
    fig = plt.figure(figsize=(W, H))
    col_w = 1 / 3
    # vertical layout, figure fractions from the bottom
    y_time, yt_b, yt_h, xt_h, gap = 0.045, 0.085, 0.215, 0.095, 0.008
    xt_b = yt_b + yt_h + gap
    fr_b, fr_top = xt_b + xt_h + 0.012, 0.935
    left_pad, right_pad = 0.028, 0.012                 # of the figure width, inside each column
    step = 0.011                                        # stack offset (figure width units)

    for i, p in enumerate(panels):
        x0 = i * col_w
        fig.add_artist(Rectangle((x0, 0), col_w, 1, transform=fig.transFigure, fc=BG[i], ec="none", zorder=-10))
        fig.text(x0 + col_w / 2, 0.968, TITLES[i], ha="center", va="center", fontsize=7)
        half = int(round(sdb.CLICK_WINDOW_S * p["fps"]))
        near = [q for q in p["pts"] if abs(q["t"] - p["frame_idx"]) <= half]

        # ---- frame stack
        fh_px, fw_px = p["frame"].shape
        h = fr_top - fr_b - 2 * step * W / H
        w = h * H / W * fw_px / fh_px
        fx = x0 + (col_w - w - 2 * step) / 2 + 2 * step
        frame_rgb = np.repeat(p["frame"][..., None], 3, axis=2)
        for k in (2, 1, 0):
            ax = fig.add_axes([fx - k * step, fr_b + k * step * W / H, w, h], zorder=3 - k)
            ax.imshow(frame_rgb, aspect="auto", interpolation="lanczos")
            ax.set_xlim(-0.5, fw_px - 0.5); ax.set_ylim(fh_px - 0.5, -0.5)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(C_PLAY if k == 0 else "white"); s.set_linewidth(0.9 if k == 0 else 0.7)
            if k == 0:
                ax.plot([p["center"]] * 2, [0, fh_px - 1], color="white", lw=0.7, dashes=(3, 2), zorder=4)
                rings(ax, [q["x"] for q in near], [q["y"] for q in near], args.ring_pt, args.ring_lw)

        # ---- xt / yt space-time images
        n = p["xt"].shape[1]
        kx, kw_ = x0 + left_pad, col_w - left_pad - right_pad
        many = len(p["pts"]) > 20
        shown = near if (many and args.dense_clicks == "frame") else p["pts"]
        small = many and args.dense_clicks == "all"      # hundreds of clicks: small thin rings, no halo
        d_pt, lw = (args.dense_ring_pt, args.dense_ring_lw) if small else (args.ring_pt, args.ring_lw)
        for kind, key, b, hh in (("xt", "x", xt_b, xt_h), ("yt", "y", yt_b, yt_h)):
            img = p[kind]
            rows = img.shape[0]
            ax = fig.add_axes([kx, b, kw_, hh])
            ax.imshow(cv2.resize(img, (KYMO_PX, rows), interpolation=cv2.INTER_AREA), aspect="auto",
                      interpolation="lanczos", extent=(0, n, rows, 0))
            ax.set_xlim(0, n); ax.set_ylim(rows, 0)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if p["grey_from"] is not None:
                ax.axvspan(p["grey_from"], n, color="#8c8c8c", alpha=args.grey_alpha, lw=0, zorder=3)
                if args.grey_label and kind == "yt":
                    ax.text((p["grey_from"] + n) / 2, rows / 2, args.grey_label, color="white", fontsize=4.6,
                            fontweight="bold", ha="center", va="center", zorder=7, path_effects=HALO)
                if args.stop_label:
                    ax.axvline(p["grey_from"], color="white", lw=0.7, zorder=4.5)
                    if kind == "xt":
                        ax.text(p["grey_from"] + 0.02 * n, 0.06 * rows, args.stop_label, color="white", fontsize=4.2,
                                fontweight="bold", ha="left", va="top", zorder=7, path_effects=HALO)
            if kind == "xt":
                ax.axhline(p["center"], color="white", lw=0.7, dashes=(3, 2), zorder=4)
            ax.axvline(p["frame_idx"], color=C_PLAY, lw=0.9, zorder=6.5 if small else 5)
            rings(ax, [q["t"] for q in shown], [q[key] for q in shown], d_pt, lw, halo=not small)
            if i == 0:
                fig.text(kx - 0.006, b + hh / 2, f"{key}-max", rotation=90, ha="right", va="center", fontsize=4.5)
            if kind == "yt":                              # 1-minute bar, top left
                L = 60.0 * p["fps"]
                bx, by, cap = 0.03 * n, 0.24 * rows, 0.035 * rows
                for xs, ys in (([bx, bx + L], [by, by]), ([bx, bx], [by - cap, by + cap]),
                               ([bx + L, bx + L], [by - cap, by + cap])):
                    ax.plot(xs, ys, color=C_BAR, lw=1.5, solid_capstyle="butt", zorder=7, path_effects=[
                        pe.Stroke(linewidth=2.6, foreground="black"), pe.Normal()])
                ax.text(bx, by - cap - 0.03 * rows, "1 min", color=C_BAR, fontsize=4.6, fontweight="bold",
                        ha="left", va="bottom", zorder=7, path_effects=HALO)

        # ---- time arrow
        cx = kx + kw_ / 2
        fig.text(cx, y_time, "time", ha="center", va="center", fontsize=5.5)
        ar = fig.add_axes([kx, y_time - 0.02, kw_, 0.04], frameon=False)
        ar.set_xlim(0, 1); ar.set_ylim(0, 1); ar.set_xticks([]); ar.set_yticks([])
        ar.plot([0, 0.40], [0.5, 0.5], color="black", lw=0.6)
        ar.annotate("", xy=(1, 0.5), xytext=(0.60, 0.5),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0))
        print(f"{TITLES[i]}: {p['stem']} frame {p['frame_idx']}, {len(near)} clicks on the frame, "
              f"{len(shown)} of {len(p['pts'])} on xt/yt")

    out = Path(FIGURES_DIR)
    fig.savefig(out / f"{args.stem}.pdf", dpi=600)
    fig.savefig(out / f"{args.stem}.png", dpi=600)
    print(f"wrote {out / args.stem}.pdf/.png ({W:.2f} x {H:.2f} in)")
    if not args.no_copy:
        shutil.copy2(out / f"{args.stem}.pdf", sdb.PAPER_REPO_FIGS / f"{args.stem}.pdf")
        print(f"copied into {sdb.PAPER_REPO_FIGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
