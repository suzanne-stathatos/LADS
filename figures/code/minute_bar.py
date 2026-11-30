#!/usr/bin/env python
"""Red 1-minute scale bar for native-pixel space-time images (one column per frame).

draw_minute_bar(img_bgr, fps, ...) draws, in place, a red (#ff3c3c, the C_RED of fig_season_density_background.py:
the posteriors never produce red) horizontal bar of round(60 * fps) columns at the bottom left, with end caps twice the
bar thickness tall on each side and a "1 min" label in DejaVu Sans (matplotlib's default face, via PIL) centred
above it. Bar, caps and label get a thin black edge so they survive dense track clutter. Thickness, label size and
margin default to fractions of the image width (12 / 90 / 70 px at 4661 columns) so the bar looks the same when
images of different widths are printed at the same width. Returns the bar length in columns.

CLI (lads_env conda python): add the bar to an existing PNG, taking the frame rate from the clip's ARIS sidecar
or from --fps:
  python minute_bar.py IN.png OUT.png (--camera LeftNear --stem LN_2021-05-18_130004 | --fps 10.0)
                       [--thickness N] [--font-px N] [--margin N] [--no-outline]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

C_RED_BGR = (60, 60, 255)       # #ff3c3c
C_RED_RGB = (255, 60, 60)
C_RED_BRIGHT_RGB = (255, 48, 48)  # #ff3030 at 1.5x bar thickness (pure #ff0000 read as too dark, 2026-11-12), the brighter bar of the *_arrows images
FONT_TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
REF_WIDTH = 4661                # the LN_2021-06-28_160004 images the defaults were tuned on
REF_THICKNESS, REF_FONT_PX, REF_MARGIN = 12, 90, 70


def draw_minute_bar(img: np.ndarray, fps: float, thickness: int | None = None, font_px: int | None = None,
                    margin: int | None = None, outline: bool = True, top: bool = False,
                    color_rgb: tuple[int, int, int] = C_RED_RGB) -> int:
    """top=True puts the bar (label still above it) at the top left instead of the bottom left; color_rgb recolours
    bar and label (C_RED_BRIGHT_RGB = pure #ff0000, 2026-11-12)."""
    h, w = img.shape[:2]
    color_bgr = tuple(int(c) for c in color_rgb[::-1])
    k = w / REF_WIDTH
    thickness = thickness or max(2, int(round(REF_THICKNESS * k)))
    font_px = font_px or max(8, int(round(REF_FONT_PX * k)))
    margin = margin if margin is not None else int(round(REF_MARGIN * k))
    length = int(round(60.0 * fps))
    x0, x1 = margin, margin + length
    cap = 2 * thickness
    edge = max(1, thickness // 4) if outline else 0
    if top:                                     # room above the bar for the label
        yc = margin + int(1.1 * font_px) + cap + edge
    else:
        yc = h - margin - thickness // 2
    rects = [((x0, yc - thickness // 2), (x1 - 1, yc + thickness // 2))]
    rects += [((xa, yc - cap), (xa + thickness - 1, yc + cap)) for xa in (x0, x1 - thickness)]
    if edge:
        for (ax, ay), (bx, by) in rects:
            cv2.rectangle(img, (ax - edge, ay - edge), (bx + edge, by + edge), (0, 0, 0), -1)
    for a, b in rects:
        cv2.rectangle(img, a, b, color_bgr, -1)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    font = ImageFont.truetype(str(FONT_TTF), font_px)
    draw = ImageDraw.Draw(pil)
    text = "1 min"
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    tx = (x0 + x1) // 2 - (right - left) // 2 - left
    ty = yc - cap - edge - int(0.35 * font_px) - bottom
    draw.text((tx, ty), text, font=font, fill=tuple(color_rgb),
              stroke_width=max(1, font_px // 30) if outline else 0,
              stroke_fill=tuple(color_rgb) if tuple(color_rgb) == C_RED_BRIGHT_RGB else (0, 0, 0))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return length


def draw_minute_tick(img: np.ndarray, fps: float, width: int | None = None, height: int | None = None,
                     color_bgr: tuple[int, int, int] = (255, 255, 255)) -> int:
    """2026-11-13, replaces the bar on the *_arrows images: a white tick rising from the bottom edge at the
    1-minute column round(60 * fps), no label. Width 18 px per 4661 columns, height 9 % of the image height,
    thin black edge. Returns the tick's column."""
    h, w = img.shape[:2]
    k = w / REF_WIDTH
    width = width or max(3, int(round(18 * k)))
    height = height or max(8, int(round(0.09 * h)))
    x = int(round(60.0 * fps))
    edge = max(1, width // 4)
    cv2.rectangle(img, (x - width // 2 - edge, h - height - edge), (x + width // 2 + edge, h - 1), (0, 0, 0), -1)
    cv2.rectangle(img, (x - width // 2, h - height), (x + width // 2, h - 1), color_bgr, -1)
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--camera", default="LeftNear")
    ap.add_argument("--stem", help="clip whose ARIS sidecar gives the frame rate (if --fps is not given)")
    ap.add_argument("--thickness", type=int)
    ap.add_argument("--font-px", type=int)
    ap.add_argument("--margin", type=int)
    ap.add_argument("--no-outline", action="store_true")
    ap.add_argument("--top", action="store_true", help="bar at the top left instead of the bottom left")
    ap.add_argument("--bright", action="store_true", help="pure red #ff0000 instead of #ff3c3c")
    args = ap.parse_args()
    fps = args.fps
    if fps is None:
        assert args.stem, "give --fps or --stem"
        from fig_season_density_background import aris_meta       # lazy: that module imports this one
        fps = float(aris_meta(args.camera, args.stem)["frame_rate"])
    img = cv2.imread(str(args.src), cv2.IMREAD_COLOR)
    assert img is not None, args.src
    n = draw_minute_bar(img, fps, args.thickness, args.font_px, args.margin, outline=not args.no_outline,
                        top=args.top, color_rgb=C_RED_BRIGHT_RGB if args.bright else C_RED_RGB)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.dst), img)
    print(f"{args.dst.name}: {img.shape[1]}x{img.shape[0]} px, bar {n} columns = 60 s at {fps:.3f} fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
