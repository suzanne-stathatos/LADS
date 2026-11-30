"""yt-kymograph from an MP4.

For each frame, take max-projection across the x-axis (cols). Stack the
resulting 1D column vectors as columns of a 2D image. Result shape:
(image_height, num_frames, 3). Time is the horizontal axis, y-range-pixel
is the vertical axis. Bright diagonal streaks reveal motion through the
sonar's range axis over time (e.g. a fish swimming toward or away).

Usage:
  python scripts/make_kymograph_yt.py path/to/clip.mp4
  python scripts/make_kymograph_yt.py path/to/clip.mp4 --out custom.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "kymographs"


def make_yt(video: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    cols: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # frame: (H, W, 3) BGR uint8
        cols.append(frame.max(axis=1))  # -> (H, 3)
    cap.release()
    if not cols:
        raise RuntimeError(f"no frames decoded from {video}")
    kymo_bgr = np.stack(cols, axis=1)   # (H, T, 3) BGR
    return kymo_bgr[:, :, ::-1]         # -> RGB


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="output PNG path. Default: results/kymographs/{stem}_yt.png")
    args = ap.parse_args()

    if not args.video.exists():
        ap.error(f"input video not found: {args.video}")
    out = args.out or (DEFAULT_OUT_DIR / f"{args.video.stem}_yt.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    kymo = make_yt(args.video)
    Image.fromarray(kymo).save(out)
    print(f"yt kymograph: {out}  shape={kymo.shape}  (y-pixel rows, time cols, RGB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
