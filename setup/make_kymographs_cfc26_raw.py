"""Build xt/yt max-projection kymographs from the RAW channel of CFC26 PNG frames.

CFC26 frames are 3-channel PNGs where cv2.imread (BGR) gives:
  channel 0 = L1, channel 1 = bg-sub, channel 2 = raw
This script pulls channel 2 as grayscale and builds:
  xt kymograph: max-project each frame over y-rows -> (W, T) uint8
  yt kymograph: max-project each frame over x-cols -> (H, T) uint8

I/O layout:
  input   : {frames_root}/{camera}/{clip_name}/*.png
  output  : {out_root}/{camera}/{clip_name}_{xt|yt}.png

Idempotent: existing outputs are skipped unless --force. Clips are processed
in parallel worker processes (--jobs).

Usage:
  python setup/make_kymographs_cfc26_raw.py \
      --frames-root $CFC26_DATA/frames \
      --out-root    $CFC26_DATA/kymographs_raw \
      --jobs 8
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMG_EXT = (".png", ".jpg", ".jpeg")
_FRAME_RE = re.compile(r"(\d+)\.(?:png|jpg|jpeg)$", re.IGNORECASE)


def _list_frames(clip_dir: Path) -> list[str]:
    names = [n for n in os.listdir(clip_dir) if n.lower().endswith(IMG_EXT)]
    def _key(n: str):
        m = _FRAME_RE.search(n)
        return int(m.group(1)) if m else n
    return sorted(names, key=_key)


def _load_raw_channel_stack(clip_dir: Path, channel_idx: int) -> np.ndarray:
    """Read all frames, keep only the requested channel. Returns (T, H, W) uint8."""
    names = _list_frames(clip_dir)
    if not names:
        raise RuntimeError(f"no frames in {clip_dir}")
    frames: list[np.ndarray] = []
    for n in names:
        img = cv2.imread(str(clip_dir / n), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"cv2.imread failed: {clip_dir / n}")
        if img.ndim == 2:
            gray = img
        elif img.ndim == 3 and img.shape[2] > channel_idx:
            gray = img[:, :, channel_idx]
        else:
            raise RuntimeError(f"frame {n} has shape {img.shape}, cannot take channel {channel_idx}")
        frames.append(gray)
    return np.stack(frames, axis=0)  # (T, H, W) uint8


def _project(stack: np.ndarray, view: str) -> np.ndarray:
    """(T, H, W) -> (W, T) for xt (max over y); -> (H, T) for yt (max over x)."""
    axis = 1 if view == "xt" else 2
    return stack.max(axis=axis).T


def _process_clip(
    clip_dir: Path,
    out_dir: Path,
    stem: str,
    views: list[str],
    channel_idx: int,
    force: bool,
) -> tuple[str, str, float]:
    """Returns (rel_id, status, seconds). status in {ok, skip, miss, fail:*}."""
    t0 = time.time()
    rel_id = f"{clip_dir.parent.name}/{stem}"
    out_paths = {v: out_dir / f"{stem}_{v}.png" for v in views}
    if not force and all(p.exists() for p in out_paths.values()):
        return (rel_id, "skip", time.time() - t0)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        stack = _load_raw_channel_stack(clip_dir, channel_idx)
        for v in views:
            km = _project(stack, v)  # (W or H, T) uint8
            # Tile grayscale to 3-channel so the LAD trainer's HWC->CHW load
            # path in KymographDensityDataset.__getitem__ works unchanged.
            km_rgb = np.stack([km, km, km], axis=-1)
            Image.fromarray(km_rgb, mode="RGB").save(out_paths[v])
        return (rel_id, "ok", time.time() - t0)
    except Exception as e:
        return (rel_id, f"fail:{type(e).__name__}:{e}", time.time() - t0)


def _find_clip_dirs(cam_root: Path) -> list[Path]:
    """Return the list of clip directories under a camera root."""
    return sorted(p for p in cam_root.iterdir() if p.is_dir())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-root", type=Path,
                    default=Path(f"{CFC26_DATA}/frames"))
    ap.add_argument("--out-root", type=Path,
                    default=Path(f"{CFC26_DATA}/kymographs_raw"))
    ap.add_argument("--cameras", default="kenai-channel,kenai-leftbank,kenai-rightbank",
                    help="comma-separated list of camera subdirs under --frames-root")
    ap.add_argument("--view", choices=["xt", "yt", "both"], default="both")
    ap.add_argument("--channel-idx", type=int, default=2,
                    help="0-indexed BGR channel to project; 2 = R = raw for CFC26")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if output PNGs exist")
    args = ap.parse_args()

    if not args.frames_root.is_dir():
        ap.error(f"--frames-root not a dir: {args.frames_root}")
    views = ["xt", "yt"] if args.view == "both" else [args.view]
    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]

    tasks: list[tuple[Path, Path, str]] = []
    for cam in cameras:
        cam_root = args.frames_root / cam
        if not cam_root.is_dir():
            print(f"[warn] camera dir missing: {cam_root}", flush=True)
            continue
        out_cam = args.out_root / cam
        for clip_dir in _find_clip_dirs(cam_root):
            tasks.append((clip_dir, out_cam, clip_dir.name))

    print(f"discovered {len(tasks)} clip(s) across {len(cameras)} camera(s); "
          f"views={views} channel_idx={args.channel_idx} jobs={args.jobs}",
          flush=True)
    args.out_root.mkdir(parents=True, exist_ok=True)

    n_ok = n_skip = n_fail = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {
            ex.submit(_process_clip, cd, od, st, views, args.channel_idx, args.force): (cd, st)
            for cd, od, st in tasks
        }
        for i, fut in enumerate(as_completed(futs), 1):
            rel_id, status, secs = fut.result()
            if status == "ok":
                n_ok += 1
            elif status == "skip":
                n_skip += 1
            else:
                n_fail += 1
            print(f"[{i}/{len(tasks)}] {status:>6}  {rel_id}  {secs:.1f}s", flush=True)

    print(f"done  ok={n_ok} skip={n_skip} fail={n_fail}  "
          f"elapsed={time.time()-t_start:.1f}s", flush=True)
    return 0 if n_fail == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
