"""Build xt/yt channelwise max-projection kymographs from CFC26 3-channel frames.

Unlike make_kymographs_cfc26_raw.py (which projects only the raw channel and
tiles it to gray RGB) this keeps all three CFC26 channels and projects each
one independently, so the kymograph is the 3-channel video condensed along
one spatial axis with no information collapsed across channels.

CFC26 frames read with cv2 are BGR: channel 0 = L1, channel 1 = bg-sub,
channel 2 = raw. Outputs are saved as RGB PNGs with the cv2 order reversed:
  R = raw, G = bg-sub, B = L1
so the raw signal lands in the same channel a viewer expects brightest.

I/O layout (same shape as the other kymo trees, so build_cfc26_lad_bridge.py
can relayout it with --kymo-cfc26-subdir):
  input   : {frames_root}/3_channel/{group}/{clip_name}/*.png
  output  : {out_root}/{group}/{clip_name}_{xt|yt}.png

Idempotent: existing outputs are skipped unless --force.

Usage:
  python setup/make_kymographs_cfc26_3ch.py \
      --frames-root $CFC26_DATA/frames/3_channel \
      --out-root    $CFC26_DATA/kymographs_3ch \
      --jobs 16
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


def _project_clip(clip_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Single pass over the frames; per-frame channelwise max projections.

    Returns (xt, yt) as (W, T, 3) / (H, T, 3) RGB uint8.
    """
    names = _list_frames(clip_dir)
    if not names:
        raise RuntimeError(f"no frames in {clip_dir}")
    xt_cols: list[np.ndarray] = []
    yt_cols: list[np.ndarray] = []
    for n in names:
        img = cv2.imread(str(clip_dir / n), cv2.IMREAD_COLOR)  # (H, W, 3) BGR
        if img is None:
            raise RuntimeError(f"cv2.imread failed: {clip_dir / n}")
        xt_cols.append(img.max(axis=0))  # (W, 3)
        yt_cols.append(img.max(axis=1))  # (H, 3)
    xt_bgr = np.stack(xt_cols, axis=1)   # (W, T, 3) BGR
    yt_bgr = np.stack(yt_cols, axis=1)   # (H, T, 3) BGR
    return xt_bgr[:, :, ::-1].copy(), yt_bgr[:, :, ::-1].copy()


def _process_clip(clip_dir: Path, out_dir: Path, stem: str,
                  force: bool) -> tuple[str, str, float]:
    """Returns (rel_id, status, seconds). status in {ok, skip, fail:*}."""
    t0 = time.time()
    rel_id = f"{clip_dir.parent.name}/{stem}"
    out_xt = out_dir / f"{stem}_xt.png"
    out_yt = out_dir / f"{stem}_yt.png"
    if not force and out_xt.exists() and out_yt.exists():
        return (rel_id, "skip", time.time() - t0)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        xt, yt = _project_clip(clip_dir)
        Image.fromarray(xt).save(out_xt)
        Image.fromarray(yt).save(out_yt)
        return (rel_id, "ok", time.time() - t0)
    except Exception as e:
        return (rel_id, f"fail:{type(e).__name__}:{e}", time.time() - t0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-root", type=Path,
                    default=Path(f"{CFC26_DATA}/frames/3_channel"))
    ap.add_argument("--out-root", type=Path,
                    default=Path(f"{CFC26_DATA}/kymographs_3ch"))
    ap.add_argument("--cameras",
                    default="kenai-channel,kenai-leftbank,kenai-rightbank",
                    help="comma-separated group subdirs under --frames-root")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0,
                    help="if >0, process only this many clips (smoke test)")
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if output PNGs exist")
    args = ap.parse_args()

    if not args.frames_root.is_dir():
        ap.error(f"--frames-root not a dir: {args.frames_root}")
    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]

    tasks: list[tuple[Path, Path, str]] = []
    for cam in cameras:
        cam_root = args.frames_root / cam
        if not cam_root.is_dir():
            print(f"[warn] camera dir missing: {cam_root}", flush=True)
            continue
        out_cam = args.out_root / cam
        for clip_dir in sorted(p for p in cam_root.iterdir() if p.is_dir()):
            tasks.append((clip_dir, out_cam, clip_dir.name))
    if args.limit:
        tasks = tasks[: args.limit]

    print(f"discovered {len(tasks)} clip(s) across {len(cameras)} camera(s); "
          f"jobs={args.jobs}", flush=True)
    args.out_root.mkdir(parents=True, exist_ok=True)

    n_ok = n_skip = n_fail = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {
            ex.submit(_process_clip, cd, od, st, args.force): st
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
            print(f"[{i}/{len(tasks)}] {status:>6}  {rel_id}  {secs:.1f}s",
                  flush=True)

    print(f"done  ok={n_ok} skip={n_skip} fail={n_fail}  "
          f"elapsed={time.time()-t_start:.1f}s", flush=True)
    return 0 if n_fail == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
