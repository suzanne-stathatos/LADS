"""Generate xt/yt kymographs in 4 flavours from raw mp4 clips.

Variants (see --variant):
  raw       : grayscale kymograph from the raw mp4 frames.
  bs        : grayscale kymograph from background-subtracted frames
              (same BS logic as setup/background_subtract_frames.py).
  rawbs     : 3-ch kymograph with channels = [raw, bs, 0].
  rawbsl1   : 3-ch kymograph with channels = [raw, bs, |dBS/dt|].

For all multi-channel variants, the max-projection is applied per-channel
so that streaks in the L1-diff channel are not conflated with raw intensity.

I/O layout:
  input   : {mp4_root}/{camera}/{stem}.mp4
  output  : {out_root}/{camera}/{stem}_{xt|yt}.png

Sharding for SLURM arrays: --shard-index N --num-shards K keeps only
lines where (i % K == N) from the clip list.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_grayscale_frames(mp4_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {mp4_path}")
    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.ndim == 3:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {mp4_path}")
    return np.stack(frames)  # (T, H, W) uint8


def compute_bs_u8(frames_u8: np.ndarray) -> np.ndarray:
    """Memory-lean 3-pass BS: same math as
    setup/background_subtract_frames.get_background_sub_frames, but never
    materializes the full float32 stack (that peaks ~35 GB on Channel clips).
    Input : uint8 (T, H, W). Output: uint8 (T, H, W), where 0.5 -> 128.
    """
    T = frames_u8.shape[0]
    # Pass 1: incremental mean of blurred frames (float32 accumulator).
    mean_frame = np.zeros(frames_u8.shape[1:], dtype=np.float32)
    for i in range(T):
        mean_frame += cv2.GaussianBlur(frames_u8[i].astype(np.float32), (5, 5), 0)
    mean_frame /= T
    # Pass 2: find per-clip peak abs deviation.
    peak = 0.0
    for i in range(T):
        d = frames_u8[i].astype(np.float32) - mean_frame
        v = float(np.max(np.abs(d)))
        if v > peak:
            peak = v
    if peak == 0.0:
        peak = 1.0
    # Pass 3: quantize BS = ((raw - mean) / peak + 1) / 2 into uint8.
    out = np.empty_like(frames_u8)  # uint8 (T, H, W)
    for i in range(T):
        bs = frames_u8[i].astype(np.float32) - mean_frame
        bs /= peak
        bs += 1.0
        bs *= 127.5
        np.clip(bs, 0, 255, out=bs)
        out[i] = bs.astype(np.uint8)
    return out


def compute_l1_of_bs_u8(bs_u8: np.ndarray) -> np.ndarray:
    """|BS_{t+1} - BS_t| as uint8, last frame repeats previous diff.
    Matches setup/l1_frames.get_frame_l1_diff_frames when its float32 output is
    quantized (the L1 diff of a [0,1] BS is in [0,1], hence *255).
    """
    T = bs_u8.shape[0]
    out = np.empty_like(bs_u8)
    for i in range(T - 1):
        d = np.abs(bs_u8[i + 1].astype(np.int16) - bs_u8[i].astype(np.int16))
        out[i] = d.astype(np.uint8)
    out[T - 1] = out[T - 2]  # duplicate last diff
    return out


def project(frames: np.ndarray, view: str) -> np.ndarray:
    """(T, H, W) -> (W, T) for xt; -> (H, T) for yt. Max over the collapsed axis."""
    axis = 1 if view == "xt" else 2  # xt: max over y (rows); yt: max over x (cols)
    return frames.max(axis=axis).T


def build_kymograph(
    raw_u8: np.ndarray,
    variant: str,
    view: str,
    bs_u8: np.ndarray | None,
    l1_u8: np.ndarray | None,
) -> np.ndarray:
    if variant == "raw":
        return project(raw_u8, view)

    if variant == "bs":
        assert bs_u8 is not None
        return project(bs_u8, view)

    if variant == "rawbs":
        assert bs_u8 is not None
        r = project(raw_u8, view)
        b = project(bs_u8, view)
        z = np.zeros_like(r)
        return np.stack([r, b, z], axis=-1)

    if variant == "rawbsl1":
        assert bs_u8 is not None and l1_u8 is not None
        r = project(raw_u8, view)
        b = project(bs_u8, view)
        ll = project(l1_u8, view)
        return np.stack([r, b, ll], axis=-1)

    raise ValueError(f"unknown variant: {variant}")


def load_clip_list(path: Path) -> list[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def log(msg: str) -> None:
    print(f"[{time.strftime('%FT%TZ', time.gmtime())}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["raw", "bs", "rawbs", "rawbsl1"], required=True)
    ap.add_argument("--view", choices=["xt", "yt", "both"], default="both")
    ap.add_argument("--mp4-root", type=Path, required=True,
                    help="root of raw mp4 tree, e.g. .../processed/mp4")
    ap.add_argument("--clip-list-file", type=Path, required=True,
                    help="text file with one 'camera/stem' per line")
    ap.add_argument("--out-root", type=Path, required=True,
                    help="output root; writes {out_root}/{camera}/{stem}_{view}.png")
    ap.add_argument("--shard-index", type=int, default=None,
                    help="process only clips where (i %% num_shards == shard_index)")
    ap.add_argument("--num-shards", type=int, default=None)
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if output PNGs already exist")
    args = ap.parse_args()

    if (args.shard_index is None) != (args.num_shards is None):
        ap.error("--shard-index and --num-shards must be given together")

    views = ["xt", "yt"] if args.view == "both" else [args.view]
    clips = load_clip_list(args.clip_list_file)
    if args.shard_index is not None:
        clips = [c for i, c in enumerate(clips) if i % args.num_shards == args.shard_index]

    log(f"variant={args.variant} view={args.view} clips={len(clips)}"
        + (f" shard={args.shard_index}/{args.num_shards}" if args.shard_index is not None else ""))

    n_ok = n_skip = n_miss = n_fail = 0
    for rel in clips:
        if "/" not in rel:
            log(f"[bad] {rel!r}: expected 'camera/stem'")
            n_fail += 1
            continue
        camera, stem = rel.split("/", 1)
        mp4 = args.mp4_root / camera / f"{stem}.mp4"
        out_cam = args.out_root / camera
        out_cam.mkdir(parents=True, exist_ok=True)
        out_paths = {v: out_cam / f"{stem}_{v}.png" for v in views}

        if not args.force and all(p.exists() for p in out_paths.values()):
            n_skip += 1
            continue
        if not mp4.exists():
            log(f"[miss] {rel}: mp4 not found at {mp4}")
            n_miss += 1
            continue

        t0 = time.time()
        try:
            raw_u8 = load_grayscale_frames(mp4)
        except Exception as e:
            log(f"[fail-load] {rel}: {e}")
            n_fail += 1
            continue

        bs_u8 = None
        l1_u8 = None
        if args.variant in ("bs", "rawbs", "rawbsl1"):
            bs_u8 = compute_bs_u8(raw_u8)
        if args.variant == "rawbsl1":
            l1_u8 = compute_l1_of_bs_u8(bs_u8)

        try:
            for v in views:
                km = build_kymograph(raw_u8, args.variant, v, bs_u8, l1_u8)
                Image.fromarray(km).save(out_paths[v])
            n_ok += 1
            log(f"[ok] {rel}  T={raw_u8.shape[0]} HxW={raw_u8.shape[1]}x{raw_u8.shape[2]}"
                f"  in {time.time()-t0:.1f}s")
        except Exception as e:
            log(f"[fail-write] {rel}: {e}")
            n_fail += 1

    log(f"done  ok={n_ok} skip={n_skip} miss={n_miss} fail={n_fail}")
    return 0 if n_fail == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
