"""Memory-lean stand-in for setup/background_subtract_frames + setup/l1_frames.

Same math, same on-disk result, a fraction of the RAM. The originals build the
whole clip as a float32 (T, H, W) stack (and several derived copies), which
peaks well past 96 GB on the larger cameras -- 60 of 120 HPC array tasks were
OOM-killed at that request. compute_bs_u8/compute_l1_of_bs_u8 in
setup/make_kymographs.py do the identical arithmetic in three streaming passes
over uint8, which is what this driver calls.

Verified equivalent on Channel/CH_2021-06-16_130009 against the stored
background_sub/ and l1/ frames: the only difference is JPEG round-trip noise
(mean |diff| 0.41 bg-sub, 0.98 L1), i.e. reading a stored JPEG back is what
differs, not the computation.

Writes exactly as the originals do: grayscale replicated to 3 channels, PIL,
quality=95, frame names carried over from the input directory.

Usage:
    python setup/bs_l1_frames_lean.py --raw-clip-dir RAW/Cam/stem \
        --bs-out BS/Cam/stem --l1-out L1/Cam/stem
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from setup.make_kymographs import compute_bs_u8, compute_l1_of_bs_u8  # noqa: E402

JPEG_QUALITY = 95


def _write(stack_u8: np.ndarray, names: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        rgb = np.dstack([stack_u8[i]] * 3)      # originals save 3 identical channels
        Image.fromarray(rgb).save(out_dir / name, quality=JPEG_QUALITY)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-clip-dir", type=Path, required=True)
    ap.add_argument("--bs-out", type=Path, required=True)
    ap.add_argument("--l1-out", type=Path, required=True)
    a = ap.parse_args()

    names = sorted(p.name for p in a.raw_clip_dir.glob("*.jpg"))
    if not names:
        print(f"no frames in {a.raw_clip_dir}", file=sys.stderr)
        return 1

    raw = np.stack([cv2.imread(str(a.raw_clip_dir / n), cv2.IMREAD_GRAYSCALE)
                    for n in names])
    bs = compute_bs_u8(raw)
    del raw
    _write(bs, names, a.bs_out)
    l1 = compute_l1_of_bs_u8(bs)
    del bs
    _write(l1, names, a.l1_out)
    print(f"  lean bs+l1: {len(names)} frames -> {a.bs_out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
