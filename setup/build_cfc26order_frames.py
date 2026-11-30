"""Build CFC26-channel-order 3-channel frames for LAD clips, straight from mp4.

Why this exists: dataset/prepare_3ch_val.sh builds the same frames in four
passes that each write a full copy to disk (raw -> background_sub -> l1 ->
raw_bs_l1, ~3.9 GB per clip per stage), then setup/swap_3ch_channel_order.py
writes a fifth. That is ~20 GB of I/O per clip, which is fine for 100 clips on a
local SSD and hopeless for 433 clips across an HPC array. This does the whole
chain in RAM and writes only the final frames (~156 MB/clip).

It is a REPLICA, not a reimplementation: every lossy step of the disk pipeline
is reproduced in memory, in the same order, because the detector sees JPEG
artifacts and we need this corpus to be scored on the same footing as CVe-TE-100
(which was built by the disk pipeline).

  stage 1  ffmpeg -q:v 2 mp4 -> raw jpg      -> imencode(JPEG, q~=2 scale) 
  stage 2  background subtraction on those   -> compute_bs_u8, JPEG round-trip
  stage 3  L1 diff of bg-sub                 -> compute_l1_of_bs_u8, round-trip
  stage 4  concat [raw, bs, l1] -> jpg       (make_3_ch_images.py)
  stage 5  reverse channels -> [l1, bs, raw] (swap_3ch_channel_order.py)

Stages 4 and 5 collapse: writing np.stack([l1, bs, raw]) once is byte-identical
to writing [raw, bs, l1] and then reversing, since both encode at quality 95.

Usage:
    python setup/build_cfc26order_frames.py \
        --mp4-root /path/to/mp4 --out-root /path/to/frames \
        --clips Channel/CH_2021-06-16_000009 [more...]
    python setup/build_cfc26order_frames.py ... --clip-list clips.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from setup.make_kymographs import (  # noqa: E402
    compute_bs_u8, compute_l1_of_bs_u8, load_grayscale_frames)

# ffmpeg -q:v 2 is a quality SCALE (2 = near-best of 2..31), not a JPEG quality
# percentage. cv2 wants 0..100; q:v 2 corresponds to roughly 95.
FFMPEG_Q2_AS_CV = 95
OUT_QUALITY = 95


def _jpeg_roundtrip(img_u8: np.ndarray, quality: int) -> np.ndarray:
    """Encode to JPEG and decode back, so downstream math sees the same
    quantization the on-disk pipeline introduced. Grayscale in, grayscale out."""
    ok, buf = cv2.imencode(".jpg", img_u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def build_clip(mp4_path: Path, out_dir: Path, skip_existing: bool = True) -> dict:
    if skip_existing and out_dir.is_dir():
        have = len(list(out_dir.glob("*.jpg")))
        if have:
            return {"clip": out_dir.name, "frames": have, "status": "skip"}

    raw = load_grayscale_frames(mp4_path)              # (T, H, W) uint8
    # stage 1: the disk pipeline stores raw frames as jpg before anything reads
    # them, so bs/l1 are computed from JPEG-quantized pixels, not raw decode.
    for i in range(raw.shape[0]):
        raw[i] = _jpeg_roundtrip(raw[i], FFMPEG_Q2_AS_CV)

    bs = compute_bs_u8(raw)                            # stage 2
    for i in range(bs.shape[0]):
        bs[i] = _jpeg_roundtrip(bs[i], OUT_QUALITY)

    l1 = compute_l1_of_bs_u8(bs)                       # stage 3
    for i in range(l1.shape[0]):
        l1[i] = _jpeg_roundtrip(l1[i], OUT_QUALITY)

    out_dir.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, OUT_QUALITY]
    for i in range(raw.shape[0]):
        # stages 4+5: CFC26 order is [L1, bg-sub, raw] in cv2's BGR slots.
        frame = np.stack([l1[i], bs[i], raw[i]], axis=2)
        cv2.imwrite(str(out_dir / f"{i + 1:06d}.jpg"), frame, params)
    n = raw.shape[0]
    del raw, bs, l1
    return {"clip": out_dir.name, "frames": n, "status": "built"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp4-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--clips", nargs="*", default=[],
                    help="Camera/stem entries")
    ap.add_argument("--clip-list", type=Path,
                    help="file with one Camera/stem per line")
    ap.add_argument("--force", action="store_true", help="rebuild even if present")
    a = ap.parse_args()

    clips = list(a.clips)
    if a.clip_list:
        clips += [ln.strip() for ln in a.clip_list.read_text().splitlines() if ln.strip()]
    if not clips:
        ap.error("no clips given")

    for rel in clips:
        cam, stem = rel.split("/", 1)
        mp4 = a.mp4_root / cam / f"{stem}.mp4"
        if not mp4.exists():
            print(f"  MISSING mp4 {rel}", flush=True)
            continue
        try:
            r = build_clip(mp4, a.out_root / cam / stem, skip_existing=not a.force)
            print(f"  {r['status']:5s} {rel}  {r['frames']} frames", flush=True)
        except Exception as e:            # one bad clip must not kill the task
            print(f"  FAIL  {rel}: {type(e).__name__}: {e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
