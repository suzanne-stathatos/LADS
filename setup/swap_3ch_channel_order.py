"""Copy a 3-channel jpg dataset to a new root with channel order reversed.

Source layout:  <src>/<Camera>/<clip>/*.jpg
Output layout:  <dst>/<Camera>/<clip>/*.jpg  (same names, channels reversed)

Motivation: LAD `raw_bs_l1` writes channels in BGR-order [raw, bg-sub, L1];
CFC26 `kenai-channel` uses [L1, bg-sub, raw]. Reversing channels aligns LAD
frames with CFC26 order so a CFC26-trained detector can be evaluated on LAD.

Idempotent per clip: if the output clip dir already contains the same number
of frames as the source, that clip is skipped.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = (".jpg", ".jpeg", ".png")


def _list_frames(clip_dir: Path):
    return sorted(f for f in os.listdir(clip_dir)
                  if f.lower().endswith(IMG_EXTS) and not f.startswith("._"))


def _swap_clip(src_clip: Path, dst_clip: Path, jpg_quality: int = 95) -> tuple[str, int]:
    src_frames = _list_frames(src_clip)
    if not src_frames:
        return (str(src_clip), 0)
    dst_clip.mkdir(parents=True, exist_ok=True)
    if len(_list_frames(dst_clip)) == len(src_frames):
        return (str(dst_clip), 0)  # already done
    n = 0
    for name in src_frames:
        out_path = dst_clip / name
        img = cv2.imread(str(src_clip / name))
        if img is None:
            continue
        # ascontiguousarray: img[:, :, ::-1] is a negative-stride view, which
        # cv2.imwrite rejects on some builds.
        swapped = np.ascontiguousarray(img[:, :, ::-1])
        params = ([cv2.IMWRITE_JPEG_QUALITY, jpg_quality]
                  if name.lower().endswith((".jpg", ".jpeg")) else [])
        cv2.imwrite(str(out_path), swapped, params)
        n += 1
    return (str(dst_clip), n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source root: <src>/<Camera>/<clip>/*.jpg")
    ap.add_argument("--dst", required=True, help="Destination root (mirrors src layout)")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel worker processes (clips)")
    ap.add_argument("--jpg-quality", type=int, default=95)
    ap.add_argument("--clips-file", default=None,
                    help="Restrict to the clips listed in this file, one "
                         "'<Camera>/<clip>' per line. Without it the entire "
                         "src tree is converted (~10k clips for LAD raw_bs_l1); "
                         "with it, only the split under test.")
    args = ap.parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)

    tasks = []
    if args.clips_file:
        missing = []
        for raw in Path(args.clips_file).read_text().splitlines():
            rel = raw.strip()
            if not rel or rel.startswith("#"):
                continue
            src_clip = src_root / rel
            if not src_clip.is_dir():
                missing.append(rel)
                continue
            tasks.append((src_clip, dst_root / rel))
        if missing:
            raise SystemExit(
                f"ERROR: {len(missing)} clip(s) from {args.clips_file} not found "
                f"under {src_root}; first few: {missing[:5]}")
    else:
        for cam in sorted(os.listdir(src_root)):
            cam_dir = src_root / cam
            if not cam_dir.is_dir():
                continue
            for clip in sorted(os.listdir(cam_dir)):
                src_clip = cam_dir / clip
                if not src_clip.is_dir():
                    continue
                dst_clip = dst_root / cam / clip
                tasks.append((src_clip, dst_clip))

    print(f"Found {len(tasks)} clip(s) to process (parallel={args.jobs})")
    dst_root.mkdir(parents=True, exist_ok=True)

    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_swap_clip, s, d, args.jpg_quality): (s, d) for s, d in tasks}
        for fut in as_completed(futs):
            s, d = futs[fut]
            path, n = fut.result()
            done += 1
            status = f"wrote {n}" if n else "skip (already done or empty)"
            print(f"[{done}/{len(tasks)}] {d.parent.name}/{d.name}: {status}")

    print("DONE")


if __name__ == "__main__":
    main()
