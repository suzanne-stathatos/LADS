"""Build a per-track crossings CSV from CFC26 MOT annotations.

For each MOT gt.txt under {cfc26_root}/mot/{channel,kenai,rightbank}/{clip_stem}/,
group bboxes by track_id, walk the track in time order, and emit one row per
track whose x_center trajectory crosses the frame x-midline. The horizontal
crossing direction (`ltr`/`rtl`) mirrors the LAD CVe click convention (LAD's
_cve_dir_to_canonical maps ltr/rtl -> up/dn via a per-camera upstream_direction).

Tracks that never cross the midline are dropped.

I/O:
  input :
    {cfc26_root}/mot/{channel|kenai|rightbank}/{clip_stem}/gt.txt
    {cfc26_root}/metadata_jsons/kenai-{channel|leftbank|rightbank}-stratum{n}/{source_stem}.json
    {cfc26_root}/frames/kenai-{channel|leftbank|rightbank}/{clip_stem}/{clip_stem}_000000.png
  output:
    {cfc26_root}/crossings.csv

CSV columns: stem, camera_cfc26, camera_lad, stratum, track_id,
  direction_x (ltr|rtl), t_cross_s, frame_cross, frame_first, frame_last,
  n_frames, x_first, x_last, y_first, y_last, img_w, img_h, framerate.

Frame -> seconds convention: t_s = (frame - 1) / framerate. MOT gt.txt is
1-indexed; CFC26 PNGs are 0-indexed; framerate comes from the ARIS-sidecar
metadata JSON's `framerate` field.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2


# CFC26 MOT-root name -> CFC26 camera-group name (mirrors kymo/frames/splits/metadata)
MOT_ROOT_TO_GROUP = {
    "channel":   "kenai-channel",
    "kenai":     "kenai-leftbank",   # CFC26 collapses LeftFar+LeftNear here
    "rightbank": "kenai-rightbank",
}
GROUP_TO_MOT_ROOT = {v: k for k, v in MOT_ROOT_TO_GROUP.items()}

# LAD camera embedded in the CFC26 clip stem, e.g.
#   2018-08-16-JD228_Channel_Stratum1_Set1_CH_2018-08-16_000005_2216_2416
LAD_CAM_RE = re.compile(r"_(Channel|LeftFar|LeftNear|RightFar|RightNear)_")
STRATUM_RE = re.compile(r"_Stratum(\d)_")
# Source-ARIS stem + [start, end] frame suffix.
SOURCE_STEM_RE = re.compile(
    r"_(CH|LO|LN|RO|RN)_(\d{4}-\d{2}-\d{2})_(\d{6})_(\d+)_(\d+)$"
)

# LAD camera -> CFC26 group
LAD_CAM_TO_GROUP = {
    "Channel":   "kenai-channel",
    "LeftFar":   "kenai-leftbank",
    "LeftNear":  "kenai-leftbank",
    "RightFar":  "kenai-rightbank",
    "RightNear": "kenai-rightbank",
}


def _parse_stem(stem: str) -> tuple[str, str, int] | None:
    """Return (camera_lad, source_aris_stem, stratum) or None if unparseable."""
    cam_m = LAD_CAM_RE.search(stem)
    if not cam_m:
        return None
    camera_lad = cam_m.group(1)
    st_m = STRATUM_RE.search(stem)
    if not st_m:
        return None
    stratum = int(st_m.group(1))
    src_m = SOURCE_STEM_RE.search(stem)
    if not src_m:
        return None
    prefix, date, hhmmss, _sf, _ef = src_m.groups()
    source_stem = f"{prefix}_{date}_{hhmmss}"
    return camera_lad, source_stem, stratum


def _load_framerate(meta_path: Path) -> float | None:
    try:
        with open(meta_path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    fr = d.get("framerate")
    try:
        return float(fr)
    except (TypeError, ValueError):
        return None


def _first_frame_wh(clip_frames_dir: Path) -> tuple[int, int] | None:
    """Return (W, H) from the first PNG in a clip's frame dir."""
    try:
        for name in sorted(os.listdir(clip_frames_dir)):
            if name.lower().endswith(".png"):
                img = cv2.imread(str(clip_frames_dir / name), cv2.IMREAD_UNCHANGED)
                if img is None:
                    return None
                h, w = img.shape[:2]
                return (int(w), int(h))
    except FileNotFoundError:
        return None
    return None


def _read_gt(path: Path) -> list[tuple[int, int, float, float, float, float]]:
    """Return list of (frame, track_id, x, y, w, h) from a MOT gt.txt.

    MOT16: 1-indexed frame; x,y are top-left of bbox.
    """
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if len(r) < 6:
                continue
            try:
                frame = int(r[0])
                tid = int(r[1])
                x, y, w, h = float(r[2]), float(r[3]), float(r[4]), float(r[5])
            except ValueError:
                continue
            rows.append((frame, tid, x, y, w, h))
    return rows


def _midline_crossing(track: list[tuple[int, float, float, float, float]],
                      mid_x: float
                      ) -> tuple[str, float, float] | None:
    """Given a track [(frame, x, y, w, h), ...] sorted by frame, return the
    first midline crossing (direction_x, frame_cross_1based_float, cx_at_cross)
    or None if the track never crosses.

    Linear interpolation between consecutive samples straddling mid_x.
    """
    prev = None
    for frame, x, y, w, h in track:
        cx = x + w / 2.0
        if prev is not None:
            pf, pcx = prev
            if (pcx - mid_x) * (cx - mid_x) < 0:
                # Straddle: linearly interpolate frame at midline.
                denom = (cx - pcx)
                # denom cannot be zero here because signs differ.
                alpha = (mid_x - pcx) / denom
                frame_cross = pf + alpha * (frame - pf)
                direction = "ltr" if cx > pcx else "rtl"
                return (direction, frame_cross, mid_x)
            if cx == mid_x and pcx != mid_x:
                direction = "ltr" if cx > pcx else "rtl"
                return (direction, float(frame), mid_x)
        prev = (frame, cx)
    return None


def _process_clip(mot_root: Path, clip_stem: str,
                  metadata_root: Path, frames_root: Path,
                  ) -> tuple[list[list], str]:
    """Returns (rows, status). rows are CSV row lists; status describes outcome."""
    gt_path = mot_root / clip_stem / "gt.txt"
    if not gt_path.exists():
        return [], "no-gt"

    parsed = _parse_stem(clip_stem)
    if parsed is None:
        return [], f"unparsed-stem"
    camera_lad, source_stem, stratum = parsed
    group = LAD_CAM_TO_GROUP[camera_lad]
    cfc26_cam = group  # kenai-channel/leftbank/rightbank

    meta_path = metadata_root / f"{group}-stratum{stratum}" / f"{source_stem}.json"
    framerate = _load_framerate(meta_path)
    if framerate is None or framerate <= 0:
        return [], f"missing-meta:{meta_path.name}"

    frames_dir = frames_root / group / clip_stem
    wh = _first_frame_wh(frames_dir)
    if wh is None:
        return [], f"no-frames:{frames_dir}"
    img_w, img_h = wh
    mid_x = img_w / 2.0

    raw = _read_gt(gt_path)
    if not raw:
        return [], "empty-gt"

    # Group by track_id, then sort by frame.
    by_tid: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for frame, tid, x, y, w, h in raw:
        by_tid.setdefault(tid, []).append((frame, x, y, w, h))

    rows: list[list] = []
    for tid in sorted(by_tid):
        pts = sorted(by_tid[tid], key=lambda r: r[0])
        if len(pts) < 2:
            continue
        cross = _midline_crossing(pts, mid_x)
        if cross is None:
            continue
        direction, frame_cross, _ = cross
        # Endpoints (bbox top-left; centers computed here).
        f_first, x0, y0, w0, h0 = pts[0]
        f_last, xL, yL, wL, hL = pts[-1]
        cx_first = x0 + w0 / 2.0
        cx_last = xL + wL / 2.0
        cy_first = y0 + h0 / 2.0
        cy_last = yL + hL / 2.0
        # Convert MOT 1-indexed frame -> PNG 0-indexed -> seconds.
        t_cross_s = (frame_cross - 1.0) / framerate
        rows.append([
            clip_stem, cfc26_cam, camera_lad, stratum, tid,
            direction,
            f"{t_cross_s:.4f}",
            f"{frame_cross:.3f}",
            f_first, f_last, len(pts),
            f"{cx_first:.3f}", f"{cx_last:.3f}",
            f"{cy_first:.3f}", f"{cy_last:.3f}",
            img_w, img_h,
            f"{framerate:.4f}",
        ])
    return rows, "ok" if rows else "no-crossings"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfc26-root", type=Path,
                    default=Path(f"{CFC26_DATA}"))
    ap.add_argument("--out-csv", type=Path, default=None,
                    help="default: {cfc26_root}/crossings.csv")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0,
                    help="if >0, only process this many clips (for smoke tests)")
    args = ap.parse_args()

    cfc26_root = args.cfc26_root
    mot_root = cfc26_root / "mot"
    metadata_root = cfc26_root / "metadata_jsons"
    frames_root = cfc26_root / "frames"
    out_csv = args.out_csv or (cfc26_root / "crossings.csv")

    tasks: list[tuple[Path, str]] = []
    for cfc26_mot_name in MOT_ROOT_TO_GROUP:
        cam_root = mot_root / cfc26_mot_name
        if not cam_root.is_dir():
            continue
        for entry in sorted(os.listdir(cam_root)):
            if entry.startswith("."):
                continue
            if not (cam_root / entry).is_dir():
                continue
            tasks.append((cam_root, entry))
    if args.limit:
        tasks = tasks[: args.limit]

    print(f"discovered {len(tasks)} clip dir(s) across "
          f"{len(MOT_ROOT_TO_GROUP)} MOT roots; jobs={args.jobs}", flush=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "stem", "camera_cfc26", "camera_lad", "stratum", "track_id",
        "direction_x", "t_cross_s", "frame_cross",
        "frame_first", "frame_last", "n_frames",
        "x_first", "x_last", "y_first", "y_last",
        "img_w", "img_h", "framerate",
    ]

    t0 = time.time()
    counts = {"ok": 0, "no-crossings": 0, "no-gt": 0, "empty-gt": 0,
              "no-frames": 0, "unparsed-stem": 0, "missing-meta": 0}
    total_rows = 0
    with open(out_csv, "w", newline="") as fout:
        w = csv.writer(fout)
        w.writerow(columns)
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = {
                ex.submit(_process_clip, mot_r, cs, metadata_root, frames_root): (mot_r, cs)
                for mot_r, cs in tasks
            }
            for i, fut in enumerate(as_completed(futs), 1):
                rows, status = fut.result()
                key = status.split(":", 1)[0]
                counts[key] = counts.get(key, 0) + 1
                if rows:
                    total_rows += len(rows)
                    w.writerows(rows)
                if i % 100 == 0 or i == len(tasks):
                    print(f"[{i}/{len(tasks)}]  rows_so_far={total_rows}  "
                          f"elapsed={time.time()-t0:.1f}s", flush=True)

    print("STATUS COUNTS:")
    for k, v in sorted(counts.items()):
        print(f"  {k:>18} = {v}")
    print(f"wrote {total_rows} crossing rows to {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
