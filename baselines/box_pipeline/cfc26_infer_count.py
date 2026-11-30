#!/usr/bin/env python3
"""Detect-then-track-to-count on the CFC26 Kenai TEST split (247 clips).

This is the in-domain diagonal for the detect-then-track row: the same
CFC26-kenai-trained YOLO checkpoint that row 6c runs on LAD, run instead on
CFC26's own held-out test clips. 6c-cross-year minus this = the cost of the
year shift for the box model, exactly as 6b minus 6d gives it for the counter.

Mirrors baselines/box_pipeline/infer.py so the two are comparable: the same fisheye
ObjectDetectionPipeline, the same run_tracker, the same Count() line-crossing.
What differs is only where the frames and ARIS metadata come from.

NOTE this cannot be done with detect_yolo.py: its yolo_to_mot() assigns
track_id = i+1 PER FRAME, i.e. detection indices, not identities. Counting
line-crossings over that would score every detection as a separate fish.

Counting rule matches the ground truth by construction. crossings.csv (the
labels the counter was trained and scored on) is built by
setup/build_cfc26_crossings_csv.py as: one crossing per MOT track whose
x_center crosses the frame x-midline, ltr/rtl mapped to up/dn by camera. This
script applies the identical midline rule to the tracker's output, so the two
numbers differ in the model and nothing else.

Usage:
    python baselines/box_pipeline/cfc26_infer_count.py --checkpoint yolo_train/<run>/weights/best.pt \\
        --output inference_results/cfc26kenai_2ep_seed1_on_CFC26test
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import CFC26_DATA

import argparse
import copy
import json
import logging
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch as _torch
_orig_torch_load = _torch.load
def _torch_load_full(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
_torch.load = _torch_load_full

from fisheye.configs import ObjectDetectionConfig, get_detector_config
from fisheye.configs.datasets import ImageDatasetConfig
from fisheye.configs.inference import TrackerConfig
from fisheye.detect.factory import DETECTOR_CLASS_REGISTRY
from fisheye.enums import DetectorType
from fisheye.export import MOTExporter
from fisheye.format import tracker_output_to_dict_rows, dict_rows_to_mot_format
from fisheye.pipelines import ObjectDetectionPipeline
from fisheye.track.tracker import run_tracker

CFC26 = Path(f"{CFC26_DATA}")
GROUPS = ("kenai-channel", "kenai-leftbank", "kenai-rightbank")
STRATA = (1, 2, 3)

LAD_CAM_RE = re.compile(r"_(Channel|LeftFar|LeftNear|RightFar|RightNear)_")
STRATUM_RE = re.compile(r"_Stratum(\d)_")
SOURCE_STEM_RE = re.compile(r"_([A-Z]{2})_(\d{4}-\d{2}-\d{2})_(\d{6})_(\d+)_(\d+)$")

# Same convention as scripts/cfc26_records.py: which horizontal direction is
# upstream for each Kenai camera bank.
CAM_UPSTREAM = {"Channel": "right", "LeftFar": "right", "LeftNear": "right",
                "RightFar": "left", "RightNear": "left"}
GROUP_OF = {"Channel": "kenai-channel",
            "LeftFar": "kenai-leftbank", "LeftNear": "kenai-leftbank",
            "RightFar": "kenai-rightbank", "RightNear": "kenai-rightbank"}

DEVICE = "cuda:0"
BATCH_SIZE = 16
NUM_WORKERS = 6
TRACKER_MAX_AGE = 20
TRACKER_MIN_HITS = 5
TRACKER_IOU_THRESHOLD = 0.001

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


def parse_stem(stem: str):
    cam = LAD_CAM_RE.search(stem)
    st = STRATUM_RE.search(stem)
    src = SOURCE_STEM_RE.search(stem)
    if not (cam and st and src):
        return None
    prefix, date, hhmmss, _a, _b = src.groups()
    return cam.group(1), f"{prefix}_{date}_{hhmmss}", int(st.group(1))


def split_stems(which: str = "test") -> list[str]:
    """Clip stems for a CFC26 kenai split. `val` gives the 221 clips the YOLO
    checkpoint was SELECTED on (by mAP) — counting them is not a held-out
    number, but it is the val-side qualitative view the counter runs already
    have via val_scatter.png."""
    out = []
    for g in GROUPS:
        for s in STRATA:
            p = CFC26 / "splits" / f"{g}-stratum{s}" / f"{which}.txt"
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("._"):
                    continue
                out.append(line[:-5] if line.endswith(".json") else line)
    return sorted(set(out))


def meta_shim(meta_path: Path, shim_dir: Path, n_frames: int) -> Path:
    """CFC26 metadata is near-native ARIS, so this mostly passes fields through —
    unlike baselines/box_pipeline/infer.py's shim, which has to derive sampleperiod because LAD's
    aris_jsons lack it. Only the handful of fields ARISMetadata requires are set,
    with the same non-zero guards so calculate_unwarped_points cannot divide by
    zero and cascade into float .iloc indices."""
    m = json.loads(meta_path.read_text())
    xdim, ydim = int(m["xdim"]), int(m["ydim"])
    soundspeed = float(m.get("soundspeed") or 1500.0)
    spb = int(m.get("samplesperbeam") or m.get("samples_per_beam") or 0)
    sp = m.get("sampleperiod") or m.get("sample_period")
    if not sp:
        wl = float(m.get("window_length") or 0.0)
        sp = (2.0 * wl / (spb * 1e-6 * soundspeed)) if (spb > 0 and wl > 0) else 10.0
    shim = {
        "xdim": xdim, "ydim": ydim,
        "image_meter_width": float(m["x_meter_stop"]) - float(m["x_meter_start"]),
        "image_meter_height": float(m["y_meter_stop"]) - float(m["y_meter_start"]),
        "pixel_meter_size": float(m["pixel_meter_size"]),
        "x_meter_start": float(m["x_meter_start"]), "x_meter_stop": float(m["x_meter_stop"]),
        "y_meter_start": float(m["y_meter_start"]), "y_meter_stop": float(m["y_meter_stop"]),
        "sampleperiod": float(sp), "soundspeed": soundspeed,
        "windowstart": float(m.get("windowstart") or m.get("WinStart") or 0.0),
        "samplesperbeam": spb,
        "BeamCount": int(m.get("BeamCount") or m.get("num_beams") or 0),
        "thesystemtype": int(m.get("thesystemtype") or 0),
        "numframes": int(n_frames),
        "largelens": int(m.get("largelens") or 0),
        "unwarped_shape": [ydim, xdim],
        "beam_width_data": None,
    }
    out = shim_dir / (meta_path.stem + ".shim.json")
    out.write_text(json.dumps(shim))
    return out


def count_midline(mot_rows, img_w: float, upstream: str) -> tuple[int, int]:
    """One crossing per track whose x_center crosses the frame x-midline.

    Deliberately re-implements the GT rule from build_cfc26_crossings_csv.py
    rather than calling fisheye's Count(), whose crossing definition is its own.
    Scoring predictions under a different rule than the labels would put the
    method difference and a definition difference into the same number.
    """
    # dict_rows_to_mot_format returns DICTS keyed
    # frame,id,bb_left,bb_top,bb_width,bb_height,conf,x,y,z — not tuples.
    by_track = defaultdict(list)
    for r in mot_rows:
        tid = int(r["id"])
        cx = float(r["bb_left"]) + float(r["bb_width"]) / 2.0
        by_track[tid].append((int(r["frame"]), cx))
    mid = img_w / 2.0
    up = dn = 0
    for tid, pts in by_track.items():
        pts.sort()
        xs = [p[1] for p in pts]
        if len(xs) < 2:
            continue
        first_side = xs[0] < mid
        for x in xs[1:]:
            side = x < mid
            if side != first_side:
                direction = "ltr" if first_side else "rtl"   # started left -> moved right
                if upstream == "right":
                    up += (direction == "ltr"); dn += (direction == "rtl")
                else:
                    up += (direction == "rtl"); dn += (direction == "ltr")
                break
    return int(up), int(dn)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N clips (smoke test)")
    ap.add_argument("--split", default="test", choices=("test", "val"),
                    help="which CFC26 kenai split to run on")
    args = ap.parse_args()

    stems = split_stems(args.split)
    if args.limit:
        stems = stems[:args.limit]
    log.info("CFC26 kenai %s clips: %d", args.split.upper(), len(stems))

    cfg = get_detector_config(DetectorType.YOLOv5, weights=str(args.checkpoint), device=DEVICE)
    detector = DETECTOR_CLASS_REGISTRY[DetectorType.YOLOv5](cfg)
    pipe = ObjectDetectionPipeline(
        model=detector,
        config=ObjectDetectionConfig(model=cfg, apply_nms_batchwise=True,
                                     apply_length_estimates_batchwise=False))

    shim_dir = Path(tempfile.mkdtemp(prefix="cfc26_meta_shim_"))
    args.output.mkdir(parents=True, exist_ok=True)
    rows_out = []
    ok = skipped = failed = 0
    t0 = time.time()

    for i, stem in enumerate(stems, 1):
        parsed = parse_stem(stem)
        if parsed is None:
            log.warning("[SKIP] unparseable stem %s", stem); skipped += 1; continue
        cam, source, stratum = parsed
        group = GROUP_OF[cam]
        frames = CFC26 / "frames/3_channel" / group / stem
        meta = CFC26 / "metadata_jsons" / f"{group}-stratum{stratum}" / f"{source}.json"
        if not frames.is_dir() or not meta.is_file():
            log.warning("[SKIP] %s — frames=%s meta=%s", stem, frames.is_dir(), meta.is_file())
            skipped += 1
            continue

        n_frames = sum(1 for f in frames.iterdir()
                       if f.suffix.lower() in (".png", ".jpg", ".jpeg")
                       and not f.name.startswith("._"))
        try:
            shim = meta_shim(meta, shim_dir, n_frames)
            pipe.load_dataset(ImageDatasetConfig(image_folder=str(frames),
                                                 metadata_file=str(shim),
                                                 batch_size=BATCH_SIZE,
                                                 workers=NUM_WORKERS))
            low, high, _, _ = pipe()
            md = pipe.metadata
            tracks = run_tracker(low, high, md.image_meter_width, md.image_meter_height,
                                 TrackerConfig(max_age=TRACKER_MAX_AGE,
                                               min_hits=TRACKER_MIN_HITS,
                                               iou_threshold=TRACKER_IOU_THRESHOLD))
            formatted = tracker_output_to_dict_rows(asdict(tracks))
            mot = dict_rows_to_mot_format(copy.deepcopy(formatted), md.xdim, md.ydim)
            clip_dir = args.output / group / stem
            if clip_dir.exists():
                shutil.rmtree(clip_dir)
            clip_dir.mkdir(parents=True, exist_ok=True)
            MOTExporter(output_dir=str(clip_dir), filename=stem).export(mot)

            up, dn = count_midline(mot, float(md.xdim), CAM_UPSTREAM[cam])
            rows_out.append({"stem": stem, "camera": cam, "group": group,
                             "pred_up": up, "pred_dn": dn,
                             "n_frames": n_frames,
                             "n_tracks": len({int(r["id"]) for r in mot})})
            ok += 1
            if i % 20 == 0 or i == len(stems):
                log.info("[%d/%d] %s  up=%d dn=%d  (%.0fs elapsed)",
                         i, len(stems), stem[:44], up, dn, time.time() - t0)
        except Exception as e:
            log.exception("[FAIL] %s — %s", stem, e)
            failed += 1

    import csv as _csv
    pred_csv = args.output / "pred_counts.csv"
    with pred_csv.open("w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["stem", "camera", "group", "pred_up",
                                           "pred_dn", "n_frames", "n_tracks"])
        w.writeheader(); w.writerows(rows_out)

    log.info("done: ok=%d skipped=%d failed=%d in %.0fs", ok, skipped, failed, time.time() - t0)
    log.info("predictions -> %s", pred_csv)
    print(f"\nnext: python baselines/box_pipeline/cfc26_eval_count.py --pred {pred_csv}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
