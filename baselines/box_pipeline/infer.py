#!/usr/bin/env python3
"""LAD analog of fisheye_infer.py.

Iterates val entries from a split JSON, runs fisheye detection + tracking
per clip on extracted-frame folders under <frames_root>/<Camera>/<clip>/,
writes MOT tracks + ADFG crossing files per clip.

Metadata is loaded from LAD aris_jsons and normalised to the
ARISMetadata schema the fisheye pipeline expects.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_REPO
import argparse
import copy
import json
import logging
import re
import shutil
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Optional

# torch.load weights_only shim (same as fisheye_infer.py) — yolov5==7.0.14
# calls torch.load() without weights_only; torch>=2.6 defaults it to True
# and refuses to unpickle DetectionModel.
import torch as _torch
_orig_torch_load = _torch.load
def _torch_load_full(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
_torch.load = _torch_load_full

from fisheye.configs import ObjectDetectionConfig, get_detector_config
from fisheye.configs.datasets import ARISMetadata, ImageDatasetConfig
from fisheye.configs.inference import TrackerConfig
from fisheye.count.counter import Count
from fisheye.detect.factory import DETECTOR_CLASS_REGISTRY
from fisheye.enums import DetectorType, ExportType
from fisheye.export import save_to_disk, MOTExporter
from fisheye.format import (
    tracker_output_to_dict_rows,
    dict_rows_to_mot_format,
    format_single_crossing,
)
from fisheye.pipelines import ObjectDetectionPipeline
from fisheye.track.tracker import run_tracker


# ── Defaults (override on CLI) ────────────────────────────────────────────────
DEFAULT_CHECKPOINT = Path(f"{LADS_REPO}/yolo_train/cfc22_raw_bs_l1_3_ch_20ep/weights/best.pt")
DEFAULT_OUTPUT_ROOT = Path(f"{LADS_REPO}/inference_results/cfc22_on_100LADval")
DEFAULT_FRAMES_ROOT = Path(f"{LADS_DATA}/raw_bs_l1")
DEFAULT_ARIS_JSONS = Path(f"{LADS_DATA}/aris_jsons")
DEFAULT_SPLIT = Path(f"{LADS_REPO}/data/splits/100train_100val.json")

DEVICE = "cuda:0"
DETECTOR_TYPE = DetectorType.YOLOv5
BATCH_SIZE = 16
NUM_WORKERS = 6

TRACKER_MAX_AGE = 20
TRACKER_MIN_HITS = 5
TRACKER_IOU_THRESHOLD = 0.001

# Kenai upstream direction differs by camera bank (left-bank sonars see fish
# going 'right' as upstream, right-bank see 'left'). Read per-clip from the
# aris_json; fall back to this map when the JSON reports 'unknown' (LeftNear
# is 'unknown' in the current data — inferred 'right' from same-bank LeftFar).
UPSTREAM_DIRECTION_FALLBACK = {
    "Channel": "right",
    "LeftFar": "right",
    "LeftNear": "right",
    "RightFar": "left",
    "RightNear": "left",
}
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _lad_aris_to_shim(lad_json_path: Path, shim_dir: Path,
                      num_frames_hint: int = 0) -> tuple[Path, str]:
    """Rewrite a LAD aris_json into an ARISMetadata-shaped JSON the fisheye
    ImageDataset._extract_metadata can consume. Returns (shim_path, upstream_dir).

    LAD aris_jsons lack image_meter_width/height, sampleperiod, soundspeed,
    BeamCount, thesystemtype, numframes, largelens, unwarped_shape, and
    beam_width_data. We derive the meter extents from x/y_meter_start/stop
    and supply neutral placeholders for fields the tracker's count logic
    doesn't consume. upstream_direction is returned separately since fisheye's
    Count/FC export takes it as a run-time arg, not via ARISMetadata.
    """
    m = json.loads(lad_json_path.read_text())
    upstream_dir = m.get("upstream_direction", "unknown")
    xdim = int(m["xdim"])
    ydim = int(m["ydim"])
    image_meter_width = float(m["x_meter_stop"]) - float(m["x_meter_start"])
    image_meter_height = float(m["y_meter_stop"]) - float(m["y_meter_start"])

    # Derive sampleperiod (µs) from range-window geometry:
    #   bin_length = sampleperiod · 1e-6 · soundspeed / 2
    #   window_length = samples_per_beam · bin_length
    # → sampleperiod = 2 · window_length / (samples_per_beam · 1e-6 · soundspeed)
    # Needed non-zero so fisheye/utils.py calculate_unwarped_points doesn't
    # divide by zero (which cascades to float indices in .iloc → TypeError).
    soundspeed = 1500.0  # freshwater Kenai; no soundspeed in LAD aris_json
    samples_per_beam = int(m.get("samples_per_beam", 0))
    window_length = float(m.get("window_length", 0.0))
    if samples_per_beam > 0 and window_length > 0:
        sampleperiod = 2.0 * window_length / (samples_per_beam * 1e-6 * soundspeed)
    else:
        sampleperiod = 10.0  # ARIS Explorer typical (µs) if we can't derive

    shim = {
        "xdim": xdim,
        "ydim": ydim,
        "image_meter_width": image_meter_width,
        "image_meter_height": image_meter_height,
        "pixel_meter_size": float(m["pixel_meter_size"]),
        "x_meter_start": float(m["x_meter_start"]),
        "x_meter_stop": float(m["x_meter_stop"]),
        "y_meter_start": float(m["y_meter_start"]),
        "y_meter_stop": float(m["y_meter_stop"]),
        "sampleperiod": sampleperiod,
        "soundspeed": soundspeed,
        "windowstart": float(m.get("window_start", 0.0)),
        "samplesperbeam": samples_per_beam,  # MUST be int (see above)
        "BeamCount": int(m.get("num_beams", 0)),
        "thesystemtype": 0,
        "numframes": int(num_frames_hint),
        "largelens": 0,
        "unwarped_shape": [ydim, xdim],
        "beam_width_data": None,
    }
    out = shim_dir / (lad_json_path.stem + ".shim.json")
    out.write_text(json.dumps(shim))
    return out, upstream_dir


def build_detector_pipeline(checkpoint: Path) -> ObjectDetectionPipeline:
    detector_cfg = get_detector_config(DETECTOR_TYPE, weights=str(checkpoint), device=DEVICE)
    detector = DETECTOR_CLASS_REGISTRY[DETECTOR_TYPE](detector_cfg)
    detection_config = ObjectDetectionConfig(
        model=detector_cfg,
        apply_nms_batchwise=True,
        apply_length_estimates_batchwise=False,
    )
    return ObjectDetectionPipeline(model=detector, config=detection_config)


def run_detection(detector_pipe: ObjectDetectionPipeline, clip_dir: Path, meta_file: Path):
    dataset_cfg = ImageDatasetConfig(
        image_folder=str(clip_dir),
        metadata_file=str(meta_file),
        batch_size=BATCH_SIZE,
        workers=NUM_WORKERS,
    )
    detector_pipe.load_dataset(dataset_cfg)
    low_preds, high_preds, _, _ = detector_pipe()
    return low_preds, high_preds, detector_pipe.metadata


def run_clip(clip_name: str, low_preds, high_preds, metadata: ARISMetadata,
             output_dir: Path, upstream_direction: str):
    output_dir.mkdir(parents=True, exist_ok=True)

    tracker_cfg = TrackerConfig(
        max_age=TRACKER_MAX_AGE,
        min_hits=TRACKER_MIN_HITS,
        iou_threshold=TRACKER_IOU_THRESHOLD,
    )

    tracker_output = run_tracker(
        low_preds,
        high_preds,
        metadata.image_meter_width,
        metadata.image_meter_height,
        tracker_cfg,
    )

    formatted_tracks = tracker_output_to_dict_rows(asdict(tracker_output))
    mot_tracks = dict_rows_to_mot_format(
        copy.deepcopy(formatted_tracks),
        metadata.xdim,
        metadata.ydim,
    )
    MOTExporter(output_dir=str(output_dir), filename=clip_name).export(mot_tracks)

    (left_count, right_count), crossing_frames = Count().count(formatted_tracks)

    if crossing_frames and (left_count or right_count):
        formatted_crossings = [
            format_single_crossing(clip_name, metadata, track_id, frame, bbox,
                                   upstream_direction, "left")
            for track_id, frame, bbox in crossing_frames["left"]
        ] + [
            format_single_crossing(clip_name, metadata, track_id, frame, bbox,
                                   upstream_direction, "right")
            for track_id, frame, bbox in crossing_frames["right"]
        ]
    else:
        logger.warning("no_counts: clip=%s", clip_name)
        formatted_crossings = [format_single_crossing(clip_name, metadata)]

    save_to_disk(
        [formatted_crossings],
        str(output_dir),
        export_types=[ExportType.FC],
        job_id="",
        distance_offset=0.0,
        upstream_direction=upstream_direction,
    )


def _find_aris_json(aris_jsons_root: Path, camera: str, stem: str) -> Optional[Path]:
    """Locate the LAD aris_json for a (camera, stem). LAD naming is
    'Kenai_<Camera>_<stem>_expertgt.json' (flat directory)."""
    exact = aris_jsons_root / f"Kenai_{camera}_{stem}_expertgt.json"
    if exact.exists():
        return exact
    # Fallback: glob for any file containing the stem (handles renames)
    hits = sorted(aris_jsons_root.glob(f"*{stem}*.json"))
    return hits[0] if hits else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--frames_root", type=Path, default=DEFAULT_FRAMES_ROOT)
    parser.add_argument("--aris_jsons", type=Path, default=DEFAULT_ARIS_JSONS)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--split_key", type=str, default="val",
                        choices=["train", "val", "test"])
    args = parser.parse_args()

    split = json.loads(args.split.read_text())
    entries = split[args.split_key]
    # Group by camera → matches fisheye's per-location output layout
    by_cam = defaultdict(list)
    for r in entries:
        by_cam[r["camera"]].append(r["video_file"])

    detector_pipe = build_detector_pipeline(args.checkpoint)

    shim_dir = Path(tempfile.mkdtemp(prefix="lad_meta_shim_"))
    logger.info("aris_json shims -> %s", shim_dir)

    t_start = time.time()
    ok, failed, skipped = 0, 0, 0

    for camera in sorted(by_cam):
        clip_stems = sorted({v.rsplit(".", 1)[0] for v in by_cam[camera]})
        print(f"\n=== {camera} ({len(clip_stems)} clips) ===")
        cam_out_dir = args.output / camera

        for stem in clip_stems:
            clip_dir = args.frames_root / camera / stem
            if not clip_dir.is_dir():
                logger.warning("[SKIP] %s/%s — frame dir not found: %s",
                               camera, stem, clip_dir)
                skipped += 1
                continue

            aris_json = _find_aris_json(args.aris_jsons, camera, stem)
            if aris_json is None:
                logger.warning("[SKIP] %s/%s — no aris_json under %s",
                               camera, stem, args.aris_jsons)
                skipped += 1
                continue

            n_frames_hint = sum(
                1 for f in clip_dir.iterdir()
                if f.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
            shim, upstream_dir = _lad_aris_to_shim(aris_json, shim_dir,
                                                    num_frames_hint=n_frames_hint)
            if upstream_dir not in ("left", "right"):
                fallback = UPSTREAM_DIRECTION_FALLBACK.get(camera)
                if fallback is None:
                    logger.warning("[SKIP] %s/%s — upstream_direction=%r and no fallback",
                                   camera, stem, upstream_dir)
                    skipped += 1
                    continue
                logger.warning("aris_json upstream_direction=%r for %s/%s; using fallback %r",
                               upstream_dir, camera, stem, fallback)
                upstream_dir = fallback

            out_clip_dir = cam_out_dir / stem
            if out_clip_dir.exists():
                shutil.rmtree(out_clip_dir)

            try:
                t0 = time.time()
                print(f"[RUN]  {camera}/{stem}")
                low_preds, high_preds, metadata = run_detection(detector_pipe, clip_dir, shim)
                run_clip(stem, low_preds, high_preds, metadata, out_clip_dir, upstream_dir)
                dt = time.time() - t0
                print(f"[OK]   {camera}/{stem}  ({dt:.1f}s)")
                ok += 1
            except Exception as e:
                logger.exception("[FAIL] %s/%s — %s", camera, stem, e)
                failed += 1

    dt_total = time.time() - t_start
    print("\n=== Inference complete ===")
    print(f"  OK:      {ok}")
    print(f"  Skipped: {skipped}")
    print(f"  Failed:  {failed}")
    print(f"  Total:   {dt_total:.1f}s ({dt_total/60:.1f}min)")


if __name__ == "__main__":
    main()
