"""Per-threshold counts from the CountGD xt detections (run_countgd_xt.py), in the clip
JSON layout tune_threshold.py / score.py read, so the CountGD + ByteTrack tuning
protocol applies unchanged (per-camera score threshold on the 150 CVe-574 tuning clips):

    python baselines/countgd_xt/count_xt.py
    python baselines/countvid/tune_threshold.py --name countgd_xt --only \
        --set xtdir=cve574:xtdir --set xtslope=cve574:xtslope
    python baselines/countvid/score.py --name countgd_xt --only \
        --set xtdir=cve574:xtdir --set xtslope=cve574:xtslope

Variants (results/baselines/countgd_xt/<variant>_t<thr>/clips/<stem>.json):
    xtdir    a box from the up exemplar set is an upstream fish, from the dn set a
             downstream fish (the two passes are counted independently)
    xtslope  the union of both passes after NMS (IoU >= --nms), each box's direction
             from its streak slope (+ = rightward in the frame) and the camera's
             upstream_is_left; boxes with no measurable slope are dropped
A box counts only in the tile whose exclusive region (the tile minus half the overlap on
each side) holds its centre column, so the overlap never counts a streak twice.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
WORKLIST = HERE.parent / "countvid" / "worklists" / "cve.tsv"
ROOT = C.RESULTS_DIR / "countgd_xt"
GRID = (0.23, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)


def exclusive(z: dict, boxes: np.ndarray, tiles: np.ndarray) -> np.ndarray:
    starts, tw, ov, T = z["starts"], int(z["tile_w"]), int(z["overlap"]), int(z["T"])
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    lo = starts[tiles] + ov / 2
    hi = starts[tiles] + tw - ov / 2
    lo = np.where(tiles == 0, -np.inf, lo)
    hi = np.where(tiles == len(starts) - 1, np.inf, hi)
    return (cx >= lo) & (cx < hi)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    order = np.argsort(-scores)
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx0 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx1 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx1 - xx0).clip(0) * (yy1 - yy0).clip(0)
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-6)
        order = rest[iou < thr]
    return np.asarray(keep, int)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets-dir", type=Path, default=ROOT / "xt_dets")
    ap.add_argument("--thresholds", default=",".join(str(t) for t in GRID))
    ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--force", action="store_true", help="rewrite existing clip JSONs")
    args = ap.parse_args()
    thrs = [float(t) for t in args.thresholds.split(",")]
    with WORKLIST.open() as fh:
        wl = {r["stem"]: r for r in csv.DictReader(fh, delimiter="\t")}
    n_written = 0
    for p in sorted(args.dets_dir.glob("*.npz")):
        stem = p.stem
        row = wl.get(stem)
        if row is None:
            continue
        up_left = str(row["upstream_is_left"]) in ("1", "True", "true")
        z = np.load(p)
        boxes, scores = z["boxes"].astype(np.float32), z["scores"].astype(np.float32)
        sets, tiles, slopes = z["set"], z["tile"], z["slope"]
        T = int(z["T"])
        own = exclusive(z, boxes, tiles) if len(boxes) else np.zeros(0, bool)
        for thr in thrs:
            keep = own & (scores >= thr)
            res = {}
            # xtdir
            res["xtdir"] = (int((keep & (sets == 0)).sum()), int((keep & (sets == 1)).sum()))
            # xtslope
            idx = np.nonzero(keep)[0]
            if len(idx):
                k = idx[nms(boxes[idx], scores[idx], args.nms)]
                right = int((slopes[k] > 0).sum())
                left = int((slopes[k] < 0).sum())
            else:
                right = left = 0
            res["xtslope"] = (left, right) if up_left else (right, left)
            for variant, (up, dn) in res.items():
                out = ROOT / f"{variant}_t{C.thr_tag(thr)}" / "clips" / f"{stem}.json"
                if out.exists() and not args.force:
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({
                    "stem": stem, "camera": row["camera"], "variant": variant, "status": "ok",
                    "conf_thresh": thr, "n_native": T, "frame_rate": float(row["frame_rate"]),
                    "upstream_is_left": up_left, "pred_up": up, "pred_dn": dn,
                    "n_boxes": int(keep.sum()), "n_tiles": int(len(z["starts"])),
                    "settings": {"tile": int(z["tile_w"]), "overlap": int(z["overlap"]),
                                 "floor": float(z["floor"]), "nms": args.nms}}))
                n_written += 1
    print(f"wrote {n_written} clip JSONs under {ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
