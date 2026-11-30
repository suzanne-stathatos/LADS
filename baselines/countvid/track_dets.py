"""CountGD boxes -> the paper's own tracker and crossing rule: the detect-then-track pipeline
(fisheye: ByteTrack, CFC26 recipe) with CountVid's image counter in place of the YOLO detector.

Reads the stage-1 detections run_countvid.py saves (<results>/<name>/<variant>_dets/<stem>.npz:
pixel xyxy boxes + scores on the ~3 fps sampled frames) and, per threshold, runs
fisheye.track.tracker.run_tracker with the CFC26 settings baselines/box_pipeline/infer.py / baselines/box_pipeline/cfc26_infer_count.py
use (ByteTrack, max_age 20, min_hits 5, iou 0.001, tracks shorter than 0.3 m dropped) and
fisheye.count.counter.Count (a track is a crossing when its first and last x-centre are on
opposite sides of the centre line). ByteTrack's two tiers: high = score >= thr, low =
thr - low_delta <= score < thr (not everything above the dump floor: on the far cameras that
band is hundreds of speckle boxes a frame). Frames are the SAMPLED frames, so max_age / min_hits
are in units of ~1/3 s rather than the native 1/8 s the YOLO pipeline runs at.

Output per clip: <results>/<out_name>/<variant>_t<thr>/clips/<stem>.json in run_countvid.py's
schema (pred_up / pred_dn / status / n_native / boxes_per_frame / tracks), so
tune_threshold.py --name <out_name> and score.py --name <out_name> work unchanged. No
"flooded" above --max-boxes-per-frame (default 100; CountVid: 30): hundreds of live tracks a frame
make the association take hours per clip, and such a threshold is no operating point anyway.

  python baselines/countvid/track_dets.py \\
      --variant cve --thresholds 0.5,0.97,0.98,0.99,0.995,0.998,0.999 --workers 12
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_SCRATCH

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "fisheye"))
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402


def thr_tag(thr: float) -> str:
    return C.thr_tag(thr)


def load_worklist(variant: str) -> dict[str, dict]:
    rows = {}
    with (HERE / "worklists" / f"{variant}.tsv").open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows[r["stem"]] = r
    return rows


def track_clip(npz_path: str, row: dict, thresholds: list[float], low_delta: float,
               max_age: int, min_hits: int, iou: float, min_length: float,
               out_dirs: dict[float, str], pixel_meter_size: float,
               max_boxes_per_frame: float = 100.0, low_ratio: float | None = None) -> tuple[str, str, float]:
    """One clip at every threshold whose JSON is missing. Returns (stem, status, seconds)."""
    t0 = time.time()
    try:
        from fisheye.configs.inference import TrackerConfig
        from fisheye.count.counter import Count
        from fisheye.format import tracker_output_to_dict_rows
        from fisheye.track.tracker import run_tracker
        import structlog
        structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(40))   # errors only

        z = np.load(npz_path)
        sample, boxes, scores = z["sample"], z["boxes"].astype(np.float32), z["scores"].astype(np.float32)
        native = z["native"]
        W, H, n_native = float(z["W"]), float(z["H"]), int(z["n_native"])
        n_sampled = len(native)
        order = np.argsort(sample, kind="stable")
        sample, boxes, scores = sample[order], boxes[order], scores[order]
        norm = boxes / np.array([W, H, W, H], np.float32)
        up_left = str(row["upstream_is_left"]) in ("1", "True", "true")
        im_w, im_h = W * pixel_meter_size, H * pixel_meter_size
        cfg = TrackerConfig(max_age=max_age, min_hits=min_hits, iou_threshold=iou)
        counter = Count()
        for thr in thresholds:
            out = Path(out_dirs[thr]) / f"{row['stem']}.json"
            if out.exists():
                continue
            hi_m = scores >= thr
            lo_thr = thr * low_ratio if low_ratio is not None else thr - low_delta   # SAM 3: TRACE 0.0096 / 0.0145
            lo_m = (scores >= lo_thr) & ~hi_m
            bpf = float(hi_m.sum()) / max(n_sampled, 1)
            if max_boxes_per_frame > 0 and bpf > max_boxes_per_frame:
                # CountVid's rule, with a higher cap: association over hundreds of live tracks per
                # frame takes hours per clip, and such a threshold is no operating point anyway.
                res = {"stem": row["stem"], "camera": row["camera"], "status": "flooded",
                       "conf_thresh": thr, "frame_rate": float(z["fps"]), "stride": int(z["stride"]),
                       "n_native": n_native, "n_sampled": n_sampled, "W": int(W), "H": int(H),
                       "boxes_per_frame": {"mean": bpf}, "upstream_is_left": up_left,
                       "pred_up": None, "pred_dn": None, "n_tracks": 0, "t_track_s": 0.0,
                       "settings": {"max_boxes_per_frame": max_boxes_per_frame}}
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(f".{out.name}.tmp")
                tmp.write_text(json.dumps(res))
                tmp.rename(out)
                continue
            low_preds, high_preds = {}, {}
            for k in range(n_sampled):
                low_preds[k] = None
                high_preds[k] = None
            # split per sampled frame
            for mask, store in ((lo_m, low_preds), (hi_m, high_preds)):
                idx = np.nonzero(mask)[0]
                if len(idx) == 0:
                    continue
                frames = sample[idx]
                starts = np.searchsorted(frames, np.unique(frames))
                for f, s0 in zip(np.unique(frames), starts):
                    s1 = s0 + int((frames == f).sum())
                    sel = idx[s0:s1]
                    store[int(f)] = np.concatenate([norm[sel], scores[sel, None]], axis=1)
            t1 = time.time()
            output = run_tracker(low_preds, high_preds, im_w, im_h, cfg, min_length=min_length)
            rows = tracker_output_to_dict_rows(asdict(output))
            (left, right), crossings = counter.count(rows)
            up, dn = (left, right) if up_left else (right, left)
            tracks = []
            if crossings:
                for side in ("left", "right"):
                    for tid, frame, bbox in crossings[side]:
                        tracks.append({"id": int(tid), "dir": side,
                                       "frame": int(native[min(int(frame), n_sampled - 1)]),
                                       "x_center": float(bbox[0])})
            n_ids = len({r["id"] for r in rows})
            res = {"stem": row["stem"], "camera": row["camera"], "variant": row.get("variant", ""),
                   "status": "ok", "conf_thresh": thr, "low_delta": low_delta, "low_thresh": float(lo_thr),
                   "frame_rate": float(z["fps"]), "stride": int(z["stride"]),
                   "n_native": n_native, "n_sampled": n_sampled, "W": int(W), "H": int(H),
                   "boxes_per_frame": {"mean": bpf, "max": int(np.bincount(sample[hi_m], minlength=n_sampled).max()) if hi_m.any() else 0},
                   "upstream_is_left": up_left, "leftward": int(left), "rightward": int(right),
                   "pred_up": int(up), "pred_dn": int(dn), "n_detections": int(hi_m.sum()),
                   "n_tracks": int(n_ids), "crossings": tracks,
                   "settings": {"tracker": "fisheye ByteTrack", "max_age": max_age, "min_hits": min_hits,
                                "iou_threshold": iou, "min_length_m": min_length,
                                "frames": "sampled (~3 fps)"},
                   "t_track_s": time.time() - t1}
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.name}.tmp")
            tmp.write_text(json.dumps(res))
            tmp.rename(out)
        return row["stem"], "ok", time.time() - t0
    except Exception as e:  # noqa: BLE001
        import traceback
        return row["stem"], "FAIL " + traceback.format_exc(limit=3).replace("\n", " | "), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="countvid", help="results/baselines/<name>/<variant>_dets/ to read")
    ap.add_argument("--dets-root", type=Path, default=None,
                    help="directory holding <variant>_dets/ (default results/baselines/<name>); the local "
                         f"A6000 detection pass writes to {LADS_SCRATCH}/countvid_local")
    ap.add_argument("--out-name", default="countvid_bytetrack", help="results/baselines/<out_name>/ to write")
    ap.add_argument("--variant", required=True, choices=["cve", "adfg", "text", "sam3", "blob"])
    ap.add_argument("--thresholds", required=True, help="comma list of CountGD score thresholds")
    ap.add_argument("--low-delta", type=float, default=0.05,
                    help="ByteTrack low tier = [thr - low_delta, thr); 0 disables the low tier")
    ap.add_argument("--low-ratio", type=float, default=None,
                    help="ByteTrack low tier = [thr * low_ratio, thr) instead of --low-delta "
                         "(SAM 3 dets: 0.0096 / 0.0145 = 0.662, the TRACE gates)")
    ap.add_argument("--max-age", type=int, default=20, help="CFC26 recipe (sampled frames here)")
    ap.add_argument("--min-hits", type=int, default=5, help="CFC26 recipe (sampled frames here)")
    ap.add_argument("--iou", type=float, default=0.001)
    ap.add_argument("--min-length", type=float, default=0.3, help="metres; fisheye TargetSizeConfig")
    ap.add_argument("--max-boxes-per-frame", type=float, default=100.0,
                    help="mean high-tier boxes/frame above which a threshold is 'flooded' for that clip "
                         "and not tracked (CountVid uses 30); 0 disables")
    ap.add_argument("--out-tag", default=None,
                    help="output dir name override (single threshold only), e.g. 'text' so the "
                         "zero-shot variant at its default 0.23 lands where score.py reads text_raw")
    ap.add_argument("--roles", default="", help="comma list; only worklist rows with one of these roles")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    thresholds = [float(t) for t in args.thresholds.split(",")]
    dets_dir = (args.dets_root or (C.RESULTS_DIR / args.name)) / f"{args.variant}_dets"
    if args.out_tag:
        if len(thresholds) != 1:
            raise SystemExit("--out-tag needs exactly one threshold")
        out_dirs = {thresholds[0]: str(C.RESULTS_DIR / args.out_name / args.out_tag / "clips")}
    else:
        out_dirs = {t: str(C.RESULTS_DIR / args.out_name / f"{args.variant}_t{thr_tag(t)}" / "clips") for t in thresholds}
    wl = load_worklist(args.variant)
    roles = {r for r in args.roles.split(",") if r}
    records = C.load_records()
    todo = []
    for stem, row in wl.items():
        if roles and not (roles & set(row["roles"].split(","))):
            continue
        p = dets_dir / f"{stem}.npz"
        if not p.exists():
            continue
        if all((Path(d) / f"{stem}.json").exists() for d in out_dirs.values()):
            continue
        rec = records.get(stem)
        if rec is None:
            print(f"no record for {stem}", flush=True)
            continue
        todo.append((str(p), row, float(rec["pixel_meter_size"])))
    if args.limit:
        todo = todo[:args.limit]
    n_dets = len(list(dets_dir.glob("*.npz"))) if dets_dir.is_dir() else 0
    print(f"{args.variant}: {n_dets} dets files, {len(todo)} clips to track at {thresholds}", flush=True)
    if not todo:
        return 0
    n_fail = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(track_clip, p, row, thresholds, args.low_delta, args.max_age, args.min_hits,
                          args.iou, args.min_length, out_dirs, pms, args.max_boxes_per_frame,
                          low_ratio=args.low_ratio)
                for p, row, pms in todo]
        for i, f in enumerate(as_completed(futs), 1):
            stem, status, dt = f.result()
            if status != "ok":
                n_fail += 1
            if status != "ok" or i % 25 == 0 or i == len(futs):
                print(f"[{i}/{len(futs)}] {stem} {status[:160]} {dt:.0f}s", flush=True)
    print(f"done, {n_fail} failures", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
