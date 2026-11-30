"""Background-model detector + ByteTrack: the CFC22 detect-then-track pipeline with the
Bayesian per-pixel fish-probability frames in place of a trained detector. Nothing is
trained; the only free parameter is the detection score threshold, tuned exactly like
the CountGD + ByteTrack baseline (per camera, on the 150 CVe-574 tuning clips).

DETECTIONS. Each sampled frame of bayes_mp4/<cam>/<stem>_bayes.mp4 (BGR channels =
mid-term, instant and short-term P(fish) from models/classical_detector/
bayesian_temporal.py, np.dstack((fpi_mid, fpi_instant, fpi_short))) is reduced to
p = max over the three channels. Pixels with p > --p-bin form 8-connected components;
each component of at least --min-area-m2 (converted with the clip's pixel_meter_size,
floor --min-area-px) is one detection: box = its bounding box, score = its mean p.
Frames are sampled at ~3 fps exactly as the CountGD pass does (stride =
round(frame_rate / 3), run_countvid.prepare_clip), so baselines/countvid/track_dets.py
applies the same ByteTrack recipe (max_age 20 / min_hits 5 on sampled frames,
min_length 0.3 m, flood cap 100 boxes/frame) and tune_threshold.py / score.py the same
tuning protocol.

OUTPUT. results/baselines/blob_track/blob_dets/<stem>.npz in the CountGD dets schema
(run_countvid.dump_dets: sample / boxes xyxy px / scores / native / W H fps stride
n_native floor), so the rest of the chain is

    python baselines/countvid/track_dets.py --name blob_track --variant blob \
        --out-name blob_bytetrack --roles calib,test \
        --thresholds 0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.98
    python baselines/countvid/tune_threshold.py --name blob_bytetrack --set blob=cve574:blob --only
    python baselines/countvid/score.py --name blob_bytetrack --set blob=cve574:blob --only

(worklists/blob.tsv is a copy of worklists/cve.tsv: the 150 CVe-574 tuning clips + the
597 test clips). Run in the fisheye-conda env (cv2 + numpy, no GPU):

    python baselines/blob_track/make_blob_dets.py --roles calib,test --workers 8
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

cv2.setNumThreads(1)       # one thread per worker process: 24 workers x OpenCV's default = load 350+ on 32 cores

HERE = Path(__file__).resolve().parent
WORKLIST = HERE.parent / "countvid" / "worklists" / "cve.tsv"
OUT_DIR = C.RESULTS_DIR / "blob_track" / "blob_dets"
TARGET_FPS = 3.0           # run_countvid.py --target-fps default


def detect_frame(frame_bgr: np.ndarray, p_bin: float, min_area_px: int) -> tuple[list, list]:
    """Boxes (xyxy px) and scores (mean P(fish)) of the components of p > p_bin."""
    p = frame_bgr.max(axis=2)                         # uint8, max over the three P(fish) channels
    mask = (p > int(round(p_bin * 255))).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return [], []
    sums = np.bincount(lab.ravel(), weights=p.ravel(), minlength=n)
    boxes, scores = [], []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < min_area_px:
            continue
        boxes.append([x, y, x + w, y + h])
        scores.append(sums[k] / (255.0 * area))
    return boxes, scores


def process_clip(row: dict, pixel_meter_size: float, out: Path, p_bin: float,
                 min_area_m2: float, min_area_px: int) -> tuple[str, str, float]:
    t0 = time.time()
    try:
        mp4 = C.mp4_path({"camera": row["camera"], "stem": row["stem"]}, "bayes")
        fps = float(row["frame_rate"])
        stride = max(1, int(round(fps / TARGET_FPS)))
        min_px = max(min_area_px, int(round(min_area_m2 / (pixel_meter_size ** 2))))
        cap = cv2.VideoCapture(str(mp4))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {mp4}")
        native, fi, bx, sc = [], [], [], []
        n, W, H = 0, 0, 0
        while True:
            if n % stride:
                if not cap.grab():           # skipped frame: decode without colour conversion
                    break
                n += 1
                continue
            ok, fr = cap.read()
            if not ok:
                break
            k = len(native)
            native.append(n)
            H, W = fr.shape[:2]
            b, s = detect_frame(fr, p_bin, min_px)
            if s:
                fi.append(np.full(len(s), k, np.int32))
                bx.append(np.asarray(b, np.float32))
                sc.append(np.asarray(s, np.float32))
            n += 1
        cap.release()
        if not native:
            raise RuntimeError(f"no frames in {mp4}")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            sample=np.concatenate(fi) if fi else np.zeros(0, np.int32),
            boxes=(np.concatenate(bx) if bx else np.zeros((0, 4), np.float32)).astype(np.float16),
            scores=np.concatenate(sc) if sc else np.zeros(0, np.float32),
            native=np.asarray(native, np.int32),
            W=W, H=H, fps=fps, stride=stride, n_native=n, floor=p_bin,
            p_bin=p_bin, min_area_px=min_px, pixel_meter_size=pixel_meter_size)
        tmp.rename(out)
        n_det = int(sum(len(s) for s in sc))
        return row["stem"], f"ok {len(native)} frames {n_det / max(len(native), 1):.1f} boxes/frame", time.time() - t0
    except Exception as e:  # noqa: BLE001
        return row["stem"], f"FAIL {type(e).__name__}: {e}", time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roles", default="calib,test", help="comma list of worklist roles")
    ap.add_argument("--p-bin", type=float, default=0.2, help="P(fish) above which a pixel is foreground")
    ap.add_argument("--min-area-m2", type=float, default=0.004,
                    help="smallest component kept, in m^2 (0.004 = a 0.2 m x 0.02 m sliver)")
    ap.add_argument("--min-area-px", type=int, default=4, help="floor on the pixel-area threshold")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stems", default="", help="comma list; only these stems")
    args = ap.parse_args()

    C.require_mount()
    roles = {r for r in args.roles.split(",") if r}
    only = {s for s in args.stems.split(",") if s}
    with WORKLIST.open() as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t")
                if (not roles or roles & set(r["roles"].split(","))) and (not only or r["stem"] in only)]
    records = C.load_records()
    todo = []
    for r in rows:
        out = OUT_DIR / f"{r['stem']}.npz"
        if out.exists():
            continue
        rec = records.get(r["stem"])
        if rec is None:
            print(f"no record for {r['stem']}", flush=True)
            continue
        todo.append((r, float(rec["pixel_meter_size"]), out))
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows)} clips in roles {sorted(roles)}, {len(todo)} to detect -> {OUT_DIR}", flush=True)
    if not todo:
        return 0
    n_fail = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process_clip, r, pms, out, args.p_bin, args.min_area_m2, args.min_area_px)
                for r, pms, out in todo]
        for i, f in enumerate(as_completed(futs), 1):
            stem, status, dt = f.result()
            if not status.startswith("ok"):
                n_fail += 1
            if not status.startswith("ok") or i % 25 == 0 or i == len(futs) or i <= 3:
                print(f"[{i}/{len(futs)}] {stem} {status} {dt:.0f}s", flush=True)
    print(f"done, {n_fail} failures", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
