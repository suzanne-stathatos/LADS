"""Van Brunt et al. 2025 echograms ("Counting Fish with Temporal Representations of
Sonar Video", arXiv 2502.05129, Sec. 3.1), built from the RAW mp4 of each clip.

Per clip:
  mean   = mean frame over the whole file
  d      = frame - mean                      (uint8 intensity units, 0..255)
  mask0  = d > a0                            step 1
  comps  = connected components of mask0 with area > size_thresh * range_scale(row)
                                             step 2 ("larger than a size threshold
                                             scaled by range")
  mask   = (d > a1) inside comps, (d > a2) outside   step 3, a0 < a1 < a2
  clean  = clip(d, 0) * mask
  I[t,r] = max over beams of clean[r, :]     echogram intensity (range x time)
  L[t,r] = argmax beam / (n_beams - 1)       "second channel stores the lateral
                                              position of that maximum", 0 where I == 0

Defaults are the paper's best row of Table 2 (a0/a1/a2/size = 20/40/60/100 -> 23.0%
KL-val nMAE). The paper orients every clip so right-moving = upstream; we flip the beam
axis on clips whose upstream is image-left, so L increases along the upstream direction
on every clip and the model's two outputs are (up, dn) directly.

UNVERIFIED in the paper and chosen here: the range scaling of the size threshold
(linear in range / y_meter_stop: beams spread with range, so noise blobs grow), and
that the cleaned value is the background-subtracted d rather than the raw pixel.

Output: <out>/<camera>/<stem>.npy, uint8 (T, H, 2) = [I, L*255], time-major so a
200-frame window is one contiguous mmap slice. Resumable; parallel over clips.

    python baselines/vanbrunt_echogram/make_echograms.py --trainsets cve574 adfg11k --workers 12
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

DEFAULT_OUT = C.DATA_ROOT / "echograms_vanbrunt"


def build_echogram(mp4: Path, y0_m: float, y1_m: float, flip_beams: bool,
                   a0: float, a1: float, a2: float, size_thresh: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {mp4}")
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames in {mp4}")
    raw = np.stack(frames)                                  # (T, H, W) uint8
    del frames
    T, H, W = raw.shape
    mean = np.zeros((H, W), np.float64)
    for f in raw:
        mean += f
    mean = (mean / T).astype(np.float32)

    # range of each image row (row 0 = y_meter_start edge, as in the kymographs)
    rng = y0_m + (y1_m - y0_m) * (np.arange(H) + 0.5) / H
    row_scale = rng / max(y1_m, 1e-6)                        # (0, 1]

    out = np.zeros((T, H, 2), np.uint8)
    beam_pos = np.linspace(0.0, 1.0, W, dtype=np.float32)
    if flip_beams:
        beam_pos = beam_pos[::-1].copy()
    for t in range(T):
        d = raw[t].astype(np.float32) - mean
        m0 = (d > a0).astype(np.uint8)
        keep = np.zeros((H, W), bool)
        if m0.any():
            n, lab, stats, cent = cv2.connectedComponentsWithStats(m0, connectivity=8)
            if n > 1:
                cy = np.clip(cent[1:, 1].astype(int), 0, H - 1)
                ok = stats[1:, cv2.CC_STAT_AREA] > size_thresh * row_scale[cy]
                good = np.zeros(n, bool)
                good[1:] = ok
                keep = good[lab]
        mask = np.where(keep, d > a1, d > a2)
        clean = np.where(mask, np.clip(d, 0, 255), 0.0)
        am = clean.argmax(axis=1)                            # (H,)
        inten = clean[np.arange(H), am]
        out[t, :, 0] = np.clip(inten, 0, 255).astype(np.uint8)
        out[t, :, 1] = np.where(inten > 0, beam_pos[am] * 255.0, 0).astype(np.uint8)
    return out


def _job(stem: str, rec: dict, out_path: str, params: dict) -> tuple[str, str, float]:
    t0 = time.time()
    try:
        eg = build_echogram(C.mp4_path(rec, "raw"), float(rec["y_meter_start"]),
                            float(rec["y_meter_stop"]),
                            flip_beams=C.upstream_is_left(rec), **params)
        tmp = Path(out_path + ".tmp.npy")
        np.save(tmp, eg)
        tmp.rename(out_path)
        return stem, "ok", time.time() - t0
    except Exception:
        return stem, "FAIL " + traceback.format_exc(limit=2).replace("\n", " | "), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trainsets", nargs="+", default=list(C.TRAINSETS), choices=list(C.TRAINSETS))
    ap.add_argument("--buckets", nargs="+", default=list(C.BUCKETS))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--a0", type=float, default=20)
    ap.add_argument("--a1", type=float, default=40)
    ap.add_argument("--a2", type=float, default=60)
    ap.add_argument("--size-thresh", type=float, default=100)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    args = ap.parse_args()
    C.require_mount()
    recs = C.load_records()
    stems = []
    for name in args.trainsets:
        ts = C.load_trainset(name)
        for b in args.buckets:
            stems += ts.buckets[b]
    stems = sorted(set(stems))
    todo = [s for s in stems if not (args.out / recs[s]["camera"] / f"{s}.npy").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(stems)} clips, {len(todo)} to build -> {args.out}", flush=True)
    params = dict(a0=args.a0, a1=args.a1, a2=args.a2, size_thresh=args.size_thresh)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "params.json").write_text(json.dumps(params, indent=2))
    for cam in {recs[s]["camera"] for s in todo}:
        (args.out / cam).mkdir(parents=True, exist_ok=True)
    n_fail = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_job, s, recs[s], str(args.out / recs[s]["camera"] / f"{s}.npy"), params)
                for s in todo]
        for i, f in enumerate(as_completed(futs), 1):
            stem, status, dt = f.result()
            if status != "ok":
                n_fail += 1
                print(f"[{i}/{len(todo)}] {stem} {status}", flush=True)
            elif i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {stem} {dt:.1f}s", flush=True)
    print(f"done, {n_fail} failures")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
