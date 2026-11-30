"""Visual exemplars for CountVid, one set per (label source, camera), from TRAINING labels.

CountVid (count_in_videos.py) takes ONE exemplar image plus boxes on it
({"exemplars": [[x0, y0, 2.0, x1, y1, 3.0], ...]}, the gradio prompter format) and
uses them on every frame. Our labels are points, not boxes, so each exemplar box is
the bounding box of the bright blob at the labelled crossing:

    bg    = per-pixel median of the clip's frames t-30..t+30 (step 5)
    diff  = frame_t - bg  > --thresh
    blob  = the connected component nearest the labelled point (within --radius px)

Sources:
    cve  CVe clicks of the CVe-574 train clips: (frame, x, y) of the click
    adfg  ADFG marks of the ADFG-574 train clips: Frame# + range -> y (the count+xyt fit), x = the
         midline (the mark is made at the crossing); marks inside the reviewed prefix
         only (common.labelled_extent), where isolation can be checked. Used for
         BOTH ADFG-574 and ADFG-11k (ADFG-574's train clips are a subset of ADFG-11k's).

Only isolated labels (no other label within +-3 s) are used, so the blob is the
labelled fish. The top-k blobs by a size/shape score come from k different clips.
They are pasted into one frame-sized image: the first exemplar's own frame is the
base, and the other crops go into its rows farthest from that fish. The exemplar
image therefore has the same size, and gets the same resize, as the video frames.

    python baselines/countvid/make_exemplars.py            # both sources, all cameras
Writes baselines/countvid/exemplars/<source>/<camera>/{exemplar_image.png,exemplars.json,meta.json}
plus an overview.png per source for checking the boxes by eye.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

OUT = Path(__file__).resolve().parent / "exemplars"
SOURCE_SPEC = {"cve": ("cve574", "cve"), "adfg": ("adfg574", "adfg_extrap")}


def read_frames(mp4: Path, idxs: list[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(mp4))
    out = {}
    for i in sorted(set(idxs)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    cap.release()
    return out


def blob_box(mp4: Path, frame: int, x: float, y: float, thresh: float, radius: float,
             n_total: int):
    lo, hi = max(0, frame - 30), min(n_total - 1, frame + 30)
    idx = list(range(lo, hi + 1, 5)) + [frame]
    frs = read_frames(mp4, idx)
    if frame not in frs or len(frs) < 5:
        return None
    img = frs[frame]
    bg = np.median(np.stack([frs[i] for i in frs if i != frame]), axis=0)
    diff = img.astype(np.float32) - bg
    m = (diff > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    best, bd = None, radius
    for k in range(1, n):
        a = stats[k, cv2.CC_STAT_AREA]
        if a < 15:
            continue
        x0, y0, w, h = stats[k, :4]
        # distance from the point to the box (0 inside)
        dx = max(x0 - x, 0, x - (x0 + w)); dy = max(y0 - y, 0, y - (y0 + h))
        d = float(np.hypot(dx, dy))
        if d <= bd:
            best, bd = k, d
    if best is None:
        return None
    x0, y0, w, h, a = stats[best]
    contrast = float(diff[lab == best].mean())
    pad = 3
    box = [max(0, x0 - pad), max(0, y0 - pad), min(img.shape[1] - 1, x0 + w + pad),
           min(img.shape[0] - 1, y0 + h + pad)]
    return {"box": [int(v) for v in box], "area": int(a), "contrast": contrast,
            "dist": bd, "image": img}


def isolated(cross: list[C.Crossing], fps: float, gap_s: float = 3.0) -> list[C.Crossing]:
    fr = sorted(c.frame for c in cross)
    out = []
    for c in cross:
        near = [f for f in fr if abs(f - c.frame) <= gap_s * fps]
        if len(near) == 1 and c.x_frac == c.x_frac and c.y_frac == c.y_frac:
            out.append(c)
    return out


def score(b: dict) -> float:
    x0, y0, x1, y1 = b["box"]
    w, h = x1 - x0, y1 - y0
    if not (12 <= w <= 200 and 8 <= h <= 120 and 40 <= b["area"] <= 4000):
        return -1.0
    return b["contrast"] - 2.0 * b["dist"]


def compose(cands: list[dict]) -> tuple[np.ndarray, list[list[int]]]:
    """First exemplar's frame is the base; paste the others into rows away from it."""
    base = cands[0]["image"].copy()
    H, W = base.shape
    boxes = [cands[0]["box"]]
    taken = [(cands[0]["box"][1], cands[0]["box"][3])]
    for c in cands[1:]:
        x0, y0, x1, y1 = c["box"]
        m = 12
        cx0, cy0 = max(0, x0 - m), max(0, y0 - m)
        cx1, cy1 = min(c["image"].shape[1], x1 + m), min(c["image"].shape[0], y1 + m)
        crop = c["image"][cy0:cy1, cx0:cx1]
        ch, cw = crop.shape
        if ch >= H or cw >= W:
            continue
        # candidate rows: pick the top-left y maximizing distance to taken bands
        best_y, best_d = None, -1
        for ty in range(0, H - ch, 8):
            d = min(min(abs(ty - a), abs(ty + ch - b), abs(ty - b), abs(ty + ch - a))
                    if not (ty < b and ty + ch > a) else -1 for a, b in taken)
            if d > best_d:
                best_y, best_d = ty, d
        if best_y is None or best_d < 0:
            continue
        tx = min(max(0, cx0), W - cw)
        base[best_y:best_y + ch, tx:tx + cw] = crop
        boxes.append([tx + (x0 - cx0), best_y + (y0 - cy0), tx + (x1 - cx0), best_y + (y1 - cy0)])
        taken.append((best_y, best_y + ch))
    return base, boxes


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=list(SOURCE_SPEC), choices=list(SOURCE_SPEC))
    ap.add_argument("--k", type=int, default=3, help="exemplars per camera")
    ap.add_argument("--max-candidates", type=int, default=40, help="labels tried per camera")
    ap.add_argument("--thresh", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None,
                    help="exemplar root (default baselines/countvid/exemplars); the k sweep writes exemplars_k<k>")
    args = ap.parse_args()
    if args.out is not None:
        OUT = args.out
    C.require_mount()
    recs = C.load_records()
    for source in args.sources:
        tsname, label_source = SOURCE_SPEC[source]
        ts = C.load_trainset(tsname)
        train = C.bucket_records(ts, "train", recs)
        rng = random.Random(args.seed)
        overview = []
        for cam in sorted({r["camera"] for r in train}):
            pool = []
            for r in train:
                if r["camera"] != cam:
                    continue
                cross = C.crossings(r, label_source)
                # isolation is only checkable where the marks are complete: inside
                # the reviewed prefix (every clip with a mark counts as cap-hit)
                ext = C.labelled_extent(r, label_source, r.get("adfg_total_frames") or 10**9)
                cross = [c for c in cross if c.frame < ext]
                for c in isolated(cross, float(r["frame_rate"])):
                    pool.append((r, c))
            rng.shuffle(pool)
            radius = 25.0 if source == "cve" else 60.0
            found, used = [], set()
            for r, c in pool[:args.max_candidates]:
                if r["stem"] in used:
                    continue
                mp4 = C.mp4_path(r, "raw")
                cap = cv2.VideoCapture(str(mp4)); n = int(cap.get(7))
                W = cap.get(3); H = cap.get(4); cap.release()
                b = blob_box(mp4, int(round(c.frame)), c.x_frac * W, c.y_frac * H,
                             args.thresh, radius, n)
                if b is None or score(b) < 0:
                    continue
                b.update(stem=r["stem"], frame=int(round(c.frame)), direction=c.direction)
                found.append(b)
                used.add(r["stem"])
            found.sort(key=score, reverse=True)
            found = found[:args.k]
            if not found:
                print(f"[{source}/{cam}] NO exemplar found among {len(pool)} labels")
                continue
            img, boxes = compose(found)
            d = OUT / source / cam
            d.mkdir(parents=True, exist_ok=True)
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(d / "exemplar_image.png"), rgb)
            (d / "exemplars.json").write_text(json.dumps(
                {"exemplars": [[b[0], b[1], 2.0, b[2], b[3], 3.0] for b in boxes]}))
            (d / "meta.json").write_text(json.dumps(
                [{k: v for k, v in f.items() if k != "image"} for f in found], indent=1))
            vis = rgb.copy()
            for b in boxes:
                cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 1)
            cv2.putText(vis, cam, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            overview.append(vis)
            print(f"[{source}/{cam}] {len(boxes)} exemplars from {len(pool)} isolated labels: "
                  + ", ".join(f"{f['stem']}@{f['frame']} {f['box'][2]-f['box'][0]}x{f['box'][3]-f['box'][1]}"
                              for f in found))
        if overview:
            h = max(v.shape[0] for v in overview)
            row = np.hstack([cv2.copyMakeBorder(v, 0, h - v.shape[0], 0, 4, cv2.BORDER_CONSTANT)
                             for v in overview])
            cv2.imwrite(str(OUT / source / "overview.png"), row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
