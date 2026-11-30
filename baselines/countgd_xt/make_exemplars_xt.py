"""Visual exemplars for CountGD on the xt space-time image, one set per (direction,
camera), from CVe-574 TRAINING clicks.

On the bayes xt image (kymographs/<cam>/<stem>_xt.png: rows = beam pixel x, columns =
ARIS frames) a fish is a streak: it spans the frames it is in view and the beam pixels it
crosses, and the sign of its slope is its direction of travel. CountGD takes one exemplar
image plus boxes on it ({"exemplars": [[x0, y0, 2.0, x1, y1, 3.0], ...]}, the gradio
prompter format) and uses them on every input image; run_countgd_xt.py feeds it
--tile-column tiles of the xt image, so the exemplar image is a tile too (same width;
heights follow the clip's frame width, which varies by clip, as the video frames do for
the CountGD + ByteTrack exemplars).

Each exemplar box is the bounding box of the bright component at an isolated CVe click
(no other click within +-3 s): column = click frame, row = x_frac * H. Candidates are
scored by contrast and distance from the click, with size limits that reject stationary
streaks (reaching the edge of the +-half-window columns) and specks; the top-k from k
different clips are composed into one tile: the first exemplar's own tile is the base,
the other crops are pasted into dark column bands of it at their own rows. Sets are
direction-specific: the "up" set holds upstream-moving streaks and the "dn" set
downstream-moving ones. Downstream clicks are rare, so a set short of k is filled with
streaks of the other direction flipped along the beam axis (rows reversed), which
reverses the direction of travel; meta.json records which. run_countgd_xt.py counts
each set's boxes as that direction (variant xtdir) or reads the direction off the slope
(variant xtslope).

    python baselines/countgd_xt/make_exemplars_xt.py            # both directions, all cameras
Writes baselines/countgd_xt/exemplars/<direction>/<camera>/{exemplar_image.png,
exemplars.json, meta.json} plus overview_<direction>.png for checking the boxes by eye.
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

HERE = Path(__file__).resolve().parent
OUT = HERE / "exemplars"
DIRECTIONS = ("up", "dn")


def load_xt(rec: dict) -> np.ndarray:
    """(H, T, 3) RGB uint8 bayes xt image."""
    p = C.KYMO_ROOT / rec["camera"] / f"{rec['stem']}_xt.png"
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {p}")
    return img[:, :, ::-1]


def isolated(cross: list[C.Crossing], fps: float, gap_s: float = 3.0) -> list[C.Crossing]:
    fr = sorted(c.frame for c in cross)
    return [c for c in cross
            if sum(abs(f - c.frame) <= gap_s * fps for f in fr) == 1 and c.x_frac == c.x_frac]


def streak_box(gray: np.ndarray, frame: int, row: float, thresh: float, half_w: int,
               radius: float) -> dict | str:
    """Bounding box of the bright component at (row, frame) within +-half_w columns,
    or the reason there is none."""
    H, T = gray.shape
    c0, c1 = max(0, frame - half_w), min(T, frame + half_w + 1)
    win = gray[:, c0:c1]
    mask = (win > thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return "no_component"
    pc = min(max(frame - c0, 0), win.shape[1] - 1)
    pr = min(max(int(round(row)), 0), H - 1)
    k, dist = int(lab[pr, pc]), 0.0
    if k == 0:
        ys, xs = np.nonzero(mask)
        d = np.hypot(ys - pr, xs - pc)
        j = int(d.argmin())
        if d[j] > radius:
            return "far"
        k, dist = int(lab[ys[j], xs[j]]), float(d[j])
    x, y, w, h, area = (int(v) for v in stats[k])
    if x == 0 or x + w == win.shape[1]:        # reaches the window edge: not one isolated streak
        return "edge"
    ys, xs = np.nonzero(lab == k)
    ev, evec = np.linalg.eigh(np.cov(np.stack([ys, xs]).astype(np.float64)))
    vy, vx = evec[:, int(ev.argmax())]          # principal axis of the component's pixels
    angle = float(np.degrees(np.arctan2(abs(vy), abs(vx))))   # 0 = horizontal band, 90 = vertical
    gx0, gx1 = c0 + x, c0 + x + w
    inside = float(gray[y:y + h, gx0:gx1].mean())
    m = 10
    ring = gray[max(0, y - m):y + h + m, max(0, gx0 - m):gx1 + m].astype(np.float64)
    ring_mean = (ring.sum() - inside * w * h) / max(ring.size - w * h, 1)
    return {"box": [gx0, y, gx1, y + h], "area": area, "contrast": inside - ring_mean, "dist": dist,
            "angle": angle}


def score(b: dict) -> float:
    x0, y0, x1, y1 = b["box"]
    w, h = x1 - x0, y1 - y0
    if not (5 <= w <= 230 and 40 <= h <= b["H"] and 150 <= b["area"] <= 12000):
        return -1.0
    return b["contrast"] - 2.0 * b["dist"]


def darkest_window(gray: np.ndarray, box: list[int], tile: int, step: int = 40) -> int:
    """Start column of the tile window containing `box` with the least background light."""
    H, T = gray.shape
    x0, y0, x1, y1 = box
    lo, hi = max(0, x1 - tile), min(x0, max(0, T - tile))
    inside = float(gray[y0:y1, x0:x1].sum())
    best = None
    for s in (range(lo, hi + 1, step) if hi >= lo else [max(0, min(x0, T - tile))]):
        win = gray[:, s:s + tile]
        m = (float(win.sum()) - inside) / max(win.size - (y1 - y0) * (x1 - x0), 1)
        if best is None or m < best[0]:
            best = (m, s)
    return best[1]


def paste_all(base: dict, others: list[dict], tile: int, k: int, dark_max: float = 12.0,
              step: int = 16, margin: int = 12) -> tuple[np.ndarray, list[int]]:
    """A tile of `base`'s xt image around its streak (the darkest window that holds it),
    with crops of `others` pasted, in order, into the darkest free spots until k boxes.
    Returns the image and the indices into `others` that were pasted."""
    rgb0 = base["rgb"]
    H, T = rgb0.shape[:2]
    x0, y0, x1, y1 = base["box"]
    start = darkest_window(rgb0.max(axis=2), base["box"], tile)
    img = np.zeros((H, tile, 3), np.uint8)
    seg = rgb0[:, start:start + tile]
    img[:, :seg.shape[1]] = seg
    boxes = [[x0 - start, y0, x1 - start, y1]]
    used = []
    for j, c in enumerate(others):
        if len(boxes) >= k:
            break
        bx0, by0, bx1, by1 = c["box"]
        src = c["rgb"]
        cx0, cy0 = max(0, bx0 - margin), max(0, by0 - margin)
        cx1, cy1 = min(src.shape[1], bx1 + margin), min(src.shape[0], by1 + margin)
        crop = src[cy0:cy1, cx0:cx1]
        ch, cw = crop.shape[:2]
        if ch > H or cw > tile // 3:
            continue
        gray = img.max(axis=2).astype(np.float64)
        S = np.zeros((H + 1, tile + 1))
        S[1:, 1:] = gray.cumsum(0).cumsum(1)
        tys = np.arange(0, H - ch + 1, step)
        txs = np.arange(0, tile - cw + 1, step)
        TY, TX = np.meshgrid(tys, txs, indexing="ij")
        mean = (S[TY + ch, TX + cw] - S[TY, TX + cw] - S[TY + ch, TX] + S[TY, TX]) / (ch * cw)
        for b in boxes:                       # keep clear of the boxes already in the tile
            hit = ((TX < b[2] + margin) & (TX + cw > b[0] - margin)
                   & (TY < b[3] + margin) & (TY + ch > b[1] - margin))
            mean = np.where(hit, np.inf, mean)
        i = int(mean.argmin())
        if not np.isfinite(mean.flat[i]) or mean.flat[i] > dark_max:
            continue
        ty, tx = int(TY.flat[i]), int(TX.flat[i])
        img[ty:ty + ch, tx:tx + cw] = crop
        boxes.append([tx + (bx0 - cx0), ty + (by0 - cy0), tx + (bx1 - cx0), ty + (by1 - cy0)])
        used.append(j)
    return img, boxes, used


def compose(cands: list[dict], tile: int, k: int) -> tuple[np.ndarray, list[list[int]], list[dict]]:
    """Try each of the first k candidates as the base; keep the composition with the most
    boxes (ties: the better base). Returns image, boxes and the candidates they show."""
    best = None
    for bi, base in enumerate(cands[:k]):
        others = [c for c in cands if c is not base]
        img, boxes, used = paste_all(base, others, tile, k)
        shown = [base] + [others[j] for j in used]
        if best is None or len(boxes) > len(best[1]):
            best = (img, boxes, shown)
        if len(boxes) >= k:
            break
    return best


def candidates(train: list[dict], direction: str, cam: str, args) -> tuple[int, list[dict], dict]:
    """Scored streak candidates of one direction on one camera, best first."""
    pool = []
    for r in train:
        if r["camera"] != cam:
            continue
        pool.extend((r, c) for c in isolated(C.crossings(r, "cve"), float(r["frame_rate"]))
                    if c.direction == direction)
    random.Random(args.seed).shuffle(pool)
    found, used, cache = [], set(), {}
    why = {"no_component": 0, "far": 0, "edge": 0, "band": 0, "size": 0, "same_clip": 0}
    for r, c in pool[:args.max_candidates]:
        if r["stem"] in used:
            why["same_clip"] += 1
            continue
        if r["stem"] not in cache:
            cache[r["stem"]] = load_xt(r)
        rgb = cache[r["stem"]]
        gray = rgb.max(axis=2)
        H = gray.shape[0]
        b = streak_box(gray, int(round(c.frame)), c.x_frac * H, args.thresh, args.half_window, args.radius)
        if isinstance(b, str):
            why[b] += 1
            continue
        if b["angle"] < args.min_angle:            # horizontal bands are stationary echoes, not crossings
            why["band"] += 1
            continue
        b.update(stem=r["stem"], frame=int(round(c.frame)), direction=c.direction, rgb=rgb, H=H)
        if score(b) < 0:
            why["size"] += 1
            continue
        found.append(b)
        used.add(r["stem"])
    found.sort(key=score, reverse=True)
    return len(pool), found, why


def flipped(b: dict) -> dict:
    """The same streak mirrored along the beam axis: its direction of travel reverses."""
    x0, y0, x1, y1 = b["box"]
    H = b["H"]
    return {**b, "rgb": np.ascontiguousarray(b["rgb"][::-1]), "box": [x0, H - y1, x1, H - y0],
            "flipped_from": b["direction"]}


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=3, help="exemplars per (direction, camera)")
    ap.add_argument("--tile", type=int, default=800, help="tile width in columns (= run_countgd_xt.py --tile)")
    ap.add_argument("--max-candidates", type=int, default=60, help="clicks tried per (direction, camera)")
    ap.add_argument("--thresh", type=float, default=40.0, help="gray level above which a pixel is streak")
    ap.add_argument("--half-window", type=int, default=120, help="columns searched on each side of the click")
    ap.add_argument("--radius", type=float, default=12.0, help="px: farthest component accepted from the click")
    ap.add_argument("--min-angle", type=float, default=15.0,
                    help="degrees from horizontal of the component's principal axis; below = stationary band")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.out is not None:
        OUT = args.out
    C.require_mount()
    recs = C.load_records()
    ts = C.load_trainset("cve574")
    train = C.bucket_records(ts, "train", recs)
    cams = sorted({r["camera"] for r in train})
    cands = {(d, cam): candidates(train, d, cam, args) for d in DIRECTIONS for cam in cams}
    for direction in DIRECTIONS:
        other = DIRECTIONS[1 - DIRECTIONS.index(direction)]
        overview = []
        for cam in cams:
            n_pool, found, why = cands[(direction, cam)]
            # own-direction streaks first, then the other direction's flipped, distinct clips
            avail, used = list(found), {b["stem"] for b in found}
            for b in cands[(other, cam)][1]:
                if b["stem"] not in used:
                    avail.append(flipped(b))
                    used.add(b["stem"])
            if not avail:
                print(f"[{direction}/{cam}] NO exemplar: {n_pool} isolated clicks, rejected {why}")
                continue
            img, boxes, chosen = compose(avail, args.tile, args.k)
            d = OUT / direction / cam
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / "exemplar_image.png"), img[:, :, ::-1])
            (d / "exemplars.json").write_text(json.dumps(
                {"exemplars": [[b[0], b[1], 2.0, b[2], b[3], 3.0] for b in boxes]}))
            (d / "meta.json").write_text(json.dumps(
                {"direction": direction, "camera": cam, "tile": args.tile, "n_isolated_clicks": n_pool,
                 "n_candidates": len(found), "rejected": why,
                 "exemplars": [{"stem": b["stem"], "frame": b["frame"], "box_xt": b["box"], "H": b["H"],
                                "area": b["area"], "contrast": round(b["contrast"], 1),
                                "dist": round(b["dist"], 1), "angle": round(b["angle"], 1),
                                "score": round(score(b), 1),
                                "flipped_from": b.get("flipped_from")}
                               for b in chosen[:len(boxes)]],
                 "boxes_tile": boxes}, indent=1))
            vis = np.ascontiguousarray(img[:, :, ::-1])
            for bx, b in zip(boxes, chosen):
                col = (0, 255, 255) if not b.get("flipped_from") else (255, 0, 255)
                cv2.rectangle(vis, (bx[0], bx[1]), (bx[2], bx[3]), col, 2)
            cv2.putText(vis, f"{direction} {cam} clicks={n_pool} cands={len(found)} k={len(boxes)} (magenta = flipped)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            overview.append(vis)
            n_flip = sum(1 for b in chosen[:len(boxes)] if b.get("flipped_from"))
            print(f"[{direction}/{cam}] {len(boxes)} exemplars ({n_flip} flipped from {other}) from "
                  f"{len(found)} candidates of {n_pool} isolated clicks; rejected {why}: " + ", ".join(
                      f"{b['stem']}@{b['frame']} {b['box'][2]-b['box'][0]}x{b['box'][3]-b['box'][1]}"
                      for b in chosen[:len(boxes)]))
        if overview:
            w = max(v.shape[1] for v in overview)
            sheet = np.concatenate([np.pad(v, ((0, 0), (0, w - v.shape[1]), (0, 0))) for v in overview])
            cv2.imwrite(str(OUT / f"overview_{direction}.png"), sheet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
