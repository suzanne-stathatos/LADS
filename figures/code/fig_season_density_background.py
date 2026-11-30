#!/usr/bin/env python
"""Five-column season overview of one LADS camera (LeftNear by default), stem season_density_background.

  (a) sparse clip, early season : one raw ARIS frame, the clip's xt space-time image beneath it
  (b) dense clip, late season   : the same layout
  (c) (d) (e)                   : the pixel-wise mean image (static river background) of the camera's first,
                                  middle and last clip of the season
All five images are cropped to the metric window the five clips share (LeftNear: x -2.47..2.44 m, range
2.45..10.2 m; its window grew 10.2 -> 16 -> 14.5 m over the season), so they have one field of view and one
height; the xt images' rows (= pixel x) are cropped to the same columns. --extent native shows the full frames.

Clip choice, reproducible from the annotation CSV (defaults; --sparse-stem / --dense-stem override):
  sparse = the camera's earliest CVe-annotated clip with 1-3 fish      -> LN_2021-05-18_130004 (CVe 1 up / 0 down;
           this is also the camera's first clip of the season, so (a) and (c) are the same clip)
  dense  = the camera's CVe-annotated clip with the most fish           -> LN_2021-08-02_150004 (920 up / 0 down, F-cap)
  means  = first / middle / last clip of the camera's --bucket range window (near = window start < 5 m, i.e. every
           LeftNear clip); middle = the clip nearest the midpoint in time between the first and the last clip.
           Means come from first_middle_last_mean_by_setting/mean_cache (fig_first_middle_last_by_setting.py) and are
           computed the same way (float64 mean over every decodable frame) when a clip is not cached.
The frame shown in (a)/(b) is the clip's frame with the largest Bayesian fish-probability mass (sum of the three
posterior channels of bayes_mp4) within +-2 s of a CVe click, i.e. an annotated crossing at its most visible; a
solid red line marks that moment on the space-time image, the dashed red line is the camera centerline (as in
fig_kymograph_gallery.py). The space-time image is area-averaged (cv2 INTER_AREA) down to KYMO_PX columns before
imshow, so the PDF embed is the same whatever dpi it is saved at (max-pooling was tried and only brightened the
low-probability blue streaks of the sparse clip).

Sources (per camera under $LADS_DATA): mp4/<cam>/<stem>.mp4, bayes_mp4/<cam>/<stem>_bayes.mp4,
kymographs/<cam>/<stem>_{xt,yt}.png, aris_jsons/Kenai_<cam>_<stem>_expertgt.json; window settings from the
first_and_last_by_camera/windows.tsv sidecar cache. Style: matplotlib defaults (paper_style.py).

Outputs: figures/paper/season_density_background.{pdf,png} (copied into the paper repo's figures/),
         paper/data/fig_season_density_background.json (every number a caption could quote),
         figures/paper/season_density_background/  (frame picks, extracted frames, new clip means)
         --subplots-dir DIR: per-panel PNGs at native pixels; (a)/(b) also get the clip's yt space-time image
         (rows = pixel y / range, cropped to the same rows as the frame) with the CVe clicks, as *_yt.png, and
         the same with a red 1-minute scale bar (minute_bar.py) as *_yt_1min.png
Run with the lads_env conda python:
  python fig_season_density_background.py [--camera LeftNear] [--extent common|native] [--vmax 255] [--no-copy] [--subplots-dir DIR]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_PAPER

import argparse
import csv
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_style import DATA_DIR, FIGURES_DIR, FULL_WIDTH_IN, save  # noqa: E402
from minute_bar import C_RED_BRIGHT_RGB, draw_minute_bar, draw_minute_tick  # noqa: E402

DATA = Path(f"{LADS_DATA}")
CSV_PATH = DATA / "annotations" / "Kenai_2021_Full_Season.csv"
PAPER = Path(FIGURES_DIR)
MEAN_CACHE = PAPER / "first_middle_last_mean_by_setting" / "mean_cache"
WINDOWS_TSV = PAPER / "first_and_last_by_camera" / "windows.tsv"
STEM = "season_density_background"
SIDE = PAPER / STEM
PAPER_REPO_FIGS = Path(f"{LADS_PAPER}/figures")

C_RED = "#ff3c3c"            # centerline / frame marker on the xt image: the posteriors never produce red
C_CVE_BGR = (0, 216, 255)    # #ffd800, the CVe click yellow of fig_kymograph_gallery.py, for cv2 drawing
BUCKETS = [("near", 0, 5), ("mid", 5, 11), ("far", 11, 1e9)]
TS_RE = re.compile(r"^[A-Z]{2}_(\d{4}-\d{2}-\d{2})_(\d{6})$")
CLICK_WINDOW_S = 2.0         # the shown frame lies within this many seconds of a CVe click
KYMO_PX = 1440               # columns the xt image is shrunk to (2x the 600 dpi embed of a ~1.1 in column)
DATE_FMT = "%b %-d"          # "May 18", as the paper writes dates

# layout, drawn inches at the print width so default text prints at 1.0x
LEFT, RIGHT, GAP = 0.42, 0.04, 0.10
GROUP_GAP = 0.42             # between (b) and (c): separates the two groups and holds the "clip mean" label
TITLE_H, ROW_GAP, KYMO_H, FOOT_H = 0.46, 0.14, 0.85, 0.42


# ------------------------------------------------------------------ data

def bucket_of(ws: float) -> str:
    return next(b for b, lo, hi in BUCKETS if lo <= ws < hi)


def clip_dt(stem: str) -> datetime:
    m = TS_RE.match(stem)
    return datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%d%H%M%S")


def paths(cam: str, stem: str) -> dict[str, Path]:
    return {"raw": DATA / "mp4" / cam / f"{stem}.mp4",
            "bayes": DATA / "bayes_mp4" / cam / f"{stem}_bayes.mp4",
            "xt": DATA / "kymographs" / cam / f"{stem}_xt.png",
            "yt": DATA / "kymographs" / cam / f"{stem}_yt.png",
            "aris": DATA / "aris_jsons" / f"Kenai_{cam}_{stem}_expertgt.json"}


def has_sources(cam: str, stem: str) -> bool:
    return all(p.exists() for p in paths(cam, stem).values())


def aris_meta(cam: str, stem: str) -> dict:
    return json.loads(paths(cam, stem)["aris"].read_text())


def _clean(v):
    v = pd.to_numeric(v, errors="coerce")
    return v.where(v != -1)


def load_csv() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, low_memory=False)
    df["stem"] = df["video_file"].astype(str).str.replace(r"\.aris$", "", regex=True)
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["cve_up"], df["cve_dn"] = _clean(df["total_upstream_count_CVE"]), _clean(df["total_downstream_count_CVE"])
    df["adfg_up"] = _clean(df["total_expert_reviewed_upstream_count"])
    df["adfg_dn"] = _clean(df["total_expert_reviewed_downstream_count"])
    df["has_cve"] = df["cve_up"].notna() | df["cve_dn"].notna()
    df["cve"] = df["cve_up"].fillna(0) + df["cve_dn"].fillna(0)
    df["fcap"] = pd.to_numeric(df["fcap_correction_applied"], errors="coerce").fillna(0).astype(int)
    return df


def select_clips(df: pd.DataFrame, cam: str, sparse_stem: str | None, dense_stem: str | None):
    d = df[(df["camera"] == cam) & df["has_cve"]].sort_values(["start_date", "stem"])
    d = d[[has_sources(cam, s) for s in d["stem"]]]
    if sparse_stem:
        sparse = d[d["stem"] == sparse_stem].iloc[0]
    else:
        sparse = d[(d["cve"] >= 1) & (d["cve"] <= 3)].iloc[0]
    if dense_stem:
        dense = d[d["stem"] == dense_stem].iloc[0]
    else:
        dense = d.sort_values(["cve", "stem"], ascending=[False, True]).iloc[0]
    return sparse, dense


def camera_clips(cam: str, bucket: str) -> list[str]:
    """Stems of the camera's clips in the range-window bucket, chronological (sidecar windows only)."""
    out = []
    with open(WINDOWS_TSV) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["camera"] == cam and bucket_of(float(r["window_start_m"])) == bucket \
                    and (DATA / "mp4" / cam / f"{r['clip']}.mp4").exists():
                out.append(r["clip"])
    return sorted(out, key=clip_dt)


def pick_means(stems: list[str]) -> dict[str, str]:
    t0, t1 = clip_dt(stems[0]), clip_dt(stems[-1])
    mid_t = t0 + (t1 - t0) / 2
    mid = min(stems, key=lambda s: abs((clip_dt(s) - mid_t).total_seconds()))
    return {"first": stems[0], "middle": mid, "last": stems[-1]}


# ------------------------------------------------------------------ images

def mean_image(cam: str, stem: str) -> tuple[np.ndarray, int, Path]:
    """Cached per-clip mean (first_middle_last_mean_by_setting/mean_cache); computed into it when missing."""
    hits = sorted(MEAN_CACHE.glob(f"{stem}_mean*f.png"))
    if not hits:
        cap = cv2.VideoCapture(str(paths(cam, stem)["raw"]))
        acc, n = None, 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            g = (f[..., 0] if f.ndim == 3 else f).astype(np.float64)
            acc = g if acc is None else acc + g
            n += 1
        cap.release()
        MEAN_CACHE.mkdir(parents=True, exist_ok=True)
        out = MEAN_CACHE / f"{stem}_mean{n:04d}f.png"
        cv2.imwrite(str(out), np.clip(np.rint(acc / n), 0, 255).astype(np.uint8))
        print(f"  computed mean of {stem} ({n} frames)", flush=True)
        hits = [out]
    png = hits[-1]
    n = int(re.search(r"_mean(\d+)f\.png$", png.name).group(1))
    return cv2.imread(str(png), cv2.IMREAD_GRAYSCALE), n, png


def metric_box(meta: dict) -> tuple[float, float, float, float]:
    """(x_left, x_right, y_far, y_near) in metres; row 0 of the image is the far end of the window."""
    return meta["x_meter_start"], meta["x_meter_stop"], meta["y_meter_start"], meta["y_meter_stop"]


def crop_metric(img: np.ndarray, meta: dict, box) -> tuple[np.ndarray, dict]:
    """Crop an ARIS image to the metric box (x_left, x_right, y_far, y_near) using the sidecar's pixel size."""
    pms = meta["pixel_meter_size"]
    x0, x1, yf, yn = box
    c0 = int(round((x0 - meta["x_meter_start"]) / pms)); c1 = int(round((x1 - meta["x_meter_start"]) / pms))
    r0 = int(round((meta["y_meter_start"] - yf) / pms)); r1 = int(round((meta["y_meter_start"] - yn) / pms))
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, img.shape[1]), min(r1, img.shape[0])
    return img[r0:r1, c0:c1], {"rows": [r0, r1], "cols": [c0, c1]}


def pick_frame(cam: str, stem: str, click_frames: list[int], fps: float) -> dict:
    """Frame with the largest Bayesian fish-probability mass within CLICK_WINDOW_S of a CVe click (cached)."""
    SIDE.mkdir(parents=True, exist_ok=True)
    cache = SIDE / f"{stem}_framepick.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        if d.get("click_frames") == click_frames and d.get("window_s") == CLICK_WINDOW_S:
            return d
    cap = cv2.VideoCapture(str(paths(cam, stem)["bayes"]))
    mass = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        mass.append(float(f.astype(np.float32).sum()) / 255.0)
    cap.release()
    mass = np.asarray(mass)
    half = int(round(CLICK_WINDOW_S * fps))
    allowed = np.zeros(len(mass), bool)
    for t in click_frames:
        allowed[max(0, t - half):min(len(mass), t + half + 1)] = True
    if not allowed.any():
        allowed[:] = True
    idx = int(np.argmax(np.where(allowed, mass, -1.0)))
    d = {"stem": stem, "frame": idx, "n_frames": int(len(mass)), "mass_at_frame": float(mass[idx]),
         "mass_max_any": float(mass.max()), "frame_max_any": int(mass.argmax()),
         "click_frames": click_frames, "window_s": CLICK_WINDOW_S,
         "clicks_within_window": int(sum(abs(t - idx) <= half for t in click_frames))}
    cache.write_text(json.dumps(d, indent=1))
    return d


def raw_frame(cam: str, stem: str, idx: int) -> np.ndarray:
    out = SIDE / f"{stem}_frame{idx:04d}.png"
    if out.exists():
        return cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
    cap = cv2.VideoCapture(str(paths(cam, stem)["raw"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    assert ok, (stem, idx)
    g = f[..., 0] if f.ndim == 3 else f
    cv2.imwrite(str(out), g)
    return g


def shrink_time(img: np.ndarray, width: int) -> np.ndarray:
    """Area-average the space-time image along time to `width` columns (rows untouched)."""
    if img.shape[1] <= width:
        return img
    return cv2.resize(img, (width, img.shape[0]), interpolation=cv2.INTER_AREA)


def _dot(img: np.ndarray, x: float, y: float, r: int) -> None:
    c = (int(round(x)), int(round(y)))
    cv2.circle(img, c, r + 1, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, c, r, C_CVE_BGR, -1, cv2.LINE_AA)


C_UP_BGR = (0, 153, 255)      # #ff9900 orange: upstream crossing arrows (user's pick 2026-11-13; pure yellow before)
C_DN_BGR = (255, 85, 221)     # #dd55ff bright purple: downstream crossing arrows
DENSE_ARROW_SCALE = 0.3       # arrow size on clips with more than ARROW_MAX_CLICKS clicks
ARROW_GAIN = 2.0              # *_arrows_gain2.png: the space-time image itself brightened by this factor
ARROW_MAX_CLICKS = 20         # arrows are drawn for sparse clips only
ARROW_REF_W = 4661            # arrow size is tuned at this image width, as in minute_bar.py


def upstream_label(pts: list[dict], n_up: int, n_dn: int) -> str:
    """Which fish_points direction label is upstream: the one whose click count equals the CVe upstream count
    (LeftNear: "ltr"; also the fallback when the counts cannot tell)."""
    n_ltr = sum(q.get("direction") == "ltr" for q in pts)
    n_rtl = sum(q.get("direction") == "rtl" for q in pts)
    if (n_rtl, n_ltr) == (n_up, n_dn) and n_up != n_dn:
        return "rtl"
    return "ltr"


def _arrow(img: np.ndarray, x: float, y: float, color, avoid: list[tuple[float, float]] = (),
           scale: float = 1.0, angle_deg: float | None = None) -> None:
    """Arrow whose tip stops just short of (x, y). Of 12 approach angles the one whose arrow stays inside the
    image, keeps clear of the other crossings and covers the least image signal is used."""
    h, w = img.shape[:2]
    k = scale * w / ARROW_REF_W
    L, gap, shaft, head_l, head_w = 330 * k, 36 * k, 30 * k, 125 * k, 115 * k   # 2.2x larger since 2026-11-12
    gray = img.max(axis=2).astype(np.float32)
    best = None
    # dense clips: one fixed approach angle (angle_deg), no search, arrows may leave the image
    for ang in np.deg2rad(np.arange(0, 360, 30) + 45 if angle_deg is None else [angle_deg]):
        u = np.array([np.cos(ang), np.sin(ang)])            # from the tip towards the tail
        n = np.array([-u[1], u[0]])
        tip = np.array([x, y]) + gap * u
        base = tip + head_l * u
        tail = tip + L * u
        poly = np.array([tip, base + n * head_w / 2, base + n * shaft / 2, tail + n * shaft / 2,
                         tail - n * shaft / 2, base - n * shaft / 2, base - n * head_w / 2])
        m = 8 * k
        if angle_deg is not None:
            best = (0.0, poly)
            break
        if poly[:, 0].min() < m or poly[:, 0].max() > w - m or poly[:, 1].min() < m or poly[:, 1].max() > h - m:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        cost = float(gray[mask > 0].sum())
        mid = tip + 0.5 * L * u
        cost += sum(1e7 for a in avoid if np.hypot(a[0] - mid[0], a[1] - mid[1]) < 1.2 * L)
        if best is None or cost < best[0]:
            best = (cost, poly)
    assert best is not None, (x, y, img.shape)
    pi = np.round(best[1] * 16).astype(np.int32)
    cv2.polylines(img, [pi], True, (0, 0, 0), max(1, int(round(10 * k))), cv2.LINE_AA, shift=4)
    cv2.fillPoly(img, [pi], color, cv2.LINE_AA, shift=4)


def save_panel_images(panels: list[dict], out_dir: Path, stem: str, vmax: int) -> None:
    """Each panel's image at its native pixels, no axes or titles. (a)/(b): the frame with the CVe clicks within
    +-CLICK_WINDOW_S of it (at their own click positions), the full-resolution xt image with every CVe click at
    (t, pixel x) and the yt image (rows = pixel y, range; same row crop as the frame) with every click at
    (t, pixel y); (c)-(e): the clip means."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(panels):
        letter = "abcde"[i]
        gray = np.clip(p["img"].astype(np.float32) * 255.0 / vmax, 0, 255).astype(np.uint8)
        if "xt" not in p:
            cv2.imwrite(str(out_dir / f"{stem}_{letter}_mean.png"), gray)
            continue
        c0, r0 = p["offset"]
        cv2.imwrite(str(out_dir / f"{stem}_{letter}_frame_noclicks.png"), gray)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        half = int(round(CLICK_WINDOW_S * p["fps"]))
        near = [q for q in p["pts"] if abs(int(q["t"]) - p["frame_idx"]) <= half]
        for q in near:
            _dot(frame, q["x"] - c0, q["y"] - r0, 6)
        cv2.imwrite(str(out_dir / f"{stem}_{letter}_frame.png"), frame)
        xt = cv2.cvtColor(np.ascontiguousarray(p["xt_native"]), cv2.COLOR_RGB2BGR)
        r = 4 if len(p["pts"]) > 20 else 10                       # a lone click must survive downscaling
        for q in p["pts"]:
            _dot(xt, q["t"], q["x"] - c0, r)
        cv2.imwrite(str(out_dir / f"{stem}_{letter}_xt.png"), xt)
        yt = cv2.cvtColor(np.ascontiguousarray(p["yt_native"]), cv2.COLOR_RGB2BGR)
        for q in p["pts"]:
            _dot(yt, q["t"], q["y"] - r0, r)
        cv2.imwrite(str(out_dir / f"{stem}_{letter}_yt.png"), yt)
        draw_minute_bar(yt, p["fps"])                 # 2026-11-02: red 1-minute bar, bottom left (minute_bar.py)
        cv2.imwrite(str(out_dir / f"{stem}_{letter}_yt_1min.png"), yt)
        if len(p["pts"]) > 0:                         # 2026-11-12: arrows at the crossings, orange up / purple down
            for key, coord, off, gain, tag in [(k, c, o, g, t) for k, c, o in (("xt", "x", c0), ("yt", "y", r0))
                                               for g, t in ((1.0, ""), (ARROW_GAIN, "_gain2"))]:
                im = cv2.cvtColor(np.ascontiguousarray(p[f"{key}_native"]), cv2.COLOR_RGB2BGR)
                im = np.clip(im.astype(np.float32) * gain, 0, 255).astype(np.uint8)
                xy = [(float(q["t"]), float(q[coord]) - off) for q in p["pts"]]
                for j, q in enumerate(p["pts"]):
                    col = C_UP_BGR if q.get("direction") == p["up_label"] else C_DN_BGR
                    if len(xy) <= ARROW_MAX_CLICKS:
                        _arrow(im, xy[j][0], xy[j][1], col, xy[:j] + xy[j + 1:])
                    else:                             # dense clip: small arrows, all from the upper right
                        _arrow(im, xy[j][0], xy[j][1], col, scale=DENSE_ARROW_SCALE, angle_deg=-45.0)
                if key == "yt":                       # 2026-11-13: white 1-minute tick at the bottom edge (was a red
                    draw_minute_tick(im, p["fps"])    # "1 min" bar at the top), drawn last so no arrow covers it
                cv2.imwrite(str(out_dir / f"{stem}_{letter}_{key}_arrows{tag}.png"), im)
        print(f"({letter}) {len(near)} clicks on the frame, {len(p['pts'])} on the xt image "
              f"({xt.shape[1]}x{xt.shape[0]} px) and the yt image ({yt.shape[1]}x{yt.shape[0]} px)", flush=True)
    print(f"panel images saved into {out_dir}")


# ------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="LeftNear")
    ap.add_argument("--bucket", choices=[b for b, _, _ in BUCKETS], default="near",
                    help="range-window setting whose first/middle/last clips give the mean images")
    ap.add_argument("--sparse-stem")
    ap.add_argument("--dense-stem")
    ap.add_argument("--extent", choices=["common", "native"], default="common",
                    help="common: crop frames, xt rows and means to the metric window the five clips share; "
                         "native: full frames")
    ap.add_argument("--vmax", type=int, default=255, help="display white point of frames and means")
    ap.add_argument("--stem", default=STEM)
    ap.add_argument("--no-copy", action="store_true", help="do not copy the outputs into the paper repo")
    ap.add_argument("--subplots-dir", type=Path,
                    help="also save every panel's image itself (PNG at native pixels, no axes) into this dir, "
                         "with the CVe clicks drawn in yellow on the (a)/(b) frames, xt and yt images")
    args = ap.parse_args()
    cam = args.camera

    df = load_csv()
    sparse, dense = select_clips(df, cam, args.sparse_stem, args.dense_stem)
    means = pick_means(camera_clips(cam, args.bucket))
    facts = {"camera": cam, "bucket": args.bucket, "click_window_s": CLICK_WINDOW_S, "kymo_columns": KYMO_PX,
             "extent": args.extent, "panels": {}}

    # the metric window all five clips share
    metas = {"a": aris_meta(cam, sparse["stem"]), "b": aris_meta(cam, dense["stem"])}
    for letter, which in zip("cde", ("first", "middle", "last")):
        metas[letter] = aris_meta(cam, means[which])
    boxes = [metric_box(m) for m in metas.values()]
    common = (max(b[0] for b in boxes), min(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes))
    facts["common_window_m"] = {"x": [common[0], common[1]], "range": [common[3], common[2]]}

    # (a) / (b): frame + xt image
    density_panels = []
    for letter, row in (("a", sparse), ("b", dense)):
        stem = row["stem"]
        meta = metas[letter]
        fps = float(meta["frame_rate"])
        pts = json.loads(row["fish_points"] or "[]") if isinstance(row["fish_points"], str) else []
        clicks = sorted(int(p["t"]) for p in pts if isinstance(p, dict) and p.get("t") is not None)
        pick = pick_frame(cam, stem, clicks, fps)
        frame = raw_frame(cam, stem, pick["frame"])
        xt = np.asarray(plt.imread(paths(cam, stem)["xt"]))
        if xt.dtype != np.uint8:
            xt = (xt * 255).astype(np.uint8)
        xt = xt[..., :3]
        assert xt.shape[1] == pick["n_frames"], (xt.shape, pick["n_frames"])
        yt = np.asarray(plt.imread(paths(cam, stem)["yt"]))
        if yt.dtype != np.uint8:
            yt = (yt * 255).astype(np.uint8)
        yt = yt[..., :3]
        assert yt.shape[1] == pick["n_frames"], (yt.shape, pick["n_frames"])
        center_row = -meta["x_meter_start"] / meta["pixel_meter_size"]      # x = 0 m, the camera centerline
        crop = None
        if args.extent == "common":
            frame, crop = crop_metric(frame, meta, common)
            xt = xt[crop["cols"][0]:crop["cols"][1]]                         # xt rows are the frame's pixel x
            yt = yt[crop["rows"][0]:crop["rows"][1]]                         # yt rows are the frame's pixel y
            center_row -= crop["cols"][0]
        n_fish = int(row["cve"])
        dt = clip_dt(stem)
        density_panels.append({"img": frame, "xt": shrink_time(xt, KYMO_PX), "n": xt.shape[1], "fps": fps,
                               "t_frame": pick["frame"] / fps, "center_row": center_row,
                               "xt_native": xt, "yt_native": yt, "pts": pts, "frame_idx": pick["frame"],
                               "up_label": upstream_label(pts, int(np.nan_to_num(row["cve_up"])), int(np.nan_to_num(row["cve_dn"]))),
                               "offset": (crop["cols"][0], crop["rows"][0]) if crop else (0, 0),
                               "title": f"({letter}) {dt:{DATE_FMT}}\n{n_fish} fish"})
        facts["panels"][letter] = {
            "clip": stem, "start": dt.isoformat(), "role": "sparse" if letter == "a" else "dense",
            "cve_up": int(row["cve_up"] or 0), "cve_down": int(row["cve_dn"] or 0), "cve_total": n_fish,
            "adfg_up": None if pd.isna(row["adfg_up"]) else int(row["adfg_up"]),
            "adfg_down": None if pd.isna(row["adfg_dn"]) else int(row["adfg_dn"]),
            "fcap_hit": bool(row["fcap"] == 1), "n_frames": xt.shape[1], "frame_rate": fps,
            "duration_min": xt.shape[1] / fps / 60, "frame_shown": pick["frame"],
            "frame_shown_time_s": pick["frame"] / fps, "clicks_within_window": pick["clicks_within_window"],
            "frame_px": [int(meta["xdim"]), int(meta["ydim"])], "crop_px": crop,
            "shown_px": [int(frame.shape[1]), int(frame.shape[0])],
            "window_m": [meta["window_start"], meta["window_end"]], "xt_rows_shown": int(xt.shape[0]),
            "yt_rows_shown": int(yt.shape[0])}
        print(f"({letter}) {stem}: CVe {n_fish} fish, frame {pick['frame']}/{xt.shape[1]} at "
              f"{pick['frame'] / fps:.1f} s ({pick['clicks_within_window']} clicks within +-{CLICK_WINDOW_S:g} s; "
              f"clip max mass at frame {pick['frame_max_any']})", flush=True)

    # (c) (d) (e): clip means on the shared metric window
    mean_panels = []
    SUB = {"first": "season start", "middle": "mid-season", "last": "season end"}
    for letter, which in zip("cde", ("first", "middle", "last")):
        stem = means[which]
        img, n, png = mean_image(cam, stem)
        meta = metas[letter]
        crop = None
        if args.extent == "common":
            img, crop = crop_metric(img, meta, common)
        dt = clip_dt(stem)
        mean_panels.append({"img": img, "title": f"({letter}) {dt:{DATE_FMT}}\n{SUB[which]}"})
        facts["panels"][letter] = {
            "clip": stem, "start": dt.isoformat(), "role": f"{which} clip of the {args.bucket} window",
            "n_frames_averaged": n, "mean_png": str(png), "frame_px": [int(meta["xdim"]), int(meta["ydim"])],
            "window_m": [meta["window_start"], meta["window_end"]], "pixel_m": meta["pixel_meter_size"],
            "crop_px": crop, "shown_px": [int(img.shape[1]), int(img.shape[0])]}
        print(f"({letter}) {stem}: mean of {n} frames, window {meta['window_start']:.1f}-{meta['window_end']:.1f} m, "
              f"shown {img.shape[1]}x{img.shape[0]} px", flush=True)

    # ---- draw
    W = FULL_WIDTH_IN
    COL = (W - LEFT - RIGHT - 3 * GAP - GROUP_GAP) / 5
    panels = density_panels + mean_panels
    row0 = max(COL * p["img"].shape[0] / p["img"].shape[1] for p in panels)
    H = TITLE_H + row0 + ROW_GAP + KYMO_H + FOOT_H
    fig = plt.figure(figsize=(W, H))
    for i, p in enumerate(panels):
        x0 = LEFT + i * (COL + GAP) + (GROUP_GAP - GAP if i >= 2 else 0)
        h = COL * p["img"].shape[0] / p["img"].shape[1]
        ax = fig.add_axes((x0 / W, (H - TITLE_H - h) / H, COL / W, h / H))
        ax.imshow(p["img"], cmap="gray", vmin=0, vmax=args.vmax, interpolation="antialiased")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(p["title"])
        if i == 0:
            ax.set_ylabel("single frame")
        if i == 2:
            ax.set_ylabel("clip mean")
        if "xt" not in p:
            continue
        y0 = H - TITLE_H - row0 - ROW_GAP - KYMO_H
        axk = fig.add_axes((x0 / W, y0 / H, COL / W, KYMO_H / H))
        dur_min = p["n"] / p["fps"] / 60
        axk.imshow(p["xt"], aspect="auto", interpolation="antialiased", extent=(0, dur_min, p["xt"].shape[0], 0))
        axk.axhline(p["center_row"], color=C_RED, lw=0.45, alpha=0.55, ls=(0, (4, 3)))
        axk.axvline(p["t_frame"] / 60, color=C_RED, lw=0.7)
        axk.set_xlim(0, dur_min); axk.set_ylim(p["xt"].shape[0], 0)
        axk.set_yticks([])
        axk.xaxis.set_major_locator(MultipleLocator(3))
        axk.set_xlabel("time (min)")
        if i == 0:
            axk.set_ylabel("xt image")

    if args.subplots_dir:
        save_panel_images(panels, args.subplots_dir, args.stem, args.vmax)
    scale = save(fig, args.stem, pdf_dpi=600)
    plt.close(fig)
    facts["drawn_in"] = [W, H]
    facts["print_scale"] = scale
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    (Path(DATA_DIR) / f"fig_{args.stem}.json").write_text(json.dumps(facts, indent=1))
    print(f"facts in {Path(DATA_DIR) / f'fig_{args.stem}.json'}")
    if not args.no_copy:
        for ext in ("pdf", "png"):
            shutil.copy2(PAPER / f"{args.stem}.{ext}", PAPER_REPO_FIGS / f"{args.stem}.{ext}")
        print(f"copied {args.stem}.pdf/.png into {PAPER_REPO_FIGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
