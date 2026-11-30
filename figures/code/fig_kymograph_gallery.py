"""Gallery of 20 xt/yt bayes-kymograph pairs with ADFG and CVe click overlays.

Each cell is one clip: the xt kymograph (rows = pixel x, so the middle row is
the camera centerline) above the yt kymograph (rows = pixel y / range), sharing
a wall-clock time axis. Both annotation sources are overlaid on both views:

  * ADFG -- the ADFG expert's ARIS marks, parsed out of the FCe_*.txt sample
    files. Time comes from the mark's HH:MM:SS column minus the clip start; the
    row comes from the mark's (R, theta) converted to image pixels with the
    ARIS sidecar's pixel_meter_size / {x,y}_meter_start.
  * CVe -- our non-expert click annotations from `fish_points`. `t` is already
    an ARIS frame index, and `x`/`y` are already in the video's pixel frame,
    which is the same frame as the kymograph rows (xt height == xdim + 1,
    yt height == ydim + 1), so both map across with no rescaling.

Marker shape is direction (triangle up = upstream, triangle down = downstream);
`direction` in fish_points is image-relative ("ltr"/"rtl"), so it is resolved
against the clip's `upstream_direction`. Marker colour is the annotation
source. On F-cap-truncated clips the expert stops at ~5 small-fish marks while
CVe keeps clicking, so the two overlays are deliberately not expected to match
in count -- that gap is part of what the figure shows.

The 20 clips are chosen deterministically to span all five cameras and four
density tiers (see QUOTA); candidates are scored to prefer clips that carry
both annotation sources, contain downstream events, and spread over months and
hours of day.

Usage:
  python figures/code/fig_kymograph_gallery.py
  python figures/code/fig_kymograph_gallery.py --out-dir /tmp/x --dpi 200
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_REPO

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paper_style import (  # noqa: E402
    CAMERA_SHORT, FIGURES_DIR, FULL_WIDTH_IN, PAD_IN, _text_artists,
    print_scale,
)

csv.field_size_limit(sys.maxsize)

CSV_PATH = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
KYMO_ROOT = Path(f"{LADS_DATA}/kymographs")          # the bayes 3-channel kymographs
ARIS_JSON_ROOT = Path(f"{LADS_DATA}/aris_jsons")
SAMPLES_ROOT = Path(f"{LADS_REPO}/results/kenai_samples")

# Overlay colours. The paper_style SERIES colours (purple ADFG / green CVe) are
# unreadable on top of a bayes kymograph: the three posterior channels put the
# background in blue, cyan, saturated white and -- on the far-bank cameras --
# strong green, which is exactly where those two hues sit. Magenta and yellow
# are the two hues the posteriors essentially never produce, so the overlay
# uses them, with a thin black edge so markers also survive the white bands.
C_ADFG = "#ff00cc"     # magenta -- expert (ADFG) marks
C_CVE = "#ffd800"     # yellow  -- CVe clicks
C_CENTER = "#ff3c3c"  # camera centerline on xt

# density tiers, on max(#CVe clicks, #ADFG marks)
TIER_EDGES = (2, 8, 40)
TIER_NAMES = ("sparse", "light", "moderate", "dense")

# One clip per (camera, tier). RightFar is a far-bank camera and has no dense
# clip in the whole season, so its dense slot goes to a second sparse clip.
QUOTA = {
    "LeftNear":  [1, 1, 1, 1],
    "LeftFar":   [1, 1, 1, 1],
    "Channel":   [1, 1, 1, 1],
    "RightNear": [1, 1, 1, 1],
    "RightFar":  [2, 1, 1, 0],
}
N_COLS = 3            # 3 x 7 (one cell spare): matplotlib's default text needs a wider cell than 2 x 10 gave

# Cell geometry in drawn inches (2026-10-22, matplotlib default text): a two-line 12 pt title, the image
# pair, then 10 pt tick labels and the "time (s)" label. The figure prints below drawn size (see build()).
CELL_W, IMG_H = 3.1, 0.68                     # cell width; xt + yt image height together
TITLE_H, FOOT_H, ROW_GAP = 0.50, 0.46, 0.14   # title block above / tick labels + xlabel below / between rows
LEFT, COL_GAP, RIGHT = 0.35, 0.40, 0.05       # room for the per-cell "xt"/"yt" ylabels
HEAD = 0.62                                   # the legend block on top

_MARK_RE = re.compile(
    r"^\s*\d+\s+\d+\s+(\d+)\s+(Up|Dn|Down|Up\?|Dn\?)\s+"
    r"(\S+)\s+(\S+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s+(\d\d):(\d\d):(\d\d)"
)
_NAME_RE = re.compile(r"^([A-Z]{2})_(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})(\d{2})\.aris$")


# ------------------------------------------------------------------ loading

def _i(s):
    try:
        return int((s or "").strip())
    except (TypeError, ValueError):
        return None


def clip_start_sec(name: str) -> int | None:
    m = _NAME_RE.match(name or "")
    return None if not m else int(m.group(3)) * 3600 + int(m.group(4)) * 60 + int(m.group(5))


def build_adfg_index() -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for p in SAMPLES_ROOT.rglob("FCe_*.txt"):
        idx.setdefault(p.name, p)
    return idx


def parse_adfg_marks(path: Path, start_s: int) -> list[dict]:
    """ADFG marks as {t_sec, dir, R, theta_deg, L}; t_sec is from clip start."""
    out = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _MARK_RE.match(ln)
        if not m:
            continue
        try:
            R, theta, L = float(m.group(3)), float(m.group(4)), float(m.group(5))
            hh, mm, ss = int(m.group(6)), int(m.group(7)), int(m.group(8))
        except ValueError:
            continue
        dt = hh * 3600 + mm * 60 + ss - start_s
        if dt < 0:
            dt += 24 * 3600          # clip straddles midnight
        out.append({"t_sec": float(dt), "dir": "up" if m.group(2).startswith("Up") else "down",
                    "R": R, "theta_deg": theta, "L": L})
    return out


def mark_xy_pixels(mark: dict, meta: dict) -> tuple[float, float]:
    """ADFG (R, theta) -> (pixel x, pixel y) in the ARIS image frame."""
    th = math.radians(mark["theta_deg"])
    x_m, y_m = mark["R"] * math.sin(th), mark["R"] * math.cos(th)
    pmps = meta["pixel_meter_size"]
    # y_meter_start > y_meter_stop: row 0 is far range, the last row is near.
    return (x_m - meta["x_meter_start"]) / pmps, (meta["y_meter_start"] - y_m) / pmps


def kymo_paths(camera: str, stem: str) -> tuple[Path, Path]:
    return KYMO_ROOT / camera / f"{stem}_xt.png", KYMO_ROOT / camera / f"{stem}_yt.png"


def collect_candidates() -> list[dict]:
    """Every clip with both kymographs, an ARIS sidecar and >=1 ADFG mark."""
    adfg_idx = build_adfg_index()
    out = []
    for r in csv.DictReader(CSV_PATH.open()):
        vf, cam = r.get("video_file") or "", r.get("camera") or ""
        if not vf or not cam:
            continue
        stem = Path(vf).stem
        xt, yt = kymo_paths(cam, stem)
        aris = ARIS_JSON_ROOT / f"Kenai_{cam}_{stem}_expertgt.json"
        if not (xt.exists() and yt.exists() and aris.exists()):
            continue
        start_s = clip_start_sec(vf)
        adfg_path = adfg_idx.get((r.get("associated_text_file") or "").strip())
        if start_s is None or adfg_path is None or not adfg_path.exists():
            continue
        marks = parse_adfg_marks(adfg_path, start_s)
        if not marks:
            continue
        try:
            pts = json.loads(r.get("fish_points") or "[]")
        except json.JSONDecodeError:
            pts = []
        pts = [p for p in pts if isinstance(p, dict) and p.get("t") is not None]
        updir = (r.get("upstream_direction") or "").strip().lower()
        for p in pts:                       # image-relative -> river-relative
            p["up"] = (p.get("direction") == "ltr") == (updir == "right")
        m = _NAME_RE.match(vf)
        out.append({
            "video_file": vf, "stem": stem, "camera": cam, "updir": updir,
            "marks": marks, "points": pts, "aris": aris,
            "xt": xt, "yt": yt,
            "date": m.group(2), "hour": int(m.group(3)),
            "fcap": _i(r.get("fcap_correction_applied")) or 0,
        })
    return out


# ------------------------------------------------------------------ selection

def tier_of(rec: dict) -> int:
    d = max(len(rec["points"]), len(rec["marks"]))
    return sum(d > e for e in TIER_EDGES)


def select(cands: list[dict]) -> list[dict]:
    """Deterministic camera x tier stratified pick, spread over month and hour."""
    buckets: dict[tuple[str, int], list[dict]] = {}
    for r in cands:
        buckets.setdefault((r["camera"], tier_of(r)), []).append(r)

    picked: list[dict] = []
    used_month: dict[str, int] = {}
    used_hour: dict[int, int] = {}
    # Fill the scarcest cells first so a rare camera/tier is not starved of the
    # clips that also satisfy the diversity preferences.
    cells = [(cam, t) for cam, q in QUOTA.items() for t, n in enumerate(q) for _ in range(n)]
    cells.sort(key=lambda c: len(buckets.get(c, ())))
    for cam, t in cells:
        pool = [r for r in buckets.get((cam, t), ()) if r not in picked]
        if not pool:
            print(f"  warning: no clip for {cam} / {TIER_NAMES[t]}")
            continue

        def score(r):
            has_dn = any(m["dir"] != "up" for m in r["marks"]) or any(not p["up"] for p in r["points"])
            dens = max(len(r["points"]), len(r["marks"]))
            return (
                3 * bool(r["points"])                       # both sources beats ADFG alone
                + 2 * has_dn                                # show downstream events
                # the dense tier is open-ended, so bias it towards clips that
                # are actually dense instead of any clip just over the edge
                + (3.0 * math.log10(dens) if t == len(TIER_EDGES) else 0.0)
                - 1.5 * used_month.get(r["date"][:7], 0)    # spread across the season
                - 1.0 * used_hour.get(r["hour"] // 6, 0),   # and across time of day
                r["stem"],                                  # deterministic tie-break
            )

        best = max(pool, key=score)
        picked.append(best)
        used_month[best["date"][:7]] = used_month.get(best["date"][:7], 0) + 1
        used_hour[best["hour"] // 6] = used_hour.get(best["hour"] // 6, 0) + 1
    picked.sort(key=lambda r: (max(len(r["points"]), len(r["marks"])), r["stem"]))
    return picked


# ------------------------------------------------------------------ drawing

def marker_size(n: int) -> float:
    """Shrink markers as a clip gets denser so the kymograph stays visible."""
    return float(np.interp(n, [1, 10, 60, 150, 400, 900], [17, 12, 5.5, 2.6, 1.4, 0.9]))


def draw_cell(rect, fig, rec: dict) -> None:
    """rect = (x0, y0, w, h) of the image pair in figure fractions; xt over yt, heights 1 : 1.32."""
    meta = json.loads(rec["aris"].read_text())
    fps = float(meta.get("frame_rate") or 10.0)
    xt = np.asarray(Image.open(rec["xt"]))
    yt = np.asarray(Image.open(rec["yt"]))
    dur = xt.shape[1] / fps            # kymograph width == ARIS num_frames

    marks, pts = rec["marks"], rec["points"]
    adfg_up = [m for m in marks if m["dir"] == "up"]
    adfg_dn = [m for m in marks if m["dir"] != "up"]
    cve_up = [p for p in pts if p["up"]]
    cve_dn = [p for p in pts if not p["up"]]
    s_adfg, s_cve = marker_size(len(marks)), marker_size(len(pts))

    x0, y0, w, h = rect
    gap = 0.03 * h
    h_xt = (h - gap) / 2.32
    boxes = ((x0, y0 + h - h_xt, w, h_xt), (x0, y0, w, h - gap - h_xt))
    for row, (im, axis) in enumerate(((xt, "xt"), (yt, "yt"))):
        ax = fig.add_axes(boxes[row])
        ax.imshow(im, aspect="auto", interpolation="antialiased",
                  extent=(0.0, dur, im.shape[0], 0.0))
        if axis == "xt":     # rows are pixel x, so the middle row is the centerline
            ax.axhline(im.shape[0] / 2.0, color=C_CENTER, lw=0.45, alpha=0.55, ls=(0, (4, 3)))

        for grp, col, size, key in ((adfg_up, C_ADFG, s_adfg, "up"), (adfg_dn, C_ADFG, s_adfg, "dn"),
                                    (cve_up, C_CVE, s_cve, "up"), (cve_dn, C_CVE, s_cve, "dn")):
            if not grp:
                continue
            if col is C_ADFG:
                xs = [m["t_sec"] for m in grp]
                ys = [mark_xy_pixels(m, meta)[0 if axis == "xt" else 1] for m in grp]
            else:
                xs = [p["t"] / fps for p in grp]
                ys = [p["x" if axis == "xt" else "y"] for p in grp]
            ax.scatter(xs, ys, s=size, marker="^" if key == "up" else "v", c=col,
                       edgecolors="black", linewidths=0.25 if size > 4 else 0.0,
                       alpha=0.95, zorder=3, clip_on=True)

        ax.set_xlim(0, dur)
        ax.set_ylim(im.shape[0], 0)
        ax.set_yticks([])
        ax.set_ylabel(axis)

        if row == 0:
            ax.set_xticks([])
            cam = CAMERA_SHORT[rec["camera"]]
            cap = "  F-cap" if rec["fcap"] else ""
            ax.set_title(
                f"{rec['stem']}  ·  {cam}\nADFG {len(adfg_up)}▲{len(adfg_dn)}▼"
                f"  ·  CVe {len(cve_up)}▲{len(cve_dn)}▼{cap}")
        else:
            step = 60 if dur <= 420 else 120
            ax.set_xticks(np.arange(0, dur + 1, step))
            ax.set_xlabel("time (s)")


def build(recs: list[dict], out_dir: Path, dpi: int, pdf_dpi: int) -> None:
    """One cell per clip, row-major in density order, at default text sizes; prints below drawn size."""
    n_rows = math.ceil(len(recs) / N_COLS)
    pitch = TITLE_H + IMG_H + FOOT_H + ROW_GAP
    w = LEFT + N_COLS * CELL_W + (N_COLS - 1) * COL_GAP + RIGHT
    h = HEAD + n_rows * pitch
    fig = plt.figure(figsize=(w, h))
    for i, rec in enumerate(recs):
        r, c = divmod(i, N_COLS)
        x0 = LEFT + c * (CELL_W + COL_GAP)
        y0 = h - HEAD - r * pitch - TITLE_H - IMG_H
        draw_cell((x0 / w, y0 / h, CELL_W / w, IMG_H / h), fig, rec)

    def mk(marker, colour, label):
        return Line2D([], [], ls="", marker=marker, ms=4.0, mfc=colour, mec="black",
                      mew=0.3, label=label)

    handles = [
        mk("^", C_ADFG, "ADFG upstream"), mk("v", C_ADFG, "ADFG downstream"),
        mk("^", C_CVE, "CVe upstream"), mk("v", C_CVE, "CVe downstream"),
        Line2D([], [], color=C_CENTER, lw=0.9, ls=(0, (4, 3)), label="camera centerline (xt)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1 - 0.02 / h))
    # (the two explanatory lines under the legend were removed 2026-10-08 on request;
    # that text belongs in the caption)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    extra = _text_artists(fig)
    for ext, d in (("pdf", pdf_dpi), ("png", dpi)):
        out = out_dir / f"kymograph_gallery.{ext}"
        fig.savefig(out, dpi=d, facecolor="white", bbox_inches="tight",
                    pad_inches=PAD_IN, bbox_extra_artists=extra)
        print(f"wrote {out}")
    print(f"  drawn {w:.2f} x {h:.2f} in; prints at "
          f"{print_scale(fig):.2f}x at \\linewidth (use a full-width figure*)")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=FIGURES_DIR)
    ap.add_argument("--dpi", type=int, default=300,
                    help="raster dpi for the .png")
    ap.add_argument("--pdf-dpi", type=int, default=600,
                    help="dpi the kymographs are embedded at in the .pdf; a fish "
                         "streak is only a few columns wide, so 300 loses traces")
    a = ap.parse_args()

    print("collecting candidate clips...", flush=True)
    cands = collect_candidates()
    print(f"  {len(cands)} clips with kymographs + ARIS sidecar + ADFG marks")
    recs = select(cands)
    print(f"selected {len(recs)}:")
    for r in recs:
        print(f"  {TIER_NAMES[tier_of(r)]:9s} {r['camera']:10s} {r['stem']:22s} "
              f"ADFG={len(r['marks']):4d} CVe={len(r['points']):4d} fcap={r['fcap']}")
    build(recs, Path(a.out_dir), a.dpi, a.pdf_dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
