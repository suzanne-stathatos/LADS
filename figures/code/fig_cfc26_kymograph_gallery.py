"""Gallery of CFC26 (Kenai 2018) bayes-kymograph pairs: two random clips per camera, MOT tracks overlaid.

The companion of fig_kymograph_gallery.py (the LADS gallery in the supplement). Same cell
layout -- the xt kymograph (rows = pixel x, middle row = camera centerline) over the yt
kymograph (rows = pixel y / range) on one wall-clock time axis -- and the same bayes
3-channel kymographs (setup/build_cfc26_bayes_kymographs.py mirrors LAD's
raw -> bayesian -> channelwise max-projection path; these are the kymographs the CFC26
kymograph-density counter trained on, via kymographs_lad_layout/). So the two figures differ
only in the data they show: a CFC26 clip is a 20-70 s window cut around tracked fish, so most
columns carry fish signal, whereas a LADS clip is a 600 s recording in which fish are rare.

Overlays come from CFC26's own annotations, the MOT boxes in mot/<root>/<stem>/gt.txt:

  * every track's box-centre trajectory is drawn as a thin line on both views
    (xt row = centre x, yt row = centre y; MOT frames are 1-indexed, kymograph columns 0-indexed,
    t = (frame - 1) / fps as in setup/build_cfc26_crossings_csv.py);
  * the frame where a track crosses the image midline (crossings_all.csv, built by that script)
    gets a triangle: up = upstream, down = downstream, resolved from the ltr/rtl crossing
    direction with the per-camera orientation in eval_count.KENAI_UPSTREAM_IS_LEFT.

Clips are a seeded random sample (--seed) of N_PER_CAM per LAD camera out of every CFC26 Kenai
clip that has a kymograph (1,419), zero-crossing clips included. The selection and every number
a caption might quote go to paper/data/fig_cfc26_kymograph_gallery.json.

Usage:
  python figures/code/fig_cfc26_kymograph_gallery.py
  python figures/code/fig_cfc26_kymograph_gallery.py --seed 3 --out-dir /tmp/x --dpi 200
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import CFC26_DATA

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from paper_style import (  # noqa: E402
    CAMERA_ORDER, CAMERA_SHORT, DATA_DIR, FIGURES_DIR, FULL_WIDTH_IN, PAD_IN,
    _text_artists, print_scale,
)
from eval_count import KENAI_UPSTREAM_IS_LEFT  # noqa: E402

CFC26_ROOT = Path(f"{CFC26_DATA}")
KYMO_ROOT = CFC26_ROOT / "kymographs_lad_layout"   # bayes kymographs under LAD camera names (== kymographs/<group>/)
MOT_ROOT = CFC26_ROOT / "mot"
META_ROOT = CFC26_ROOT / "metadata_jsons"
CROSSINGS_CSV = CFC26_ROOT / "crossings_all.csv"

CAM_TO_GROUP = {"Channel": "kenai-channel", "LeftFar": "kenai-leftbank", "LeftNear": "kenai-leftbank",
                "RightFar": "kenai-rightbank", "RightNear": "kenai-rightbank"}
GROUP_TO_MOT = {"kenai-channel": "channel", "kenai-leftbank": "kenai", "kenai-rightbank": "rightbank"}

N_PER_CAM = 2
N_COLS = 2

# Cell geometry in drawn inches (2026-10-22, matplotlib default text): a two-line 12 pt title, the image
# pair, then 10 pt tick labels and the "time (s)" label. The figure prints below drawn size (see build()).
CELL_W, IMG_H = 4.0, 0.80                     # cell width; xt + yt image height together
TITLE_H, FOOT_H, ROW_GAP = 0.50, 0.46, 0.14   # title block above / tick labels + xlabel below / between rows
LEFT, COL_GAP, RIGHT = 0.35, 0.40, 0.05       # room for the per-cell "xt"/"yt" ylabels
HEAD = 0.40                                   # the legend row on top
STEM = "kymograph_gallery_cfc26"

# Same overlay hues as the LADS gallery, for the same reason: the bayes posteriors paint the
# background blue / cyan / white / green, and magenta and yellow are the hues they never produce.
# Semantics carry over too: magenta = the expert-made annotation (here the MOT box track),
# yellow triangles = midline-crossing events (there CVe clicks, here crossings derived from the track).
C_TRACK = "#ff00cc"
C_CROSS = "#ffd800"
C_CENTER = "#ff3c3c"

# 2018-08-16-JD228_Channel_Stratum1_Set1_CH_2018-08-16_000005_2216_2416
_STEM_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})-JD\d+_(?P<cam>Channel|LeftFar|LeftNear|RightFar|RightNear)"
    r"_Stratum(?P<stratum>\d)_Set\d+_(?P<src>(?:CH|LO|LN|RO|RN)_\d{4}-\d{2}-\d{2}_\d{6})"
    r"_(?P<f0>\d+)_(?P<f1>\d+)$")


# ------------------------------------------------------------------ loading

def load_crossings() -> tuple[dict[str, list[dict]], dict[str, float]]:
    """stem -> midline crossings [{track_id, dir_x, frame_cross}], and stem -> fps."""
    cross: dict[str, list[dict]] = defaultdict(list)
    fps: dict[str, float] = {}
    for r in csv.DictReader(CROSSINGS_CSV.open()):
        if not r["camera_cfc26"].startswith("kenai"):
            continue
        cross[r["stem"]].append({"track_id": int(r["track_id"]), "dir_x": r["direction_x"],
                                 "frame_cross": float(r["frame_cross"])})
        fps[r["stem"]] = float(r["framerate"])
    return cross, fps


def sidecar_fps(stem: str, group: str, m: re.Match) -> float:
    """Frame rate from the ARIS-sidecar metadata JSON (clips with no crossing row)."""
    p = META_ROOT / f"{group}-stratum{m.group('stratum')}" / f"{m.group('src')}.json"
    return float(json.loads(p.read_text())["framerate"])


def load_tracks(stem: str, group: str) -> dict[int, list[tuple[int, float, float]]]:
    """track_id -> [(frame, centre x, centre y)] in time order, from the MOT gt.txt."""
    p = MOT_ROOT / GROUP_TO_MOT[group] / stem / "gt.txt"
    tracks: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    if p.exists():
        for ln in p.read_text().splitlines():
            parts = ln.split(",")
            if len(parts) < 6:
                continue
            f, tid = int(parts[0]), int(parts[1])
            x, y, w, h = (float(v) for v in parts[2:6])
            tracks[tid].append((f, x + w / 2.0, y + h / 2.0))
    return {k: sorted(v) for k, v in tracks.items()}


def load_clip(cam: str, stem: str, cross: dict, fps_map: dict) -> dict:
    m = _STEM_RE.match(stem)
    if m is None:
        raise ValueError(f"unexpected CFC26 stem: {stem}")
    group = CAM_TO_GROUP[cam]
    xt = np.asarray(Image.open(KYMO_ROOT / cam / f"{stem}_xt.png"))
    yt = np.asarray(Image.open(KYMO_ROOT / cam / f"{stem}_yt.png"))
    fps = fps_map.get(stem) or sidecar_fps(stem, group, m)
    tracks = load_tracks(stem, group)
    up_left = KENAI_UPSTREAM_IS_LEFT[cam]
    events = []
    for c in cross.get(stem, []):
        tr = tracks.get(c["track_id"], [])
        fr = c["frame_cross"]
        if tr:
            fs = [t[0] for t in tr]
            x = float(np.interp(fr, fs, [t[1] for t in tr]))
            y = float(np.interp(fr, fs, [t[2] for t in tr]))
        else:                                   # should not happen; fall back to the midline
            x, y = xt.shape[0] / 2.0, yt.shape[0] / 2.0
        # upstream is image-left on the right bank, so a right-to-left crossing is upstream there
        events.append({"t": (fr - 1.0) / fps, "x": x, "y": y,
                       "up": (c["dir_x"] == "ltr") != up_left})
    return {
        "camera": cam, "stem": stem, "src": m.group("src"),
        "f0": int(m.group("f0")), "f1": int(m.group("f1")),
        "fps": fps, "n_frames": int(xt.shape[1]), "dur_s": xt.shape[1] / fps,
        "xt": xt, "yt": yt, "tracks": tracks, "events": events,
        "n_up": sum(e["up"] for e in events), "n_dn": sum(not e["up"] for e in events),
    }


# ------------------------------------------------------------------ selection

def select(seed: int) -> list[tuple[str, str]]:
    """N_PER_CAM clips per camera, drawn uniformly from every CFC26 Kenai clip with a kymograph."""
    rng = random.Random(seed)
    picked = []
    for cam in CAMERA_ORDER:
        stems = sorted(p.name[:-len("_xt.png")] for p in (KYMO_ROOT / cam).glob("*_xt.png"))
        picked += [(cam, s) for s in rng.sample(stems, N_PER_CAM)]
    return picked


# ------------------------------------------------------------------ drawing

def draw_cell(rect, fig, rec: dict) -> None:
    """rect = (x0, y0, w, h) of the image pair in figure fractions; xt over yt, heights 1 : 1.32."""
    fps, dur = rec["fps"], rec["dur_s"]
    x0, y0, w, h = rect
    gap = 0.03 * h
    h_xt = (h - gap) / 2.32
    boxes = ((x0, y0 + h - h_xt, w, h_xt), (x0, y0, w, h - gap - h_xt))
    for row, (im, axis) in enumerate(((rec["xt"], "xt"), (rec["yt"], "yt"))):
        ax = fig.add_axes(boxes[row])
        ax.imshow(im, aspect="auto", interpolation="antialiased",
                  extent=(0.0, dur, im.shape[0], 0.0))
        if axis == "xt":
            ax.axhline(im.shape[0] / 2.0, color=C_CENTER, lw=0.45, alpha=0.55, ls=(0, (4, 3)))

        col = 1 if axis == "xt" else 2
        for tr in rec["tracks"].values():
            # the last MOT box can sit one frame past the clip's last kymograph column
            ts = np.clip([(t[0] - 1.0) / fps for t in tr], 0.0, dur)
            ax.plot(ts, [t[col] for t in tr], color=C_TRACK, lw=0.6, alpha=0.9,
                    solid_capstyle="round", zorder=2, clip_on=True)
        for up in (True, False):
            ev = [e for e in rec["events"] if e["up"] == up]
            if ev:
                ax.scatter([e["t"] for e in ev], [e["x" if axis == "xt" else "y"] for e in ev],
                           s=17, marker="^" if up else "v", c=C_CROSS, edgecolors="black",
                           linewidths=0.3, alpha=0.95, zorder=3, clip_on=True)

        ax.set_xlim(0, dur)
        ax.set_ylim(im.shape[0], 0)
        ax.set_yticks([])
        ax.set_ylabel(axis)

        if row == 0:
            ax.set_xticks([])
            n_tr = len(rec["tracks"])
            ax.set_title(
                f"{rec['src']} [{rec['f0']}–{rec['f1']}]  ·  {CAMERA_SHORT[rec['camera']]}"
                f"\n{n_tr} track{'s' if n_tr != 1 else ''}"
                f"  ·  crossings {rec['n_up']}▲{rec['n_dn']}▼")
        else:
            step = 5 if dur <= 35 else 10 if dur <= 80 else 20
            ax.set_xticks(np.arange(0, dur + 1e-9, step))
            ax.set_xlabel("time (s)")


def build(recs: list[dict], out_dir: Path, dpi: int, pdf_dpi: int) -> None:
    """One cell per clip, one camera per row, sized to print full width (as the LADS gallery)."""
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

    def mk(marker, label):
        return Line2D([], [], ls="", marker=marker, ms=4.0, mfc=C_CROSS, mec="black", mew=0.3, label=label)

    handles = [
        Line2D([], [], color=C_TRACK, lw=1.2, label="MOT track (box center)"),
        mk("^", "upstream crossing"), mk("v", "downstream crossing"),
        Line2D([], [], color=C_CENTER, lw=0.9, ls=(0, (4, 3)), label="camera centerline (xt)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1 - 0.02 / h))

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    extra = _text_artists(fig)
    for ext, d in (("pdf", pdf_dpi), ("png", dpi)):
        out = out_dir / f"{STEM}.{ext}"
        fig.savefig(out, dpi=d, facecolor="white", bbox_inches="tight",
                    pad_inches=PAD_IN, bbox_extra_artists=extra)
        print(f"wrote {out}")
    print(f"  drawn {w:.2f} x {h:.2f} in; prints at "
          f"{print_scale(fig):.2f}x at \\linewidth (use a full-width figure*)")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=FIGURES_DIR)
    ap.add_argument("--dpi", type=int, default=300, help="raster dpi for the .png")
    ap.add_argument("--pdf-dpi", type=int, default=600,
                    help="dpi the kymographs are embedded at in the .pdf (fish streaks are a few columns wide)")
    a = ap.parse_args()

    cross, fps_map = load_crossings()
    recs = [load_clip(cam, stem, cross, fps_map) for cam, stem in select(a.seed)]
    # within a camera's row, the sparser clip goes left
    recs.sort(key=lambda r: (CAMERA_ORDER.index(r["camera"]), r["n_up"] + r["n_dn"], len(r["tracks"]), r["stem"]))
    print(f"selected {len(recs)} (seed {a.seed}):")
    for r in recs:
        print(f"  {r['camera']:10s} {r['stem']}  {r['n_frames']} fr @ {r['fps']:.2f} fps = {r['dur_s']:.1f} s"
              f"  tracks={len(r['tracks'])} up={r['n_up']} dn={r['n_dn']}")
    build(recs, Path(a.out_dir), a.dpi, a.pdf_dpi)

    meta = {
        "seed": a.seed, "n_per_camera": N_PER_CAM,
        "population": {cam: len(list((KYMO_ROOT / cam).glob("*_xt.png"))) for cam in CAMERA_ORDER},
        "clips": [{k: r[k] for k in ("camera", "stem", "src", "f0", "f1", "fps", "n_frames", "dur_s", "n_up", "n_dn")}
                  | {"n_tracks": len(r["tracks"])} for r in recs],
    }
    meta["dur_s_min"] = min(c["dur_s"] for c in meta["clips"])
    meta["dur_s_max"] = max(c["dur_s"] for c in meta["clips"])
    # every CFC26 Kenai clip: duration = kymograph width / the clip's frame rate
    durs = []
    for cam in CAMERA_ORDER:
        for p in (KYMO_ROOT / cam).glob("*_xt.png"):
            stem = p.name[:-len("_xt.png")]
            fps = fps_map.get(stem) or sidecar_fps(stem, CAM_TO_GROUP[cam], _STEM_RE.match(stem))
            durs.append(Image.open(p).size[0] / fps)
    meta["population_dur_s"] = {"n": len(durs), "min": min(durs), "median": float(np.median(durs)),
                                "max": max(durs), "total_h": sum(durs) / 3600.0}
    out = Path(DATA_DIR) / "fig_cfc26_kymograph_gallery.json"
    out.write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
