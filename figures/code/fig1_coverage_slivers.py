"""Figure 1 (fig:cfc22_vs_cfc26_vs_lad): annotation coverage per camera, CFC22 (2018) vs CFC26 (2018) vs LADS (2021).

A self-contained matplotlib figure. The only project import is paper_style.py next to it (print width, type
sizes, frame / panel-title / save helpers shared by every paper figure); the clip definitions and the drawing
live here, no longer in scripts/compare_cfc22_cfc26_coverage.py.

Layout: three stacked panels, one per release, five lanes (cameras) each. Each lane is a coverage map at
CELL_MIN-minute resolution: the season is cut into 10-minute cells and a cell is filled when an annotated clip
overlaps it (overlaps shorter than EDGE_S are ignored, so a 10-minute clip starting a few seconds after the
hour fills one cell, not two). Each panel's lane stack (white ground, lane bands, filled cells) is ONE opaque RGB image
built directly in numpy with exactly one pixel column per 10-minute cell (COVERAGE_ROWS_PER_UNIT rows per lane
unit vertically) and placed with imshow at its true extent, so it is embedded in the PDF at native size (about
14,400 x 510 px, a few hundred kB, no soft mask) and never resampled by matplotlib. At page scale every viewer
averages it to the same tints, so a lane's shade is the share of time annotated (LADS records one 10-minute clip
every 20-60 minutes depending on the camera, so its lanes read as 16-49 % tints; the CFC lanes, at 7-21 % of
their 18 sampled days, are faint by the same rule), and zooming in resolves the individual clips and gaps, one
cell per image pixel. Text and axes stay vector. The x-axis is
the calendar day within the seasonThe x-axis is
the calendar day within the season with the year removed, so the 2018 and 2021 runs line up day-for-day. Drawn
at FIG_W_IN = FULL_WIDTH_IN / PRINT_SCALE (a figure*, so the default-size text prints at PRINT_SCALE of its drawn
size); all text is matplotlib's default text (DejaVu Sans at the rcParams default sizes and weight, plain title
strings, no mathtext).
History. 2026-10-08: one 0.5 pt tick per clip at its start time, judged to over-read coverage (17x a cell).
2026-10-23 (i): cells at true width rasterised by Agg at 3000 dpi: three ~30,000 x 2,800 px images with soft
masks (pdf.js needed 2.3 GB to draw them) and cell edges blurred across pixels. 2026-10-23 (ii): vector runs
with a 0.5 pt printed floor; rejected by the user because the LADS lanes went solid and the 10-minute slices
vanished. 2026-10-23 (iii): this version, the numpy image.

Data definitions
  * CFC22 "annotated clip" = one sub-clip directory under Data/CFC22/annotations_mot/{kenai-train, kenai-val,
    kenai-channel, kenai-rightbank}; CFC26 = one under Data/CFC26/mot/{kenai, channel, rightbank} (the
    per-stratum groups there are the same clips partitioned differently; these three cover every Kenai clip
    exactly once). The directory name encodes the source ARIS recording and the annotated frame span:
        2018-05-27-JD147_LeftFar_Stratum2_Set1_LO_2018-05-27_031004_584_1064
        |__date__|      |camera|          |code|_|__source start__|_|frames|
    Start time = source recording start + first frame / framerate; the framerate comes from the CFC22
    metadata of the same source recording (CFC26 ships none), else the camera-code median. Duration =
    (f1 - f0) / fps. Clip identity across the two releases = (camera code, source date, source time, first
    frame); CFC26 nudged some end frames by one, so the end frame stays out of the key.
  * LADS "annotated clip" = a row of Kenai_2021_Full_Season.csv with a parseable start_date and an expert
    count OR an CVe count (either up/down column != -1); duration = clip_minutes_sampled (median-filled when
    NaN). The annotated unit is the whole ~10-minute clip.

Outputs  figures/paper/coverage_slivers_2018_vs_2021.{pdf,png}
         paper/data/coverage_slivers_2018_vs_2021_stats.json   (the numbers the caption quotes, plus the
         calendar facts behind it: the LADS span is 97 calendar days of which 95 are sampled -- no camera
         recorded on Jun 14-15 -- and the per-camera start dates / long gaps; CFC clip-duration percentiles)

    cd ~/LAD && python figures/code/fig1_coverage_slivers.py \
        [--subplots-dir figures/coverage_slivers_subplots]   # also CFC26 / LADS panels + legend as separate PDFs
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_WORK

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from paper_style import CAMERA_ORDER, CSV_PATH, DATA_DIR, FIGURES_DIR, FULL_WIDTH_IN, PAD_IN, _text_artists, save  # noqa: E402

STEM = "coverage_slivers_2018_vs_2021"

# ---- inputs ---------------------------------------------------------------------------------------------
CFC22_ROOT = Path(f"{LADS_WORK}/CFC22")
CFC26_ROOT = Path(f"{LADS_WORK}/CFC26")
CFC22_KENAI_GROUPS = ["kenai-train", "kenai-val", "kenai-channel", "kenai-rightbank"]
CFC26_KENAI_GROUPS = ["kenai", "channel", "rightbank"]
DEFAULT_FPS = 9.0      # only if a camera code has no CFC22 metadata at all (does not happen on Kenai)

STEM_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})-JD(?P<jd>\d+)"
    r"_(?P<camera>Channel|LeftFar|LeftNear|RightFar|RightNear)"
    r"_Stratum(?P<stratum>\d)_Set(?P<set>\d+)"
    r"_(?P<code>CH|LO|LN|RO|RN)_(?P<src_date>\d{4}-\d{2}-\d{2})_(?P<src_time>\d{6})"
    r"_(?P<f0>\d+)_(?P<f1>\d+)$")

# ---- look -----------------------------------------------------------------------------------------------
# Release colours (not camera colours: lanes are labelled by camera name, colour carries the release).
# Validated with the dataviz six checks on the #f2f2f2 lane surface: normal-vision dE 18.1, worst CVD dE 8.1.
# SERIES['fcap'] orange for LADS was tried and fails against the gold additions (normal-vision dE 10, deutan
# dE 0.8), so LADS keeps the dark red. The gold sits at 2.1:1 on the lane surface, under the 3:1 bar, which
# the checks allow only when identity is also carried in text: it is, in the legend count and the stats JSON.
COLOR_2018 = "#4f9a4f"      # clip annotated in CFC22 and CFC26
COLOR_2021 = "#b0400f"      # LADS
COLOR_NEW = "#d4a017"       # added in CFC26
COLOR_GONE = "#b5179e"      # dropped in CFC26 (one clip)
LANE_BG = "#f2f2f2"
LANE_H = 0.78               # lane height in y units (lanes are 1 apart)
PRINT_SCALE = 0.62          # the figure prints at this fraction of its drawn size, so matplotlib's default 10 pt text
                            # prints at 6.2 pt (2026-10-23: shrunk twice at the user's request, from the 8.8 pt it printed
                            # at when the canvas was FULL_WIDTH_IN wide, to fit the 8-page limit)
FIG_W_IN = FULL_WIDTH_IN / PRINT_SCALE   # 8.8 in: wider than the four-entry legend (~7.9 in), which otherwise sets
                            # the tight bbox width and hence the print scale, whatever the canvas width
FIG_H_IN = 4.6              # figure height; prints ~2.75 in tall (was ~4.6 in before the 8-page cut)
CELL_MIN = 10               # time resolution of the coverage map, minutes (= one LADS clip)
EDGE_S = 30                 # a clip must overlap a cell by at least this many seconds to fill it
COVERAGE_ROWS_PER_UNIT = 100   # image rows per lane unit (lanes are 1 apart): 5.1 units -> 510 rows, ~640 dpi at print
# Drawing order where marks of different colours share a cell (the Aug 16/17 Channel cells hold both shared and
# added CFC26 sub-clips, 29 of them): delta colours sit above the base colours.
DRAW_ORDER = {COLOR_2018: 0.3, COLOR_2021: 0.3, COLOR_NEW: 0.4, COLOR_GONE: 7}

# Both seasons are mapped onto one non-leap reference year so 2018 and 2021 are compared at the same point in
# the run. Feb 29 never enters the May-Aug window, so the mapping is exact.
REF_YEAR = 2001
_ORIGIN = date(REF_YEAR, 1, 1)


# ---- data -----------------------------------------------------------------------------------------------
def _clip_record(camera: str, stem: str, clip_key: tuple, start: datetime, duration_s: float) -> dict:
    """One annotated clip in the shape every panel draws from; `x` is its position on the season axis."""
    tod_h = start.hour + start.minute / 60 + start.second / 3600
    return {"camera": camera, "stem": stem, "clip_key": clip_key, "start": start, "date": start.date(),
            "duration_s": duration_s,
            "x": (start.date().replace(year=REF_YEAR) - _ORIGIN).days + tod_h / 24.0}


def load_cfc22_framerates() -> tuple[dict, dict]:
    """(code, src_date, src_time) -> framerate from the CFC22 metadata, plus the per-camera-code median.

    Every sub-clip of one source recording shares that recording's framerate, so the source key is the right
    granularity and lets CFC26 clips borrow a framerate from the CFC22 metadata.
    """
    by_source: dict[tuple[str, str, str], float] = {}
    by_code: dict[str, list[float]] = defaultdict(list)
    for group in CFC22_KENAI_GROUPS:
        path = CFC22_ROOT / "metadata" / f"{group}.json"
        if not path.exists():
            continue
        for rec in json.loads(path.read_text()):
            m = STEM_RE.match(rec["clip_name"])
            if not m:
                continue
            by_source[(m["code"], m["src_date"], m["src_time"])] = float(rec["framerate"])
            by_code[m["code"]].append(float(rec["framerate"]))
    return by_source, {c: statistics.median(v) for c, v in by_code.items()}


def load_cfc(mot_root: Path, groups: list[str], fps_by_source: dict, fps_by_code: dict, label: str) -> list[dict]:
    """One record per sub-clip directory of a CFC release (Kenai groups only)."""
    rows: list[dict] = []
    unparsed: list[str] = []
    fallback = 0
    for group in groups:
        group_dir = mot_root / group
        if not group_dir.is_dir():
            raise FileNotFoundError(group_dir)
        stems = sorted(p.name for p in group_dir.iterdir()
                       if p.is_dir() and not p.name.startswith("._") and p.name != ".DS_Store")
        for stem in stems:
            m = STEM_RE.match(stem)
            if not m:
                unparsed.append(f"{group}/{stem}")
                continue
            src_key = (m["code"], m["src_date"], m["src_time"])
            fps = fps_by_source.get(src_key)
            if fps is None:
                fps = fps_by_code.get(m["code"], DEFAULT_FPS)
                fallback += 1
            f0, f1 = int(m["f0"]), int(m["f1"])
            src_start = datetime.strptime(f"{m['src_date']} {m['src_time']}", "%Y-%m-%d %H%M%S")
            rows.append(_clip_record(m["camera"], stem, (*src_key, f0),
                                     src_start + timedelta(seconds=f0 / fps), (f1 - f0) / fps))
    if unparsed:
        print(f"  [{label}] {len(unparsed)} unparsed stems, e.g. {unparsed[:3]}")
    if fallback:
        print(f"  [{label}] {fallback}/{len(rows)} clips used the camera-code median framerate "
              f"(no CFC22 metadata for that source recording)")
    return rows


def load_lads(csv_path: str) -> list[dict]:
    """LADS's 2021 Kenai clips: every row with an expert or an CVe count. Rows with neither (-1 in all four
    count columns) are recordings nothing was annotated in, and are dropped."""
    df = pd.read_csv(csv_path)
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    has_expert = ((df["total_expert_reviewed_upstream_count"] != -1)
                  | (df["total_expert_reviewed_downstream_count"] != -1))
    has_cve = (df["total_upstream_count_CVE"] != -1) | (df["total_downstream_count_CVE"] != -1)
    keep = df["start_date"].notna() & (has_expert | has_cve)
    df = df[keep]
    minutes = pd.to_numeric(df["clip_minutes_sampled"], errors="coerce")
    minutes = minutes.fillna(minutes.median())
    rows = [_clip_record(r["camera"], r["video_file"], (r["video_file"],), r["start_date"].to_pydatetime(),
                         float(mins) * 60.0)
            for (_, r), mins in zip(df.iterrows(), minutes)]
    print(f"  [LADS] {len(rows)} annotated clips ({int((~keep).sum())} rows dropped: no expert and no CVe count)")
    return rows


# ---- numbers --------------------------------------------------------------------------------------------
def _hours(rows) -> float:
    return sum(r["duration_s"] for r in rows) / 3600.0


def _fmt_hours(h: float) -> str:
    return f"{h:,.0f} h" if h >= 100 else f"{h:.1f} h"


def _median_day_fraction(rows) -> float:
    """Median share of a sampled day that a (camera, date) actually annotates: the counterweight to the
    fixed-width ticks. ~50 ten-minute LADS clips is a third of a day; ten half-minute CFC excerpts is a third
    of a percent. Without this number the tick density reads as if the releases sampled comparable fractions."""
    per = defaultdict(float)
    for r in rows:
        per[(r["camera"], r["date"])] += r["duration_s"]
    return statistics.median(v / 86400.0 for v in per.values())


def _calendar_facts(rows, gap_hours: float = 6.0) -> dict:
    """Span vs sampled days, whole days with no clip on any camera, and per-camera first/last clip and every
    gap between consecutive clip starts longer than `gap_hours` (the blank stretches in the lanes)."""
    dates = sorted({r["date"] for r in rows})
    span = [dates[0] + timedelta(days=k) for k in range((dates[-1] - dates[0]).days + 1)]
    facts = {"first_date": str(dates[0]), "last_date": str(dates[-1]), "calendar_span_days": len(span),
             "sampled_days": len(dates), "days_with_no_clip_on_any_camera": [str(d) for d in span if d not in set(dates)],
             "per_camera": {}}
    for cam in CAMERA_ORDER:
        starts = sorted(r["start"] for r in rows if r["camera"] == cam)
        if not starts:
            continue
        gaps = [(a, b) for a, b in zip(starts[:-1], starts[1:]) if (b - a) > timedelta(hours=gap_hours)]
        facts["per_camera"][cam] = {
            "clips": len(starts), "first_clip": starts[0].isoformat(sep=" "), "last_clip": starts[-1].isoformat(sep=" "),
            "sampled_days": len({s.date() for s in starts}),
            f"gaps_over_{gap_hours:g}h": [f"{a:%Y-%m-%d %H:%M} -> {b:%Y-%m-%d %H:%M} ({(b - a).total_seconds() / 3600:.1f} h)"
                                          for a, b in gaps]}
    return facts


def _duration_percentiles(rows) -> dict:
    d = sorted(r["duration_s"] for r in rows)
    q = lambda f: d[min(len(d) - 1, int(round(f * (len(d) - 1))))]
    return {"min": round(d[0], 1), "p5": round(q(0.05), 1), "median": round(q(0.5), 1),
            "p95": round(q(0.95), 1), "max": round(d[-1], 1), "n": len(d)}


# ---- drawing --------------------------------------------------------------------------------------------
def _day_x(month: int, day: int) -> int:
    """x of a calendar day, in the same reference-year coordinate as the clip records."""
    return (date(REF_YEAR, month, day) - _ORIGIN).days


_CELL_DAYS = CELL_MIN / 1440.0


def clip_cells(r) -> range:
    """Indices of the CELL_MIN cells a clip fills: every cell it overlaps by at least EDGE_S seconds."""
    c0 = math.floor(r["x"] / _CELL_DAYS)
    end = r["x"] + max(r["duration_s"] - EDGE_S, 0.0) / 86400.0
    return range(c0, max(c0, math.floor(end / _CELL_DAYS)) + 1)


def _major_ticks(x_lo, x_hi) -> list:
    """The 1st and 15th of each month inside the axis: the x tick (and grid line) positions."""
    return [_day_x(m, d) for m in (5, 6, 7, 8) for d in (1, 15) if x_lo <= _day_x(m, d) <= x_hi]


def _rgb(hex_colour: str) -> np.ndarray:
    return np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def coverage_image(rows, color_of, c_lo: int, c_hi: int) -> tuple[np.ndarray, float, float]:
    """One opaque RGB array for a panel: column j is cell c_lo + j, rows run from y_top to y_bot at
    COVERAGE_ROWS_PER_UNIT per lane unit; white ground, LANE_BG lane bands, and a lane's rows filled in the
    release colour wherever the cell is covered (DRAW_ORDER decides where two colours share a cell)."""
    y_top, y_bot = -0.55, len(CAMERA_ORDER) - 0.45
    height = int(round((y_bot - y_top) * COVERAGE_ROWS_PER_UNIT))
    img = np.full((height, c_hi - c_lo, 3), 255, dtype=np.uint8)
    ys = y_top + (np.arange(height) + 0.5) / COVERAGE_ROWS_PER_UNIT
    lane_rows = {cam: np.abs(ys - i) <= LANE_H / 2 for i, cam in enumerate(CAMERA_ORDER)}
    for sel in lane_rows.values():
        img[sel] = _rgb(LANE_BG)
    cells: dict = defaultdict(set)
    for r in rows:
        cells[(r["camera"], color_of(r))].update(clip_cells(r))
    for cam, color in sorted(cells, key=lambda k: DRAW_ORDER.get(k[1], 0.3)):
        cols = np.array(sorted(c - c_lo for c in cells[(cam, color)] if c_lo <= c < c_hi), dtype=int)
        img[np.ix_(lane_rows[cam], cols)] = _rgb(color)
    return img, y_top, y_bot


def draw_panel(ax, rows, color_of, x_lo, x_hi) -> tuple[int, int]:
    """Five camera lanes (LeftNear on top) as one native-resolution image, one pixel column per 10-minute cell;
    returns the image size (columns, rows). interpolation="none" is what makes the PDF backend embed the array
    UNSAMPLED (any other interpolation resamples it to the savefig dpi: 2,983 columns at 300 dpi, five cells per
    pixel); it must also be the only image in the axes (image.composite_image kicks in with two or more)."""
    c_lo, c_hi = math.floor(x_lo / _CELL_DAYS), math.ceil(x_hi / _CELL_DAYS)
    img, y_top, y_bot = coverage_image(rows, color_of, c_lo, c_hi)
    ax.imshow(img, extent=(c_lo * _CELL_DAYS, c_hi * _CELL_DAYS, y_bot, y_top), aspect="auto",
              interpolation="none", zorder=0.2)
    ax.set_yticks(range(len(CAMERA_ORDER)))
    ax.set_yticklabels(CAMERA_ORDER)
    ax.set_ylim(y_bot, y_top)
    ax.set_xlim(x_lo, x_hi)
    return img.shape[1], img.shape[0]


def mark_dropped(ax, x, lane):
    """The one CFC22 clip CFC26 lacks: a purple MARKER (1.8 pt, not a coverage cell: its 22 s would be invisible)
    across the lane where it would sit in (b); the legend names it, no callout."""
    ax.vlines([x], lane - LANE_H / 2, lane + LANE_H / 2, color=COLOR_GONE, linewidth=1.8, zorder=7)


def season_axis(ax, x_lo, x_hi):
    """Month/day ticks on the 1st and 15th, a minor tick per day; the year is deliberately absent."""
    ticks = _major_ticks(x_lo, x_hi)
    ax.set_xticks(ticks)
    ax.set_xticklabels([(_ORIGIN + timedelta(days=t)).strftime("%b %-d") for t in ticks])
    ax.set_xticks([t for t in range(int(x_lo), int(x_hi) + 1) if t not in ticks], minor=True)
    ax.set_xlabel("Day of season")


def _panels(rows26, rows_lad):
    return [
        # ("a", "CFC22", 2018, rows22, lambda r: COLOR_2018),   # all green: the dropped clip is marked in (b) only
        ("CFC26", 2018, rows26, lambda r: COLOR_2018),
        ("LADS", 2021, rows_lad, lambda r: COLOR_2021),
    ]


def _legend_handles(n_added, n_dropped):
    return [
        Line2D([], [], color=COLOR_2018, linewidth=5, label="2018: CFC22 / CFC26"),
        Line2D([], [], color=COLOR_2021, linewidth=5, label="2021: LADS"),
        Line2D([], [], color=COLOR_NEW, linewidth=5, label=f"added in CFC26 ({n_added})"),
        Line2D([], [], color=COLOR_GONE, linewidth=5, label=f"dropped in CFC26 ({n_dropped})"),
    ]


def save_subplots(out_dir: Path, rows26, rows_lad) -> None:
    """CFC26 vs LADS only, for arranging by hand: each panel as its own vector PDF (same width, lanes and x range
    as the combined figure, every panel with its own day-of-season axis) plus a two-entry legend. CFC22 is left
    out, so CFC26 is drawn in one colour (no added / dropped deltas)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = rows26 + rows_lad
    x_lo = min(r["x"] for r in all_rows) - 1.5
    x_hi = max(r["x"] for r in all_rows) + 1.5
    panels = [("a", "CFC26", 2018, rows26, lambda r: COLOR_2018),
              ("b", "LADS", 2021, rows_lad, lambda r: COLOR_2021)]
    for letter, label, year, rows, color_of in panels:
        fig, ax = plt.subplots(figsize=(FIG_W_IN, (FIG_H_IN - 0.3) / 3 + 0.45))
        draw_panel(ax, rows, color_of, x_lo, x_hi)
        ax.set_title(f"({letter}) {label}, Kenai {year}", loc="center")
        season_axis(ax, x_lo, x_hi)
        fig.tight_layout()
        path = out_dir / f"{STEM}_{letter}_{label}.pdf"
        fig.savefig(path, bbox_inches="tight", pad_inches=PAD_IN)
        plt.close(fig)
        print(f"wrote {path}")
    fig = plt.figure(figsize=(FIG_W_IN, 0.4))
    fig.legend(handles=[Line2D([], [], color=COLOR_2018, linewidth=5, label="2018: CFC26"),
                        Line2D([], [], color=COLOR_2021, linewidth=5, label="2021: LADS")],
               loc="center", ncol=2)
    path = out_dir / f"{STEM}_legend.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=PAD_IN)
    plt.close(fig)
    print(f"wrote {path}")


def draw_figure(rows26, rows_lad):
    panels = _panels(rows26, rows_lad)
    all_rows = rows26 + rows_lad
    x_lo = min(r["x"] for r in all_rows) - 1.5
    x_hi = max(r["x"] for r in all_rows) + 1.5

    fig, axes = plt.subplots(2, 1, figsize=(FIG_W_IN, FIG_H_IN), sharex=True)
    image_px = {}
    for ax, (label, year, rows, color_of) in zip(axes, panels):
        image_px[label] = draw_panel(ax, rows, color_of, x_lo, x_hi)
        ndays = len({r["date"] for r in rows})
        ax.set_title(f"Kenai {year}", loc="center")#: {len(rows):,} clips, "
                    #  f"{_fmt_hours(_hours(rows))} annotated, {ndays} sampled days", loc="left")

    season_axis(axes[-1], x_lo, x_hi)
    # fig.legend(handles=_legend_handles(n_added, len(dropped)), loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.6)
    return fig, image_px


def _cell_stats(rows, color_of) -> dict:
    """Filled cells per camera, their share of the cells on sampled days, and how many cells a clip fills."""
    per_cam: dict = defaultdict(set)
    days: dict = defaultdict(set)
    n_cells = Counter()
    for r in rows:
        cs = clip_cells(r)
        per_cam[r["camera"]].update(cs)
        days[r["camera"]].add(r["date"])
        n_cells[len(cs)] += 1
    cells_per_day = 1440 // CELL_MIN
    return {"filled_cells": {c: len(per_cam[c]) for c in CAMERA_ORDER if c in per_cam},
            "share_of_cells_on_sampled_days_pct": {c: round(100 * len(per_cam[c]) / (cells_per_day * len(days[c])), 1)
                                                   for c in CAMERA_ORDER if c in per_cam},
            "cells_per_clip": dict(sorted(n_cells.items()))}


# ---- main -----------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subplots-dir", type=Path,
                    help="also save CFC26 and LADS panels (no CFC22) and a 2-entry legend, each as its own PDF, into this dir")
    args = ap.parse_args()
    fps_by_source, fps_by_code = load_cfc22_framerates()
    # rows22 = load_cfc(CFC22_ROOT / "annotations_mot", CFC22_KENAI_GROUPS, fps_by_source, fps_by_code, "CFC22")
    rows26 = load_cfc(CFC26_ROOT / "mot", CFC26_KENAI_GROUPS, fps_by_source, fps_by_code, "CFC26")
    rows_lad = load_lads(CSV_PATH)

    # keys22 = {r["clip_key"] for r in rows22}
    keys26 = {r["clip_key"] for r in rows26}
    # dropped = [r for r in rows22 if r["clip_key"] not in keys26]
    # added = [r for r in rows26 if r["clip_key"] not in keys22]

    if args.subplots_dir:
        save_subplots(args.subplots_dir, rows26, rows_lad)
    fig, image_px = draw_figure(rows26, rows_lad)
    scale = save(fig, STEM, FULL_WIDTH_IN)
    # The PDF has the image unsampled (interpolation "none"). For the 200 dpi PNG, where Agg must downsample
    # ~14,400 columns to ~1,600, "none" degrades to nearest and picks cells at random; rewrite the PNG with
    # area-averaging so its lanes read as the same tints as the PDF at page scale.
    for ax in fig.axes:
        for im in ax.images:
            im.set_interpolation("antialiased")
    fig.savefig(Path(FIGURES_DIR) / f"{STEM}.png", bbox_inches="tight", pad_inches=PAD_IN, dpi=200,
                bbox_extra_artists=_text_artists(fig))
    plt.close(fig)


if __name__ == "__main__":
    main()
