"""Figure 2 (fig:data_overview) and its supplement companion (fig:data_overview_supp), drawn at print size.

Figure 2, stem `dataset_overview`: one row of three panels at \\textwidth (FULL_WIDTH_IN).
  (a) clips per camera
  (b) clips with counts                                   all / has expert / has CVe, F-cap-hit subset, with a legend
  (c) fish per clip, raw expert vs TailFill (F-cap-corrected) log-log; the zero-fish clips are one bar at
                                                          x = 10^-0.5 on the same log axis, its tick labelled "0"
  --donut also writes figures/explore/dataset_overview_donut.{pdf,png}: panel (b) alone as a nested donut, a
  comparison for the author (not a paper figure; an in-axes legend wider than a 2 in panel defeats fit_width).

Supplement, stem `dataset_overview_supp`: the two per-camera panels moved out of Figure 2 on 2026-10-16,
stacked at \\columnwidth (COL_WIDTH_IN) so a single-column `figure` prints them at 1.00x.
  (a) storage per camera, TB, estimated full season       size cache (paper/data/dataset_overview_sizes.json)
  (b) native frame rate per camera                        share of clips at each fps, from the per-clip sidecars

Since 2026-10-27 the paper includes NEITHER of those two: fig:data_overview moved whole into the supplement
(sec:setup_supp) and absorbed the supplement companion, so the included file is the combined figure, stem
`dataset_overview_combined`, a `figure*` at \\textwidth printed at MAIN_SCALE like Figure 2 was:
  row 1  (a) (b) (c)   exactly Figure 2's row
  row 2      (d) (e)   the storage and frame-rate panels, centred under it at the same panel width
                       (6-column grid, two columns per panel, the bottom row offset by one)
The two older stems are still written for comparison / in case the split is restored.

The recording days per camera (Figure 2's old panel (b)) are no longer drawn: the season total is the
"Recording days (Kenai)" row of tab:datasets and the per-camera days are in that table's caption. They are
still computed (days_stats) and written to the numbers JSON.

All text is matplotlib's default text (DejaVu Sans at the rcParams default sizes and weight: 10 pt ticks,
labels, legend and bar labels, 12 pt plain "(a) ..." titles, no mathtext), as in fig1_coverage_slivers.py;
the shared FONT sizes, paper_frame() and panel_title() of paper_style.py are not used here. No panel carries
a boxed total (removed 2026-10-08): the captions state those numbers. Since 2026-10-23 (b) has a legend naming
its four colours, the "ADFG > 0" bar is gone (the zero-fish clips are drawn in (c) instead), the camera bars of
(a) and the supplement's storage panel have no edges, and CVe is SERIES["cve"] brown, not the Channel green.

Definitions follow scripts/dataset_overview_panel.py and dataset_analysis.py exactly:
  * has_expert  : either total_expert_reviewed_{up,down}stream_count != -1
  * has_cve     : either total_{up,down}stream_count_CVE != -1
  * expert_total: up + down with -1 -> 0;  expert_total_fcap: extrapolated_expert_*_count_per_clip likewise
    (equals the raw count on non-cap-hit clips, F*T/t5 + kings on cap-hit clips)
  * F-cap-hit   : fcap_correction_applied == 1
  * storage reuses the cached per-clip .aris size scan: clips not on disk are imputed with the per-camera
    mean of those that are, so the total is a full-season estimate (dataset_overview_panel.measure_sizes).
  * frame rate reads 'frame_rate' from $LADS_DATA/aris_jsons/Kenai_<camera>_<clip stem>_expertgt.json
    and caches the table to paper/data/clip_frame_rates.csv (--rescan-fps rebuilds it).

Every number in the panels is recomputed from the CSV; the recomputed caption numbers are printed at the end
and written to paper/data/dataset_overview_numbers.json.

    python figures/code/fig2_dataset_overview.py [--rescan-fps]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_REPO

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
from matplotlib.ticker import (FixedFormatter, FixedLocator, FuncFormatter, LogLocator, MultipleLocator,  # noqa: E402
                               NullFormatter)

from paper_style import (  # noqa: E402
    CAMERA_COLORS, CAMERA_ORDER, CAMERA_SHORT, COL_WIDTH_IN, CSV_PATH, DATA_DIR, FULL_WIDTH_IN, SERIES,
    print_scale, save,
)

STEM = "dataset_overview"            # Figure 2: 1 x 3 at \textwidth
STEM_DONUT = "dataset_overview_donut"  # --donut: panel (b) alone as a nested donut, written to EXPLORE_DIR
EXPLORE_DIR = Path(f"{LADS_REPO}/figures/explore")
STEM_SUPP = "dataset_overview_supp"  # supplement: 2 x 1 at \columnwidth
STEM_COMBINED = "dataset_overview_combined"  # the included figure since 2026-10-27: (a)-(c) over (d)-(e), \textwidth
MAIN_SCALE = 0.9               # Figure 2 prints at this scale (default 10 pt text needs the room)
FIG_H_IN = 3.1                 # one row of panels with 10 pt axis text and 12 pt titles
SUPP_H_IN = 5.0                # two stacked panels, same per-panel height as Figure 2's row
COMBINED_H_IN = 5.7            # Figure 2's row (3.1) over a slightly shorter row of per-camera panels (no x labels)
COMBINED_ROW_RATIOS = (1.0, 0.84)
SIZE_CACHE = Path(DATA_DIR) / "dataset_overview_sizes.json"      # copied from plots/dataset_analysis_out/
SIZE_CACHE_SRC = Path(f"{LADS_REPO}/plots/dataset_analysis_out/dataset_overview_sizes.json")
FPS_CACHE = Path(DATA_DIR) / "clip_frame_rates.csv"
NUMBERS_OUT = Path(DATA_DIR) / "dataset_overview_numbers.json"
ARIS_JSON_DIR = Path(f"{LADS_DATA}/aris_jsons")

E_UP = "total_expert_reviewed_upstream_count"
E_DN = "total_expert_reviewed_downstream_count"
S_UP = "total_upstream_count_CVE"
S_DN = "total_downstream_count_CVE"
F_UP = "extrapolated_expert_upstream_count_per_clip"
F_DN = "extrapolated_expert_downstream_count_per_clip"

CAM_FACE = [CAMERA_COLORS[c] for c in CAMERA_ORDER]   # no bar edges, the pale far-bank bars included (2026-10-23)
BAR_W = 0.7
Y_MIN_C = 0.7                  # bottom of the log y-axis of (c): the "0" bar and the histogram start here
X_ZERO = 10 ** -0.5            # where (c) draws the zero-fish bar on its log x-axis, ticked "0" (user: "plot it at
HALF_W_DEC = 0.075             # epsilon", no broken axis, 2026-10-23); half-width in decades, about one histogram bin
C_NONE = "#d9d9d9"             # donut variant only: the complement of a ring ("no count" / "no CVe")


# ----------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------

def load(csv_path: str = CSV_PATH) -> pd.DataFrame:
    """Same sentinel handling as dataset_analysis.load() / dataset_overview_panel.load()."""
    df = pd.read_csv(csv_path, low_memory=False)
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["date"] = df["start_date"].dt.date
    df["has_expert"] = (df[E_UP] != -1) | (df[E_DN] != -1)
    df["has_cve"] = (df[S_UP] != -1) | (df[S_DN] != -1)
    for col in (E_UP, E_DN, S_UP, S_DN, F_UP, F_DN):
        df[col] = df[col].where(df[col] != -1)
    df["expert_total"] = df[E_UP].fillna(0) + df[E_DN].fillna(0)
    df["expert_total_fcap"] = df[F_UP].fillna(0) + df[F_DN].fillna(0)
    df["fcap_hit"] = df["fcap_correction_applied"] == 1
    return df


def load_sizes(n_rows: int) -> dict:
    """Per-camera GB (estimated full season) from the cached .aris size scan, read from paper/data."""
    if not SIZE_CACHE.exists():
        SIZE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        SIZE_CACHE.write_text(SIZE_CACHE_SRC.read_text())
        print(f"copied {SIZE_CACHE_SRC} -> {SIZE_CACHE}")
    sizes = json.loads(SIZE_CACHE.read_text())
    if sizes.get("csv_rows") != n_rows:
        print(f"WARNING: size cache was built on {sizes.get('csv_rows')} rows, CSV has {n_rows}")
    return sizes


def sidecar_path(cam: str, video_file: str) -> Path:
    return ARIS_JSON_DIR / f"Kenai_{cam}_{os.path.splitext(str(video_file))[0]}_expertgt.json"


def load_frame_rates(df: pd.DataFrame, rescan: bool) -> pd.DataFrame:
    """(camera, video_file, frame_rate) for every clip; NaN when the sidecar is missing or has no rate."""
    if FPS_CACHE.exists() and not rescan:
        fr = pd.read_csv(FPS_CACHE)
        if fr["video_file"].fillna("").tolist() == df["video_file"].fillna("").tolist():
            print(f"using cached frame rates from {FPS_CACHE} (--rescan-fps to redo)")
            return fr
        print("frame-rate cache does not match the CSV; rebuilding")
    print(f"reading frame_rate from {len(df):,} sidecars under {ARIS_JSON_DIR} ...")
    rows, n_missing, n_bad = [], 0, 0
    for cam, vf in zip(df["camera"], df["video_file"]):
        fr = np.nan
        p = sidecar_path(cam, vf)
        if not p.exists():
            n_missing += 1
        else:
            try:
                with open(p) as fh:
                    v = json.load(fh).get("frame_rate")       # stored as a float or a string
                fr = float(v)
            except (OSError, ValueError, TypeError):
                n_bad += 1
        rows.append((cam, vf, fr))
    fr = pd.DataFrame(rows, columns=["camera", "video_file", "frame_rate"])
    FPS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    fr.to_csv(FPS_CACHE, index=False)
    print(f"  wrote {FPS_CACHE}: {n_missing} clips without a sidecar, {n_bad} without a usable frame_rate")
    return fr


def frame_rate_stats(fr: pd.DataFrame) -> dict:
    """Per camera: n, median / min / max fps, modal rate (to 0.01 fps) and its share of clips."""
    out = {}
    for cam in CAMERA_ORDER:
        v = fr.loc[fr["camera"] == cam, "frame_rate"].dropna()
        vc = v.round(2).value_counts()
        out[cam] = {
            "n": int(len(v)), "median": float(v.median()), "min": float(v.min()), "max": float(v.max()),
            "mode": float(vc.index[0]), "mode_share_pct": float(100 * vc.iloc[0] / len(v)),
            "n_distinct_0p01": int(len(vc)),
        }
    return out


def days_stats(df: pd.DataFrame) -> dict:
    """Recording days (calendar dates with >= 1 clip) per camera and over the season. Not drawn since
    2026-10-16: the season total is the "Recording days (Kenai)" row of tab:datasets and the per-camera days
    are in that table's caption."""
    days = df.groupby("camera")["date"].nunique().reindex(CAMERA_ORDER).fillna(0).astype(int)
    return {"per_camera_days": {c: int(days[c]) for c in CAMERA_ORDER}, "season_days": int(df["date"].nunique()),
            "first_clip": str(df["start_date"].min()), "last_clip": str(df["start_date"].max())}


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------

def _frame(ax, xlab=None, ylab=None, grid_axis="y"):
    """Plain axis labels; frame, ticks and text stay at matplotlib's defaults (grid_axis kept for callers)."""
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)
    return ax


def _k_fmt(v, _):
    """1, 10, 100, 1k, 10k, 100k: short enough for 10 pt tick labels on a 2-inch panel."""
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def _k_formatter(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(FuncFormatter(_k_fmt))


_BAR_LABELS: list[tuple[plt.Axes, list]] = []     # (axes, its bar labels in x order), for _lift_overlapping_labels


def _camera_bars(ax, values, fmt="{:,.0f}", headroom=1.25):
    x = np.arange(len(CAMERA_ORDER))
    bars = ax.bar(x, values, width=BAR_W, color=CAM_FACE, linewidth=0)
    top = max(values)
    texts = [ax.text(b.get_x() + b.get_width() / 2, v + top * 0.02, fmt.format(v), ha="center", va="bottom")
             for b, v in zip(bars, values)]
    _BAR_LABELS.append((ax, texts))
    ax.set_xticks(x)
    ax.set_xticklabels([CAMERA_SHORT[c] for c in CAMERA_ORDER])
    ax.set_xlim(-0.6, len(CAMERA_ORDER) - 0.4)
    ax.set_ylim(0, top * headroom)
    return bars


def _lift_overlapping_labels(fig, gap_pt=1.5):
    """Where two neighbouring bar labels overlap (10 pt "0.88" and "0.89" over the near-equal CH and RN bars
    of the storage panel at 2-inch panel widths), lift the right one to clear the left one, and raise the
    y-limit if it then leaves the axes. Needs a laid-out figure: call after fig.canvas.draw()."""
    r = fig.canvas.get_renderer()
    gap_px = gap_pt / 72 * fig.dpi
    for ax, texts in _BAR_LABELS:
        prev = None
        y_top = ax.get_ylim()[1]
        for t in texts:
            bb = t.get_window_extent(r)
            if prev is not None and bb.overlaps(prev):
                x, y = t.get_position()
                y_px = ax.transData.transform((x, y))[1] + (prev.y1 - bb.y0) + gap_px
                t.set_position((x, ax.transData.inverted().transform((0, y_px))[1]))
                bb = t.get_window_extent(r)
            y_top = max(y_top, ax.transData.inverted().transform((0, bb.y1 + gap_px))[1])
            prev = bb
        ax.set_ylim(0, y_top)


# ----------------------------------------------------------------------------------------------------------
# panels (each takes its letter, so the two figures can letter them independently)
# ----------------------------------------------------------------------------------------------------------

def panel_clips_per_camera(ax, df: pd.DataFrame, letter: str) -> dict:
    counts = df["camera"].value_counts().reindex(CAMERA_ORDER).fillna(0).astype(int)
    _camera_bars(ax, counts.values, fmt="{:,d}")
    _frame(ax, ylab="# clips")   # the corpus total goes to the caption, not the panel
    _k_formatter(ax)
    ax.set_title(f"({letter}) Clips per camera")
    return {"per_camera_clips": {c: int(counts[c]) for c in CAMERA_ORDER}}


def _counts(df: pd.DataFrame) -> dict:
    """The numbers behind (b), shared by the bar and the donut version (JSON keys unchanged since 2026-10-16).

    n_expert_nonzero is no longer drawn in (b) (the zero-fish clips are a bar in (c) instead) but stays in
    the JSON; the F-cap correction never moves it (it rescales an already non-zero count), which is asserted.
    """
    n_total = len(df)
    n_expert = int(df["has_expert"].sum())
    n_nonzero = int((df["has_expert"] & (df["expert_total"] > 0)).sum())
    n_nonzero_fcap = int((df["has_expert"] & (df["expert_total_fcap"] > 0)).sum())
    assert n_nonzero == n_nonzero_fcap, f"F-cap changed the non-zero clip count ({n_nonzero} vs {n_nonzero_fcap})"
    n_cve = int(df["has_cve"].sum())
    n_hit = int(df["fcap_hit"].sum())
    return {"n_clips": n_total, "n_has_expert": n_expert, "pct_has_expert": round(100 * n_expert / n_total, 2),
            "n_expert_nonzero": n_nonzero, "pct_expert_nonzero": round(100 * n_nonzero / n_total, 2),
            "n_has_cve": n_cve, "pct_has_cve": round(100 * n_cve / n_total, 2),
            "n_fcap_hit": n_hit, "pct_fcap_hit_of_expert": round(100 * n_hit / n_expert, 2),
            "pct_fcap_hit_of_all": round(100 * n_hit / n_total, 2)}


def panel_clips_with_counts(ax, df: pd.DataFrame, letter: str) -> dict:
    """all / has expert / has CVe, with the F-cap-hit subset of the expert bar in orange, and a legend naming
    the four colours (the x ticks name the bars; the legend is what names the orange subset)."""
    d = _counts(df)
    n_total, n_expert, n_cve, n_hit = d["n_clips"], d["n_has_expert"], d["n_has_cve"], d["n_fcap_hit"]
    labels = ["all\nclips", "ADFG", "CVe"]
    vals = [n_total, n_expert, n_cve]
    x = np.arange(3)
    w = 0.72
    ax.bar(x[[0]], [n_total], width=w, color=SERIES["all"], label="all clips")
    ax.bar(x[[1]], [n_expert], width=w, color=SERIES["raw"], label="ADFG count")
    ax.bar(x[[1]], [n_hit], width=w, color=SERIES["fcap"], label="F-cap hit")
    ax.bar(x[[2]], [n_cve], width=w, color=SERIES["cve"], label="CVe clicks")
    # bars 0 and 1 are the same height, so their labels are pushed outward to keep a gap between them
    align = [("right", w / 2), ("left", -w / 2), ("center", 0)]
    for xi, v, (ha, dx) in zip(x, vals, align):
        pct = "100%" if v == n_total else f"{100 * v / n_total:.1f}%"
        ax.text(xi + dx, v + n_total * 0.02, f"{v:,}\n{pct}", ha=ha, va="bottom", linespacing=1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-1.0, 2.6)       # bar 0's outward 10 pt label must stay right of the y spine
    ax.set_ylim(0, n_total * 1.85)   # the two-row legend sits above the tall bars' two-line labels
    ax.legend(loc="upper center", ncol=2, handlelength=0.9, handletextpad=0.4, columnspacing=0.8,
              borderaxespad=0.2, borderpad=0.3, labelspacing=0.3)
    _frame(ax, ylab="# clips")
    _k_formatter(ax)
    ax.set_title(f"({letter}) Clips with counts")
    return d


def panel_counts_donut(ax, df: pd.DataFrame, letter: str) -> dict:
    """--donut comparison: (b) as a nested donut. Outer ring = all clips split into ADFG without / with an F-cap
    hit / no count; inner ring = the CVe subset. The sets overlap (CVe clips are ADFG clips, 259 of them cap-hit),
    so one ring cannot show all three bars of the bar version; that is the case against this form."""
    d = _counts(df)
    n_total, n_expert, n_cve, n_hit = d["n_clips"], d["n_has_expert"], d["n_has_cve"], d["n_fcap_hit"]
    pct = lambda v: f"{100 * v / n_total:.1f}%"
    outer = [n_expert - n_hit, n_hit, n_total - n_expert]
    ax.pie(outer, radius=1.0, colors=[SERIES["raw"], SERIES["fcap"], C_NONE], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.34, edgecolor="white", linewidth=1.0),
           labels=[f"ADFG count ({pct(n_expert)})", f"F-cap hit ({pct(n_hit)})", f"no count ({pct(n_total - n_expert)})"],
           labeldistance=None)
    ax.pie([n_cve, n_total - n_cve], radius=0.62, colors=[SERIES["cve"], C_NONE], startangle=90,
           counterclock=False, wedgeprops=dict(width=0.24, edgecolor="white", linewidth=1.0),
           labels=[f"CVe clicks ({pct(n_cve)})", None], labeldistance=None)
    ax.text(0, 0, f"{n_total:,}\nclips", ha="center", va="center")
    ax.set(xlim=(-1.7, 1.7), ylim=(-1.95, 1.05))     # the rings in the upper part, the legend below them
    ax.set_aspect("equal", adjustable="box")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="lower center", ncol=2, handlelength=1.0, handletextpad=0.5, columnspacing=0.8,
              borderaxespad=0.0, frameon=False)
    ax.set_title(f"({letter}) Clips with counts")
    return d


def panel_fish_hist(ax, df: pd.DataFrame, letter: str) -> dict:
    """Raw expert (filled) vs TailFill-corrected (step) fish per clip, log-log, same bin edges for both.

    Zero cannot sit on a log axis, so the zero-fish clips are one bar at X_ZERO, half a decade left of 1, with
    its major tick labelled "0" and no minor ticks below 1. The bar is drawn in both series' styles because the
    count is the same for both: the correction rescales a non-zero count and never turns a 0 into a non-zero
    (asserted).
    """
    expert = df[df["has_expert"]]
    raw, cor = expert["expert_total"], expert["expert_total_fcap"]
    n_zero = int((raw == 0).sum())
    assert n_zero == int((cor == 0).sum()), "F-cap changed the zero-fish clip count"
    bins = np.logspace(0, np.log10(max(raw.max(), cor.max())), 45)
    ax.hist(raw[raw > 0], bins=bins, color=SERIES["raw"], alpha=0.75, edgecolor="white", linewidth=0.3,
            label="raw expert (ADFG)")
    ax.hist(cor[cor > 0], bins=bins, histtype="step", color=SERIES["fcap"], linewidth=1.6,
            label="TailFill")
    left, right = X_ZERO * 10 ** -HALF_W_DEC, X_ZERO * 10 ** HALF_W_DEC
    ax.bar(left, n_zero, width=right - left, align="edge", color=SERIES["raw"], alpha=0.75, linewidth=0)
    ax.bar(left, n_zero, width=right - left, align="edge", fill=False, edgecolor=SERIES["fcap"], linewidth=1.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    decades = [1, 10, 100, 1000]
    ax.xaxis.set_major_locator(FixedLocator([X_ZERO] + decades))
    ax.xaxis.set_major_formatter(FixedFormatter(["0"] + [_k_fmt(v, None) for v in decades]))
    ax.xaxis.set_minor_locator(FixedLocator([m * d for d in decades for m in range(2, 10)]))   # none below 1
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    _k_formatter(ax, "y")
    ax.set_xlim(X_ZERO * 10 ** -0.2, ax.get_xlim()[1])
    _frame(ax, xlab="fish per clip (up + down)", ylab="# clips", grid_axis="both")
    ax.set_ylim(Y_MIN_C, 1.5e5)      # 1.5 decades of headroom above the peak so the legend covers no bars
    ax.legend(loc="upper right")
    ax.set_title(f"({letter}) Fish per clip (log–log)")
    pct_zero = float((raw == 0).mean() * 100)
    return {"n_expert_clips": int(len(raw)), "n_zero_fish": n_zero, "pct_zero_fish": round(pct_zero, 2),
            "raw_mean": round(float(raw.mean()), 3), "raw_max": int(raw.max()),
            "fcap_mean": round(float(cor.mean()), 3), "fcap_max": int(cor.max()),
            "raw_p50": float(raw.quantile(.5)), "raw_p95": float(raw.quantile(.95)),
            "fcap_p50": float(cor.quantile(.5)), "fcap_p95": float(cor.quantile(.95))}


def panel_storage(ax, sizes: dict, letter: str) -> dict:
    gb = pd.Series(sizes["per_camera_gb_estimated"]).reindex(CAMERA_ORDER).fillna(0)
    _camera_bars(ax, (gb / 1000).values, fmt="{:.2f}")
    _frame(ax, ylab="TB")   # the caption says these are estimated full-season sizes and gives the total
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title(f"({letter}) Storage per camera")
    return {"per_camera_gb": {c: round(float(gb[c]), 1) for c in CAMERA_ORDER},
            "tb_estimated_total": round(float(sizes["tb_estimated_total"]), 3),
            "clips_present_on_disk": int(sizes["clips_present_on_disk"])}


def panel_frame_rate(ax, fr: pd.DataFrame, letter: str) -> dict:
    """Share of each camera's clips at each native frame rate (nearest whole fps), as a grey cell matrix.

    The ARIS rates are 6.8-10.6 fps and cluster tightly around whole numbers (LeftNear/LeftFar spread over
    7.0-7.2), so the nearest-fps bin is the honest resolution at this size; the exact per-camera median, min,
    max and modal rate go to the caption via frame_rate_stats().
    """
    ok = fr.dropna(subset=["frame_rate"]).copy()
    # nearest whole fps; the 18 LeftFar clips at 10.64 fps (0.3%) go into the 10 row rather than an "11" row
    ok["fps_bin"] = ok["frame_rate"].round().astype(int).clip(upper=10)
    rates = sorted(ok["fps_bin"].unique())
    share = np.zeros((len(rates), len(CAMERA_ORDER)))
    for j, cam in enumerate(CAMERA_ORDER):
        v = ok.loc[ok["camera"] == cam, "fps_bin"]
        for i, r in enumerate(rates):
            share[i, j] = 100 * (v == r).mean()
    # whole percents that still sum to 100 down each column (largest remainder), so the panel reads as a
    # share-out of each camera's clips rather than a set of independently rounded numbers
    shown = np.zeros_like(share, dtype=int)
    for j in range(len(CAMERA_ORDER)):
        col = share[:, j]
        base = np.floor(col).astype(int)
        for i in np.argsort(-(col - base))[:int(round(col.sum())) - int(base.sum())]:
            base[i] += 1
        shown[:, j] = base
        assert shown[:, j].sum() == 100, (CAMERA_ORDER[j], col, base)
    ax.imshow(share, cmap="Greys", vmin=0, vmax=115, aspect="auto", origin="lower",
              extent=(-0.5, len(CAMERA_ORDER) - 0.5, -0.5, len(rates) - 0.5))
    for i in range(len(rates)):
        for j in range(len(CAMERA_ORDER)):
            if share[i, j] <= 0:
                continue
            ax.text(j, i, f"{shown[i, j]:d}", ha="center", va="center",
                    color="white" if share[i, j] > 55 else "black")
    ax.set_xticks(range(len(CAMERA_ORDER)))
    ax.set_xticklabels([CAMERA_SHORT[c] for c in CAMERA_ORDER])
    ax.set_yticks(range(len(rates)))
    ax.set_yticklabels([str(r) for r in rates])
    ax.set_ylabel("fps")   # the caption states these are nearest-whole bins
    ax.set_ylim(-0.5, len(rates) - 0.5)
    ax.set_title(f"({letter}) Frame rate (% of clips)")
    table = {cam: {str(r): round(float(share[i, j]), 2) for i, r in enumerate(rates)}
             for j, cam in enumerate(CAMERA_ORDER)}
    return {"fps_bin_share_pct": table, "n_clips_with_rate": int(len(ok)),
            "n_clips_without_rate": int(fr["frame_rate"].isna().sum())}


# ----------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------

def build_main(df: pd.DataFrame, width_in: float) -> tuple[plt.Figure, dict]:
    """Figure 2 on a canvas `width_in` wide: (a) clips per camera, (b) clips with counts, (c) fish per clip."""
    _BAR_LABELS.clear()
    fig = plt.figure(figsize=(width_in, FIG_H_IN), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.03, hspace=0.04)
    axs = fig.subplots(1, 3)
    nums = {}
    nums["a_clips_per_camera"] = panel_clips_per_camera(axs[0], df, "a")
    nums["b_clips_with_counts"] = panel_clips_with_counts(axs[1], df, "b")
    nums["c_fish_hist"] = panel_fish_hist(axs[2], df, "c")
    fig.canvas.draw()                  # runs the layout so label extents can be measured
    _lift_overlapping_labels(fig)
    return fig, nums


def build_donut_preview(df: pd.DataFrame) -> plt.Figure:
    """Panel (b) as a nested donut on its own 2.7 in canvas (about the width Figure 2's panels print at)."""
    fig = plt.figure(figsize=(2.7, 3.1))       # no constrained layout: it collapses a fixed-aspect axes
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.9)   # with a wide in-axes legend
    panel_counts_donut(fig.add_subplot(), df, "b")
    return fig


def build_supp(sizes: dict, fr: pd.DataFrame, width_in: float) -> tuple[plt.Figure, dict]:
    """The supplement figure on a canvas `width_in` wide: (a) storage per camera over (b) frame rate."""
    _BAR_LABELS.clear()
    fig = plt.figure(figsize=(width_in, SUPP_H_IN), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.03, hspace=0.06)
    axs = fig.subplots(2, 1)
    nums = {}
    nums["supp_a_storage"] = panel_storage(axs[0], sizes, "a")
    nums["supp_b_frame_rate"] = panel_frame_rate(axs[1], fr, "b")
    fig.canvas.draw()
    _lift_overlapping_labels(fig)
    return fig, nums


def build_combined(df: pd.DataFrame, sizes: dict, fr: pd.DataFrame, width_in: float) -> tuple[plt.Figure, dict]:
    """The included figure since 2026-10-27, on a canvas `width_in` wide: Figure 2's row (a) clips per camera,
    (b) clips with counts, (c) fish per clip, over (d) storage per camera and (e) frame rate, the bottom pair
    centred at about the same panel width (a 6-column grid, two columns per panel, offset by one; each row is
    its own subfigure so the rows' axis margins do not interact).
    The JSON keys of the numbers are those of the two older figures, so nothing downstream changes."""
    _BAR_LABELS.clear()
    fig = plt.figure(figsize=(width_in, COMBINED_H_IN), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.03, hspace=0.04)
    # one subfigure per row: a single 2 x 6 grid gave the offset bottom row's y-axis margins to columns inside
    # the top row's panels, which came out narrower than in Figure 2 (touching bar labels in (a), the legend of
    # (b) over its top tick). With its own layout grid the top row is laid out exactly as Figure 2 was.
    top, bottom = fig.subfigures(2, 1, height_ratios=COMBINED_ROW_RATIOS)
    axs = top.subplots(1, 3)
    gs = bottom.add_gridspec(1, 6)
    axd, axe = bottom.add_subplot(gs[0, 1:3]), bottom.add_subplot(gs[0, 3:5])
    nums = {}
    nums["a_clips_per_camera"] = panel_clips_per_camera(axs[0], df, "a")
    nums["b_clips_with_counts"] = panel_clips_with_counts(axs[1], df, "b")
    nums["c_fish_hist"] = panel_fish_hist(axs[2], df, "c")
    nums["supp_a_storage"] = panel_storage(axd, sizes, "d")
    nums["supp_b_frame_rate"] = panel_frame_rate(axe, fr, "e")
    fig.canvas.draw()
    _lift_overlapping_labels(fig)
    return fig, nums


def fit_width(build, target_in: float):
    """Build on a canvas `target_in` wide, then shrink it by the title overhang until the saved tight bbox
    is `target_in` (print scale 1.00): the 12 pt titles can be wider than their panels and constrained
    layout ignores a title's x-extent, so they overhang the canvas."""
    width = target_in
    for _ in range(4):
        fig, nums = build(width)
        s = print_scale(fig, target_in)
        if abs(s - 1) < 0.003:
            break
        plt.close(fig)
        width -= target_in * (1 / s - 1)
    return fig, nums, width


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=CSV_PATH)
    ap.add_argument("--rescan-fps", action="store_true", help="re-read every sidecar instead of the cache")
    ap.add_argument("--donut", action="store_true",
                    help=f"also write {STEM_DONUT}: Figure 2 with (b) as a nested donut, for comparison")
    args = ap.parse_args()

    df = load(args.csv)
    sizes = load_sizes(len(df))
    fr = load_frame_rates(df, args.rescan_fps)

    # drawn MAIN_SCALE^-1 times wider than \textwidth so the default-size bar labels and legend fit their panels
    fig, nums, width = fit_width(lambda w: build_main(df, w), FULL_WIDTH_IN / MAIN_SCALE)
    scale = save(fig, STEM, FULL_WIDTH_IN)
    print(f"  canvas {width:.3f} x {FIG_H_IN} in")
    plt.close(fig)
    if args.donut:
        fig = build_donut_preview(df)
        EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
        for ext, dpi in (("pdf", 300), ("png", 200)):
            fig.savefig(EXPLORE_DIR / f"{STEM_DONUT}.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=dpi)
        print(f"  donut comparison of (b): {EXPLORE_DIR / STEM_DONUT}.pdf/.png (not a paper figure)")
        plt.close(fig)
    fig, nums_supp, width_supp = fit_width(lambda w: build_supp(sizes, fr, w), COL_WIDTH_IN)
    scale_supp = save(fig, STEM_SUPP, COL_WIDTH_IN)
    print(f"  canvas {width_supp:.3f} x {SUPP_H_IN} in")
    plt.close(fig)
    # the included figure: both of the above on one \textwidth canvas, printed at MAIN_SCALE like Figure 2 was
    fig, nums_comb, width_comb = fit_width(lambda w: build_combined(df, sizes, fr, w), FULL_WIDTH_IN / MAIN_SCALE)
    scale_comb = save(fig, STEM_COMBINED, FULL_WIDTH_IN)
    print(f"  canvas {width_comb:.3f} x {COMBINED_H_IN} in")
    plt.close(fig)
    for k in ("a_clips_per_camera", "b_clips_with_counts", "c_fish_hist"):
        assert nums_comb[k] == nums[k], k            # same panels, same numbers
    for k in ("supp_a_storage", "supp_b_frame_rate"):
        assert nums_comb[k] == nums_supp[k], k
    print(f"  (text is at matplotlib defaults: {plt.rcParams['font.size']:g} pt axis text, "
          f"{plt.rcParams['axes.titlesize']} titles, printed at {scale:.2f}x / {scale_supp:.2f}x / "
          f"{scale_comb:.2f}x combined)")

    nums["days"] = days_stats(df)
    nums.update(nums_supp)
    nums["supp_b_frame_rate"]["per_camera"] = frame_rate_stats(fr)
    m = df.merge(fr, on=["camera", "video_file"], how="left")
    minutes = pd.to_numeric(m["clip_minutes_sampled"], errors="coerce")
    nums["corpus"] = {
        "n_clips": int(len(df)), "print_scale": round(float(scale), 3),
        "print_scale_supp": round(float(scale_supp), 3),
        "print_scale_combined": round(float(scale_comb), 3),
        "hours_sampled": round(float(minutes.sum() / 60), 1),
        "frames_estimated_M": round(float((minutes * 60 * m["frame_rate"]).sum() / 1e6), 1),
        "cameras": len(CAMERA_ORDER),
    }
    NUMBERS_OUT.write_text(json.dumps(nums, indent=2))
    print(f"wrote {NUMBERS_OUT}")

    f, d, c, b, a, e = (nums["a_clips_per_camera"], nums["b_clips_with_counts"], nums["c_fish_hist"],
                        nums["days"], nums["supp_a_storage"], nums["supp_b_frame_rate"])
    print("\nCaption numbers (recomputed):")
    print(f"  clips {d['n_clips']:,}; storage {a['tb_estimated_total']:.2f} TB est. "
          f"({a['clips_present_on_disk']} clips on disk); recording days {b['season_days']} "
          f"({b['first_clip'][:10]} .. {b['last_clip'][:10]})")
    print(f"  expert coverage {d['n_has_expert']:,} = {d['pct_has_expert']:.1f}%;  expert > 0: "
          f"{d['n_expert_nonzero']:,} = {d['pct_expert_nonzero']:.1f}%;  CVe {d['n_has_cve']:,} = "
          f"{d['pct_has_cve']:.1f}%;  F-cap-hit {d['n_fcap_hit']:,} = {d['pct_fcap_hit_of_expert']:.1f}% of expert")
    print(f"  fish/clip: zero-fish {c['n_zero_fish']:,} = {c['pct_zero_fish']:.1f}%; raw mean {c['raw_mean']:.1f} max {c['raw_max']}; "
          f"F-cap mean {c['fcap_mean']:.1f} max {c['fcap_max']:,}")
    print(f"  clips per camera: " + ", ".join(f"{k} {v:,}" for k, v in f['per_camera_clips'].items()))
    print(f"  days per camera (tab:datasets caption): " + ", ".join(f"{k} {v}" for k, v in
                                                                      b['per_camera_days'].items()))
    print(f"  GB per camera:    " + ", ".join(f"{k} {v:,.0f}" for k, v in a['per_camera_gb'].items()))
    print(f"  frame rate ({e['n_clips_with_rate']:,} clips with a sidecar rate, "
          f"{e['n_clips_without_rate']} without):")
    for cam, s in e["per_camera"].items():
        print(f"    {cam:10s} n={s['n']:5d}  median {s['median']:.2f}  min {s['min']:.2f}  max {s['max']:.2f}  "
              f"mode {s['mode']:.2f} fps on {s['mode_share_pct']:.1f}% of clips;  "
              f"nearest-fps shares " + ", ".join(f"{k}:{v:.1f}%" for k, v in e['fps_bin_share_pct'][cam].items()
                                                if v > 0))
    print(f"  hours sampled {nums['corpus']['hours_sampled']:,.0f}; frames ~{nums['corpus']['frames_estimated_M']:.0f}M")
    return 0


if __name__ == "__main__":
    sys.exit(main())
