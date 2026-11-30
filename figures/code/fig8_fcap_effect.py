"""Figure 3 (fig:fcap-correction-effect) + Supp. fig:fcap-daily-by-camera: the F-cap correction, before vs after.

Since 2026-10-28 the five panels are drawn as two figures (user request: the daily-by-camera row moves to the
supplement):
  figures/paper/fcap_figure_panel.{pdf,png}     main: (a) per clip raw, (b) per clip TailFill, (c) daily totals
  figures/paper/fcap_daily_by_camera.{pdf,png}  supp: (a) daily by camera raw, (b) daily by camera TailFill
`--combined` draws the old single five-panel figure (a-e) into fcap_figure_panel instead. The notes below and the
S[...] stats keys keep the old letters a-e.
`--subplots-dir DIR` also draws each MAIN-figure panel on its own (same panel functions, the size the panel has in the
composite) as DIR/fcap_figure_panel_{a,b,c}.{pdf,png}, for arranging by hand (2026-10-30, user request).
2026-10-30: (c)'s y-axis ends 4 % above the band's highest day (was 25 % above, i.e. 4,000 fish/day of which the top
quarter was empty) with ticks every 1,000, and its row is shorter (height ratio 0.92 -> 0.78, figure 5.3 -> 5.05 in)
so fish/day per inch is unchanged; the four-entry legend still sits over the near-zero May days (overlap_report).
2026-11-02 (user request): the per-clip panels (a)/(b) no longer shade the +-20 % agreement wedge along y = x (it read
as an unexplained grey band), and the cap-hit points in (b) are one colour instead of "in band" dots / "outside"
diamonds. The inside/outside counts are still computed (fig8_stats.json "d": inside/above/below/coverage_pct and the
printed report); only the drawing changed. The main-text figure is a Google Slides collage of the --subplots-dir
panels (plus the F-cap xt example), so after a rebuild the collage has to be re-exported by hand.


Paper-size rebuild of scripts/fcap_figure_panel.py (same three comparisons) drawn at \\textwidth, with two
changes of definition:

  1. The corrected expert count on an F-cap-hit clip is the CLUSTERED-ARRIVAL predictive MEAN (clust_mean)
     with its 95% predictive band [clust_lo95, clust_hi95] from paper/data/clustered_bands_all_caphit.csv
     (Thomas cluster process with geometric cluster sizes, pi rising with density: the model of the paper's
     "Within a clip, fish arrive in clusters" paragraph and eq:pi), not the stored point extrapolation
     F*T/t5 (+kings). On a non-cap-hit clip the expert count is exact (raw = corrected, no band). The five
     cap-hit clips with no video_file in the season CSV (hence no clip key, absent from the bands file) fall
     back to the stored point extrapolation; they are listed in the printed report and in fig8_stats.json.
  2. Every count is the clip TOTAL (upstream + downstream), because the clustered band is for the total.
     The old figure was upstream-only.

  Row 1  daily expert total per camera over the whole season, all 22,511 expert-annotated clips
    (a) raw ADFG count                    (b) clustered mean, with a per-camera "approx. 95%" band
  Row 2  per clip, the 1,744 clips with both an expert and an CVe count (symlog axes keep the zeros; CVe on x)
    (c) raw expert vs CVe                (d) clustered mean vs CVe; vertical bar = the clip's 95% band
                                             (cap-hit points were coloured inside / outside it until 2026-11-02)
  Row 3  (e) daily totals over the CVe-annotated clips: raw, clustered mean with approx. 95% band, CVe

  Aggregate bands ((b), (e), season totals) treat clips as independent with sigma_i = (hi95 - lo95)/3.92 and
  draw sum +- 1.96 sqrt(sum sigma_i^2). This is an approximation (the per-clip predictive is right-skewed,
  not normal, and clips of one camera-day are not independent), hence "approx. 95%".

Camera colours appear only in row 1; rows 2-3 use SERIES (raw blue / corrected orange / CVe brown), light grey
for exact (non-cap-hit) clips and dark grey for cap-hit clips.

Outputs  figures/paper/fcap_figure_panel.{pdf,png}   paper/data/fig8_stats.json
Run      python figures/code/fig8_fcap_effect.py [--subplots-dir DIR]
         (prints every number the caption quotes and, per panel, how many plotted points lie under the
         legend / stat box: all should be 0)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, MultipleLocator
from matplotlib.transforms import Bbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps  # noqa: E402

BANDS_CSV = Path(ps.DATA_DIR) / "clustered_bands_all_caphit.csv"
STEM = "fcap_figure_panel"
STEM_SUPP = "fcap_daily_by_camera"
STATS_JSON = Path(ps.DATA_DIR) / "fig8_stats.json"

E_UP, E_DN = "total_expert_reviewed_upstream_count", "total_expert_reviewed_downstream_count"
S_UP, S_DN = "total_upstream_count_CVE", "total_downstream_count_CVE"
F_UP, F_DN = "extrapolated_expert_upstream_count_per_clip", "extrapolated_expert_downstream_count_per_clip"

Z975 = 1.96
AGREE_TOL, AGREE_MIN = 0.20, 10                     # the caption's "+-20% for counts above 10 fish"
# (e) only (2026-10-30, user request: brown CVe / dark-purple TailFill / dark-orange raw were too close to tell
# apart). The three daily lines are red (ADFG raw), orange (ADFG TailFill, = SERIES["fcap"], the paper's TailFill
# colour in Fig. 2 and tab:count_samples) and green (CVe); the band keeps its purple. Green is the Channel camera's
# colour elsewhere, but no camera is drawn in (e), and brown SERIES["cve"] stays the CVe colour in every other figure.
C_CVE = "#2ca02c"
C_RAW = "#d62728"
# Every predictive interval in this figure is the clustered-arrival 95 % band, so it takes the same purple
# that band has in the stand-alone figure (fcap-band-clustered). The clustered MEAN keeps the F-cap orange,
# so a panel still separates the estimate from its uncertainty.
C_BAND = ps.MODEL_COLORS["chosen"]
# (e) clustered mean (TailFill): orange, see C_CVE / C_RAW above; until 2026-10-30 a dark purple one hue with its band
C_MEAN_E = ps.SERIES["fcap"]
C_CAP = "#333333"                                   # cap-hit clip (one colour since 2026-11-02; until then
# the (d) points inside the band took this and the ones outside MODEL_COLORS["linear"] diamonds, as in fig9).
# Not MODEL_COLORS["chosen"]: that purple is now SERIES["raw"], the expert series in (e)
C_EXACT = "#a6a6a6"                                 # non-cap-hit clip: exact expert count, no band
BOX = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.95)
LEG = dict()                                        # legends at matplotlib's defaults


# ----------------------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    df = pd.read_csv(ps.CSV_PATH, low_memory=False)
    for c in (E_UP, E_DN, S_UP, S_DN, F_UP, F_DN, "clip_minutes_sampled", "fcap_correction_applied"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["has_expert"] = (df[E_UP] != -1) | (df[E_DN] != -1)
    df["has_cve"] = (df[S_UP] >= 0) | (df[S_DN] >= 0)
    df["cap_hit"] = df["fcap_correction_applied"] == 1
    df["ts"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["date"] = df["ts"].dt.normalize()
    df["clip"] = df["video_file"].fillna("").astype(str).map(lambda s: os.path.splitext(os.path.basename(s))[0])
    e = df[df["has_expert"]].copy()

    b = pd.read_csv(BANDS_CSV)
    assert b["clip"].is_unique, "duplicate clip keys in the bands file"
    e = e.merge(b[["clip", "clust_mean", "clust_lo95", "clust_hi95", "point_est"]], on="clip", how="left")
    assert e.loc[e["clust_mean"].notna(), "cap_hit"].all(), "a band clip is not cap-hit in the season CSV"

    e["raw"] = e[E_UP] + e[E_DN]                                      # totals throughout
    e["point"] = e[F_UP] + e[F_DN]                                    # old stored point extrapolation (+kings)
    ok = e["point_est"].notna()
    assert np.allclose(e.loc[ok, "point_est"], e.loc[ok, "point"]), "bands point_est != stored extrapolation"
    e["cve"] = np.where(e["has_cve"], e[S_UP] + e[S_DN], np.nan)
    e["fallback"] = e["cap_hit"] & e["clust_mean"].isna()             # cap-hit clips absent from the bands file
    e["corr"] = np.where(e["cap_hit"], e["clust_mean"].fillna(e["point"]), e["raw"])
    e["lo95"] = np.where(e["cap_hit"], e["clust_lo95"].fillna(e["point"]), e["corr"])
    e["hi95"] = np.where(e["cap_hit"], e["clust_hi95"].fillna(e["point"]), e["corr"])
    e["sigma"] = (e["hi95"] - e["lo95"]) / (2 * Z975)                  # 0 on non-cap-hit and fallback clips
    assert ((e["lo95"] <= e["corr"] + 1e-9) & (e["corr"] <= e["hi95"] + 1e-9)).all()
    return e


def daily(d: pd.DataFrame, by=("date",)) -> pd.DataFrame:
    """Daily sums of raw / point / corr / cve and the approx. 95% half-width of the corrected sum."""
    g = (d.assign(var=d["sigma"] ** 2).groupby(list(by))
         .agg(raw=("raw", "sum"), point=("point", "sum"), corr=("corr", "sum"), cve=("cve", "sum"),
              var=("var", "sum"), n=("raw", "size"), n_cap=("cap_hit", "sum"), lo_sum=("lo95", "sum")))
    g["err"] = Z975 * np.sqrt(g["var"])
    # the sum of the per-clip lower edges is a hard floor of the corrected sum; the normal approximation can
    # dip below it (even below 0) on days where one wide band dominates
    g["lo_band"] = np.maximum(g["corr"] - g["err"], g["lo_sum"])
    return g


def reindex_days(s: pd.DataFrame) -> pd.DataFrame:
    """Continuous daily index so station-offline gaps read as gaps, not joins."""
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))


def agree(x, y, tol=AGREE_TOL, above=AGREE_MIN) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = x > above
    r = np.abs(y[m] - x[m]) / x[m]
    return dict(n=int(m.sum()), within20=float((r <= tol).mean() * 100) if m.any() else float("nan"),
                within10=float((r <= 0.10).mean() * 100) if m.any() else float("nan"))


def adfg_expansion(d: pd.DataFrame) -> dict:
    """ADFG ROP Eqs 1-3 season estimate (60/m per clip, x 24/h per camera-day, summed), as
    scripts/compare_to_adfg_published.py computes it: the definition behind the tex's 738,834 / 730,048."""
    d = d.copy()
    m = d["clip_minutes_sampled"].where(d["clip_minutes_sampled"] > 0, 10.0)
    h = d.groupby(["date", "camera"])["ts"].transform(lambda t: t.dt.hour.nunique())
    d["f"] = (60.0 / m) * (24.0 / h)
    out = {c: float((d[c] * d["f"]).sum()) for c in ("raw", "point", "corr", "cve") if d[c].notna().all()}
    out["corr_err95"] = float(Z975 * np.sqrt(((d["sigma"] * d["f"]) ** 2).sum()))
    return out


# ----------------------------------------------------------------------------------------- helpers
def date_axis(ax, mid=True):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    if mid:
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonthday=15))


def symlog_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FixedFormatter([f"{t:,}" for t in ticks]))
    axis.set_minor_locator(FixedLocator([]))


def stats_box(ax, text, loc="lower right"):
    x, y, ha, va = {"lower right": (0.98, 0.03, "right", "bottom"), "upper right": (0.98, 0.96, "right", "top"),
                    "upper left": (0.02, 0.96, "left", "top")}[loc]
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
                   linespacing=1.15, bbox=BOX, zorder=6)


def finish(ax, xlab, ylab, title, grid_axis="both"):
    ps.paper_frame(ax, xlab, ylab, grid_axis=grid_axis)
    ps.panel_title(ax, title)


# ----------------------------------------------------------------------------------------- panels
def panel_ab(ax, e, col, title, ylim, band, S, key):
    """Daily expert total per camera on a shared symlog axis (a linear shared axis flattens the raw panel;
    independent axes hide the ~8x gap). `band` adds the per-camera approx. 95% band of the corrected sum."""
    pts_x, pts_y, totals = [], [], {}
    for cam in ps.CAMERA_ORDER:
        d = reindex_days(daily(e[e["camera"] == cam]))
        totals[cam] = float(d[col].sum())
        c = ps.CAMERA_COLORS[cam]
        if band:
            # (b) keeps CAMERA colours, not C_BAND: five overlaid purple bands would lose which camera
            # each belongs to. The intervals that are not camera-specific, (d) and (e), take C_BAND.
            ax.fill_between(d.index, d["lo_band"], d["corr"] + d["err"],
                            color=c, alpha=0.35 if cam in ps.PALE_CAMS else 0.25, linewidth=0, zorder=1)
        ax.plot(d.index, d[col], "-", color=c, lw=1.0, label=ps.CAMERA_SHORT[cam], zorder=3)   # LN/LO/CH/RN/RO as in Fig. 2
        pts_x.append(mdates.date2num(d.index[d[col].notna()])); pts_y.append(d[col].dropna().values)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(0, ylim)
    symlog_ticks(ax.yaxis, [0, 10, 100, 1000, 10000])
    date_axis(ax)
    ax.set_xlim(e["date"].min() - pd.Timedelta(days=1), e["date"].max() + pd.Timedelta(days=1))
    S[key] = dict(per_camera_total=totals, season_total=float(sum(totals.values())))
    box = stats_box(ax, f"season total {S[key]['season_total']:,.0f}")
    finish(ax, None, "fish / day" if not band else None, title)
    # Legends per panel at matplotlib's defaults (2026-10-23, user request: no horizontal strip under the
    # figure): the five cameras in (a) and the band swatch in (b).
    if band:
        leg = ax.legend(handles=[Patch(facecolor="#888888", alpha=0.35, label="approx. 95% band")],
                        loc="upper left", **LEG)
    else:
        leg = ax.legend(loc="upper left", **LEG)   # like every other panel; the y headroom keeps it off the lines
    return dict(leg=leg, box=box, x=np.concatenate(pts_x), y=np.concatenate(pts_y))


def panel_cd(ax, p, corrected, title, xlim, ylim, S, key):
    """Per clip expert vs CVe on symlog axes (zeros stay on the plot). Non-cap-hit clips are exact and
    identical in (c) and (d); cap-hit clips move from raw (c) to the clustered mean with its band (d)."""
    x = p["corr"] if corrected else p["raw"]
    # Both panels put the reference (CVe) on x and the expert count on y, so (c) and (d) read the same
    # way and the clip's band in (d) is a vertical error bar on the estimate.
    swap = True
    exp_lab = "ADFG TailFill count per clip" if corrected else "ADFG raw count per clip"
    cve_lab = "CVe count per clip"
    cap, non = p["cap_hit"], ~p["cap_hit"]
    # no +-AGREE_TOL wedge along y = x since 2026-11-02 (see the docstring); the agreement numbers stay in S[key]
    h_diag = ax.plot([0, xlim], [0, xlim], "k--", lw=0.9, alpha=0.6, zorder=2, label="y = x")[0]
    nx, ny = (p.loc[non, "cve"], x[non]) if swap else (x[non], p.loc[non, "cve"])
    ax.scatter(nx, ny, s=7, color=C_EXACT, linewidth=0, alpha=0.85, zorder=3)
    handles = [Line2D([], [], marker="o", ms=3.5, color=C_EXACT, lw=0, label="not cap-hit")]
    if not corrected:
        ax.scatter(p.loc[cap, "cve"], x[cap], s=9, color=C_CAP, linewidth=0, zorder=4)
        handles.append(Line2D([], [], marker="o", ms=3.5, color=C_CAP, lw=0, label="cap-hit"))
        a_non, a_cap = agree(x[non], p.loc[non, "cve"]), agree(x[cap], p.loc[cap, "cve"])
        S[key] = dict(n=int(len(p)), non_cap=a_non, cap_raw=a_cap)
        txt = (f"not cap-hit, expert > {AGREE_MIN}:\n"
               f"within ±{AGREE_TOL:.0%}: {a_non['within20']:.0f}% (n = {a_non['n']})")
        loc = "upper left"
    else:
        c = p[cap]
        inside = (c["cve"] >= c["lo95"]) & (c["cve"] <= c["hi95"])
        ax.errorbar(c["cve"], c["corr"], yerr=[c["corr"] - c["lo95"], c["hi95"] - c["corr"]], fmt="none",
                    ecolor=C_BAND, elinewidth=0.9, alpha=0.6, capsize=0, zorder=2)
        # one colour for every cap-hit clip (2026-11-02); `inside` only feeds the stats below
        ax.scatter(c["cve"], c["corr"], s=9, color=C_CAP, linewidth=0, zorder=4)
        handles += [Line2D([], [], color=C_BAND, lw=2, alpha=0.9, label="95% band"),
                    Line2D([], [], marker="o", ms=3.5, color=C_CAP, lw=0, label="cap-hit")]
        loc = "upper left"
        a_cap = agree(c["corr"], c["cve"])
        S[key] = dict(n=int(len(p)), n_cap=int(len(c)), cap_clust=a_cap, cap_point=agree(c["point"], c["cve"]),
                      inside=int(inside.sum()), above=int((c["cve"] > c["hi95"]).sum()),
                      below=int((c["cve"] < c["lo95"]).sum()), coverage_pct=float(inside.mean() * 100))
        txt = (f"cap-hit, mean > {AGREE_MIN}:\n"
               f"within ±{AGREE_TOL:.0%}: {a_cap['within20']:.0f}% (n = {a_cap['n']})\n"
               f"CVe in band: {S[key]['inside']}/{S[key]['n_cap']}")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    symlog_ticks(ax.xaxis, [0, 1, 10, 100, 1000])
    symlog_ticks(ax.yaxis, [0, 1, 10, 100, 1000])
    leg = ax.legend(handles=handles, loc=loc, **LEG)
    _ = txt                      # the agreement / coverage numbers live in the caption, not in the panel
    box = None
    finish(ax, cve_lab if swap else exp_lab, exp_lab if swap else cve_lab, title)
    return dict(leg=leg, box=box,
                x=(p["cve"] if swap else x).values, y=(x if swap else p["cve"]).values)


def panel_e(ax, p, S, label="(e)"):
    d = reindex_days(daily(p))
    ax.fill_between(d.index, d["lo_band"], d["corr"] + d["err"], color=C_BAND,
                    alpha=0.3, linewidth=0, zorder=1, label="approx. 95% band")
    for col, c, lab, z in (("raw", C_RAW, "ADFG raw", 4), ("corr", C_MEAN_E, "ADFG TailFill", 3),
                           ("cve", C_CVE, "CVe", 5)):
        ax.plot(d.index, d[col], "-o", color=c, lw=1.1, ms=2.2, label=lab, zorder=z)
    date_axis(ax)
    ax.set_xlim(d.index.min() - pd.Timedelta(days=1), d.index.max() + pd.Timedelta(days=1))
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ymax = float(np.nanmax(d["corr"] + d["err"]))
    # 2026-10-30: just above the band's highest day; the legend sits over the near-zero May days, so it needs no
    # headroom (overlap_report checks). Was 1.25x, which left the top quarter of the panel empty.
    ax.set_ylim(0, ymax * 1.04)
    ax.yaxis.set_major_locator(MultipleLocator(1000))
    leg = ax.legend(loc="upper left", ncol=1, **LEG)
    tot = daily(p.assign(date=pd.Timestamp("2021-01-01"))).iloc[0]
    days = d.dropna(subset=["cve"])
    withband = days[days["err"] > 0]
    in_band = ((withband["cve"] >= withband["corr"] - withband["err"])
               & (withband["cve"] <= withband["corr"] + withband["err"]))
    S["e"] = dict(n_clips=int(len(p)), n_days=int(len(days)), raw=float(tot["raw"]), point=float(tot["point"]),
                  corr=float(tot["corr"]), corr_err95=float(tot["err"]), cve=float(tot["cve"]),
                  raw_over_cve=float(tot["raw"] / tot["cve"]), point_over_cve=float(tot["point"] / tot["cve"]),
                  corr_over_cve=float(tot["corr"] / tot["cve"]),
                  days_with_band=int(len(withband)), days_cve_in_band=int(in_band.sum()),
                  daily_corr_over_cve_median=float((days["corr"] / days["cve"])[days["cve"] > 0].median()))
    box = None                   # the season ratios live in the caption, not in the panel
    finish(ax, None, "fish / day", f"{label} Daily totals over the {len(p):,} CVe-annotated clips")
    ok = d["cve"].notna()
    return dict(leg=leg, box=box, x=np.tile(mdates.date2num(d.index[ok]), 3),
                y=np.concatenate([d.loc[ok, c].values for c in ("raw", "corr", "cve")]))


# ----------------------------------------------------------------------------------------- overlap check
def _axes_frac_bbox(artist, ax, renderer, pad_pt=0.0):
    bb = artist.get_window_extent(renderer)
    pad = pad_pt * ax.figure.dpi / 72
    bb = Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
    return bb.transformed(ax.transAxes.inverted())


def overlap_report(fig, panels):
    """Count plotted points under each panel's legend and stat box (axes fractions)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    out = {}
    for key, (ax, p) in panels.items():
        boxes = {} if p["box"] is None else {"stats": _axes_frac_bbox(p["box"], ax, r, pad_pt=2)}
        if p["leg"] is not None:
            boxes["legend"] = _axes_frac_bbox(p["leg"], ax, r)
        t_w, ax_w = ax.title.get_window_extent(r).width, ax.get_window_extent(r).width
        pts = ax.transAxes.inverted().transform(ax.transData.transform(np.c_[p["x"], p["y"]]))
        res = {}
        for name, bb in boxes.items():
            hit = (pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)
            res[name] = dict(n_under=int(hit.sum()), x0=round(bb.x0, 2), x1=round(bb.x1, 2), y0=round(bb.y0, 2),
                             y1=round(bb.y1, 2))
            if hit.any():
                res[name]["covered_xy"] = [[round(float(a), 1), round(float(b), 1)] for a, b in zip(p["x"][hit], p["y"][hit])][:12]
        res.setdefault("stats", dict(n_under=0, x0=0.0, x1=0.0, y0=0.0, y1=0.0))
        res["title_width_over_axes"] = round(float(t_w / ax_w), 2)
        out[key] = res
        lg = (f"legend x[{res['legend']['x0']:.2f},{res['legend']['x1']:.2f}] y[{res['legend']['y0']:.2f},{res['legend']['y1']:.2f}] "
              f"covers {res['legend']['n_under']:>2}" if "legend" in res else "legend: figure strip           ")
        print(f"  ({key}) {lg} | stats x[{res['stats']['x0']:.2f},{res['stats']['x1']:.2f}] "
              f"y[{res['stats']['y0']:.2f},{res['stats']['y1']:.2f}] covers {res['stats']['n_under']:>2} | "
              f"title/axes width {res['title_width_over_axes']:.2f}")
    return out


MAIN_H = 5.05                     # main-figure height (in); 5.3 until 2026-10-30, see the docstring
MAIN_RATIOS = [1.45, 0.78]        # per-clip row : daily-totals row


def save_subplots(out_dir: Path, e, p, S, W, xlim_cd, ylim_cd) -> None:
    """Each main-figure panel as its own PDF + PNG at the size it has in the composite (so type matches when the
    three are laid out at the same scale): (a), (b) half the width and the top row's height, (c) the full width."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h_top = MAIN_H * MAIN_RATIOS[0] / sum(MAIN_RATIOS)
    h_bot = MAIN_H * MAIN_RATIOS[1] / sum(MAIN_RATIOS)
    specs = [("a", (W / 2, h_top), lambda ax: panel_cd(ax, p, False, "(a) Per clip vs. CVe: raw", xlim_cd, ylim_cd, S, "c")),
             ("b", (W / 2, h_top), lambda ax: panel_cd(ax, p, True, "(b) Per clip vs. CVe: TailFill", xlim_cd, ylim_cd, S, "d")),
             ("c", (W, h_bot), lambda ax: panel_e(ax, p, S, "(c)"))]
    print("subplots (overlap check per standalone panel):")
    for letter, size, draw in specs:
        fig = plt.figure(figsize=size, layout="constrained")
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04)
        ax = fig.add_subplot(1, 1, 1)
        res = draw(ax)
        overlap_report(fig, {letter: (ax, res)})
        for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
            fig.savefig(out_dir / f"{STEM}_{letter}.{ext}", bbox_inches="tight", pad_inches=ps.PAD_IN, **kw)
        plt.close(fig)
        print(f"  wrote {out_dir / f'{STEM}_{letter}'}.pdf/.png  ({size[0]:.2f} x {size[1]:.2f} in drawn)")


# ----------------------------------------------------------------------------------------- main
def main() -> int:
    e = load()
    p = e[e["has_cve"]].copy()
    S = dict(expert_clips=int(len(e)), cap_hit=int(e["cap_hit"].sum()), paired=int(len(p)),
             paired_cap_hit=int(p["cap_hit"].sum()),
             season=[f"{e['date'].min():%Y-%m-%d}", f"{e['date'].max():%Y-%m-%d}"],
             fallback_clips=[dict(camera=r.camera, start_date=r.start_date, point=float(r.point), has_cve=bool(r.has_cve))
                             for r in e[e["fallback"]].itertuples()])
    tot = daily(e.assign(date=pd.Timestamp("2021-01-01"))).iloc[0]
    S["season_totals_all_clips"] = dict(raw=float(tot["raw"]), point=float(tot["point"]), corr=float(tot["corr"]),
                                        corr_err95=float(tot["err"]), corr_lo=float(tot["corr"] - tot["err"]),
                                        corr_hi=float(tot["corr"] + tot["err"]),
                                        raw_up=float(e[E_UP].sum()), point_up=float(e[F_UP].sum()))
    S["adfg_eq123_paired"] = adfg_expansion(p)
    S["adfg_eq123_all_clips"] = adfg_expansion(e)
    a = S["adfg_eq123_paired"]
    S["adfg_eq123_paired"]["corr_over_cve"] = a["corr"] / a["cve"]
    S["adfg_eq123_paired"]["point_over_cve"] = a["point"] / a["cve"]
    S["adfg_eq123_paired"]["raw_over_cve"] = a["raw"] / a["cve"]
    # the old figure's statistic (expert > 0, all paired clips, +-10/20%) for the old-vs-new comparison
    S["agree_expert_gt0_all_paired"] = dict(raw=agree(p["raw"], p["cve"], above=0), point=agree(p["point"], p["cve"], above=0),
                                            corr=agree(p["corr"], p["cve"], above=0))

    print(f"expert-annotated clips {S['expert_clips']:,} (cap-hit {S['cap_hit']:,}); paired with CVe {S['paired']:,} "
          f"(cap-hit {S['paired_cap_hit']})")
    print(f"cap-hit clips without a clustered band (stored point extrapolation used): {len(S['fallback_clips'])}")
    for r in S["fallback_clips"]:
        print(f"    {r['camera']:10s} {r['start_date']}  point = {r['point']:.0f}  has_cve = {r['has_cve']}")
    t = S["season_totals_all_clips"]
    print(f"SEASON TOTALS over {S['expert_clips']:,} clips: raw {t['raw']:,.0f} | old point extrapolation {t['point']:,.0f} | "
          f"clustered mean {t['corr']:,.0f} approx. 95% [{t['corr_lo']:,.0f}, {t['corr_hi']:,.0f}]  (upstream only: raw {t['raw_up']:,.0f}, point {t['point_up']:,.0f})")
    print(f"ADFG Eqs 1-3 expansion, paired subset: raw {a['raw']:,.0f} | point {a['point']:,.0f} | clustered {a['corr']:,.0f} "
          f"± {a['corr_err95']:,.0f} | CVe {a['cve']:,.0f}  -> clustered/CVe {a['corr_over_cve']:.3f}, point/CVe {a['point_over_cve']:.3f}")
    b = S["adfg_eq123_all_clips"]
    print(f"ADFG Eqs 1-3 expansion, all clips: raw {b['raw']:,.0f} | point {b['point']:,.0f} | clustered {b['corr']:,.0f} ± {b['corr_err95']:,.0f}")

    dc = daily(e, by=("date", "camera"))
    ylim_ab = float(max(dc["raw"].max(), (dc["corr"] + dc["err"]).max())) * 6.0   # headroom: the legend in (a) must
    # end above ~450 fish/day, the LN/RN values of Jun 5-7 under its left-hand column (overlap_report checks)
    xlim_cd = float(max(p["raw"].max(), p["hi95"].max())) * 1.3
    ylim_cd = float(p["cve"].max()) * 4.0    # headroom so the default-size legend in (d) clears the band bars
    combined = "--combined" in sys.argv
    # drawn wider than \textwidth (prints at ~0.9x) so the panels keep their room at default text size
    W = ps.FULL_WIDTH_IN / 0.9
    if combined:
        # the pre-2026-10-28 five-panel layout, kept for comparison. Row 1 is taller (2026-10-23) so the
        # five-entry camera legend in (a) clears the June rise.
        fig = plt.figure(figsize=(W, 8.3), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.03, hspace=0.02)
        gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 1.45, 0.92])
        ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
        ax_e = fig.add_subplot(gs[2, :])
        fig_supp, lab = None, dict(a="(a)", b="(b)", c="(c)", d="(d)", e="(e)")
    else:
        # main figure (fig:fcap-correction-effect): the per-clip pair over the daily totals
        fig = plt.figure(figsize=(W, MAIN_H), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.03, hspace=0.02)
        gs = fig.add_gridspec(2, 2, height_ratios=MAIN_RATIOS)
        ax_c, ax_d = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_e = fig.add_subplot(gs[1, :])
        # supplement figure (fig:fcap-daily-by-camera): the daily per-camera pair
        fig_supp = plt.figure(figsize=(W, 3.4), layout="constrained")
        fig_supp.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.03)
        ax_a, ax_b = fig_supp.subplots(1, 2)
        lab = dict(a="(a)", b="(b)", c="(a)", d="(b)", e="(c)")
    panels = {
        "a": (ax_a, panel_ab(ax_a, e, "raw", f"{lab['a']} Daily by camera: raw", ylim_ab, False, S, "a")),
        "b": (ax_b, panel_ab(ax_b, e, "corr", f"{lab['b']} Daily by camera: TailFill", ylim_ab, True, S, "b")),
        "c": (ax_c, panel_cd(ax_c, p, False, f"{lab['c']} Per clip vs. CVe: raw", xlim_cd, ylim_cd, S, "c")),
        "d": (ax_d, panel_cd(ax_d, p, True, f"{lab['d']} Per clip vs. CVe: TailFill", xlim_cd, ylim_cd, S, "d")),
        "e": (ax_e, panel_e(ax_e, p, S, lab["e"])),
    }
    print("overlap check (points under legend / stat box, axes fractions):")
    S["overlaps"] = overlap_report(fig, {k: v for k, v in panels.items() if v[0].figure is fig})
    if fig_supp is not None:
        S["overlaps"].update(overlap_report(fig_supp, {k: v for k, v in panels.items() if v[0].figure is fig_supp}))
    scale = ps.save(fig, STEM, ps.FULL_WIDTH_IN)
    S["print_scale"] = float(scale)
    S["fig_height_in"] = float(fig.get_size_inches()[1])
    if fig_supp is not None:
        S["print_scale_supp"] = float(ps.save(fig_supp, STEM_SUPP, ps.FULL_WIDTH_IN))

    c, d, ee = S["c"], S["d"], S["e"]
    print(f"(c) not cap-hit, expert > {AGREE_MIN}: within ±20% {c['non_cap']['within20']:.1f}% (±10% {c['non_cap']['within10']:.1f}%), n = {c['non_cap']['n']}")
    print(f"(d) cap-hit, mean > {AGREE_MIN}: clustered mean within ±20% {d['cap_clust']['within20']:.1f}% (n = {d['cap_clust']['n']}); "
          f"old point extrapolation {d['cap_point']['within20']:.1f}% (n = {d['cap_point']['n']}); "
          f"CVe inside 95% band {d['inside']}/{d['n_cap']} = {d['coverage_pct']:.1f}% (above {d['above']}, below {d['below']})")
    g = S["agree_expert_gt0_all_paired"]
    print(f"old-figure statistic (all paired, expert > 0): raw ±10/20% {g['raw']['within10']:.1f}/{g['raw']['within20']:.1f}% (n={g['raw']['n']}); "
          f"point {g['point']['within10']:.1f}/{g['point']['within20']:.1f}%; clustered {g['corr']['within10']:.1f}/{g['corr']['within20']:.1f}%")
    print(f"(e) {ee['n_days']} days: raw {ee['raw']:,.0f}, point {ee['point']:,.0f}, clustered {ee['corr']:,.0f} ± {ee['corr_err95']:,.0f}, CVe {ee['cve']:,.0f}; "
          f"raw/CVe {ee['raw_over_cve']:.3f}, point/CVe {ee['point_over_cve']:.3f}, clustered/CVe {ee['corr_over_cve']:.3f}; "
          f"days with CVe inside the approx. band {ee['days_cve_in_band']}/{ee['days_with_band']}; median daily clustered/CVe {ee['daily_corr_over_cve_median']:.2f}")
    if "--subplots-dir" in sys.argv and not combined:
        save_subplots(Path(sys.argv[sys.argv.index("--subplots-dir") + 1]), e, p, S, W, xlim_cd, ylim_cd)
    STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps(S, indent=2, default=float))
    print(f"stats -> {STATS_JSON}")
    plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
