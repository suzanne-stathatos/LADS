"""Figure 9 (fig:acceptable_variance): CVe vs expert agreement across aggregation scales.

Paper-size rebuild of scripts/cve_vs_expert_agreement_panel.py (2x3 panel, same six comparisons, same filters
and stat boxes), drawn at \\textwidth so nothing is shrunk in LaTeX, with ONE change of definition:

  The expert-side count on an F-cap-hit clip is the CLUSTERED-ARRIVAL predictive MEAN (clust_mean) with its
  95% predictive band [clust_lo95, clust_hi95] from latex/bands/data/clustered_bands.csv (the model of
  latex/bands/make_clustered_bands.py, built on the clustering parameter pi of the paper's eq:pi paragraph),
  not the stored point extrapolation F*T/t5 (+kings). On a non-cap-hit clip the expert count is exact
  (the raw ADFG total, no band). Every cap-hit CVe clip must be in the bands file (asserted).

  (a), (b)   -- per clip, cap-hit clips only (n = 259)
    (a) CVe total vs clustered mean; vertical bar = per-clip 95% band; points coloured inside/outside it
    (b) distribution of CVe - clustered mean, in fish, stacked by inside/outside the band
  (c)-(f)    -- all paired clips (CVe and expert both annotated), rolled up on the same ladder the counters
                are scored on (sec. results): (c) per day x camera  (d) per ISO week x camera
                (e) per month x camera  (f) per season x camera.  (c) replaced a per-hour rate panel on
                2026-10-12: rate = count x 60/m was panel (a) rescaled by a near-constant factor.
    Expert side = sum of clust_mean (cap-hit) + raw ADFG total (others). Error bar = approximate 95% band,
    treating clips as independent with sigma_i = (hi95 - lo95) / 3.92 and drawing +-1.96 sqrt(sum sigma_i^2).
    This is an approximation (the per-clip predictive is right-skewed, not normal, and clips of one
    camera-day are not independent); it is labelled "~95% band" in the legend.

Direction: the clustered band is for the clip TOTAL (up + dn); every panel uses totals, as the old script did.
Camera colours appear only in (c)-(f) and are explained once, in the strip under the figure.

Outputs  figures/paper/cve_vs_expert_agreement_panel.{pdf,png}   paper/data/fig9_stats.json
Run      python figures/code/fig9_cve_vs_expert_agreement.py
         (prints, per panel, how many plotted points lie under the legend / stat box: all should be 0)
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps  # noqa: E402

BANDS_CSV = f"{LADS_REPO}/latex/bands/data/clustered_bands.csv"
STEM = "cve_vs_expert_agreement_panel"
STATS_JSON = Path(ps.DATA_DIR) / "fig9_stats.json"

E_UP, E_DN = "total_expert_reviewed_upstream_count", "total_expert_reviewed_downstream_count"
S_UP, S_DN = "total_upstream_count_CVE", "total_downstream_count_CVE"
F_UP, F_DN = "extrapolated_expert_upstream_count_per_clip", "extrapolated_expert_downstream_count_per_clip"

BAND_TOLS = (30, 20, 10)                 # additive fish tolerances (widest first so the wedges compound)
WEDGE = dict(color="#4d4d4d", alpha=0.075)
# Every predictive interval in the paper is drawn in the clustered band's purple, so this figure's bands
# match figures 5 and 6. No expert-raw series appears here, so that purple does not collide with SERIES["raw"].
# Every scatter in this figure puts the independent CVe count on x and the expert count on y, so a
# predictive band is always a vertical bar on the quantity being estimated and the panels can be read
# against one another. (b) is a histogram of the difference and has no such pair.
C_BAND = ps.MODEL_COLORS["chosen"]
C_MED = ps.SERIES["fcap"]                # the median in (b) is a summary, not an interval: keep it orange
C_IN, C_OUT = "#333333", ps.MODEL_COLORS["linear"]   # inside / outside the 95% band (no camera colour,
# and not the "chosen" purple, which is now SERIES["raw"]; fig8 uses the same pair)
BOX = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.95)
LEG = dict()                                        # legends at matplotlib's defaults


# ----------------------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    df = pd.read_csv(ps.CSV_PATH, low_memory=False)
    for c in (E_UP, E_DN, S_UP, S_DN, F_UP, F_DN, "clip_minutes_sampled", "fcap_correction_applied"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["cve_total"] = df[S_UP].fillna(0) + df[S_DN].fillna(0)
    df["raw_total"] = df[E_UP] + df[E_DN]
    df["point_est"] = df[F_UP].fillna(0) + df[F_DN].fillna(0)          # old expert side, kept for the report
    df["has_expert"] = (df[E_UP] != -1) | (df[E_DN] != -1)
    df["has_cve"] = (df[S_UP] >= 0) | (df[S_DN] >= 0)
    df["date"] = pd.to_datetime(df["start_date"], errors="coerce").dt.normalize()
    df["cap_hit"] = df["fcap_correction_applied"] == 1
    df["clip"] = df["video_file"].fillna("").astype(str).map(lambda s: os.path.splitext(os.path.basename(s))[0])

    # Clustered-arrival predictive for the cap-hit clips.
    b = pd.read_csv(BANDS_CSV)
    assert b["clip"].is_unique, "duplicate clip keys in clustered_bands.csv"
    df = df.merge(b[["clip", "clust_mean", "clust_lo95", "clust_hi95"]], on="clip", how="left")

    paired = df[df["has_cve"] & df["has_expert"]].copy()
    cap_missing = paired.loc[paired["cap_hit"] & paired["clust_mean"].isna(), "clip"]
    assert cap_missing.empty, f"{len(cap_missing)} cap-hit CVe clips missing from {BANDS_CSV}: {cap_missing.tolist()[:5]}"

    paired["expert_total"] = np.where(paired["cap_hit"], paired["clust_mean"], paired["raw_total"])
    paired["lo95"] = np.where(paired["cap_hit"], paired["clust_lo95"], paired["expert_total"])
    paired["hi95"] = np.where(paired["cap_hit"], paired["clust_hi95"], paired["expert_total"])
    paired["sigma"] = (paired["hi95"] - paired["lo95"]) / 3.92                # 0 on non-cap-hit clips

    m = paired["clip_minutes_sampled"]
    paired = paired[(paired["cve_total"] >= 0) & (paired["expert_total"] >= 0) & m.notna() & (m > 0)].copy()
    iso = paired["date"].dt.isocalendar()
    paired["iso_year_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(int).map("{:02d}".format)
    paired["day"] = paired["date"].dt.strftime("%Y-%m-%d")
    paired["year_month"] = paired["date"].dt.strftime("%Y-%m")
    paired["season"] = "2021"
    return paired


# ----------------------------------------------------------------------------------------- helpers
def wedges(ax, lo, hi):
    """Shade y = x +- 30/20/10 fish; one legend entry for the three (darker = tighter)."""
    x = np.geomspace(lo, hi, 400)
    for tol in BAND_TOLS:
        ax.fill_between(x, np.maximum(x - tol, lo), x + tol, linewidth=0, zorder=0, **WEDGE)
    return Patch(facecolor=WEDGE["color"], alpha=0.25, label="±10/20/30")


def within(pred, truth):
    d = np.abs(np.asarray(truth, float) - np.asarray(pred, float))
    return {t: float((d <= t).mean() * 100) for t in sorted(BAND_TOLS)}


def within_lines(w):
    return f"±10/20/30:\n{w[10]:.0f}/{w[20]:.0f}/{w[30]:.0f} %"


def square_loglog(ax, lo, hi, ylo=None, xlo=None):
    """Square log-log axes spanning the same number of decades on x and y, so y = x is a 45-degree line.
    `ylo` / `xlo` shift that window (same span) when the data cloud must clear the legend and stat-box
    corners. Lowering `xlo` slides the cloud right, away from the upper-left legend; lowering `ylo` slides
    it up, away from the lower-right stat box."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    xlo = lo if xlo is None else xlo
    ax.set_xlim(xlo, xlo * hi / lo)
    ylo = lo if ylo is None else ylo
    ax.set_ylim(ylo, ylo * hi / lo)
    ax.set_box_aspect(1)


def diagonal(ax, lo, hi):
    return ax.plot([lo, hi], [lo, hi], "k--", alpha=0.6, linewidth=0.9, zorder=2, label="y = x")[0]


def stats_box(ax, text, loc="lower right"):
    """The per-panel n / ratio / within-tolerance boxes are no longer drawn (2026-10-12); the numbers still go
    to fig9_stats.json and the caption. Returns None so the overlap report skips them."""
    return None


def cam_scatter(ax, agg, x, y, size):
    for cam in ps.CAMERA_ORDER:
        sub = agg[agg["camera"] == cam]
        if sub.empty:
            continue
        ax.scatter(sub[x], sub[y], s=size(sub) if callable(size) else size, alpha=0.75,
                   color=ps.CAMERA_COLORS[cam], edgecolor="k", linewidth=0.4, zorder=4)


def finish(ax, xlab, ylab, title, grid_axis="both", log=True):
    ps.paper_frame(ax, xlab, ylab, grid_axis=grid_axis)
    ps.panel_title(ax, title)


# ----------------------------------------------------------------------------------------- panels
def panel_a(ax, cap, S):
    lo = max(1.0, min(cap["cve_total"].min(), cap["lo95"].min())) * 0.75
    # 2.0, not 1.25: with CVe on x the 95 % bars run vertically, and the taller cloud needs headroom for
    # the upper-left legend. Checked by the overlap report at the end of this script.
    hi = max(cap["cve_total"].max(), cap["hi95"].max()) * 2.0
    h_diag = diagonal(ax, lo, hi)
    # CVe, the reference, goes on x; the clustered mean and its band go on y as a vertical error bar.
    ax.errorbar(cap["cve_total"], cap["expert_total"],
                yerr=[cap["expert_total"] - cap["lo95"], cap["hi95"] - cap["expert_total"]],
                fmt="none", ecolor=C_BAND, elinewidth=0.7, alpha=0.5, capsize=0, zorder=1)
    inside = cap["in_band"]
    ax.scatter(cap.loc[inside, "cve_total"], cap.loc[inside, "expert_total"], s=9, color=C_IN, linewidth=0, zorder=3)
    ax.scatter(cap.loc[~inside, "cve_total"], cap.loc[~inside, "expert_total"], s=16, marker="D", color=C_OUT,
               edgecolor="k", linewidth=0.3, zorder=4)
    square_loglog(ax, lo, hi)
    handles = [Line2D([], [], color=C_BAND, lw=2, alpha=0.8, label="95% band"),
               Line2D([], [], marker="o", ms=4, color=C_IN, lw=0, label="inside"),
               Line2D([], [], marker="D", ms=4, color=C_OUT, markeredgecolor="k", mew=0.3, lw=0,
                      label="outside")]
    leg = None                   # entries go to the shared legend under the figure (shared_legend)
    S["a"] = dict(n=int(len(cap)), ratio=float(cap["cve_total"].sum() / cap["expert_total"].sum()),
                  within=within(cap["expert_total"], cap["cve_total"]),
                  inside=int(inside.sum()), outside=int((~inside).sum()))
    box = stats_box(ax, f"n = {S['a']['n']}\nCVe/exp {S['a']['ratio']:.2f}\n{within_lines(S['a']['within'])}")
    finish(ax, "CVe (up + dn), per clip", "expert clustered mean, per clip",
           "(a) Per clip, cap-hit clips:\nclustered mean vs. CVe")
    return dict(leg=leg, box=box, x=cap["cve_total"].values, y=cap["expert_total"].values)


def panel_b(ax, cap, S):
    diff = cap["diff"]
    lim = 200.0
    bins = np.arange(-lim, lim + 10, 10)
    for tol in BAND_TOLS:
        ax.axvspan(-tol, tol, zorder=0, linewidth=0, **WEDGE)
    inside = cap["in_band"]
    counts, _, _ = ax.hist([diff[inside].clip(-lim, lim), diff[~inside].clip(-lim, lim)], bins=bins, stacked=True,
                           color=[C_IN, C_OUT], edgecolor="white", linewidth=0.4, zorder=2)
    med = float(diff.median())
    h_med = ax.axvline(med, color=C_MED, lw=1.8, zorder=3, label="median")
    ax.set_xlim(-lim, lim)
    ax.set_xticks([-200, -100, 0, 100, 200])
    ax.set_ylim(0, counts[-1].max() * 1.06)
    ax.set_box_aspect(1)
    handles = [Patch(facecolor=C_IN, label="inside"), Patch(facecolor=C_OUT, label="outside"), h_med]
    leg = None                   # entries go to the shared legend under the figure (shared_legend)
    n_lo, n_hi = int((diff < -lim).sum()), int((diff > lim).sum())
    S["b"] = dict(n=int(len(diff)), median=med, q25=float(diff.quantile(.25)), q75=float(diff.quantile(.75)),
                  clipped_lo=n_lo, clipped_hi=n_hi, within=within(np.zeros(len(diff)), diff),
                  hist_total_counts=[int(c) for c in counts[-1]])
    txt = (f"n = {len(diff)}\nmed. {med:+.1f}\nIQR {S['b']['q25']:+.0f}, {S['b']['q75']:.0f}\n"
           f"< -200: {n_lo}\n> +200: {n_hi}\n").replace("-", "\u2212")      # Unicode minus, as on the tick labels
    box = stats_box(ax, txt + within_lines(S['b']['within']), loc="upper right")
    finish(ax, "CVe − ADFG-adjusted", "clips", "(b) Per clip, cap-hit clips:\ndifference", grid_axis="y", log=False)
    # bar tops (x centre, height) for the overlap check
    centres = 0.5 * (bins[1:] + bins[:-1])
    return dict(leg=leg, box=box, x=centres, y=counts[-1], bars=True)


def panel_agg(ax, paired, group_col, title, key, S, size):
    agg = (paired.assign(var=paired["sigma"] ** 2)
           .groupby([group_col, "camera"])
           .agg(cve_total=("cve_total", "sum"), expert_total=("expert_total", "sum"), var=("var", "sum"),
                n_clips=("cve_total", "size"), n_cap=("cap_hit", "sum"))
           .reset_index())
    agg = agg[(agg["cve_total"] > 0) & (agg["expert_total"] > 0)].copy()
    agg["err95"] = 1.96 * np.sqrt(agg["var"])
    lo = max(1.0, min(agg["cve_total"].min(), (agg["expert_total"] - agg["err95"]).clip(lower=1).min())) * 0.7
    hi = max(agg["cve_total"].max(), (agg["expert_total"] + agg["err95"]).max()) * 1.4
    h_diag = diagonal(ax, lo, hi)
    e = agg[agg["err95"] > 0]
    dense = len(agg) > 100          # per-day panel: ~140 bars, drawn thin and faint like the per-clip bars in (a)
    ax.errorbar(e["cve_total"], e["expert_total"], yerr=e["err95"], fmt="none", ecolor=C_BAND,
                elinewidth=0.6 if dense else 1.0, alpha=0.45 if dense else 0.85,
                capsize=0 if dense else 2, capthick=1.0, zorder=1 if dense else 5)
    # sparse panels draw bars above the markers so no bar is hidden; the dense panel puts them behind
    cam_scatter(ax, agg, "cve_total", "expert_total", size)
    square_loglog(ax, lo, hi)
    h_band = Line2D([], [], color=C_BAND, lw=1.2, label="~95% band")
    leg = None                   # entries go to the shared legend under the figure (shared_legend)
    S[key] = dict(points=int(len(agg)), ratio=float(agg["cve_total"].sum() / agg["expert_total"].sum()),
                  within=within(agg["expert_total"], agg["cve_total"]),
                  median_rel_diff=float((np.abs(agg["cve_total"] - agg["expert_total"]) / agg["expert_total"]).median()),
                  cve_sum=float(agg["cve_total"].sum()), expert_sum=float(agg["expert_total"].sum()),
                  inside_approx95=int(((agg["cve_total"] >= agg["expert_total"] - agg["err95"])
                                       & (agg["cve_total"] <= agg["expert_total"] + agg["err95"])).sum()),
                  points_with_band=int((agg["err95"] > 0).sum()),
                  max_rel_err95=float((agg["err95"] / agg["expert_total"]).max()))
    box = stats_box(ax, f"{len(agg)} points\nCVe/exp {S[key]['ratio']:.2f}\n{within_lines(S[key]['within'])}")
    finish(ax, "CVe, summed", "ADFG-with-F-cap-corrected,\nsummed", title)
    return dict(leg=leg, box=box, x=agg["cve_total"].values, y=agg["expert_total"].values)


# ----------------------------------------------------------------------------------------- overlap check
def _axes_frac_bbox(artist, ax, renderer, pad_pt=0.0):
    bb = artist.get_window_extent(renderer)
    pad = pad_pt * ax.figure.dpi / 72
    bb = Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
    return bb.transformed(ax.transAxes.inverted())


def overlap_report(fig, panels):
    """Count plotted points (or histogram bars) under each panel's legend and stat box, in axes fractions."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    out = {}
    for key, (ax, p) in panels.items():
        boxes = {} if p["leg"] is None else {"legend": _axes_frac_bbox(p["leg"], ax, r)}
        if p.get("box") is not None:
            boxes["stats"] = _axes_frac_bbox(p["box"], ax, r, pad_pt=0.3 * ps.FONT["annot"])
        pts = ax.transAxes.inverted().transform(ax.transData.transform(np.c_[p["x"], p["y"]]))
        res = {}
        for name, bb in boxes.items():
            if p.get("bars"):
                # a bar collides if its x-range meets the box and its top is above the box's bottom
                w = 0.5 * (pts[1, 0] - pts[0, 0])
                hit = (pts[:, 0] + w > bb.x0) & (pts[:, 0] - w < bb.x1) & (pts[:, 1] > bb.y0)
            else:
                hit = (pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)
            res[name] = dict(n_under=int(hit.sum()), x0=round(bb.x0, 2), x1=round(bb.x1, 2), y0=round(bb.y0, 2), y1=round(bb.y1, 2))
            if hit.any():
                res[name]["covered_xy"] = [[round(float(a), 1), round(float(b), 1)] for a, b in zip(p["x"][hit], p["y"][hit])]
                print(f"    ({key}) {name} covers: {res[name]['covered_xy']}")
        out[key] = res
        if "legend" in res:
            print(f"  ({key}) legend x[{res['legend']['x0']:.2f},{res['legend']['x1']:.2f}] y[{res['legend']['y0']:.2f},{res['legend']['y1']:.2f}] "
              f"covers {res['legend']['n_under']:>2}")
    return out


# ----------------------------------------------------------------------------------------- main
def main() -> int:
    paired = load()
    cap = paired[paired["cap_hit"] & (paired["cve_total"] > 0) & (paired["expert_total"] > 0)].copy()
    cap["in_band"] = (cap["cve_total"] >= cap["lo95"]) & (cap["cve_total"] <= cap["hi95"])
    cap["diff"] = cap["cve_total"] - cap["expert_total"]

    S = dict(paired=int(len(paired)), cap_hit=int(len(cap)), non_cap=int((~paired["cap_hit"]).sum()),
             cap_hit_in_band=int(cap["in_band"].sum()),
             season=[f"{paired['date'].min():%Y-%m-%d}", f"{paired['date'].max():%Y-%m-%d}"],
             weeks=int(paired["iso_year_week"].nunique()), months=int(paired["year_month"].nunique()),
             point_est_ratio_old_def=float(cap["cve_total"].sum() / cap["point_est"].sum()),
             clust_mean_over_point_est_median=float((cap["expert_total"] / cap["point_est"]).median()),
             band_width_median=float((cap["hi95"] - cap["lo95"]).median()))
    print(f"paired CVe+expert clips: {S['paired']:,}  (cap-hit {S['cap_hit']}, non-cap-hit {S['non_cap']})")
    print(f"cap-hit clips inside their 95% band: {S['cap_hit_in_band']}/{S['cap_hit']}")
    print(f"old-definition (F*T/t5) CVe/expert on cap-hit clips: {S['point_est_ratio_old_def']:.3f}; "
          f"median clust_mean / point_est = {S['clust_mean_over_point_est_median']:.3f}")

    # drawn wider than \textwidth (prints at ~0.9x) so six square panels keep their size at default text
    fig, axes = plt.subplots(2, 3, figsize=(ps.FULL_WIDTH_IN / 0.9, 5.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.03, hspace=0.02)
    sz = lambda s: 8 + 0.6 * s["n_clips"]  # noqa: E731
    panels = {
        "a": (axes[0, 0], panel_a(axes[0, 0], cap, S)),
        "b": (axes[0, 1], panel_b(axes[0, 1], cap, S)),
        "c": (axes[0, 2], panel_agg(axes[0, 2], paired, "day", "(c) Per day × camera", "c", S, sz)),
        "d": (axes[1, 0], panel_agg(axes[1, 0], paired, "iso_year_week", "(d) Per ISO week × camera", "d", S, sz)),
        "e": (axes[1, 1], panel_agg(axes[1, 1], paired, "year_month", "(e) Per month × camera", "e", S, sz)),
        "f": (axes[1, 2], panel_agg(axes[1, 2], paired, "season", "(f) Per season × camera", "f", S, sz)),
    }
    cams = [Patch(alpha=0, label="Camera, (c)–(f):")] + [
        Line2D([], [], marker="o", ms=5, lw=0, color=ps.CAMERA_COLORS[c], markeredgecolor="k", mew=0.4, label=c)
        for c in ps.CAMERA_ORDER]
    # The per-panel legends covered the data at default text size, so their entries go under the figure:
    # the panel symbols (left) and the cameras (right), side by side below the canvas (save() crops to fit).
    marks = [Line2D([], [], color=C_BAND, lw=2, alpha=0.8, label="95% band"),
             Line2D([], [], marker="o", ms=4, color=C_IN, lw=0, label="inside"),
             Line2D([], [], marker="D", ms=4, color=C_OUT, markeredgecolor="k", mew=0.3, lw=0, label="outside"),
             Line2D([], [], color=C_MED, lw=1.8, label="median (b)"),
             Line2D([], [], color="k", ls="--", alpha=0.6, lw=0.9, label="y = x"),
             Line2D([], [], color=C_BAND, lw=1.2, label="~95% band (c)–(f)")]
    fig.legend(handles=marks, loc="upper right", bbox_to_anchor=(0.52, 0.0), ncol=2)
    fig.legend(handles=cams, loc="upper left", bbox_to_anchor=(0.54, 0.0), ncol=2)

    print("overlap check (points under legend / stat box, axes fractions):")
    S["overlaps"] = overlap_report(fig, panels)
    scale = ps.save(fig, STEM, ps.FULL_WIDTH_IN)
    S["print_scale"] = float(scale)
    S["a"]["median_rel_diff"] = float((np.abs(cap["cve_total"] - cap["expert_total"]) / cap["expert_total"]).median())
    print(f"  per clip (cap-hit): median |CVe-expert|/expert {100 * S['a']['median_rel_diff']:.1f}%")
    for k in ("c", "d", "e", "f"):
        print(f"  per {k}: {S[k]['points']} points, CVe/expert {S[k]['ratio']:.3f}, "
              f"median |CVe-expert|/expert {100 * S[k]['median_rel_diff']:.1f}%, "
              f"within ±10/20/30: {S[k]['within'][10]:.1f}/{S[k]['within'][20]:.1f}/{S[k]['within'][30]:.1f}%, "
              f"inside ~95% band: {S[k]['inside_approx95']}/{S[k]['points_with_band']} points that have one, "
              f"largest half-width {S[k]['max_rel_err95'] * 100:.0f}% of the expert sum")
    STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps(S, indent=2))
    print(f"stats -> {STATS_JSON}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
