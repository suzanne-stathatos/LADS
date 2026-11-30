"""The four supervision targets the counting experiments regress onto, drawn on real clips.

One column per target form, each the clip's xt kymograph (rows = pixel x) over its yt kymograph
(rows = pixel y / range) -- the observation every counter sees -- with the label overlaid the way it
was recorded:

  (a) count                     one count per clip and direction and nothing else, so nothing is
                                marked on the kymographs. On the 11k-corpus arms U, D are the F-cap
                                extrapolated expert counts; here the expert log's 11 up / 3 down.
  (b) frame                     an event TIME per fish (an CVe click's frame index / native fps),
                                drawn as a vertical line at that time. The trainer turns each into a
                                unit-integral Gaussian (sigma 1 s, --sigma-s-nocap) on the frame axis.
  (c) frame + spatial           the same CVe click also carries (x, y) on the frame, so it lands at a
                                ROW of each kymograph: (t, x) on xt and (t, y) on yt. count+xyt (--spt-sup)
                                trains the kymograph counter on exactly this, a 2-D Gaussian around
                                (t, row) per view; the box pipeline (all-boxes and box-budget runs) prompts SAM3 at
                                the click to get a box, or trains on CFC26's drawn boxes.
  (d) interval                  a cap-hit clip: the expert's marks stop at the 5th small fish and the
                                rest of the clip (faded) was never reviewed, so the count is only
                                known to lie in a band. The band used by the interval arms (hinge
                                or Gaussian likelihood) and the other band
                                constructions for this clip are written to paper/data/fig_targets.json.

Under each panel one line states the label against the prediction in the paper's notation
(FORMULAS): (a) U_gt, D_gt vs U-hat, D-hat; (b) the same lists indexed by event time t; (c) by (x, y, t);
(d) the band on the total, U_gt + D_gt in [L, H] vs U-hat + D-hat (the interval bounds carry no
direction). Each line is measured before the figure is laid out and set on one, two (ground truth /
"vs prediction") or four (one per U, D, U-hat, D-hat) lines, the first that fits its column.

Clips: (a)-(c) CH_2021-06-20_170004 (Channel; expert 11 up / 3 down, CVe 10 / 4, not cap-hit);
(d) CH_2021-07-11_150009 (Channel; expert stopped at F = 5, CVe re-count 28 / 2, v2 band [8, 33]).

Outputs figures/paper/targets.{pdf,png} (full width, 1 x 4), targets_2x2.{pdf,png} (full width,
2 x 2, for a slide) and one figure per panel at column width,
targets_{point,point_frame,point_frame_spatial,interval}.{pdf,png}; numbers to
paper/data/fig_targets.json.

  python figures/code/fig_targets.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_kymograph_gallery as G  # noqa: E402  (loaders + kymograph overlay colours)
from paper_style import COL_WIDTH_IN, DATA_DIR, FULL_WIDTH_IN, panel_title, save  # noqa: E402

csv.field_size_limit(sys.maxsize)
REPO = Path(__file__).resolve().parents[2]
SPLIT = REPO / "data" / "splits" / "v2_tier_cve_ciband_median.json"
THOMAS_CSV = REPO / "paper" / "data" / "clustered_bands_all_caphit.csv"

CLIP_ABC = ("Channel", "CH_2021-06-20_170004")
CLIP_D = ("LeftNear", "LN_2021-06-28_160004")   # the Figure 1 inverse-sampled clip (was CH_2021-07-11_150009)
C_ADFG = "#D62728"              # ADFG marks: red, as the partially labeled clips of Figures 1 and 2 (tzCap)
WHITE_HALO = [pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()]   # white outline (user, 2026-11-18)
C_CVE = "#2CA02C"               # CVe clicks: green, as CVe in Figures 1 and 2 (tzCVe)
SIGMA_S = 1.0                   # --sigma-s-nocap: frame-target Gaussian sd (s) for CVe clicks
PREFIX_PAD_S = 2.5              # count up to t_F: the reviewed window ends 2.5 s after the last small mark
Z_CONF = 1.959963984540054      # the split's z_conformal (95 % band)
GAUSS_FLOOR = 1.0               # --v2-gauss-sigma-floor, in fish

# weakest supervision first (reordered 2026-11-18; until then interval was the last panel, (d))
KINDS = ("interval", "point", "point_frame", "point_frame_spatial")
TITLES = {"interval": "(a) interval", "point": "(b) count", "point_frame": "(c) frame",
          "point_frame_spatial": "(d) frame + spatial"}
ARROW_IN = 0.42                 # strip under the notation lines for the "supervision increases" arrow
# (U_gt, D_gt, U-hat, D-hat) in mathtext; see formula_layouts() for how they are joined
_GT, _UH, _DH = r"_{\mathrm{gt}}", r"\hat{U}", r"\hat{D}"
FORMULAS = {
    "point": (rf"$U{_GT}$", rf"$D{_GT}$", rf"${_UH}$", rf"${_DH}$"),
    "point_frame": (rf"$U{_GT}[t_0, t_1, \ldots, t_n]$", rf"$D{_GT}[t_0, \ldots, t_m]$",
                    rf"${_UH}[t'_0, t'_1, \ldots, t'_j]$", rf"${_DH}[t'_0, \ldots, t'_k]$"),
    "point_frame_spatial": (rf"$U{_GT}[xyt_0, xyt_1, \ldots, xyt_n]$", rf"$D{_GT}[xyt_0, \ldots, xyt_m]$",
                            rf"${_UH}[xyt'_0, xyt'_1, \ldots, xyt'_j]$", rf"${_DH}[xyt'_0, \ldots, xyt'_k]$"),
    # the band constrains the total only (the bounds carry no direction)
    "interval": (rf"$U{_GT} + D{_GT} \in [L, H]$", None, rf"${_UH} + {_DH}$", None),
}
FORMULA_GAP_IN = 0.07           # between the time-axis label and the notation line
FORMULA_LINE_IN = 0.19          # height of one notation line at the default text size (mathtext hats included)
FORMULA_SLACK_IN = 0.30         # a line may borrow this much of the gutters beside its column


# ------------------------------------------------------------------ data

def load_clip(camera: str, stem: str, rows: dict, adfg_idx: dict) -> dict:
    r = rows[stem + ".aris"]
    meta = json.loads((G.ARIS_JSON_ROOT / f"Kenai_{camera}_{stem}_expertgt.json").read_text())
    fps = float(meta["frame_rate"])
    xt_p, yt_p = G.kymo_paths(camera, stem)
    xt, yt = np.asarray(Image.open(xt_p)), np.asarray(Image.open(yt_p))
    n = xt.shape[1]
    pts = [p for p in json.loads(r.get("fish_points") or "[]")
           if isinstance(p, dict) and p.get("t") is not None]
    updir = (r.get("upstream_direction") or "").strip().lower()
    for p in pts:                                   # image-relative -> river-relative, frames -> s
        p["up"] = (p.get("direction") == "ltr") == (updir == "right")
        p["t_s"] = float(p["t"]) / fps
    start = G.clip_start_sec(stem + ".aris")
    adfg_path = adfg_idx.get((r.get("associated_text_file") or "").strip())
    marks = G.parse_adfg_marks(adfg_path, start) if (adfg_path and start is not None) else []

    def _int(k):
        return int(float(r[k])) if (r.get(k) or "").strip() not in ("", "nan") else None

    return {
        "camera": camera, "stem": stem, "meta": meta, "fps": fps, "xt": xt, "yt": yt,
        "n": n, "dur": n / fps, "pts": pts, "marks": marks,
        "hdr": (_int("total_expert_reviewed_upstream_count"), _int("total_expert_reviewed_downstream_count")),
        "extrap": (_int("extrapolated_expert_upstream_count_per_clip"),
                   _int("extrapolated_expert_downstream_count_per_clip")),
        "cve": (_int("total_upstream_count_CVE"), _int("total_downstream_count_CVE")),
        "F": _int("F_observed_small_fish_marks"), "fcap": _int("fcap_correction_applied") or 0,
        "cal95": (float(r["fcap_cal_lo95"]), float(r["fcap_cal_hi95"])) if r.get("fcap_cal_lo95") else None,
    }


def band_record(video_file: str) -> dict | None:
    for r in json.load(SPLIT.open())["train"]:
        if r["video_file"] == video_file:
            return r
    return None


def thomas_band(stem: str) -> tuple[float, float] | None:
    for r in csv.DictReader(THOMAS_CSV.open()):
        if r["clip"] == stem:
            return float(r["clust_lo95"]), float(r["clust_hi95"])
    return None


# ------------------------------------------------------------------ drawing

def draw_strips(fig, cell, clip: dict, title: str, n_ticks: int = 5):
    """xt over yt with a shared time axis; returns (ax_xt, ax_yt)."""
    inner = cell.subgridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.07)
    axes = []
    for row, (im, name) in enumerate(((clip["xt"], "x-max"), (clip["yt"], "y-max"))):   # as in Figure 1
        ax = fig.add_subplot(inner[row])
        ax.imshow(im, aspect="auto", interpolation="antialiased",
                  extent=(0.0, clip["dur"], im.shape[0], 0.0))
        ax.set_xlim(0, clip["dur"])
        ax.set_ylim(im.shape[0], 0)
        ax.set_yticks([])
        ax.set_ylabel(name)
        ax.xaxis.set_major_locator(MaxNLocator(n_ticks, integer=True))
        if row == 0:
            ax.tick_params(axis="x", labelbottom=False)
            panel_title(ax, title)
        else:
            ax.set_xlabel("time (s)")
        axes.append(ax)
    return axes


def panel_point(fig, cell, clip: dict) -> tuple[dict, plt.Axes]:
    """Bare kymographs: the label carries no time, so there is nothing to overlay."""
    n_up, n_dn = clip["hdr"]
    _, ax_yt = draw_strips(fig, cell, clip, TITLES["point"])
    return {"U": n_up, "D": n_dn}, ax_yt


def panel_point_frame(fig, cell, clip: dict) -> dict:
    ax_xt, ax_yt = draw_strips(fig, cell, clip, TITLES["point_frame"])
    for p in clip["pts"]:
        for ax in (ax_xt, ax_yt):
            ax.axvline(p["t_s"], color=C_CVE, lw=1.1, path_effects=WHITE_HALO)
    n_up = sum(p["up"] for p in clip["pts"])
    return {"n_clicks_up": n_up, "n_clicks_dn": len(clip["pts"]) - n_up, "sigma_s": SIGMA_S}, ax_yt


def panel_point_frame_spatial(fig, cell, clip: dict) -> dict:
    ax_xt, ax_yt = draw_strips(fig, cell, clip, TITLES["point_frame_spatial"])
    for up, mk in ((True, "^"), (False, "v")):
        grp = [p for p in clip["pts"] if p["up"] == up]
        if not grp:
            continue
        ax_xt.scatter([p["t_s"] for p in grp], [p["x"] for p in grp], s=24, marker=mk, c=C_CVE,
                      edgecolors="white", linewidths=0.7, zorder=3)
        ax_yt.scatter([p["t_s"] for p in grp], [p["y"] for p in grp], s=24, marker=mk, c=C_CVE,
                      edgecolors="white", linewidths=0.7, zorder=3)
    return {"clicks": [{"t": p["t"], "t_s": round(p["t_s"], 2), "x": p["x"], "y": p["y"],
                        "up": bool(p["up"])} for p in clip["pts"]]}, ax_yt


def panel_interval(fig, cell, clip: dict, band: dict, thomas) -> dict:
    ax_xt, ax_yt = draw_strips(fig, cell, clip, TITLES["interval"])
    times = sorted(m["t_sec"] for m in clip["marks"])
    t_f = times[-1] + PREFIX_PAD_S
    for ax in (ax_xt, ax_yt):
        for tm in times:
            ax.axvline(tm, color=C_ADFG, lw=0.8, alpha=0.95)
        ax.axvspan(t_f, clip["dur"], facecolor="white", alpha=0.55, lw=0, zorder=2)
    wide = (clip["dur"] - t_f) > 0.45 * clip["dur"]  # the label fits on one line only in a wide grey span
    ax_yt.text((t_f + clip["dur"]) / 2, clip["yt"].shape[0] * 0.5, "not reviewed" if wide else "not\nreviewed",
               ha="center", va="center", color="black", zorder=3,
               fontsize=None if wide else 0.78 * matplotlib.rcParams["font.size"], linespacing=1.0)
    if band is None:                                # clip not in the v2 band split: clustered band only
        band = {"lo": thomas[0], "hi": thomas[1], "mmed": float("nan")}
    lo, hi, med = float(band["lo"]), float(band["hi"]), float(band["mmed"])
    return {"lo": lo, "hi": hi, "median": med,
            "gauss_sd": round(max((hi - lo) / 2.0 / Z_CONF, GAUSS_FLOOR), 3),
            "F_recorded": len(times), "mark_times_s": [round(v, 1) for v in times],
            "prefix_end_s": round(t_f, 1),
            "point_label": sum(v for v in clip["extrap"] if v is not None),
            "cve_recount": sum(v for v in clip["cve"] if v is not None),
            "mle9999_band": [band.get("mlo"), band.get("mhi")],
            "conformal_wide_band": [band.get("wlo"), band.get("whi")],
            "thomas95_band": thomas, "fcap_cal95": clip["cal95"]}, ax_yt


OVERLAY_HANDLES = {
    "point_frame": [Line2D([], [], color=C_CVE, lw=1.4, label="CVe click time")],
    "point_frame_spatial": [Line2D([], [], ls="", marker="^", ms=5.5, mfc=C_CVE, mec="black", mew=0.3,  # dark edge here: the legend is white
                                   label="CVe click (t, x) / (t, y)")],
    "interval": [Line2D([], [], color=C_ADFG, lw=1.2, label="ADFG mark"),
                 Patch(facecolor="white", edgecolor="#444444", lw=0.6, alpha=0.55,
                       label="not reviewed (after the 5th small mark)")],
}


def formula_layouts(kind: str) -> list[str]:
    """The panel's label-vs-prediction text on 1, 2 or 4 lines, widest first."""
    u, d, uh, dh = FORMULAS[kind]
    if d is None:                                   # a single expression per side
        return [f"{u}  vs  {uh}", f"{u}\nvs {uh}"]
    return [f"{u}, {d}  vs  {uh}, {dh}", f"{u}, {d}\nvs {uh}, {dh}", f"{u},\n{d}\nvs {uh},\n{dh}"]


def text_width_in(text: str, fontsize: float | None = None) -> float:
    """Rendered width (widest line) of `text`, measured on a scratch figure."""
    fig = plt.figure(figsize=(1, 1))
    t = fig.text(0, 0, text, fontsize=fontsize, linespacing=1.25)
    fig.canvas.draw()
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    plt.close(fig)
    return w


def choose_formula(kind: str, col_w_in: float) -> str:
    """The first layout whose widest line fits the column plus the slack; else the narrowest."""
    for cand in formula_layouts(kind):
        if text_width_in(cand) <= col_w_in + FORMULA_SLACK_IN:
            return cand
    return formula_layouts(kind)[-1]


def place_formula(fig, ax_yt, text: str) -> None:
    """Centre `text` under the panel's time-axis label, as figure text so paper_style.save()
    counts it in the tight bbox."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = ax_yt.get_tightbbox(r).transformed(fig.transFigure.inverted())   # incl. ticks + xlabel
    pos = ax_yt.get_position()
    fig.text((pos.x0 + pos.x1) / 2, box.y0 - FORMULA_GAP_IN / fig.get_size_inches()[1], text,
             ha="center", va="top", color="black", linespacing=1.25)


def build(kinds: tuple[str, ...], ncols: int, width_in: float, stem: str, data: dict,
          target_in: float | None = None, arrow: bool = False, dpi_png: int = 200) -> dict:
    """Panels `kinds` on an ncols-wide grid; returns the numbers each panel drew."""
    nrows = -(-len(kinds) // ncols)
    handles = [hd for k in kinds for hd in OVERLAY_HANDLES.get(k, [])]
    # the overlay legend wraps: two columns on a full-width figure, one on a column-width one
    ncol_leg = 2 if width_in > 6 else 1
    leg_rows = -(-len(handles) // ncol_leg) if handles else 0
    head = 0.35 + 0.22 * leg_rows
    row_h = 1.6 if ncols > 1 else 2.3           # the kymograph pair
    left, right, wspace = (0.05 if ncols > 1 else 0.11), 0.995, 0.30
    col_w_in = width_in * (right - left) / (ncols + (ncols - 1) * wspace)
    texts = {k: choose_formula(k, col_w_in) for k in kinds}
    n_lines = max(t.count("\n") + 1 for t in texts.values())
    foot = 0.48 + FORMULA_GAP_IN + FORMULA_LINE_IN * n_lines   # time-axis label + notation lines
    foot += ARROW_IN if arrow else 0.0
    h = (row_h + foot) * nrows + head
    fig = plt.figure(figsize=(width_in, h))
    outer = fig.add_gridspec(nrows, ncols, left=left, right=right, top=1 - head / h,
                             bottom=foot / h, wspace=wspace,
                             hspace=(foot + 0.36) / row_h)      # + the next row's panel title
    out = {}
    for i, k in enumerate(kinds):
        cell = outer[i // ncols, i % ncols]
        if k == "point":
            out[k], ax_yt = panel_point(fig, cell, data["clip_abc"])
        elif k == "point_frame":
            out[k], ax_yt = panel_point_frame(fig, cell, data["clip_abc"])
        elif k == "point_frame_spatial":
            out[k], ax_yt = panel_point_frame_spatial(fig, cell, data["clip_abc"])
        else:
            out[k], ax_yt = panel_interval(fig, cell, data["clip_d"], data["band"], data["thomas"])
        place_formula(fig, ax_yt, texts[k])
        out[k]["formula"] = texts[k]
    if handles:
        fig.legend(handles=handles, loc="upper center", ncol=ncol_leg,
                   bbox_to_anchor=(0.5, 1.0))
    extra = []
    if arrow:                                       # one arrow under all panels, weakest -> strongest
        y = 0.16 / h
        extra.append(fig.add_artist(FancyArrowPatch((left, y), (right - 0.005, y), transform=fig.transFigure,
                                                    arrowstyle="-|>", mutation_scale=22, lw=2.2, color="black")))
        extra.append(fig.text((left + right) / 2, y, "supervision increases", ha="center", va="center",
                              fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=4.0)))
    save(fig, stem, target_in=target_in or width_in, extra_artists=extra, dpi_png=dpi_png)
    plt.close(fig)
    return out


def main() -> int:
    rows = {r["video_file"]: r for r in csv.DictReader(G.CSV_PATH.open())}
    adfg_idx = G.build_adfg_index()
    clip_abc = load_clip(*CLIP_ABC, rows, adfg_idx)
    clip_d = load_clip(*CLIP_D, rows, adfg_idx)
    band = band_record(CLIP_D[1] + ".aris")
    if band is None or band.get("tier") != "band":
        print(f"note: {CLIP_D[1]} is not a band-tier clip in {SPLIT.name}; JSON band = clustered 95 % band")
        band = None
    assert clip_d["marks"] and len(clip_d["marks"]) == clip_d["F"], \
        f"(d) expects every recorded mark to be a small-fish mark: {len(clip_d['marks'])} vs F={clip_d['F']}"
    data = {"clip_abc": clip_abc, "clip_d": clip_d, "band": band, "thomas": thomas_band(CLIP_D[1])}
    for c in (clip_abc, clip_d):
        print(f"{c['stem']}: fps {c['fps']:.3f}, {c['n']} frames = {c['dur']:.0f} s, "
              f"expert {c['hdr']}, extrap {c['extrap']}, CVe {c['cve']}, F={c['F']} fcap={c['fcap']}, "
              f"{len(c['pts'])} clicks, {len(c['marks'])} marks")

    nums = {"clip_abc": {"camera": CLIP_ABC[0], "stem": CLIP_ABC[1], "fps": clip_abc["fps"],
                         "n_frames": clip_abc["n"], "expert_up_dn": clip_abc["hdr"],
                         "cve_up_dn": clip_abc["cve"], "fcap": clip_abc["fcap"]},
            "clip_d": {"camera": CLIP_D[0], "stem": CLIP_D[1], "fps": clip_d["fps"],
                       "n_frames": clip_d["n"], "expert_up_dn": clip_d["hdr"],
                       "extrap_up_dn": clip_d["extrap"], "cve_up_dn": clip_d["cve"],
                       "F": clip_d["F"], "fcap": clip_d["fcap"], "split": SPLIT.name}}
    nums["panels"] = build(KINDS, 4, 9.6, "targets", data, target_in=FULL_WIDTH_IN, arrow=True, dpi_png=400)
    build(KINDS, 2, 8.0, "targets_2x2", data, target_in=FULL_WIDTH_IN)
    for k in KINDS:
        build((k,), 1, 4.2, f"targets_{k}", data, target_in=COL_WIDTH_IN)
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    (Path(DATA_DIR) / "fig_targets.json").write_text(json.dumps(nums, indent=2))
    print(f"wrote {Path(DATA_DIR) / 'fig_targets.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
