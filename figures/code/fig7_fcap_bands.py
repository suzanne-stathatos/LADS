"""Figure 7 and its supplement companions: the F-cap predictive band of each model against CVe.

One figure per uncertainty model, all on the same 259 clips (F-cap-hit clips that also carry an
independent CVe re-annotation). The three supplement figures share one layout and one clip order (sorted by
the flat-prior E[N], so a clip sits at the same x in each); Figure 3 instead puts each clip at its time left
after the 5th mark (draw_time_axis), where the band should widen to the right:

  stepped fills   the model's 95 % and 99.99 % predictive bands for the clip total
  line            the model's predictive mean
  dots / crosses  the CVe count, marked by which band holds it

Models (keys are the output stems):

  fcap-band-clustered        geometric cluster model (Gaussian offsets with the Thomas-fit sigma, geometric
                             group sizes, pi rising with density), simulated
                             (latex/bands/make_clustered_bands.py -> data/clustered_bands.csv).
                             This is Figure 3 of the main paper; the other three go to the supplement.
  fcap-band-bernoulli-flat   independent Bernoulli seconds, flat Beta(1, 1) prior on p. The band the
                             pipeline shipped; read from data/fcap_bernoulli_ci.csv (exact_lo/exact_hi)
                             with the 99.99 % edges recomputed from the same grid predictive.
  fcap-band-bernoulli-mle    the same Bernoulli model under the Beta(2.27, 3.62) prior fitted by
                             maximum likelihood on the deal-1 calibration clips
                             (latex/bands/fit_beta_prior_mle.py -> data/beta_prior_mle.json, fits/pred).
  fcap-band-conformal        the split-conformal band around the Bernoulli point estimate
                             (fcap_cal_lo95 / fcap_cal_hi95 in the CSV). One level only: conformal
                             calibrates a single alpha, so there is no 99.99 % companion.

Both wide levels are 99.99 %, not 99.9 %: that is the level the clustered bands were simulated at and the
level latex/bands reports throughout, and re-simulating the clustered ABC at a different level would move
Figure 7's numbers away from the ones already quoted in the text.

Every coverage and width the captions quote is recomputed here and written to
paper/data/fig7_fcap_bands.json; nothing in the figures repeats a number the caption can carry.

Inputs   latex/bands/data/fcap_bernoulli_ci.csv   (Bernoulli bands, conformal band, CVe)
         latex/bands/data/clustered_bands.csv     (clustered band, 259 rows)
         latex/bands/data/beta_prior_mle.json     (the fitted Beta prior)
Outputs  figures/paper/fcap-band-{clustered,bernoulli-flat,bernoulli-mle,conformal}.pdf / .png
         paper/data/fig7_fcap_bands.json

Run (~1 min, the grid predictives dominate):
  python figures/code/fig7_fcap_bands.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, f"{LADS_REPO}")

import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import scripts.fcap_bernoulli_grid_ci as M  # noqa: E402
from paper_style import (  # noqa: E402
    DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save,
)

BANDS = Path(f"{LADS_REPO}/latex/bands/data")
NUMBERS_OUT = Path(DATA_DIR) / "fig7_fcap_bands.json"

GRID_BINS = 101
FISH_TICKS = (3, 10, 30, 100, 300, 1000, 3000)
INK = "#000000"
# The CVe count that a band misses is drawn in red. No camera series appears in these figures, so the
# palette rule (never a camera hue for a non-camera series) is not in play here.
MISS = "#d62728"
# the band is simulated from the geometric cluster model; the Thomas fit only supplies its sigma
CLUSTERED_TITLE = "Geometric cluster model: simulated count bands vs. CVe"


def _shade(hex_color: str, t: float) -> str:
    """Blend towards white by t, for the two nested band fills of one model colour."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(int(round(c + (255 - c) * t)) for c in (r, g, b))


# ----------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------

def load() -> pd.DataFrame:
    """The 259 F-cap-hit clips with an CVe count, sorted by the flat-prior predictive mean."""
    s = pd.read_csv(BANDS / "fcap_bernoulli_ci.csv", low_memory=False)
    s = s[(s.fcap_flag == 1) & s.cve.notna()]
    c = pd.read_csv(BANDS / "clustered_bands.csv")
    keep = ["camera", "clip"] + [k for k in c.columns if k.startswith("clust_")]
    p = s.merge(c[keep], on=["camera", "clip"], how="inner", validate="one_to_one")
    assert len(p) == len(s) == len(c), (len(p), len(s), len(c))
    return p.sort_values("N_mean", kind="stable").reset_index(drop=True)


def bernoulli_bands(df: pd.DataFrame, prior_w: np.ndarray | None, levels=(0.025, 0.975, 5e-5, 1 - 5e-5)):
    """Predictive mean and band edges of the clip total under one prior on p.

    The clip total is F (the marks already made) + the extrapolated fish in the unwatched seconds + the
    kings, where the extrapolation scales the predictive count of active seconds by F / s_active; this is
    the reconstruction latex/bands uses, and it is asserted against the CSV for the flat prior.
    """
    M.set_grid_and_prior(GRID_BINS, "uniform")
    if prior_w is not None:
        M.PRIOR = prior_w / prior_w.sum()
    mean, edges = [], [[] for _ in levels]
    for r in df.itertuples():
        _, post = M.grid_posterior(int(r.s_active), int(r.f_quiet))
        pmf = M.predictive_active_seconds(post, int(r.tau))
        mult = r.F_clip / r.s_active
        base = r.F_clip + r.kings
        mean.append(base + mult * float(np.dot(np.arange(pmf.size), pmf)))
        for j, q in enumerate(levels):
            edges[j].append(base + mult * M.quantile_from_pmf(pmf, q))
    return np.array(mean), [np.array(e) for e in edges]


def build_models(df: pd.DataFrame) -> list[dict]:
    y = df.cve.to_numpy(float)

    flat_mean, (f_lo95, f_hi95, f_lo4, f_hi4) = bernoulli_bands(df, None)
    assert np.allclose(f_lo95, df.exact_lo) and np.allclose(f_hi95, df.exact_hi), \
        "reconstructed flat-prior 95 % band does not match the CSV"
    # N_mean in the CSV already carries the kings, and is stored to 4 decimals
    assert np.allclose(flat_mean, df.N_mean, atol=1e-3), \
        "reconstructed flat-prior mean does not match the CSV"

    mle = json.loads((BANDS / "beta_prior_mle.json").read_text())["fits"]["pred"]
    a, b = float(mle["a"]), float(mle["b"])
    mle_mean, (m_lo95, m_hi95, m_lo4, m_hi4) = bernoulli_bands(df, M._beta_w(GRID_BINS, a, b))

    return [
        dict(stem="fcap-band-clustered", color=MODEL_COLORS["chosen"],
             title=CLUSTERED_TITLE, axis="time",
             mean=df.clust_mean.to_numpy(float),
             lo95=df.clust_lo95.to_numpy(float), hi95=df.clust_hi95.to_numpy(float),
             lo4=df.clust_lo9999.to_numpy(float), hi4=df.clust_hi9999.to_numpy(float)),
        dict(stem="fcap-band-bernoulli-flat", color=MODEL_COLORS["null"],
             title="Independent Bernoulli seconds, flat prior",
             mean=flat_mean, lo95=f_lo95, hi95=f_hi95, lo4=f_lo4, hi4=f_hi4),
        dict(stem="fcap-band-bernoulli-mle", color=MODEL_COLORS["alternative"],
             title=f"Independent Bernoulli seconds, MLE prior Beta({a:.2f}, {b:.2f})",
             mean=mle_mean, lo95=m_lo95, hi95=m_hi95, lo4=m_lo4, hi4=m_hi4),
        dict(stem="fcap-band-conformal", color=MODEL_COLORS["linear"],
             title="Split-conformal band on the Bernoulli point estimate",
             mean=flat_mean, lo95=df.cal_lo.to_numpy(float), hi95=df.cal_hi.to_numpy(float),
             lo4=None, hi4=None),
    ], y


# ----------------------------------------------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------------------------------------------

def draw(mdl: dict, y: np.ndarray, ymax: float, *, order: str = "ordered by predicted count",
         xticks: tuple[np.ndarray, list[str]] | None = None,
         legend_below: bool = False) -> tuple[plt.Figure, dict]:
    """One band figure. `order` finishes the x-axis label; `xticks` = (positions, labels) replaces the
    default clip-rank ticks (fig7_fcap_bands_orderings.py marks the minutes left on the x axis)."""
    n = len(y)
    x = np.arange(n)
    c = mdl["color"]
    c95, c4 = _shade(c, 0.55), _shade(c, 0.85)
    two = mdl["lo4"] is not None

    in95 = (mdl["lo95"] <= y) & (y <= mdl["hi95"])
    if two:
        in4 = (mdl["lo4"] <= y) & (y <= mdl["hi4"])
        mid, out = (~in95 & in4), ~in4
    else:
        # one level only: every miss is drawn with the small cross the legend shows
        in4, mid, out = in95, ~in95, np.zeros(n, bool)

    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN - 0.02, 3.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    if two:
        ax.fill_between(x, mdl["lo4"], mdl["hi4"], step="mid", color=c4, lw=0, zorder=1)
    ax.fill_between(x, mdl["lo95"], mdl["hi95"], step="mid", color=c95, lw=0, zorder=2)
    ax.plot(x, mdl["mean"], color=c, lw=1.1, drawstyle="steps-mid", zorder=3)
    ax.scatter(x[in95], y[in95], s=7, color=INK, lw=0, zorder=5)
    ax.scatter(x[mid], y[mid], s=14, marker="x", color=MISS, lw=0.9, zorder=5)
    ax.scatter(x[out], y[out], s=24, marker="X", color=MISS, edgecolor=INK, lw=0.4, zorder=6)

    paper_frame(ax, xlab=f"{n} $F$-cap-hit clips with a CVe count, {order}",
                ylab="fish in clip", grid_axis="y")
    if xticks is not None:
        ax.set_xticks(xticks[0])
        ax.set_xticklabels(xticks[1])
    # counts reach the thousands and bottom out at zero, so the y axis is log in (count + 1)
    ax.set_yscale("function", functions=(lambda v: np.log10(np.maximum(v, 0) + 1), lambda u: 10 ** u - 1))
    ax.set_yticks(FISH_TICKS)
    ax.set_yticklabels([f"{t:,}" for t in FISH_TICKS])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(2.5, ymax)
    ax.set_xlim(-1.5, n + 0.5)
    panel_title(ax, mdl["title"])

    handles = [Line2D([], [], color=c, lw=1.1),
               Patch(color=c95, lw=0),
               Line2D([], [], marker="o", ls="none", color=INK, markersize=3.2, markeredgewidth=0),
               Line2D([], [], marker="x", ls="none", color=MISS, markersize=4.4, markeredgewidth=0.9)]
    labels = ["predictive mean", "95 % band", "CVe inside 95 %", "CVe outside 95 %"]
    if two:
        handles.insert(1, Patch(color=c4, lw=0))
        labels.insert(1, "99.99 % band")
        handles.append(Line2D([], [], marker="X", ls="none", color=MISS, markeredgecolor=INK,
                              markersize=5.4, markeredgewidth=0.4))
        labels.append("CVe outside 99.99 %")
    if legend_below:      # under the axes, for orderings whose bands spike up into the upper-left corner
        # anchored a fixed distance under the axes (just below the x label), so constrained layout makes room;
        # a figure-level "outside lower center" legend overlapped the x label
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        drop_in = (ax.get_window_extent(r).y0 - ax.xaxis.label.get_window_extent(r).y0) / fig.dpi + 0.05
        ax.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0),
                  bbox_transform=ax.transAxes + ScaledTranslation(0, -drop_in, fig.dpi_scale_trans))
    else:
        ax.legend(handles, labels, loc="upper left", ncol=2)

    return fig, band_stats(mdl, y)


def band_stats(mdl: dict, y: np.ndarray) -> dict:
    """Coverage, width and sum numbers the captions quote; independent of the x ordering."""
    n = len(y)
    two = mdl["lo4"] is not None
    in95 = (mdl["lo95"] <= y) & (y <= mdl["hi95"])
    in4 = (mdl["lo4"] <= y) & (y <= mdl["hi4"]) if two else in95
    stats = dict(
        n=n, cov95=round(100 * float(in95.mean()), 1), n95=int(in95.sum()),
        width95=round(float(np.median(mdl["hi95"] - mdl["lo95"])), 1),
        above95=int((y > mdl["hi95"]).sum()), below95=int((y < mdl["lo95"]).sum()),
        sum_mean=int(round(float(np.sum(mdl["mean"])))), sum_cve=int(round(float(y.sum()))),
    )
    stats["mean_over_cve_pct"] = round(100 * stats["sum_mean"] / stats["sum_cve"] - 100, 1)
    if two:
        stats.update(cov9999=round(100 * float(in4.mean()), 1), n9999=int(in4.sum()),
                     width9999=round(float(np.median(mdl["hi4"] - mdl["lo4"])), 1),
                     above9999=int((y > mdl["hi4"]).sum()), below9999=int((y < mdl["lo4"]).sum()))
    return stats


def draw_time_axis(mdl: dict, y: np.ndarray, tau_s: np.ndarray, ymax: float) -> tuple[plt.Figure, dict]:
    """Figure 3: x = minutes left after the 5th mark's second (tau / 60), so the band should widen rightwards.

    A stepped band needs one slot per clip, which a time axis does not give (ties, uneven spacing), so each
    clip is one vertical segment: light for the 99.99 % band, darker for the 95 % band, a dash for the mean.
    """
    c = mdl["color"]
    c95, c4 = _shade(c, 0.55), _shade(c, 0.85)
    x = tau_s / 60.0
    in95 = (mdl["lo95"] <= y) & (y <= mdl["hi95"])
    in4 = (mdl["lo4"] <= y) & (y <= mdl["hi4"])
    mid, out = (~in95 & in4), ~in4

    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN - 0.02, 3.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    ax.vlines(x, mdl["lo4"], mdl["hi4"], color=c4, lw=1.4, zorder=1)
    ax.vlines(x, mdl["lo95"], mdl["hi95"], color=c95, lw=1.4, zorder=2)
    ax.scatter(x, mdl["mean"], marker="_", s=18, color=c, lw=1.0, zorder=3)
    ax.scatter(x[in95], y[in95], s=7, color=INK, lw=0, zorder=5)
    ax.scatter(x[mid], y[mid], s=14, marker="x", color=MISS, lw=0.9, zorder=5)
    ax.scatter(x[out], y[out], s=24, marker="X", color=MISS, edgecolor=INK, lw=0.4, zorder=6)

    paper_frame(ax, xlab=f"minutes left in the clip after the 5th marked fish ({len(y)} $F$-cap clips, one band each)",
                ylab="fish in clip", grid_axis="y")
    ax.set_yscale("function", functions=(lambda v: np.log10(np.maximum(v, 0) + 1), lambda u: 10 ** u - 1))
    ax.set_yticks(FISH_TICKS)
    ax.set_yticklabels([f"{t:,}" for t in FISH_TICKS])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(2.5, ymax)
    ax.set_xlim(-0.2, 10.0)
    ax.set_xticks(range(0, 11))
    panel_title(ax, mdl["title"])

    handles = [Line2D([], [], marker="_", ls="none", color=c, markersize=6, markeredgewidth=1.0),
               Line2D([], [], color=c4, lw=3),
               Line2D([], [], color=c95, lw=3),
               Line2D([], [], marker="o", ls="none", color=INK, markersize=3.2, markeredgewidth=0),
               Line2D([], [], marker="x", ls="none", color=MISS, markersize=4.4, markeredgewidth=0.9),
               Line2D([], [], marker="X", ls="none", color=MISS, markeredgecolor=INK, markersize=5.4,
                      markeredgewidth=0.4)]
    labels = ["predictive mean", "99.99 % band", "95 % band", "CVe inside 95 %", "CVe outside 95 %",
              "CVe outside 99.99 %"]
    ax.legend(handles, labels, loc="upper left", ncol=2)

    stats = band_stats(mdl, y)
    stats.update(x_axis="minutes left after the 5th mark (tau / 60)", x_max_min=round(float(x.max()), 2),
                 clips_same_second=int(len(y) - len(np.unique(tau_s))))
    return fig, stats


def main() -> int:
    df = load()
    models, y = build_models(df)
    ymax = 1.25 * max(float(np.max(m["hi4"] if m["lo4"] is not None else m["hi95"])) for m in models)

    numbers = {"n_clips": len(df), "cve_total": int(round(float(y.sum()))), "y_max": round(ymax, 1)}
    for mdl in models:
        if mdl.get("axis") == "time":
            fig, stats = draw_time_axis(mdl, y, df.tau.to_numpy(float), ymax)
        else:
            fig, stats = draw(mdl, y, ymax)
        scale = save(fig, mdl["stem"], FULL_WIDTH_IN)
        plt.close(fig)
        stats["print_scale"] = round(float(scale), 3)
        stats["title"] = mdl["title"]
        numbers[mdl["stem"]] = stats

    NUMBERS_OUT.write_text(json.dumps(numbers, indent=2))
    print(f"\nwrote {NUMBERS_OUT}")
    print(f"\nCaption numbers over {numbers['n_clips']} clips (CVe total {numbers['cve_total']:,}):")
    for mdl in models:
        s = numbers[mdl["stem"]]
        wide = (f"; 99.99 % covers {s['cov9999']}% ({s['n9999']}/{s['n']}), median width "
                f"{s['width9999']:.0f}, {s['above9999']} above / {s['below9999']} below"
                if "cov9999" in s else "; no 99.99 % band (conformal fixes one level)")
        print(f"  {mdl['stem']:26s} 95 % covers {s['cov95']}% ({s['n95']}/{s['n']}), median width "
              f"{s['width95']:.0f}, {s['above95']} above / {s['below95']} below{wide}")
        print(f"  {'':26s} predictive mean sums to {s['sum_mean']:,} "
              f"({s['mean_over_cve_pct']:+.1f}% vs CVe)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
