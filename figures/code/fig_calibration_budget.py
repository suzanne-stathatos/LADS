"""Calibration clips vs counter error on the F-cap test clips: the calibration-budget curve.

x = the number of CVe-annotated clips the F-cap band's arrival model (pi(lambda)) was fitted on, drawn from
the 1,155 non-test CVe clips (scripts/calibration_budget_pi.py); 0 = no calibration (pi = 0, the Poisson band).
y = the error of a counter trained on ADFG-11k with that band on its 2,484 band-tier train clips, scored on
the 76 cap-hit CVe clips of the 597-clip v3 test (the F-cap clips with an CVe count). Two trained series:

  mean      count loss on the band's mean                adfg11k_count_tailfill_cal<x>      (recipe of adfg11k_count_tailfill)
  interval  interval hinge over the band's 95 % edges    adfg11k_interval_clustered_cal<x>  (recipe of adfg11k_interval_clustered)

and one reference drawn: the paper's own fit (adfg11k_count_tailfill: pi fitted on all 1,752 CVe clips, test
included; hollow marker at x = 1,752). The T/t_F extrapolation point label (adfg11k_count_ttf: no band at all) is
scored into the CSV but no longer drawn (dropped from the figure 2026-11-03).

Panels: (a) nMNE (upstream-oriented, eval_count.nmne_upstream) and (b) nMAE (both directions, labelled "nMAE")
of the trained counters -- lines join seed means, error bars are +-1 s.d. over seeds, small dots are the seeds,
a rung with no landed seed is marked "pending" -- and (c) the label itself: the share of the same 76 clips whose
CVe count the 95 % band covers, at the same six calibration sizes as (a) and (b): the median over the 20 random
calibration draws per x of scripts/calibration_budget_labels.py, joined across x, and the paper's shipped bands
(latex/bands/data/clustered_bands.csv, in_clust95) on the same clips as the hollow diamond. --draws adds a violin
over the draws (symmetric on the log axis; x = 0 is deterministic and has none) and one dot per draw. The label's own
nMNE / nMAE curve (median and IQR over draws) can be shaded behind (a) and (b) with --label-band; it is off by
default (user's call, 2026-11-02).
A COLLAPSED seed (experiments/_watch_runs.sh's rule: overall test nMAE > 0.80, or a checkpoint selected before
half an epoch) is kept in the CSV with collapsed = True, drawn as a small hollow cross, and left out of the mean
and the error bar, exactly as the watcher replaces it with a fresh seed.

Inputs   results/training_runs/*_v3_adfg11k_{count_tailfill,interval_clustered}_cal<x>_seed*/test_predictions_final.csv
         results/training_runs/*_v3_{adfg11k_count_tailfill,adfg11k_count_ttf}_seed*/test_predictions_final.csv
         latex/bands/data/clustered_bands.csv + data/splits/tier_full.json   (the 76 test cap-hit clips)
         results/analysis/calib_budget/label_metrics.csv                        (label companion; optional)
Outputs  figures/paper/calibration_budget.pdf / .png
         paper/data/calibration_budget.csv   one row per run: arm, x, seed, metrics on the 76 and on all 597

Run:
  python figures/code/fig_calibration_budget.py
      [--metrics nMNE_up,nMAE] [--stem calibration_budget] [--all-597]   (score on the whole test instead)
      [--paper]   paper wording (CVe -> CVe, ADFG -> ADFG, "the band" -> TailFill, "paper" -> "main text") and no
                  collapsed-seed crosses (they stay excluded from the means and in the CSV); this is what
                  make_figures.py publishes to the paper repository
      [--label-band]   shade the label's own nMNE / nMAE (median, IQR over draws) behind panels (a) and (b)
      [--draws]        panel (c): violin over the 20 draws + one dot per draw behind the median (off in the paper)
Also writes paper/data/<stem>_coverage.csv: per x the coverage's n, median, q1, q3, min, max, mean, + the paper's fit.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, f"{LADS_REPO}")
import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects Agg)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

import eval_count as ec  # noqa: E402
from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save  # noqa: E402

LAD = Path(f"{LADS_REPO}")
RUNS = LAD / "results" / "training_runs"
AN = LAD / "results" / "analysis" / "calib_budget"
SIZES = [0, 10, 30, 100, 300, 1155]
X0_POS = 3.0                      # where x = 0 sits on the log axis
PAPER_X = 1752                    # the paper's fit pooled every CVe clip (899 of 1,752 enter the fit)
PAPER_POS = 5000.0                # drawn to the right of the sweep, off the budget axis (labelled as such)
SERIES = {"mean": ("adfg11k_count_tailfill_cal{x}", MODEL_COLORS["chosen"], "-", "o"),
          "interval": ("adfg11k_interval_clustered_cal{x}", MODEL_COLORS["alternative"], "--", "s")}
PAPER_ARM = "adfg11k_count_tailfill"
CONTROL_ARM = "adfg11k_count_ttf"
# every string a reader sees, in the session's words and in the paper's (the band = TailFill)
LAD_WORDS = {
    "mean": "trained on the band mean (count loss)",
    "interval": "trained on the 95 % band (interval hinge)",
    "paper": "paper's fit (all 1,752 CVe clips, test included), counter on the band mean",
    "label": "the label itself: band mean vs CVe, median and IQR over 20 draws",
    "cov": "band coverage of the CVe count, median over 20 draws",
    "cov_violin": "spread of the 20 draws",
    "cov_draw": "one calibration draw",
    "cov_paper": "paper's shipped bands, same 76 clips (91 % over all 259 cap-hit CVe clips)",
    "ylab_nmne": "nMNE (upstream-oriented)",
    "collapsed": "collapsed seed (excluded from the mean)",
    "paper_tick": "paper (1,752)",
    "xlabel": "CVe clips the F-cap band was calibrated on",
    "where_caphit": "the 76 cap-hit CVe clips of the 597-clip v3 test",
    "where_all": "all 597 clips of the v3 test",
}
PAPER_WORDS = {
    "mean": "trained on the TailFill mean (count loss)",
    "interval": "trained on the TailFill 95 % band (interval loss)",
    "paper": "main-text fit (all 1,752 CVe clips), counter on the TailFill mean",
    "label": "the label itself: TailFill mean vs CVe count, median and IQR over 20 draws",
    "cov": "TailFill band covers the CVe count, median over 20 draws",
    "cov_violin": "spread of the 20 draws",
    "cov_draw": "one draw of the calibration clips",
    "cov_paper": "main text's bands, same 76 clips (91 % over all 259 $F$-cap CVe clips)",
    "ylab_nmne": "nMNE",
    "collapsed": None,                 # collapsed seeds are excluded, not drawn
    "paper_tick": "main text",
    "xlabel": "CVe clips used to fit $\\pi(\\lambda)$",
    "where_caphit": "the 76 $F$-cap test clips with a CVe count",
    "where_all": "all 597 test clips",
}
WORDS = LAD_WORDS
LABEL_COLOR = "#8c564b"
PENDING_GREY = "#9a9a9a"
METRICS = ["nMNE_up", "nMANE", "nMAE", "nMAE_up", "cov95"]
YLAB = {"nMNE_up": "nMNE (upstream-oriented)", "nMANE": "nMANE (upstream-oriented)",
        "nMAE": "nMAE", "nMAE_up": "nMAE, upstream", "cov95": "clips covered by the 95 % band (%)"}
TITLE = {"nMNE_up": "nMNE", "nMANE": "nMANE", "nMAE": "nMAE", "nMAE_up": "nMAE, upstream", "cov95": "95 % band coverage"}
LABEL_COL = {"nMNE_up": "nmne_up", "nMANE": "nmane_up", "nMAE": "nmae_per_direction", "nMAE_up": None}


def caphit_test_stems() -> set[str]:
    test = {c["video_file"].rsplit(".", 1)[0] for c in json.loads((LAD / "data/splits/tier_full.json").read_text())["test"]}
    b = pd.read_csv(LAD / "latex/bands/data/clustered_bands.csv")
    s = set(b["clip"]) & test
    assert len(s) == 76, len(s)
    return s


def score(P: pd.DataFrame) -> dict:
    pu, tu, pdn, tdn = (P[c].to_numpy(float) for c in ("pred_up", "true_up", "pred_dn", "true_dn"))
    t = tu.sum() + tdn.sum()
    return {"nMNE_up": float(ec.nmne_upstream(pu, tu, pdn, tdn)), "nMANE": float(ec.nmane_upstream(pu, tu, pdn, tdn)),
            "nMAE": float((np.abs(pu - tu) + np.abs(pdn - tdn)).sum() / max(t, 1)),
            "nMAE_up": float(np.abs(pu - tu).sum() / max(tu.sum(), 1)), "n_clips": int(len(P))}


COLLAPSE_NMAE, COLLAPSE_EPOCH = 0.80, 0.5          # experiments/_watch_runs.sh


def collapsed(d: Path) -> bool:
    m = json.loads((d / "metrics.json").read_text())
    nm, ep = m.get("test_nmae_overall_final"), m.get("selected_epoch")
    return (nm is not None and nm > COLLAPSE_NMAE) or (ep is not None and ep < COLLAPSE_EPOCH)


def runs_of(arm: str) -> list[tuple[int, Path]]:
    out = []
    for d in sorted(RUNS.glob(f"*_v3_{arm}_seed*")):
        m = re.search(rf"_v3_{re.escape(arm)}_seed(\d+)$", d.name)
        if m and (d / "test_predictions_final.csv").exists() and (d / "metrics.json").exists():
            out.append((int(m.group(1)), d))
    return out


def load(stems: set[str]) -> pd.DataFrame:
    rows = []
    arms = [(k, SERIES[k][0].format(x=x), x) for k in SERIES for x in SIZES]
    arms += [("paper", PAPER_ARM, PAPER_X), ("control", CONTROL_ARM, np.nan)]
    for series, arm, x in arms:
        for seed, d in runs_of(arm):
            P = pd.read_csv(d / "test_predictions_final.csv")
            if len(P) != 597:
                raise SystemExit(f"{d.name}: {len(P)} test clips, not the 597-clip v3 test")
            sub = P[P["stem"].isin(stems)]
            assert len(sub) == len(stems), (d.name, len(sub))
            r = dict(series=series, arm=arm, x=x, seed=seed, run=d.name, collapsed=collapsed(d))
            r.update({f"{k}_caphit": v for k, v in score(sub).items()})
            r.update({f"{k}_all": v for k, v in score(P).items()})
            rows.append(r)
    return pd.DataFrame(rows)


def label_curve() -> pd.DataFrame | None:
    f = AN / "label_metrics.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f)
    g = t.groupby("x")
    out = pd.DataFrame({"x": sorted(t["x"].unique())}).set_index("x")
    for k, col in LABEL_COL.items():
        if col is None:
            continue
        out[f"{k}_med"] = g[col].median()
        out[f"{k}_q1"] = g[col].quantile(0.25)
        out[f"{k}_q3"] = g[col].quantile(0.75)
    return out.reset_index()


def label_raw() -> pd.DataFrame | None:
    f = AN / "label_metrics.csv"
    return pd.read_csv(f) if f.exists() else None


def paper_coverage(stems: set[str]) -> float:
    """The paper's own shipped clustered bands on the same test clips: share holding the CVe count."""
    b = pd.read_csv(LAD / "latex/bands/data/clustered_bands.csv")
    t = b[b["clip"].isin(stems)]
    assert len(t) == len(stems), (len(t), len(stems))
    return float(t["in_clust95"].mean())


def xpos(x) -> float:
    return X0_POS if x == 0 else (PAPER_POS if x == PAPER_X else float(x))


def style_x(ax) -> None:
    ax.set_xscale("log")
    ticks = [xpos(x) for x in SIZES] + [PAPER_POS]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"{x:,}" for x in SIZES[1:]] + [WORDS["paper_tick"]], fontsize=FONT["tick"] - 1,
                       rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xticks([], minor=True)
    ax.set_xlim(X0_POS / 1.7, PAPER_POS * 1.6)


VIOLIN_HALF_DEC = 0.15            # violin half-width in decades of x (the six sizes are >= 0.48 decades apart)
VIOLIN_BW_PTS = 1.3               # KDE bandwidth in coverage points (one clip of 76 is 1.3 points)


def log_violin(ax, pos: float, vals: np.ndarray, color: str, lo: float, hi: float = 100.0) -> None:
    """A violin of `vals` (coverage in %) at log-axis position `pos`, symmetric in log10(x).

    Coverage is a share of 76 clips, so the draws sit on a 1.3-point grid; the KDE bandwidth is one grid step.
    A size whose draws all agree (x = 1,155 is every non-test clip, so each draw is the same fit) gets a flat bar.
    """
    v = np.asarray(vals, float)
    if v.std() == 0:
        ax.plot([pos * 10 ** -VIOLIN_HALF_DEC, pos * 10 ** VIOLIN_HALF_DEC], [v[0], v[0]], color=color, lw=1.2, alpha=0.45, zorder=2)
        return
    kde = gaussian_kde(v, bw_method=VIOLIN_BW_PTS / v.std(ddof=1))
    grid = np.linspace(max(lo, v.min() - 3 * VIOLIN_BW_PTS), min(hi, v.max() + 3 * VIOLIN_BW_PTS), 200)
    dens = kde(grid)
    hw = VIOLIN_HALF_DEC * dens / dens.max()
    ax.fill_betweenx(grid, pos * 10 ** -hw, pos * 10 ** hw, facecolor=color, alpha=0.28, edgecolor=color, lw=0.6, zorder=2)


def coverage_panel(ax, raw: pd.DataFrame, paper_cov: float | None, draws: bool = False) -> tuple[list, pd.DataFrame]:
    """Panel (c): the band's coverage of the test cap-hit clips' CVe count per calibration size, over the draws.

    Drawn at the six sizes of (a) and (b) only (label_metrics.csv also holds 20 / 50 / 200 / 500 / 800, which stay
    in the coverage CSV): the median joined across x. With draws=True (--draws) a violin over the draws and one dot
    per draw sit behind it (the user dropped both from the paper figure on 2026-11-03).
    """
    g = raw.groupby("x")["cov95"]
    agg = pd.DataFrame({"n_draws": g.size(), "median": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75),
                        "min": g.min(), "max": g.max(), "mean": g.mean()}).reset_index().sort_values("x")
    shown = raw[raw["x"].isin(SIZES)]
    agg_shown = agg[agg["x"].isin(SIZES)]
    handles = []
    lo = min(70.0, float(np.floor(100 * shown["cov95"].min() / 5) * 5))
    if draws:
        for x, grp in shown.groupby("x"):
            if x == 0 or len(grp) < 2:
                continue
            log_violin(ax, xpos(x), 100 * grp["cov95"].to_numpy(), LABEL_COLOR, lo)
        ax.scatter([xpos(x) for x in shown["x"]], 100 * shown["cov95"], s=7, color=LABEL_COLOR, alpha=0.35, zorder=3, linewidths=0)
    ax.plot([xpos(x) for x in agg_shown["x"]], 100 * agg_shown["median"],
            color=LABEL_COLOR, lw=1.6, ls="-", marker="o", ms=5.5, mec="white", mew=0.8, zorder=5)
    handles.append((Line2D([], [], color=LABEL_COLOR, lw=1.6, marker="o", ms=5.5, mec="white"), WORDS["cov"]))
    if draws:
        handles.append((Patch(facecolor=LABEL_COLOR, alpha=0.28, edgecolor=LABEL_COLOR, lw=0.6), WORDS["cov_violin"]))
        handles.append((Line2D([], [], color=LABEL_COLOR, ls="none", marker="o", ms=3, alpha=0.5), WORDS["cov_draw"]))
    if paper_cov is not None:
        ax.scatter([PAPER_POS], [100 * paper_cov], marker="D", s=42, facecolor="white", edgecolor=LABEL_COLOR, linewidths=1.6, zorder=5)
        handles.append((Line2D([], [], color=LABEL_COLOR, ls="none", marker="D", ms=6.5, mfc="white", mew=1.6), WORDS["cov_paper"]))
        agg = pd.concat([agg, pd.DataFrame([{"x": PAPER_X, "n_draws": 1, "median": paper_cov, "q1": paper_cov, "q3": paper_cov,
                                             "min": paper_cov, "max": paper_cov, "mean": paper_cov}])], ignore_index=True)
    style_x(ax)
    ax.set_ylim(lo, 101)
    paper_frame(ax, None, YLAB["cov95"], grid_axis="y")
    return handles, agg


def panel(ax, tab: pd.DataFrame, lab: pd.DataFrame | None, metric: str, suffix: str) -> list:
    col = f"{metric}{suffix}"
    handles = []
    if lab is not None and f"{metric}_med" in lab:
        xs = [xpos(x) for x in lab["x"]]
        ax.fill_between(xs, lab[f"{metric}_q1"], lab[f"{metric}_q3"], color=LABEL_COLOR, alpha=0.15, lw=0, zorder=1)
        ax.plot(xs, lab[f"{metric}_med"], color=LABEL_COLOR, lw=1.2, ls=":", zorder=2)
        handles.append((Patch(facecolor=LABEL_COLOR, alpha=0.3, edgecolor=LABEL_COLOR, ls=":"), WORDS["label"]))
    for key, (fmt, c, ls, mk) in SERIES.items():
        name = WORDS[key]
        g_all = tab[tab["series"] == key]
        bad = g_all[g_all["collapsed"]] if WORDS["collapsed"] else g_all.iloc[0:0]
        g = g_all[~g_all["collapsed"]]
        agg = g.groupby("x")[col].agg(["mean", "std", "count"]).reset_index().sort_values("x")
        if len(bad):
            ax.scatter([xpos(x) for x in bad["x"]], bad[col], s=22, marker="x", color=c, alpha=0.6, zorder=3, linewidths=0.9)
        if len(g):
            ax.scatter([xpos(x) for x in g["x"]], g[col], s=9, color=c, alpha=0.45, zorder=3, linewidths=0)
            ax.errorbar([xpos(x) for x in agg["x"]], agg["mean"], yerr=agg["std"].fillna(0), color=c, lw=1.6, ls=ls,
                        marker=mk, ms=5.5, mec="white", mew=0.8, capsize=2.5, elinewidth=1, zorder=5)
        handles.append((Line2D([], [], color=c, lw=1.6, ls=ls, marker=mk, ms=5.5, mec="white"), name))
        if len(bad) and not any(n == WORDS["collapsed"] for _, n in handles):
            handles.append((Line2D([], [], color="#777777", ls="none", marker="x", ms=5, mew=0.9), WORDS["collapsed"]))
        for x in SIZES:
            if x not in set(agg["x"]):
                ax.text(xpos(x) * (1.12 if key == "interval" else 0.89), 0.02, "pending", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", rotation=90, fontsize=FONT["annot"] - 3, color=c, alpha=0.85)
    p = tab[tab["series"] == "paper"]
    if len(p):
        ax.scatter([PAPER_POS] * len(p), p[col], s=9, color=SERIES["mean"][1], alpha=0.45, zorder=3, linewidths=0)
        ax.errorbar([PAPER_POS], [p[col].mean()], yerr=[p[col].std() if len(p) > 1 else 0], color=SERIES["mean"][1],
                    ls="none", marker="D", ms=6.5, mfc="white", mew=1.6, capsize=2.5, elinewidth=1, zorder=5)
        handles.append((Line2D([], [], color=SERIES["mean"][1], ls="none", marker="D", ms=6.5, mfc="white", mew=1.6), WORDS["paper"]))
    style_x(ax)
    if metric in ("nMNE_up", "nMANE"):
        ax.axhline(0, color="#888888", lw=0.8, ls=":", zorder=1)
    else:
        ax.set_ylim(bottom=0)
    paper_frame(ax, None, WORDS["ylab_nmne"] if metric == "nMNE_up" else YLAB[metric], grid_axis="y")
    return handles


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--metrics", default="nMNE_up,nMAE,cov95", help="panels, in order; cov95 is the label's band coverage")
    ap.add_argument("--stem", default="calibration_budget")
    ap.add_argument("--all-597", action="store_true", help="score on the whole 597-clip test, not the 76 cap-hit clips")
    ap.add_argument("--paper", action="store_true", help="paper wording (CVe / ADFG / TailFill), no collapsed-seed crosses")
    ap.add_argument("--label-band", action="store_true", help="shade the label's own nMNE / nMAE behind panels (a) and (b)")
    ap.add_argument("--draws", action="store_true", help="panel (c): also draw a violin over the 20 draws and one dot per draw")
    args = ap.parse_args()
    global WORDS
    WORDS = PAPER_WORDS if args.paper else LAD_WORDS
    metrics = args.metrics.split(",")
    suffix = "_all" if args.all_597 else "_caphit"
    stems = caphit_test_stems()
    tab = load(stems)
    lab = label_curve() if (args.label_band and not args.all_597) else None
    raw = label_raw()
    if "cov95" in metrics and (raw is None or args.all_597):
        print("!! no label_metrics.csv (or --all-597): dropping the coverage panel")
        metrics = [m for m in metrics if m != "cov95"]
    out_csv = Path(DATA_DIR) / f"{args.stem}.csv"
    tab.to_csv(out_csv, index=False)
    fig, axes = plt.subplots(1, len(metrics), figsize=(FULL_WIDTH_IN, 2.9), layout="constrained")
    axes = np.atleast_1d(axes)
    handles: dict[str, object] = {}
    cov = None
    for ax, m, letter in zip(axes, metrics, "abcd"):
        if m == "cov95":
            hs, cov = coverage_panel(ax, raw, paper_coverage(stems), draws=args.draws)
        else:
            hs = panel(ax, tab, lab, m, suffix)
        for h, n in hs:
            handles.setdefault(n, h)
        panel_title(ax, f"({letter}) {TITLE.get(m, YLAB[m])}")
    where = WORDS["where_caphit"] if suffix == "_caphit" else WORDS["where_all"]
    fig.supxlabel(f"{WORDS['xlabel']}   (scored on {where})", fontsize=FONT["label"])
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=2,
               fontsize=FONT["legend"] - 1.5, frameon=False, bbox_to_anchor=(0.5, -0.36), columnspacing=1.2, handlelength=2.2)
    save(fig, args.stem)
    if cov is not None:
        cov_csv = Path(DATA_DIR) / f"{args.stem}_coverage.csv"
        cov.to_csv(cov_csv, index=False)
        with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
            print(f"\nband coverage of the {len(stems)} clips per calibration size (wrote {cov_csv}):")
            print(cov.to_string(index=False))
    # the numbers behind the figure
    print(f"{len(tab)} runs scored ({suffix[1:]}); wrote {out_csv}")
    if len(tab):
        cols = [f"{m}{suffix}" for m in metrics if m != "cov95"]
        nbad = int(tab["collapsed"].sum())
        if nbad:
            print(f"{nbad} collapsed seed(s) excluded from the means: "
                  + ", ".join(f"{r.arm} s{r.seed}" for r in tab[tab["collapsed"]].itertuples()))
        agg = tab[~tab["collapsed"]].groupby(["series", "x"])[cols].agg(["mean", "std", "count"])
        with pd.option_context("display.width", 160, "display.float_format", "{:+.3f}".format):
            print(agg)
    if lab is not None:
        with pd.option_context("display.width", 160, "display.float_format", "{:+.3f}".format):
            print("\nlabel companion (median over draws):")
            print(lab[["x"] + [c for c in lab.columns if c.endswith("_med")]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
