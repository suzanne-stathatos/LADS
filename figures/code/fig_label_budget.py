"""Training labels vs upstream error: the label-budget curve on the 597-clip v3 test.

x = the number of training clips, i.e. of clip-level count labels, the counter was trained on; y = its
upstream error on the 597-clip v3 test. Four points:

  LADS 2021           574 CVe (cve574_count) -> 8,057 (nofcap8k_count: + the 7,483 non-F-cap ADFG clips)
                      -> 10,568 (adfg11k_count_tailfill, every v3 train clip, TailFill counts).
  CFC26-Kenai 2018    the shift-matrix cfc26_id counter trained on CFC26-Kenai's 951 train clips (3 seeds),
                      scored on the same v3 test as *_on_v3test. A different season AND a different label
                      type (box tracks counted by midline crossing), so it is its own hollow marker, not a
                      point on the LADS line.

Metric (default) nMAE_up = sum |pred_up - true_up| / sum true_up over the test clips: the upstream-direction
nMAE, oriented by the river per camera (never image left/right). Every run's nMAE_dn, nMAE (both directions
on the clip sums, the registry's nMAE), nMANE and nMNE_up (eval_count.nmane_upstream / nmne_upstream) go to
the CSV as well, and any of them can be drawn with --metric.

Lines join the LADS rungs' seed means; error bars are +-1 s.d. over the kept seeds; small dots are the seeds.
The legend carries what each series is (no direct label beside the 2018 point: it sits where the legend goes
on a single-column panel). A rung with no landed seed is marked "pending" above the axis at its x position,
so the axis shows what the curve will hold.

Inputs   results/training_runs/*_v3_<arm>_seed*/test_predictions_final.csv            via figures/code/arms.py
         results/training_runs/*_cfc26kenai_count_seed*_on_v3test/test_predictions_final.csv
Outputs  figures/paper/label_budget.pdf / .png
         paper/data/label_budget.csv      (one row per run: series, arm, n_train, seed, every metric)

Since 2026-10-27 (user's request) the supplement's pair figure is drawn WITHOUT the 2018 point (--no-cfc26: the LADS
curve is then autoscaled so rung-to-rung differences are visible), with a log y axis (--log-y; nMAE log-log, nMNE
and nMANE, which are signed and cross zero, on a SYMLOG y: log away from zero, linear within +-SYMLOG_LINTHRESH)
and with no "upstream" / "(up)" in its labels (the metrics are still the upstream-oriented ones). Later that day the
user asked for LINEAR y again (log x kept, autoscaled y: no --log-y, no zero floor without the 2018 point). Same day: a third
panel, nMANE; no panel titles (the y labels say what each panel is); x label is just "training clips"; x ticks every
1,000 clips (labels 1k, 2k, 3k, 5k, 10k; the 574 point sits left of the first tick). The CSV still carries the CFC26 rows.

Run:
  python figures/code/fig_label_budget.py
      [--metric nMAE_up|nMAE_dn|nMAE|nMANE|nMNE_up] [--stem label_budget] [--no-cfc26] [--log-y]
      --pair --stem label_budget_pair --no-cfc26             the supplement's three-panel figure (nMAE | nMNE | nMANE)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter  # noqa: E402

import arms as V  # noqa: E402
import eval_count as ec  # noqa: E402  (arms puts the repo root on sys.path)
from paper_style import COL_WIDTH_IN, DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save  # noqa: E402

# the LADS rungs, in budget order: (arm key, train clips, tick label, what the clips are)
# 2026-10-27: the user tried ADFG-574 / ADFG-574 (adfg574_count_ttf: the same 574 clips with ADFG labels) as the first
# rung and then went back to CVe-574 (cve574_count). To swap again, change this one row (the larger rungs give those
# 574 clips their CVe labels either way, trainer v2 semantics: CVe where the clip has it, ADFG extrapolated otherwise).
# Three training sets (CVe-574, + the 7,483 non-F-cap ADFG clips, all of ADFG-11k on TailFill counts).
RUNGS = [("cve574_count",                574,   "574",    "574 CVe"),
         ("nofcap8k_count",      8057,  "8,057",  "574 CVe + 7,483 non-F-cap ADFG"),
         ("adfg11k_count_tailfill",  10568, "10,568", "ADFG-11k (all), TailFill counts")]
CFC26_N = 951
CFC26_GLOB = "*_cfc26kenai_count_seed*_on_v3test"
LADS, CFC26 = "LADS 2021", "CFC26-Kenai 2018"
# the season figures' colours: cyan = trained on 2018 (CFC26-Kenai), purple = trained on 2021 (LADS)
COLOR = {LADS: MODEL_COLORS["chosen"], CFC26: MODEL_COLORS["linear"]}
METRICS = ["nMAE_up", "nMAE_dn", "nMAE", "nMANE", "nMNE_up"]
YLAB = {"nMAE_up": "nMAE, upstream", "nMAE_dn": "nMAE, downstream", "nMAE": "nMAE (both directions)",
        "nMANE": "nMANE (upstream-oriented)", "nMNE_up": "nMNE (upstream-oriented)"}
PAIR_LAB = {"nMAE_up": "nMAE", "nMAE": "nMAE", "nMNE_up": "nMNE", "nMANE": "nMANE"}   # the pair figure's y labels: no "upstream" (2026-10-27)
SIGNED = ("nMANE", "nMNE_up")                           # cross zero: symlog, not log, when --log-y
SYMLOG_LINTHRESH, SYMLOG_YLIM = 0.01, 0.3               # linear within +-0.01; both signed panels span +-0.3
SYMLOG_TICKS = [-0.3, -0.1, -0.03, -0.01, 0, 0.01, 0.03, 0.1, 0.3]
XTICKS_1K = list(range(1000, 10001, 1000))               # tick every 1,000 clips; labelled at 1k, 2k, 3k, 5k, 10k (4k would touch 5k)
XLABELLED_1K = (1000, 2000, 3000, 5000, 10000)


def score(P: pd.DataFrame) -> dict:
    """Every metric of one run on its test clips (sums over clips, oriented up/down per camera)."""
    pu, tu, pdn, tdn = (P[c].to_numpy(float) for c in ("pred_up", "true_up", "pred_dn", "true_dn"))
    t = tu.sum() + tdn.sum()
    return {"nMAE_up": float(np.abs(pu - tu).sum() / max(tu.sum(), 1)),
            "nMAE_dn": float(np.abs(pdn - tdn).sum() / max(tdn.sum(), 1)),
            "nMAE": float((np.abs(pu - tu) + np.abs(pdn - tdn)).sum() / max(t, 1)),
            "nMANE": float(ec.nmane_upstream(pu, tu, pdn, tdn)),
            "nMNE_up": float(ec.nmne_upstream(pu, tu, pdn, tdn)),
            "n_clips": int(len(P))}


def load() -> tuple[pd.DataFrame, list[str]]:
    """One row per run, and the rungs that have not landed."""
    # 2026-11-11: the 574 rung is the prior-init rerun (cve574_count_prior), the run tab:baselines and Figure 5 report
    L = V.load(prior_init_574=True)
    rows, pending = [], []
    for key, n, _, what in RUNGS:
        g = L.reg[L.reg["arm"] == L.run_arm.get(key, key)]
        runs = [(int(r.seed), Path(r.dir)) for r in g.itertuples()]
        if not runs:                      # arms outside arms.ARMS (e39, e37): straight from the run dirs
            runs = [(int(re.search(r"_seed(\d+)$", d.name).group(1)), d)
                    for d in sorted(V.RUNS.glob(f"*_v3_{key}_seed*"))
                    if re.search(r"_seed\d+$", d.name) and (d / "test_predictions_final.csv").exists()]
        if not runs:
            pending.append(key)
        for seed, d in runs:
            P = pd.read_csv(d / "test_predictions_final.csv")
            rows.append(dict(series=LADS, arm=key, n_train=n, labels=what, seed=seed, **score(P)))
    for d in sorted(V.RUNS.glob(CFC26_GLOB)):
        f = d / "test_predictions_final.csv"
        if not f.exists():
            continue
        seed = int(re.search(r"_seed(\d+)_on_v3test$", d.name).group(1))
        rows.append(dict(series=CFC26, arm="cfc26kenai_count", n_train=CFC26_N,
                         labels="951 CFC26-Kenai clips, box tracks", seed=seed, **score(pd.read_csv(f))))
    tab = pd.DataFrame(rows, columns=["series", "arm", "n_train", "labels", "seed"] + METRICS + ["n_clips"])
    bad = tab[tab["n_clips"] != 597]
    if len(bad):
        raise SystemExit(f"runs not scored on the 597-clip v3 test:\n{bad[['arm', 'seed', 'n_clips']]}")
    return tab.sort_values(["series", "n_train", "seed"]).reset_index(drop=True), pending


def panel(ax, tab: pd.DataFrame, pending: list[str], metric: str, legend: bool = True,
          paper_names: bool = False, show_cfc26: bool = True, log_y: bool = False, xticks_1k: bool = False) -> None:
    """One metric on one axes: the LADS curve, the 2018 point, pending marks, legend.
    paper_names: label the series as the paper does (CVe / ADFG) instead of the code's CVe / ADFG.
    show_cfc26: draw the 2018-trained counter's point; log_y: log y axis (symlog for the signed metrics);
    xticks_1k: x ticks every 1,000 clips instead of one tick per rung."""
    agg = (tab.groupby(["series", "n_train"])[metric].agg(["mean", "std", "count"]).reset_index())
    # the LADS curve: seed means joined, +-1 s.d., seeds as small dots behind
    lads = agg[agg["series"] == LADS].sort_values("n_train")
    c = COLOR[LADS]
    pts = tab[tab["series"] == LADS]
    ax.scatter(pts["n_train"], pts[metric], s=9, color=c, alpha=0.45, zorder=2, linewidths=0)
    ax.errorbar(lads["n_train"], lads["mean"], yerr=lads["std"].fillna(0), color=c, lw=1.6, marker="o",
                ms=6, mec="white", mew=0.8, capsize=2.5, elinewidth=1, zorder=4, label=LADS)
    # the 2018 counter: its own hollow marker at 951 clips, seeds behind
    cf = agg[agg["series"] == CFC26]
    if len(cf) and show_cfc26:
        pc = tab[tab["series"] == CFC26]
        ax.scatter(pc["n_train"], pc[metric], s=9, color=COLOR[CFC26], alpha=0.45, zorder=2, linewidths=0)
        ax.errorbar(cf["n_train"], cf["mean"], yerr=cf["std"].fillna(0), color=COLOR[CFC26], ls="none",
                    marker="D", ms=6.5, mfc="white", mew=1.6, capsize=2.5, elinewidth=1, zorder=4, label=CFC26)
    ax.set_xscale("log")
    if xticks_1k:
        ax.set_xticks(XTICKS_1K)
        ax.set_xticklabels([f"{t // 1000}k" if t in XLABELLED_1K else "" for t in XTICKS_1K], fontsize=FONT["tick"])
    else:
        ax.set_xticks([n for _, n, _, _ in RUNGS])
        ax.set_xticklabels([lab for _, _, lab, _ in RUNGS], fontsize=FONT["tick"])
    ax.set_xticks([], minor=True)
    ax.set_xlim(574 / 1.25, 10568 * 1.25)
    for key, n, _, _ in RUNGS:          # a rung without a seed: say so where it will sit
        if key in pending:
            ax.text(n, 0.02, "pending", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=FONT["annot"] - 1, color=V.PENDING_GREY)
    if metric in SIGNED:
        ax.axhline(0, color="#888888", lw=0.8, ls=":", zorder=1)
        if log_y:
            ax.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH, linscale=0.5)
            ax.set_ylim(-SYMLOG_YLIM, SYMLOG_YLIM)
            ax.yaxis.set_major_locator(FixedLocator(SYMLOG_TICKS))
            ax.set_yticklabels([f"{t:g}" for t in SYMLOG_TICKS], fontsize=FONT["tick"])
            ax.yaxis.set_minor_locator(NullLocator())
    elif log_y:
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ticks = [t for t in (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 1, 2, 3) if lo <= t <= hi]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
    elif show_cfc26:
        ax.set_ylim(bottom=0)       # the 2018 point is read against zero; without it the rungs autoscale
    paper_frame(ax, "training clips", f"{YLAB[metric]}, v3 test (597 clips)",
                grid_axis="y")
    # the legend names both series and says what the 2018 point is, so no direct label has to fit beside it
    if legend:
        handles = [Line2D([], [], color=COLOR[LADS], marker="o", ms=6, mec="white", lw=1.6,
                          label=f"{LADS}\n574 CVe + ADFG clips" if paper_names else f"{LADS}\n574 CVe + ADFG clips")]
        if show_cfc26:
            handles.append(Line2D([], [], color=COLOR[CFC26], marker="D", ms=6.5, mfc="white", mew=1.6, ls="none",
                                  label=f"{CFC26}\n951 clips, box tracks"))
        ax.legend(handles=handles, fontsize=FONT["legend"] - 0.5, frameon=False, loc="center right",
                  handletextpad=0.5, labelspacing=0.9, handlelength=1.4, borderaxespad=0.2)
    if show_cfc26:
        ax.set_ylim(top=ax.get_ylim()[1] * 1.08)      # headroom for the 2018 point's error bar


def seeds_phrase(tab: pd.DataFrame) -> str:
    per_rung = tab.groupby(["series", "n_train"])["seed"].nunique()
    return (f"{per_rung.min()} seeds per point" if per_rung.min() == per_rung.max()
            else f"{per_rung.min()}-{per_rung.max()} seeds per point")


def draw(tab: pd.DataFrame, pending: list[str], metric: str, stem: str, show_cfc26: bool = True, log_y: bool = False) -> None:
    """The single-column, one-metric figure."""
    fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, 2.9))
    panel(ax, tab, pending, metric, show_cfc26=show_cfc26, log_y=log_y)
    ax.set_title(f"mean over seeds, bars +-1 s.d. ({seeds_phrase(tab)})", fontsize=FONT["annot"], color="#444444",
                 loc="left", pad=4)
    save(fig, stem, target_in=COL_WIDTH_IN)
    plt.close(fig)


PAIR_METRICS = ("nMAE", "nMNE_up", "nMANE")   # 2026-11-11: nMAE over both directions, the paper's nMAE (was nMAE_up)


def draw_pair(tab: pd.DataFrame, pending: list[str], stem: str, show_cfc26: bool = True, log_y: bool = False) -> None:
    """The supplement's three-panel figure: nMAE | nMNE | nMANE (all upstream-oriented, unlabelled as such), full
    width, no panel titles (the y labels name the metric). The legend only exists to tell the two series apart, so
    it goes when the 2018 point does."""
    fig, axes = plt.subplots(1, len(PAIR_METRICS), figsize=(9.6, 3.0))   # wider canvas: five x tick labels per panel
    for ax, m in zip(axes, PAIR_METRICS):
        panel(ax, tab, pending, m, legend=(m == PAIR_METRICS[0] and show_cfc26), paper_names=True,
              show_cfc26=show_cfc26, log_y=log_y, xticks_1k=True)
        ax.set_ylabel(PAIR_LAB[m])
    # no suptitle (user, 2026-10-27): the caption says what the test set, the bars and the seed count are
    fig.tight_layout(w_pad=1.0)
    save(fig, stem, target_in=FULL_WIDTH_IN)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", default="nMAE_up", choices=METRICS)
    ap.add_argument("--stem", default="label_budget")
    ap.add_argument("--pair", action="store_true",
                    help="the three-panel supplement figure (nMAE | nMNE | nMANE) instead of one metric")
    ap.add_argument("--no-cfc26", action="store_true", help="leave out the 2018-trained counter's point")
    ap.add_argument("--log-y", action="store_true", help="log y axis (symlog, linear within +-0.01, for the signed nMNE/nMANE)")
    args = ap.parse_args()
    tab, pending = load()
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    tab.to_csv(Path(DATA_DIR) / f"{args.stem}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.groupby(["series", "n_train"])[METRICS].agg(["mean", "std"]).round(3))
        print(f"seeds per rung: {tab.groupby(['series', 'n_train'])['seed'].apply(list).to_dict()}")
    if pending:
        print(f"pending rungs (no landed seed): {pending}")
    if args.pair:
        draw_pair(tab, pending, args.stem, show_cfc26=not args.no_cfc26, log_y=args.log_y)
        print(f"wrote figures/paper/{args.stem}.pdf/.png and paper/data/{args.stem}.csv  (pair: {' | '.join(PAIR_METRICS)})")
    else:
        draw(tab, pending, args.metric, args.stem, show_cfc26=not args.no_cfc26, log_y=args.log_y)
        print(f"wrote figures/paper/{args.stem}.pdf/.png and paper/data/{args.stem}.csv  ({args.metric})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
