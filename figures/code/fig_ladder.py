"""The same predictions re-aggregated clip -> day -> week -> month -> season.

The agency does not act on a clip. It acts on a day's passage estimate and on a season total, so
the scale at which an arm is scored is a choice about what the number is for, and the arms do not
keep their order across that choice. This figure re-sums predictions and truths inside each
calendar group and re-scores the groups, which is the only aggregation that leaves the metric
definition untouched.

WHAT MOVES AND WHAT CANNOT.

  nMNE is a ratio of two sums over the same clips, so grouping only computes partial sums before
  dividing: every scale gives the identical number. The script ASSERTS that for every run rather
  than asking the reader to take it on faith, and it is therefore not plotted -- a flat line by
  construction is not evidence.

  nMANE and nMAE do move, and the direction is the diagnosis. Inside a day an over-count on one
  clip can cancel an under-count on another, so an arm whose errors are unbiased noise improves up
  the ladder while an arm with a systematic bias does not. The gap between an arm's clip value and
  its month value is, roughly, how much of its clip error was noise.

ORIENTATION (user, 2026-10-08). nMANE is oriented by the RIVER per camera (eval_count.nmane_upstream:
net = up - dn), not by image left/right. Image orientation made the two banks' nets cancel inside every
pooled group, so the nMANE denominator fell from 6,336 (clip) to 3,620 (season) on the v3 test and |nMANE|
grew up the ladder for no reason but that. nMAE is per direction on the group sums,
(|P_up - T_up| + |P_dn - T_dn|) / sum T, so at the clip scale it is the registry's nMAE.

READ THE SEASON ENDPOINT CAREFULLY. At the season scale there is exactly one group, so
nMANE = sign(net) sum D / |sum net| has a single term and collapses to the upstream nMNE by
construction. Every nMANE line ends at that arm's pooled nMNE; the last segment is a definition,
not a result, and the informative part of the curve is clip -> month. The tick is labelled to say
so.

Every arm carries its own colour (green and blue for the two 574-clip label regimes, a warm hue
per ADFG-11k arm) and keeps the marker it has in every other figure.

Error bars are the standard deviation over the arm's kept seeds. They are applicable at every
scale because at every scale the metric is one number per seed. The spread of the individual days
inside the day scale is deliberately NOT drawn: nMANE and nMAE are ratios of sums over groups, not
averages of per-group values, so that spread is a statement about how uneven the days are and not
an uncertainty on the aggregate.

Inputs   results/training_runs/*_v3_*_seed*/  via figures/code/arms.py
Outputs  figures/paper/ladder.pdf / .png
         paper/data/ladder.csv   (per arm, per seed, per scale)

Run:
  python figures/code/fig_ladder.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import arms as V  # noqa: E402
import eval_count as ec  # noqa: E402  (arms puts the repo root on sys.path)
from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, paper_frame, panel_title, save  # noqa: E402

SCALES = ["clip", "day", "week", "month", "season"]


def ladder(P: pd.DataFrame) -> dict:
    """nMNE / nMANE / nMAE with predictions and truths summed inside each calendar group."""
    d = P.assign(day=P["stem"].str.extract(r"_(\d{4}-\d{2}-\d{2})_")[0])
    d["tt"] = d["true_up"] + d["true_dn"]
    d["pp"] = d["pred_up"] + d["pred_dn"]
    d["week"] = d["day"].map(lambda x: "{}-W{:02d}".format(*date(*map(int, x.split("-")))
                                                           .isocalendar()[:2]))
    d["month"] = d["day"].str[:7]
    d["season"] = "s"
    d["clip"] = d["stem"]
    out = {}
    for sc in SCALES:
        g = d.groupby(sc).agg(t=("tt", "sum"), pu=("pred_up", "sum"), tu=("true_up", "sum"),
                              pdn=("pred_dn", "sum"), tdn=("true_dn", "sum"))
        # upstream-oriented, per camera (never image left/right): banks add, they do not cancel
        out[f"nMNE_{sc}"] = ec.nmne_upstream(g["pu"], g["tu"], g["pdn"], g["tdn"])
        out[f"nMANE_{sc}"] = ec.nmane_upstream(g["pu"], g["tu"], g["pdn"], g["tdn"])
        out[f"nMAE_{sc}"] = float(((g["pu"] - g["tu"]).abs() + (g["pdn"] - g["tdn"]).abs()).sum()
                                  / max(g["t"].sum(), 1))
        out[f"groups_{sc}"] = int(len(g))
    return out


def main() -> None:
    L = V.load()
    drawn = V.line_figure_arms(L)          # the shared five-arm subset
    rows = []
    for a in drawn:
        reg = L.reg[L.reg["arm"] == a.key]
        for r in reg.itertuples():
            P = pd.read_csv(Path(r.dir) / "test_predictions_final.csv")
            rows.append(dict(supervision=a.supervision, train_set=a.trainset,
                             name=V.display_name(a, drawn), tag=a.tag,
                             arm=a.key, seed=r.seed, **ladder(P)))
    lad = pd.DataFrame(rows)
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    lad.to_csv(Path(DATA_DIR) / "ladder.csv", index=False)

    # nMNE is a ratio of sums; assert the invariance instead of claiming it in the caption
    for r in lad.itertuples():
        v = [getattr(r, f"nMNE_{sc}") for sc in SCALES]
        assert max(v) - min(v) < 1e-9, f"nMNE varies with scale on {r.arm} seed {r.seed}: {v}"
    n_groups = [int(lad[f"groups_{sc}"].iloc[0]) for sc in SCALES]
    print(f"  checked: nMNE identical at all five scales on all {len(lad)} runs (a ratio of sums)")
    print("  groups per scale: " + "  ".join(f"{s} {n}" for s, n in zip(SCALES, n_groups)))

    agg = lad.groupby("arm", sort=False).agg(
        **{f"{m}_{sc}": (f"{m}_{sc}", "mean") for m in ("nMANE", "nMAE") for sc in SCALES},
        **{f"{m}_{sc}_sd": (f"{m}_{sc}", "std") for m in ("nMANE", "nMAE") for sc in SCALES})

    x = np.arange(len(SCALES))
    fig, axes = plt.subplots(2, 1, figsize=(FULL_WIDTH_IN, 5.6), sharex=True)
    for ax, m, ylab, title in (
            (axes[0], "nMANE", "test nMANE",
             "(a) nMANE (upstream) up the ladder — improvement means the clip error was cancelling noise"),
            (axes[1], "nMAE", "test nMAE",
             "(b) nMAE per direction on group sums")):
        for j, a in enumerate(drawn):
            kw = V.series_kw(L, a, distinct=True, among=drawn)
            xo = x + (j - (len(drawn) - 1) / 2) * 0.055     # offsets keep the bars apart
            ax.errorbar(xo, [agg.loc[a.key, f"{m}_{sc}"] for sc in SCALES],
                        yerr=np.nan_to_num([agg.loc[a.key, f"{m}_{sc}_sd"] for sc in SCALES]),
                        capsize=2.2, elinewidth=0.8, ecolor=kw["color"], **kw)
        ax.axhline(0, color="black", lw=0.8)
        paper_frame(ax, ylab=ylab, grid_axis="y")
        panel_title(ax, title)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"{sc}\n{n} group{'s' if n != 1 else ''}"
                              for sc, n in zip(SCALES, n_groups)], fontsize=FONT["tick"])
    axes[-1].set_xlim(-0.45, len(SCALES) - 0.55)

    # the season endpoint is a definition, not a result (one group: nMANE == nMNE); shaded only,
    # its label was removed from the figure on request 2026-09-28
    axes[0].axvspan(len(SCALES) - 1.45, len(SCALES) - 0.55, color="#f2f3f5", zorder=0)

    V.legend_below(fig, axes[-1], ncol=3, y=-0.30)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.24)
    # (status footer removed from the figure on request 2026-09-28; V.inflight_report still prints it)
    save(fig, "ladder")

    best = agg["nMANE_month"].abs().idxmin()
    print(f"  tightest |nMANE| at the month scale: {V.display_name(V.BY_KEY[best], drawn)} "
          f"({agg.loc[best, 'nMANE_month']:+.3f}, from {agg.loc[best, 'nMANE_clip']:+.3f} at clip)")


if __name__ == "__main__":
    main()
