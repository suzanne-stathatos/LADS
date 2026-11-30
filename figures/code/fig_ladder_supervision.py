"""fig_ladder restricted to the arms of fig_supervision_interaction, as small multiples.

Same aggregation as fig_ladder (predictions and truths re-summed clip -> day -> week -> month ->
season, then re-scored; nMNE is scale-invariant and not drawn; at the season scale nMANE == nMNE by
definition, so that column is shaded). The arms are the interaction figure's cells: one column per
supervision level (count, count+frame, count+frame+spatial, count+interval), one line per training set
in the interaction figure's colours and markers, so a panel reads as "this annotation amount, three
label regimes" and a row reads across annotation amounts. Mean over kept seeds, +-1 sd bars. A cell
that has not landed (ADFG-11k spt until it lands) or does not exist (CVe-574 interval) is simply
absent from its panel.

Inputs   results/training_runs/*_v3_*_seed*/  via figures/code/arms.py
Outputs  figures/paper/ladder_supervision.pdf / .png, paper/data/ladder_supervision.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as PS  # noqa: E402
import arms as V  # noqa: E402
import fig_ladder as LD  # noqa: E402
import fig_supervision_interaction as SI  # noqa: E402

SUPS = [V.POINT, V.FRAME, V.SPT, V.INTERVAL]
SUBST = {"adfg11k_count_ttf": "adfg11k_count_tailfill", "adfg574_count_ttf": "adfg574_count_tailfill",
         "adfg574_count_time_ttf": "adfg574_count_time_tailfill_prior", "adfg574_count_xyt_ttf": "adfg574_count_xyt_tailfill_prior",
         "adfg11k_count_time_ttf": "adfg11k_count_time_tailfill", "adfg11k_count_xyt_ttf": "adfg11k_count_xyt_tailfill"}
SUP_TITLE = {V.POINT: "count", V.FRAME: "count+time", V.SPT: "count+$xyt$",     # the paper's names (2026-11-02)
             V.INTERVAL: "count+interval"}
SHORT = {"clip": "clip", "day": "day", "week": "wk", "month": "mo", "season": "ssn"}


def main() -> None:
    # 2026-11-11: the 574-clip cells are read from their prior-init reruns, the runs tab:baselines and Figure 5 report
    L = V.load(prior_init_574=True)
    # 2026-11-13 (user): +time / +xyt ADFG cells are the TailFill runs (TailFill count over the whole clip, time / xyt loss
    # up to t_F; the runs whose count loss also stops at t_F were shown 2026-11-12/13). The two collapsed TailFill ADFG-574 +time seeds (1, 2; test
    # nMAE 0.92 / 0.91) are removed and not replaced, so that cell is seed 0 alone.
    L.reg = L.reg[~((L.reg["arm"] == "adfg574_count_time_tailfill_prior") & (L.reg["seed"].astype(int).isin([1, 2])))]
    rows = []
    for ts, cells in SI.CELLS.items():
        for sup, arm in cells.items():
            # 2026-11-12 (user): the ADFG count cells are the TailFill-mean counters of tab:baselines, and the ADFG
            # count+time / count+xyt cells are the runs that stop at t_F (count masked after t_F too) as soon as at least one seed is
            # local -- the same substitutions Figure 5 makes (export_tikz_data.TAILFILL_OF / E40_OF).
            run = L.run_arm.get(arm, arm)
            sub = SUBST.get(arm)
            if sub and len(L.reg[L.reg["arm"] == sub]):
                run = sub
            for r in L.reg[L.reg["arm"] == run].itertuples():
                P = pd.read_csv(Path(r.dir) / "test_predictions_final.csv")
                rows.append(dict(train_set=ts, supervision=sup, arm=arm, seed=r.seed, **LD.ladder(P)))
    lad = pd.DataFrame(rows)
    lad.to_csv(Path(PS.DATA_DIR) / "ladder_supervision.csv", index=False)
    n_groups = [int(lad[f"groups_{sc}"].iloc[0]) for sc in LD.SCALES]

    x = np.arange(len(LD.SCALES))
    fig, axes = plt.subplots(2, 4, figsize=(9.0, 6.2), sharex=True, sharey="row")
    for i, (m, ylab) in enumerate((("nMANE", "test nMANE"), ("nMAE", "test nMAE"))):
        for j, sup in enumerate(SUPS):
            ax = axes[i, j]
            PS.paper_frame(ax, ylab=ylab if j == 0 else None, grid_axis="y")
            for ts in V.TRAINSET_ORDER:
                g = lad[(lad["train_set"] == ts) & (lad["supervision"] == sup)]
                if g.empty:
                    continue
                mu = [g[f"{m}_{sc}"].mean() for sc in LD.SCALES]
                sd = [g[f"{m}_{sc}"].std() if len(g) > 1 else 0.0 for sc in LD.SCALES]
                c = SI.COLOR[ts]
                ax.errorbar(x + SI.DX[ts] * 0.6, mu, yerr=sd, color=c, marker=SI.MARK[ts], ms=4.5, lw=1.4,
                            elinewidth=0.8, capsize=1.8, ecolor=c)
            ax.axhline(0, color="black", lw=0.8, zorder=1)
            if m == "nMANE":
                for y in (-0.1, 0.1):
                    ax.axhline(y, color="#555555", lw=0.7, ls="--", zorder=1)
                ax.axvspan(len(LD.SCALES) - 1.5, len(LD.SCALES) - 0.5, color="#f2f3f5", zorder=0)
            if i == 0:
                PS.panel_title(ax, f"({chr(ord('a') + j)}) {SUP_TITLE[sup]}")
            else:
                PS.panel_title(ax, f"({chr(ord('e') + j)})")
    for ax in axes[-1]:
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[s] for s in LD.SCALES])
        ax.set_xlim(-0.5, len(LD.SCALES) - 0.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=SI.COLOR[t], marker=SI.MARK[t], lw=1.4, ms=5, label=SI.LEGEND[t])
         for t in V.TRAINSET_ORDER]
    fig.legend(handles=h, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    PS.save(fig, "ladder_supervision")
    print("  groups per scale: " + "  ".join(f"{s} {n}" for s, n in zip(LD.SCALES, n_groups)))
    print(lad.groupby(["supervision", "train_set"])[["nMANE_clip", "nMANE_month", "nMAE_clip", "nMAE_month"]]
          .mean().round(3).to_string())
    print(lad.groupby(["supervision", "train_set"])[["nMANE_season", "nMAE_season"]].mean().round(3).to_string())
    print(lad.groupby(["supervision", "train_set"])["seed"].apply(list).to_string())


if __name__ == "__main__":
    main()
