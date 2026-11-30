"""In-season vs cross-season, with the model held fixed: the kymograph counter trained on one season,
tested on both.

A 2 x 2 train/test design, drawn as one panel per metric. Two groups on each x-axis, one per REGIME:
S-ID (each counter on its own season's test set) and S-OOD (each counter on the other season's test
set). Inside a group, one bar per TRAINING season (2018 left, 2021 right, named under the bar), coloured
by the season it is TESTED on (cyan = CFC26-Kenai 2018 test, purple = LADS 2021 test, the same colours
as the box-budget figure). The architecture is the same everywhere, so the left bar of S-ID and the left
bar of S-OOD are the same model on two seasons. (Regrouped 2026-10-14; before that the groups were the
training seasons and cross-season bars were hatched.)

  trained on CFC26-Kenai 2018   the shift-matrix cfc26_id counter, 3 seeds (the box ladder's "0" rung)
  trained on LADS 2021          ADFG-11k, uniform sampling (adfg11k_count_ttf), 3 seeds

Bars are the mean over seeds, dots the individual seeds, error bars +-1 s.d. Metrics are the season
figure's four: CFC26-literal pooled nMNE (image left-right), nMNE oriented by upstream, nMANE, nMAE.

Outputs  figures/drafts/cross_season.png  (draft; --paper writes figures/paper/cross_season.pdf/.png)
         paper/data/cross_season.csv   (--from-csv redraws from this file without touching the results disk)
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import fig_2018_to_2021_season as F  # noqa: E402
import draft_2018_to_2021_season_variants as D  # noqa: E402
from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, PAD_IN, panel_title, paper_frame, save, _text_artists  # noqa: E402

STEM = "cross_season"
TRAIN = ["trained\n2018", "trained\n2021"]
TEST = [("2018 test (CFC26-Kenai)", F.C_ID), ("2021 test (LADS)", F.C_OOD)]
# the season figure's panels, with "(upstream)" dropped from nMNE's title and y-label (user, 2026-10-14)
TITLES = {m: t.replace(" (upstream)", "") for m, t in F.PANELS}     # (a) nMNE, (b) nMANE, (c) nMAE
YLAB = {m: y.replace(" (upstream)", "") for m, y in F.YLAB.items()}
GROUPS = ["S-ID", "S-OOD"]
# bars inside each group, in training-season order: (index into TRAIN, index into TEST)
PAIRS = {"S-ID": [(0, 0), (1, 1)], "S-OOD": [(0, 1), (1, 0)]}
SUBLABEL = ["train\n2018", "train\n2021"]      # under each bar


def load() -> pd.DataFrame:
    v3 = F.v3_test_stems()
    id_truth = F.id_frame("kymograph", 1).sort_values("stem").set_index("stem")[["true_up", "true_dn"]]
    rows = []
    for s in F.SEEDS:
        rows.append(dict(train=TRAIN[0], test=TEST[0][0], seed=s, **F.score(F.id_frame("kymograph", s))))
        rows.append(dict(train=TRAIN[0], test=TEST[1][0], seed=s, **F.score(F.ood_frame("kymograph", s, v3))))
    for test, df in ((TEST[0][0], D.lads_counter_on_cfc26(id_truth)), (TEST[1][0], D.lads_counter_on_lads(v3))):
        for r in df.to_dict("records"):
            rows.append(dict(train=TRAIN[1], test=test, **r))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true", help="write figures/paper/ instead of figures/drafts/")
    ap.add_argument("--from-csv", action="store_true",
                    help=f"redraw from paper/data/{STEM}.csv (the last build's numbers) instead of re-scoring "
                         "the prediction CSVs; for when the results disk is unreachable")
    args = ap.parse_args()
    csv = Path(DATA_DIR) / f"{STEM}.csv"
    if args.from_csv:
        tab = pd.read_csv(csv)
        print(f"read {csv} (not re-scored)")
    else:
        tab = load()
        Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
        tab.to_csv(csv, index=False)
    n_seed = tab.groupby("train")["seed"].nunique()

    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH_IN + 0.02, 2.75), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.05)
    handles = draw_panels(list(axes), tab, titles=TITLES)
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=FONT["legend"] - 1, frameon=False,
               handlelength=1.3, columnspacing=1.0, handletextpad=0.4)
    _finish(fig, args, tab)
    return 0


def draw_panels(axes, tab, titles=None) -> list:
    """One bar group per regime (S-ID, S-OOD) on each metric panel; inside a group one bar per training
    season, coloured by the test season. Returns the legend handles."""
    titles = titles or TITLES
    w = 0.36
    for ax, (metric, title) in zip(axes, F.PANELS):
        xs, subs = [], []
        for gi, grp in enumerate(GROUPS):
            for bi, (tr_i, te_i) in enumerate(PAIRS[grp]):
                te, col = TEST[te_i]
                v = tab[(tab.train == TRAIN[tr_i]) & (tab.test == te)][metric].to_numpy()
                x = gi + (bi - 0.5) * w
                xs.append(x)
                subs.append(SUBLABEL[tr_i])
                ax.bar(x, v.mean(), w * 0.92, color=col, alpha=0.9, edgecolor="black", linewidth=0.5, zorder=2)
                if len(v) > 1:
                    ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color="black", elinewidth=0.8, capsize=2, zorder=3)
                    ax.plot(np.full(len(v), x), v, "o", ms=2.2, color="black", alpha=0.6, zorder=4)
        ax.axhline(0, color="black", lw=0.8, zorder=1)
        D.tolerance_lines(ax, metric)
        ax.set_xlim(-0.6, len(GROUPS) - 0.4)
        paper_frame(ax, grid_axis="y")
        # two-level x axis: the training season under each bar, the regime under each group
        ax.set_xticks(xs, minor=True)
        ax.set_xticklabels(subs, minor=True, fontsize=FONT["tick"] - 1.5)
        ax.tick_params(axis="x", which="minor", length=0, pad=2)
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels(GROUPS, fontsize=FONT["tick"])
        ax.tick_params(axis="x", which="major", length=0, pad=20)
        ax.tick_params(axis="y", labelsize=FONT["tick"] - 1)
        panel_title(ax, titles[metric])
        ax.set_ylabel(f"test {YLAB[metric]}", fontsize=FONT["label"] - 0.5)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=t) for t, c in TEST]
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color="#6b6b6b", lw=0.9, ls=(0, (4, 2.5)), label=D.TOL_KEY)]
    return handles


def _finish(fig, args, tab) -> None:
    if args.paper:
        save(fig, STEM, FULL_WIDTH_IN)
    else:
        out = Path(f"{LADS_REPO}/figures/drafts") / f"{STEM}.png"
        fig.canvas.draw()
        fig.savefig(out, bbox_inches="tight", pad_inches=PAD_IN, dpi=250, bbox_extra_artists=_text_artists(fig))
        bb = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=_text_artists(fig))
        print(f"wrote {out}  (prints at {FULL_WIDTH_IN / (bb.width + 2 * PAD_IN):.2f}x of full width)")
    plt.close(fig)
    g = tab.groupby(["train", "test"])[[m for m, _ in F.PANELS]].agg(["mean", "std"]).round(3)
    print(g.to_string())


if __name__ == "__main__":
    sys.exit(main())
