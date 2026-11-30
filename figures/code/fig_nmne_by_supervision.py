"""Three single-column plots, one per training set, of test nMNE for the three supervision forms the
results discussion compares side by side:

    count+interval   the count loss plus an interval hinge on the F-capped clips
    count            the count loss alone (the code's "point" loss)
    count+click      the count loss plus the per-frame click loss (the code's "point + frame"); on an
                     F-cap clip only the windows before the reviewer stopped carry a count, the rest
                     are masked out of the loss

one plot each for CVe-574, ADFG-574 and ADFG-11k (user, 2026-10-14). The arms are the registry's
controls and their partners, the same ones fig_interval_direction.py pairs:

    CVe-574   --                       cve574_count        cve574_count_time
    ADFG-574   adfg574_interval_conformal  adfg574_count_ttf    adfg574_count_time_ttf
    ADFG-11k   adfg11k_interval_conformal          adfg11k_count_ttf      adfg11k_count_time_ttf

CVe-574 has no interval arm: its counts are exact, so there is no F-cap interval to supervise with;
that slot is drawn empty and says so. nMNE is the upstream-oriented one (arms.metrics), as in every
v3 figure. Bars are the mean over seeds, dots the seeds, error bars +-1 s.d.; an arm with fewer than
three seeds says how many. The three plots share one y-range so they can be read against each other.

A fourth, full-width plot (_all) puts the nine bars on one axis: one group per training set, the
supervision form named under each bar, the same colours, y-range and seed marks, so it reads as the
three single plots side by side with no legend to decode (user, 2026-10-14).

Outputs  figures/paper/nmne_by_supervision_{cve574,adfg574,adfg11k,all}.pdf/.png   (--paper)
         figures/drafts/nmne_by_supervision_*.png                              (default)
         paper/data/nmne_by_supervision.csv        per-seed values behind every bar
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

import arms as A  # noqa: E402
import draft_2018_to_2021_season_variants as D  # noqa: E402
from paper_style import COL_WIDTH_IN, DATA_DIR, FONT, FULL_WIDTH_IN, PAD_IN, paper_frame, save, _text_artists  # noqa: E402

STEM = "nmne_by_supervision"
METRIC = "nMNE_up"
FORMS = [(A.INTERVAL, "count+interval"), (A.POINT, "count"), (A.FRAME, "count+click")]
CELLS = {
    A.CVE574: {A.INTERVAL: None, A.POINT: "cve574_count", A.FRAME: "cve574_count_time"},
    A.ADFG574: {A.INTERVAL: "adfg574_interval_conformal", A.POINT: "adfg574_count_ttf", A.FRAME: "adfg574_count_time_ttf"},
    A.ADFG11K: {A.INTERVAL: "adfg11k_interval_conformal", A.POINT: "adfg11k_count_ttf", A.FRAME: "adfg11k_count_time_ttf"},
}
# x tick labels; the F-cap masking note goes where the user asked for it (ADFG-11k, count+click)
TICK = {(ts, f): lab for ts in CELLS for f, lab in FORMS}
TICK[(A.ADFG11K, A.FRAME)] = "count+click\n(masked past F-cap)"
SUFFIX = {A.CVE574: "cve574", A.ADFG574: "adfg574", A.ADFG11K: "adfg11k"}
NA_NOTE = "n/a\n(CVe counts\nare exact)"
# the combined plot: short form names under each bar, the F-cap note as a dagger + footnote
SHORT = {A.INTERVAL: "+interval", A.POINT: "count", A.FRAME: "+click"}
FOOTNOTE = "n/a: CVe counts are exact, so there is no interval arm.      \u2020 click loss masked past the F-cap."


def load() -> pd.DataFrame:
    L = A.load()
    rows = []
    for ts, cell in CELLS.items():
        for form, _ in FORMS:
            key = cell[form]
            if key is None:
                continue
            ps = L.per_seed[L.per_seed.arm == key]
            for r in ps.itertuples():
                rows.append(dict(train_set=ts, form=form, arm=key, seed=r.seed,
                                 nMNE_up=r.nMNE_up, nMANE=r.nMANE, nMAE=r.nMAE))
    return pd.DataFrame(rows)


def draw_one(ax, tab: pd.DataFrame, ts: str, ylim: tuple[float, float]) -> None:
    col = A.TRAINSET_COLORS[ts]
    w = 0.62
    for x, (form, _) in enumerate(FORMS):
        key = CELLS[ts][form]
        if key is None:
            ax.text(x, 0.55 * ylim[1], NA_NOTE, ha="center", va="center",      # clear of the 0 / +-0.1 lines
                    fontsize=FONT["annot"] - 1.5, color="#6b6b6b", zorder=2)
            continue
        v = tab[(tab.train_set == ts) & (tab.form == form)][METRIC].to_numpy()
        ax.bar(x, v.mean(), w, color=col, alpha=0.9, edgecolor="black", linewidth=0.5, zorder=2)
        if len(v) > 1:
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color="black", elinewidth=0.8, capsize=2, zorder=3)
        ax.plot(np.full(len(v), x), v, "o", ms=2.2, color="black", alpha=0.6, zorder=4)
        if len(v) < 3:
            top = max(v.max(), v.mean() + (v.std(ddof=1) if len(v) > 1 else 0), 0)   # above the bar, never inside it
            ax.text(x, top + 0.02 * (ylim[1] - ylim[0]), f"{len(v)} seeds", ha="center", va="bottom",
                    fontsize=FONT["annot"] - 1.5, color="#6b6b6b", zorder=4)
    ax.axhline(0, color="black", lw=0.8, zorder=1)
    D.tolerance_lines(ax, METRIC)
    ax.set_xticks(range(len(FORMS)))
    ax.set_xticklabels([TICK[(ts, f)] for f, _ in FORMS], fontsize=FONT["tick"] - 0.5)
    ax.set_xlim(-0.6, len(FORMS) - 0.4)
    ax.set_ylim(*ylim)
    paper_frame(ax, grid_axis="y")
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=FONT["tick"] - 0.5)
    ax.set_ylabel("test nMNE", fontsize=FONT["label"] - 0.5)
    ax.set_title(f"trained on {ts}", fontsize=FONT["panel_title"], pad=4)


def draw_all(ax, tab: pd.DataFrame, ylim: tuple[float, float]) -> None:
    """All nine bars on one axis: groups = training sets, bars = supervision forms, colour = training set."""
    w, step = 0.27, 0.3
    xs, subs = [], []
    for gi, ts in enumerate(CELLS):
        col = A.TRAINSET_COLORS[ts]
        for bi, (form, _) in enumerate(FORMS):
            x = gi + (bi - 1) * step
            xs.append(x)
            subs.append(SHORT[form] + ("\u2020" if (ts, form) == (A.ADFG11K, A.FRAME) else ""))
            key = CELLS[ts][form]
            if key is None:
                ax.text(x, 0.55 * ylim[1], "n/a", ha="center", va="center", fontsize=FONT["annot"] - 1.5,
                        color="#6b6b6b", zorder=2)
                continue
            v = tab[(tab.train_set == ts) & (tab.form == form)][METRIC].to_numpy()
            ax.bar(x, v.mean(), w, color=col, alpha=0.9, edgecolor="black", linewidth=0.5, zorder=2)
            if len(v) > 1:
                ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color="black", elinewidth=0.8, capsize=2, zorder=3)
            ax.plot(np.full(len(v), x), v, "o", ms=2.2, color="black", alpha=0.6, zorder=4)
            if len(v) < 3:
                top = max(v.max(), v.mean() + (v.std(ddof=1) if len(v) > 1 else 0), 0)
                ax.text(x, top + 0.02 * (ylim[1] - ylim[0]), f"{len(v)} seeds", ha="center", va="bottom",
                        fontsize=FONT["annot"] - 1.5, color="#6b6b6b", zorder=4)
    ax.axhline(0, color="black", lw=0.8, zorder=1)
    D.tolerance_lines(ax, METRIC)
    ax.set_xlim(-0.6, len(CELLS) - 0.4)
    ax.set_ylim(*ylim)
    paper_frame(ax, grid_axis="y")
    # two-level x axis: the supervision form under each bar, the training set under each group
    ax.xaxis.remove_overlapping_locs = False     # the "count" bar sits exactly on its group's major tick
    ax.set_xticks(xs, minor=True)
    ax.set_xticklabels(subs, minor=True, fontsize=FONT["tick"] - 1)
    ax.tick_params(axis="x", which="minor", length=0, pad=2)
    ax.set_xticks(range(len(CELLS)))
    ax.set_xticklabels([f"trained on {ts}" for ts in CELLS], fontsize=FONT["tick"])
    ax.tick_params(axis="x", which="major", length=0, pad=14)
    ax.tick_params(axis="y", labelsize=FONT["tick"] - 0.5)
    ax.set_ylabel("test nMNE", fontsize=FONT["label"] - 0.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true", help="write figures/paper/ instead of figures/drafts/")
    ap.add_argument("--from-csv", action="store_true", help=f"redraw from paper/data/{STEM}.csv without re-scoring")
    args = ap.parse_args()
    csv = Path(DATA_DIR) / f"{STEM}.csv"
    if args.from_csv:
        tab = pd.read_csv(csv)
        print(f"read {csv} (not re-scored)")
    else:
        tab = load()
        Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
        tab.to_csv(csv, index=False)

    # one y-range for all three plots, covering every seed and the +-0.1 reference band
    lo = min(tab[METRIC].min(), -D.TOL)
    hi = max(tab[METRIC].max(), D.TOL)
    pad = 0.08 * (hi - lo)
    ylim = (lo - pad, hi + 2.5 * pad)      # extra headroom for the seed-count note

    for ts in CELLS:
        fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, 2.4), layout="constrained")
        draw_one(ax, tab, ts, ylim)
        stem = f"{STEM}_{SUFFIX[ts]}"
        if args.paper:
            save(fig, stem, COL_WIDTH_IN)
        else:
            out = Path(f"{LADS_REPO}/figures/drafts") / f"{stem}.png"
            fig.canvas.draw()
            fig.savefig(out, bbox_inches="tight", pad_inches=PAD_IN, dpi=250, bbox_extra_artists=_text_artists(fig))
            print(f"wrote {out}")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, 2.6), layout="constrained")
    draw_all(ax, tab, ylim)
    fig.text(0.5, 0.0, FOOTNOTE, ha="center", va="bottom", fontsize=FONT["annot"] - 1.5, color="#4d4d4d")
    fig.get_layout_engine().set(rect=(0, 0.07, 1, 0.93))     # keep the axis clear of the footnote
    stem = f"{STEM}_all"
    if args.paper:
        save(fig, stem, FULL_WIDTH_IN)
    else:
        out = Path(f"{LADS_REPO}/figures/drafts") / f"{stem}.png"
        fig.canvas.draw()
        fig.savefig(out, bbox_inches="tight", pad_inches=PAD_IN, dpi=250, bbox_extra_artists=_text_artists(fig))
        print(f"wrote {out}")
    plt.close(fig)

    g = tab.groupby(["train_set", "form"], sort=False)[METRIC].agg(["mean", "std", "count"]).round(3)
    print(g.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
