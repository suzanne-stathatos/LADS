"""2018_to_2021_season redrawn around one question: what do more boxes per track buy over the count model?

Every model is trained on the same 951 CFC26-Kenai 2018 clips; only the label strength changes. The bar/line
version puts the count model at "0" on the box axis, so its value has to be read off by comparing heights
across panels. Here it is the yardstick:

  Three panels, one per metric (nMNE upstream, nMANE, nMAE), each as ERROR RELATIVE TO THE COUNT MODEL:
  |metric(box model)| / |metric(count model)| per test season, the count model trained on the
      same 2018 clips, scored on the same test clips). 1 = no better than counts; below 1 = boxes help;
      log y, so 0.5 means half the error. x is the box budget, labelled with boxes per
      track (and total training boxes). Green = below 1, boxes beat the CFC26-counter (the count model trained
      on 2018). The dotted blue line is the LADS-counter (the count model TRAINED ON 2021, ADFG-11k, adfg11k_count_ttf)
      relative to the CFC26-counter on the 2021 test; blue = below it, boxes beat the LADS-counter too (read it
      against the 2021-test line only: the LADS-counter is scored on the 2021 test).
      For the signed metrics the ratio is of magnitudes and the marker carries the sign (up = over-count,
      down = under-count), since a ratio of signed values with different signs means nothing.

Mean over three training seeds; error bars on (a) are the seed s.d. of the ratio (count-model nMAE taken as its
seed mean). Data: paper/data/2018_to_2021_season.csv (fig_2018_to_2021_season.py) and the training box
budgets in plots/cfc26_analysis/{box_budget_arms,dense_arm_budgets}.csv.
Output: figures/drafts/boxes_vs_counter.png / .pdf
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_2018_to_2021_season as F  # noqa: E402
from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, paper_frame, panel_title  # noqa: E402

LAD = Path(f"{LADS_REPO}")
RUNGS = [("crossing1", "1"), ("around5", "5"), ("uniform10", "10"), ("uniform20", "20"),
         ("uniform50", "50"), ("uniform100", "100"), ("all", "all")]
B18, B21 = "2018 (CFC26 Kenai test)", "2021 (LADS v3 test)"
BUCKETS = [(B18, "tested 2018 (in-season)", F.C_ID), (B21, "tested 2021 (cross-season)", F.C_OOD)]


def train_boxes() -> dict:
    a = pd.read_csv(LAD / "plots/cfc26_analysis/box_budget_arms.csv")
    d = pd.read_csv(LAD / "plots/cfc26_analysis/dense_arm_budgets.csv")
    n = {r.arm: int(r.n_boxes) for r in a[a.split == "train"].itertuples()}
    n.update({r.arm: int(r.n_boxes) for r in d[d.split == "train"].itertuples()})
    return n


METRICS = [("nMNE_up", "(a) nMNE", True), ("nMANE", "(b) nMANE", True),
           ("nMAE", "(c) nMAE", False)]


def main() -> None:
    t = pd.read_csv(Path(DATA_DIR) / "2018_to_2021_season.csv")
    t = t[t["status"] == "landed"]
    nb = train_boxes()
    xs = np.arange(len(RUNGS), dtype=float)          # evenly spaced rungs; totals go in the tick labels
    counter = {b: t[(t.rung == "kymograph") & (t.bucket == b)] for b, _, _ in BUCKETS}
    ref21 = t[(t.rung == "reference") & (t.bucket == B21)]

    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH_IN, 3.0), sharey=True)
    for k, (ax, (m, title, signed)) in enumerate(zip(axes, METRICS)):
        r21 = abs(ref21[m].mean()) / abs(counter[B21][m].mean())
        # green: beats the count model trained on 2018 (CFC26-counter); blue, on top: also beats the count
        # model trained on 2021 (LADS-counter), which is defined on the 2021 test only
        ax.axhspan(1e-3, 1.0, color="#dcefd6", zorder=0, lw=0)
        ax.axhspan(1e-3, r21, color="#d6e6f5", zorder=0, lw=0)
        for b, lab, c in BUCKETS:
            base = abs(counter[b][m].mean())
            mu, sd, sgn = [], [], []
            for r, _ in RUNGS:
                raw = t[(t.rung == r) & (t.bucket == b)][m]
                v = raw.abs() / base
                mu.append(v.mean()); sd.append(v.std() if len(v) > 1 else 0.0); sgn.append(raw.mean())
            ax.errorbar(xs, mu, yerr=sd, color=c, lw=1.6, capsize=2, fmt="-", zorder=3)
            for x, y, sg in zip(xs, mu, sgn):
                mk = "o" if not signed else ("^" if sg >= 0 else "v")
                ax.scatter([x], [y], marker=mk, s=34, color=c, edgecolor="black", lw=0.5, zorder=4)
        ax.axhline(1.0, color="black", lw=1.0)
        ax.axhline(r21, color="#3b6ea5", lw=1.0, ls=":")
        ax.text(xs[0] - 0.3, r21 * 0.85, f"= LADS-counter ({r21:.2f})", va="top",
                fontsize=FONT["annot"] - 1.5, color="#2b5a8a")
        ax.set_yscale("log")
        ax.set_ylim(0.01, 3.5)
        ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3])
        ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
        ax.minorticks_off()
        lab_y = ("|error| ÷ CFC26-counter's |error|" if k == 0 else None)
        paper_frame(ax, xlab="boxes per track (training)", ylab=lab_y, grid_axis="y")
        panel_title(ax, title)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{lab}\n{nb[r] / 1000:.0f}k" if nb[r] >= 10000 else f"{lab}\n{nb[r] / 1000:.1f}k"
                            for r, lab in RUNGS], fontsize=FONT["tick"] - 1.5)
        ax.set_xlim(-0.5, len(RUNGS) - 0.5)
    axes[0].text(xs[-1] + 0.3, 1.1, "= CFC26-counter", ha="right", va="bottom", fontsize=FONT["annot"] - 1.5)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color=c, lw=1.6, label=lab) for _, lab, c in BUCKETS]
    h += [Line2D([], [], color="#555555", marker="^", ls="", mec="black", mew=0.5, label="over-count"),
          Line2D([], [], color="#555555", marker="v", ls="", mec="black", mew=0.5, label="under-count"),
          Patch(color="#dcefd6", label="boxes beat CFC26-counter (count model trained 2018)"),
          Patch(color="#d6e6f5", label="boxes beat LADS-counter (count model trained 2021; 2021 test)")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=FONT["legend"] - 1, frameon=False,
               bbox_to_anchor=(0.5, -0.24))
    fig.tight_layout(w_pad=0.8)
    out = LAD / "figures" / "drafts"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"boxes_vs_counter.{ext}", bbox_inches="tight", dpi=200)
    print(f"wrote {out}/boxes_vs_counter.png")
    for m, _, _ in METRICS:
        for b, _, _ in BUCKETS:
            base = abs(counter[b][m].mean())
            print(f"{m:8s} {b[:4]}", "  ".join(
                f"{lab}:{abs(t[(t.rung == r) & (t.bucket == b)][m].mean()) / base:.2f}" for r, lab in RUNGS),
                f" | 2021 counter {abs(ref21[m].mean()) / abs(counter[B21][m].mean()):.2f}" if b == B21 else "")


if __name__ == "__main__":
    main()
