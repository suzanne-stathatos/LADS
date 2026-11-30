"""v3 box budget split by test set: raw (signed) error per box budget, one row per test season.

Every model trains on the same 951 CFC26-Kenai 2018 clips; only boxes per track change. y is the metric itself,
not a ratio: nMNE upstream and nMANE keep their sign (above 0 = over-count, below 0 = under-count), nMAE is
>= 0. Row 1 is the 2018 CFC26-Kenai test (in-season), with the CFC26-counter (count model trained on 2018) as
the dashed reference. Row 2 is the 2021 LADS v3 test (cross-season), with the SAME CFC26-counter scored on the
2021 test (rung "kymograph", 2021 bucket) as the dashed reference, so everything on row 2 is S-OOD; the
LADS-counter (count model trained on 2021, rung "reference") is not drawn. Before 2026-10-15 row 2 used the
LADS-counter as its reference. Mean over three seeds, error bars = seed s.d.; the reference's seed s.d. is the
shaded band around its line.
Output: figures/drafts/boxes_vs_counter_by_test.png / .pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draft_boxes_vs_counter import B18, B21, BUCKETS, LAD, METRICS, RUNGS, train_boxes  # noqa: E402
from paper_style import DATA_DIR, paper_frame, panel_title  # noqa: E402

# per test set: the count-model rung drawn as the reference, and its legend name. Both rows use the
# CFC26-counter (count model trained on 2018), scored on that row's test set.
REF = {B18: ("kymograph", "CFC26-counter (count model trained 2018)"),
       B21: ("kymograph", "CFC26-counter (count model trained 2018)")}
C_REF = "#444444"


def main() -> None:
    t = pd.read_csv(Path(DATA_DIR) / "2018_to_2021_season.csv")
    t = t[t["status"] == "landed"]
    nb = train_boxes()
    xs = np.arange(len(RUNGS), dtype=float)

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8))
    for i, (b, lab, c) in enumerate(BUCKETS):
        ref_rung, ref_name = REF[b]
        ref = t[(t.rung == ref_rung) & (t.bucket == b)]
        for j, (m, title, signed) in enumerate(METRICS):
            ax = axes[i, j]
            g = [t[(t.rung == r) & (t.bucket == b)][m] for r, _ in RUNGS]
            mu = np.array([v.mean() for v in g])
            sd = np.array([v.std() if len(v) > 1 else 0.0 for v in g])
            rm, rs = ref[m].mean(), ref[m].std()
            if signed:
                ax.axhline(0.0, color="black", lw=0.8)
            ax.axhspan(rm - rs, rm + rs, color=C_REF, alpha=0.12, lw=0, zorder=1)
            ax.axhline(rm, color=C_REF, lw=1.2, ls="--", zorder=2)
            ax.errorbar(xs, mu, yerr=sd, color=c, lw=1.6, capsize=2, fmt="-", zorder=3)
            ax.scatter(xs, mu, marker="o", s=30, color=c, edgecolor="black", lw=0.5, zorder=4)
            if not signed:
                ax.set_ylim(bottom=0)
            paper_frame(ax, xlab="boxes per track (training)" if i == 1 else None,
                        ylab=(f"{lab.replace('in-season', 'S-ID').replace('cross-season', 'S-OOD')}\nerror" if j == 0 else None), grid_axis="y")
            panel_title(ax, f"({'abc'[j] if i == 0 else 'def'[j]}) {title.split(') ', 1)[1]}")
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{rl}\n{nb[r] / 1000:.0f}k" if nb[r] >= 10000 else f"{rl}\n{nb[r] / 1000:.1f}k"
                                for r, rl in RUNGS])
            ax.set_xlim(-0.5, len(RUNGS) - 0.5)
        rm = ref["nMAE"].mean()
        dy = 0.03 * axes[i, 2].get_ylim()[1]
        if i == 0:
            # row 1: label above the line at the right (data are below it on the right)
            axes[i, 2].text(xs[-1] + 0.3, rm + dy, ref_name.split(" (")[0], ha="right", va="bottom",
                            color=C_REF)
        else:
            # row 2: the line sits near the top; label below it at the left, where the data are far beneath it
            axes[i, 2].text(xs[0] - 0.3, rm - 2 * dy, ref_name.split(" (")[0], ha="left", va="top",
                            color=C_REF)
    fig.tight_layout()
    out = LAD / "figures" / "drafts"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"boxes_vs_counter_by_test.{ext}", bbox_inches="tight", dpi=200)
    print(f"wrote {out}/boxes_vs_counter_by_test.png")


if __name__ == "__main__":
    main()
