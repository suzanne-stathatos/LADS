"""sec:annot-effects_supp: how closely ADFG and CVe agree per clip depends on how the tolerance is stated.

Clips: the 1,482 paired, non-cap-hit clips of fig_annotator_aggregate_gap.py (fig8_fcap_effect.load(), has CVe,
not cap-hit, minus the three unflagged F-cap stops with ADFG <= 10 and CVe >= 200). Counts are clip totals.
Clips are grouped by their CVe count with the buckets of tab:count_samples (0, 1-2, 3-10, 11-30, >=31).

  (a) share of clips with |ADFG - CVe| <= k fish, k = 0..10       (0 fish = exact match, 2 fish = "within two")
  (b) share of clips with |ADFG - CVe| <= r * CVe, r = 0..50 %     (a 0-fish clip agrees only when ADFG is 0 too)

One line per bucket plus all clips (thick red). The paper's three numbers (71 % exact, 92 % within two fish,
76 % within 10 %) are the marked points on the red line.

Outputs  figures/paper/annotator-agreement-by-count.{pdf,png}   paper/data/annotator_agreement_by_count.json
Run      python figures/code/fig_annotator_agreement_by_count.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig8_fcap_effect as f8  # noqa: E402
import paper_style as ps  # noqa: E402

STEM = "annotator-agreement-by-count"
STATS_JSON = Path(ps.DATA_DIR) / "annotator_agreement_by_count.json"
BUCKETS = [("0", 0, 0), ("1–2", 1, 2), ("3–10", 3, 10), ("11–30", 11, 30), ("≥31", 31, np.inf)]
K_MAX, R_MAX = 10, 0.50


def main() -> int:
    e = f8.load()
    p = e[e["has_cve"] & ~e["cap_hit"]].copy()
    p = p[~((p["raw"] <= 10) & (p["cve"] >= 200))]
    x, y = p["raw"].to_numpy(float), p["cve"].to_numpy(float)
    ad = np.abs(x - y)
    ks = np.arange(0, K_MAX + 1)
    rs = np.linspace(0, R_MAX, 501)

    groups = [("all clips", np.ones(len(p), bool))] + [(lab, (y >= lo) & (y <= hi)) for lab, lo, hi in BUCKETS]
    cols = ["red"] + [plt.cm.viridis(v) for v in np.linspace(0.0, 0.92, len(BUCKETS))]
    S = {}
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(ps.FULL_WIDTH_IN, 3.5), layout="constrained", sharey=True)
    for (lab, m), c in zip(groups, cols):
        fa = np.array([(ad[m] <= k).mean() for k in ks]) * 100
        fr = np.array([(ad[m] <= r * y[m] + 1e-9).mean() for r in rs]) * 100
        kw = dict(color=c, lw=3.5 if lab == "all clips" else 1.4, zorder=5 if lab == "all clips" else 3)
        ax_a.plot(ks, fa, marker="o", ms=3, label=f"{lab} (n = {m.sum():,})", **kw)
        ax_b.plot(rs * 100, fr, **kw)
        S[lab] = dict(n=int(m.sum()), exact=float(fa[0]), within1=float(fa[1]), within2=float(fa[2]), within5=float(fa[5]),
                      within10pct=float((ad[m] <= 0.10 * y[m]).mean() * 100),
                      within20pct=float((ad[m] <= 0.20 * y[m]).mean() * 100),
                      median_abs_diff=float(np.median(ad[m])))

    a = S["all clips"]
    for ax, px, py, txt, at in [(ax_a, 0, a["exact"], f"{a['exact']:.0f}% match exactly", (2.6, 14)),
                                (ax_a, 2, a["within2"], f"{a['within2']:.0f}% within 2 fish", (3.6, 36)),
                                (ax_b, 10, a["within10pct"], f"{a['within10pct']:.0f}% within 10%", (16, 14))]:
        ax.annotate(txt, (px, py), xytext=at, textcoords="data", ha="left", va="center", zorder=7,
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.8, shrinkA=2, shrinkB=5))
        ax.plot([px], [py], "o", ms=7, mfc="white", mec="red", mew=1.8, zorder=8)

    ax_a.set_xticks(ks)
    ax_a.set_xlim(-0.4, K_MAX + 0.3)
    ax_a.set_ylim(0, 102)
    ax_a.set_xlabel("tolerance (fish)")
    ax_a.set_ylabel("clips within tolerance (%)")
    ax_a.set_title("(a) Absolute tolerance")
    ax_b.set_xlim(-1.5, 45)
    ax_b.set_xlabel("tolerance (% of the CVe count)")
    ax_b.set_title("(b) Relative tolerance")
    fig.legend(*ax_a.get_legend_handles_labels(), title="CVe fish per clip", loc="outside lower center", ncols=3)

    ps.save(fig, STEM, ps.FULL_WIDTH_IN)
    STATS_JSON.write_text(json.dumps(S, indent=2))
    for k, v in S.items():
        print(f"{k:10s} n {v['n']:5d}  exact {v['exact']:5.1f}  <=1 {v['within1']:5.1f}  <=2 {v['within2']:5.1f}  "
              f"<=5 {v['within5']:5.1f}  <=10% {v['within10pct']:5.1f}  <=20% {v['within20pct']:5.1f}  "
              f"median |diff| {v['median_abs_diff']:.0f}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
