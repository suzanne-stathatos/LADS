"""arm_subset redrawn as an interaction plot: supervision on x, one line per training set.

The bar version files 17 arms into blocks, so the two questions the paper asks of them are left to the
reader. This figure answers them by position:

  * along a line (left to right)  -- what richer annotation of the SAME clips buys:
                                     count -> count+frame -> count+frame+spatial (spt), then count+interval
                                     (a different label kind, set apart on the right)
  * between lines (vertically)    -- CVe-574 vs ADFG-574: annotation QUALITY (same 574 clips, exact vs
                                     extrapolated-expert labels)
                                     ADFG-574 vs ADFG-11k: data QUANTITY (same label kind, 18x the clips)

Rows are the three metrics (upstream nMNE, nMANE, nMAE) on the 597-clip test set. Points are the mean over kept seeds with a +-1 sd
bar; small dots are the seeds. Mass-sampled arms are not drawn; ADFG-11k's spt point is not
mass-sampled (F-cap window ending at the last small mark) and is absent until it lands.
CVe-574 has no interval arm: its labels are exact, so the band is a point. Seed counts below three are
not marked on the plot (user, 2026-10-08); the CSV carries n.

Inputs   the v3 run registry (arms.load)
Outputs  figures/paper/supervision_interaction.pdf / .png, paper/data/supervision_interaction.csv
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

X = {V.POINT: 0.0, V.FRAME: 1.0, V.SPT: 2.0, V.INTERVAL: 3.35}
XTICKS = ["count", "count\n+frame", "count+frame\n+spatial", "count\n+interval"]

# (training set, supervision) -> arm; one line per training set, plus the mass-sampled variants
CELLS = {
    V.CVE574: {V.POINT: "cve574_count", V.FRAME: "cve574_count_time", V.SPT: "cve574_count_xyt"},
    V.ADFG574: {V.POINT: "adfg574_count_ttf", V.FRAME: "adfg574_count_time_ttf", V.SPT: "adfg574_count_xyt_ttf",
               V.INTERVAL: "adfg574_interval_conformal"},
    V.ADFG11K: {V.POINT: "adfg11k_count_ttf", V.FRAME: "adfg11k_count_time_ttf", V.SPT: "adfg11k_count_xyt_ttf",
               V.INTERVAL: "adfg11k_interval_conformal"},
}
# Mass sampling is a separate axis (how clips are drawn, not how they are annotated): not drawn for now
# (user, 2026-10-08). ADFG-11k's spt point is the non-mass-sampled spt arm.
MASS = {V.CVE574: {}, V.ADFG574: {}, V.ADFG11K: {}}
COLOR = V.DISTINCT_TRAINSET_COLORS
MARK = {V.CVE574: "o", V.ADFG574: "s", V.ADFG11K: "^"}
DX = {V.CVE574: -0.13, V.ADFG574: 0.0, V.ADFG11K: 0.13}        # dodge so error bars do not overlap
MASS_DX = 0.07
LEGEND = {V.CVE574: "CVe-574 — exact counts, 574 clips",
          V.ADFG574: "ADFG-574 — extrapolated ADFG counts, same 574 clips",
          V.ADFG11K: "ADFG-11k — extrapolated ADFG counts, 10,568 clips"}
METRICS = [("nMNE_up", "(a) nMNE (upstream)", True), ("nMANE", "(b) nMANE", True),
           ("nMAE", "(c) nMAE — absolute count error (lower is better)", False)]


def draw_cell(ax, ps, arm, x, color, marker, hollow, metric):
    g = ps.loc[ps["arm"] == arm, metric].dropna().to_numpy(float)
    if g.size == 0:
        return None
    m, sd = g.mean(), (g.std(ddof=1) if g.size > 1 else 0.0)
    ax.scatter(np.full(g.size, x), g, s=9, color=color, alpha=0.35, lw=0, zorder=2)
    ax.errorbar(x, m, yerr=sd if g.size > 1 else None, fmt=marker, ms=6.5, color=color, ecolor=color,
                elinewidth=1.1, capsize=2.5, mfc="white" if hollow else color, mec=color, mew=1.3, zorder=4)
    return m


def draw_panel(ax, ps, metric, signed):
    for ts in V.TRAINSET_ORDER:
        c = COLOR[ts]
        pts = []
        for sup, arm in CELLS[ts].items():
            m = draw_cell(ax, ps, arm, X[sup] + DX[ts], c, MARK[ts], False, metric)
            if m is not None and sup != V.INTERVAL:
                pts.append((X[sup] + DX[ts], m))
        if len(pts) > 1:
            ax.plot(*zip(*pts), color=c, lw=1.6, zorder=3)
        mpts = []
        for sup, arm in MASS[ts].items():
            m = draw_cell(ax, ps, arm, X[sup] + DX[ts] + MASS_DX, c, MARK[ts], True, metric)
            if m is not None:
                mpts.append((X[sup] + DX[ts] + MASS_DX, m))
        if len(mpts) > 1:
            ax.plot(*zip(*mpts), color=c, lw=1.1, ls=":", zorder=3)
    if signed:
        ax.axhline(0, color="black", lw=0.8, zorder=1)
    for y in ((-0.1, 0.1) if signed else ()):
        ax.axhline(y, color="#555555", lw=0.7, ls="--", zorder=1)
    ax.axvline((X[V.SPT] + X[V.INTERVAL]) / 2, color="#999999", lw=0.8, ls=":", zorder=1)
    ax.set_xlim(-0.45, X[V.INTERVAL] + 0.45)
    ax.set_xticks([X[s] for s in (V.POINT, V.FRAME, V.SPT, V.INTERVAL)])
    ax.text(X[V.INTERVAL] + DX[V.CVE574], 0.03, "n/a", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=6.5, color=COLOR[V.CVE574])


def main() -> None:
    L = V.load()
    tests = [("gold test (597 CVe clips)", L.per_seed)]
    nc = len(tests)
    fig, axes = plt.subplots(3, nc, figsize=(PS.FULL_WIDTH_IN, 7.6 if nc == 2 else 7.0), sharex=True,
                             squeeze=False)
    for j, (tname, ps) in enumerate(tests):
        for i, (metric, title, signed) in enumerate(METRICS):
            ax = axes[i, j]
            PS.paper_frame(ax, grid_axis="y")
            draw_panel(ax, ps, metric, signed)
            letter, rest = title.split(" ", 1)
            PS.panel_title(ax, f"({chr(ord('a') + nc * i + j)}) {rest}" + (f"\n{tname}" if i == 0 and nc > 1 else ""))
            if j == 0:
                ax.set_ylabel(rest.split(" —")[0], fontsize=PS.FONT["label"])
            if i == 2:
                ax.set_xticklabels(XTICKS, fontsize=PS.FONT["tick"])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR[t], marker=MARK[t], lw=1.6, ms=6, label=LEGEND[t]) for t in V.TRAINSET_ORDER]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=PS.FONT["legend"] - 0.5, frameon=False,
               bbox_to_anchor=(0.5, -0.075 if nc == 2 else -0.06))
    fig.tight_layout(h_pad=0.8, w_pad=1.2)
    PS.save(fig, "supervision_interaction")

    rows = []
    for tname, ps in tests:
        for ts in V.TRAINSET_ORDER:
            for kind, d in (("", CELLS[ts]), ("mass-sampled", MASS[ts])):
                for sup, arm in d.items():
                    g = ps[ps["arm"] == arm]
                    rows.append(dict(test=tname, trainset=ts, supervision=sup, variant=kind, arm=arm, n=len(g),
                                     **{m: g[m].mean() for m, _, _ in METRICS},
                                     **{f"{m}_sd": g[m].std() for m, _, _ in METRICS}))
    out = pd.DataFrame(rows)
    out.to_csv(Path(PS.DATA_DIR) / "supervision_interaction.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
