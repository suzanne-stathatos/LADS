"""A focused subset of fig_arm_overview (Figure 5, fig:v3_exps): the plain count arm of each training set,
every count+frame and spt arm, and the best count+interval arm so far. Since 2026-10-30 (user request) NO
mass-sampled arm is drawn, so the figure compares the training sets (CVe-574 vs ADFG-574 vs ADFG-11k) under
each supervision; mass sampling has its own table (tab:mass_sampling) and fig_arm_overview still shows it.

Same layout, colours, error bars and pending columns as the overview (it calls
fig_arm_overview.main with this subset), so a bar here is the same bar there. The legend is the three
training-set names alone (plus the hatch entry when some bar has fewer than 3 seeds); the width scales with
the number of slots so a bar is as wide as in the 15-arm version. No arm names under the bars: block header +
colour identify each one (the interval block's band name, lo-conf95hi, is then caption material). Panels: nMNE and
nMAE only (no nMANE) since 2026-10-30. Since 2026-11-02 the block names (count | count+time | count+xyt |
count+interval) are drawn under the bottom panel as well as above the top one.

  count            CVe-574, ADFG-574, ADFG-11k
  count+time       every per-frame click-loss (count+frame) arm (none is mass-sampled)
  count+$xyt$      every spt-sup arm except ADFG-11k-mass-sampled-spt-sup
  count+interval   ADFG-574-lo-t95hi and ADFG-11k-lo-t95hi: the two Thomas-band
                   interval arms, chosen 2026-10-30 (user) because both have three kept seeds. Until then the
                   block held the landed interval arm with mean test nMANE closest to 0 (printed by
                   best_interval(), kept below for reference) plus ADFG-11k-lo-conf95hi.

Since 2026-11-02 (user: the figure and tab:count_results must agree on the 574-clip rows, and the honest recipe is
the one with no replaced seeds) every 574-clip bar is the PRIOR-INIT rerun of its arm (V.PRIOR_INIT_574: run dirs
<arm>_prior, --output-bias-init prior, seeds 0/1/2, no collapsed seed replaced), read through
V.load(prior_init_574=True) under the plain keys. The ADFG-11k bars never collapsed and have no rerun, so they are
the same runs as before. The CSV's run_arm column names the run dir each bar came from.

Outputs  figures/paper/arm_subset.pdf / .png, paper/data/arm_subset.csv

Run:
  python figures/code/fig_arm_subset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as V  # noqa: E402
import fig_arm_overview as O  # noqa: E402

COUNT_ARMS = ["cve574_count", "adfg574_count_ttf", "adfg11k_count_ttf"]
INTERVAL_ARMS = ["adfg574_interval_flat_clustered95", "adfg11k_interval_flat_clustered95"]   # ADFG-574-lo-t95hi, ADFG-11k-lo-t95hi
IN_PER_SLOT = 9.0 / 17.4          # the 2026-10-27 15-arm figure: 9.0 in over 15 slots + 3 gaps of 0.8


def is_mass_sampled(a: "V.Arm") -> bool:
    return a.key.endswith("_mass")


def best_interval(L) -> "V.Arm | None":
    """The landed count+interval arm whose mean test nMANE is closest to zero."""
    cand = [(abs(V.arm_stats(L, a.key)["nMANE"]), a) for a in V.ARMS
            if a.supervision == V.INTERVAL and V.arm_stats(L, a.key)["n"] > 0]
    return min(cand, key=lambda t: t[0])[1] if cand else None


def main() -> None:
    L = V.load(prior_init_574=True)            # 574-clip arms from their prior-init reruns (module docstring)
    arms = [V.BY_KEY[k] for k in COUNT_ARMS]
    arms += [a for a in V.ARMS if a.supervision in (V.FRAME, V.SPT) and not is_mass_sampled(a)]
    arms += [V.BY_KEY[k] for k in INTERVAL_ARMS]
    best = best_interval(L)                      # printed only, so a better-scoring interval arm is not missed
    if best is not None:
        st = V.arm_stats(L, best.key)
        print(f"  (best count+interval by nMANE: {V.display_name(best)}, nMANE {st['nMANE']:+.3f}, {st['n']} seeds; "
              f"drawn: {', '.join(V.display_name(V.BY_KEY[k]) for k in INTERVAL_ARMS)})")
    # no "narrowest band first": the interval arms here share one band, ordered by training set
    # no panel titles; plain metric names on the y axes (user request 2026-10-27)
    assert not any(is_mass_sampled(a) for a in arms), [a.key for a in arms if is_mass_sampled(a)]
    n_blocks = len(list(V.blocks(arms)))
    width = IN_PER_SLOT * (len(arms) + 0.8 * (n_blocks - 1))
    print(f"  {len(arms)} arms in {n_blocks} blocks -> {width:.2f} in wide: " + ", ".join(V.display_name(a) for a in arms))
    # 2026-10-30 (user): only nMNE and nMAE, no nMANE panel. Height = the header band (~1.2 in of points-anchored
    # legend + block rules) plus one panel-height per metric, the panel height being the 3-panel figure's.
    metrics = ["nMNE_up", "nMAE"]
    panel_in = (10.0 * width / 9.0 - 1.2) / 3
    O.main(arms=arms, stem="arm_subset", L=L, height_in=1.2 + panel_in * len(metrics), block_notes=False,
           width_in=width, titles=False, ylabels={"nMNE_up": "nMNE", "nMANE": "nMANE", "nMAE": "nMAE"},
           legend_long=False, metrics=metrics,
           xticklabels=False,      # 2026-10-30: block header + colour name every bar, so no arm names under them
           block_headers_bottom=True)   # 2026-11-02 (user): the block names repeated under the nMAE panel too


if __name__ == "__main__":
    main()
