"""Where the interval counter's net error comes from: predicted minus true fish per density bin, by direction,
against the count-loss counter, on ADFG-574 and ADFG-11k.

Results (sec/6_results.tex): on ADFG-11k every metric worsens under interval supervision (upstream nMNE
-0.04 -> -0.25); on ADFG-574 the net metrics barely move. The per-bin, per-direction error shows why. One
figure, 2 x 2: columns are the training sets, rows are the directions; each bar is (predicted - true) fish
summed over the clips of one true-count bin (the paper's bins, arms.DENSITY_BINS, on the 597-clip v3 test),
with its value printed on it, and each panel prints the sum over bins. Kept seeds, clip-wise mean over seeds.

  adfg574   adfg574_count_ttf_prior (seeds 0/1/2) vs adfg574_interval_conformal_prior (seeds 0/1/2)    the ADFG-574 paragraph
  adfg11k   adfg11k_count_ttf (seeds 0/1/2) vs adfg11k_interval_conformal (seeds 1/2/3)                          the ADFG-11k paragraph

Since 2026-11-02 the ADFG-574 pair is read from its PRIOR-INIT reruns (<arm>_prior, no replaced seed), the recipe
fig_arm_subset (Figure 5) and tab:count_results report; see arms.PRIOR_INIT_574. Before that it was the plain
adfg574_count_ttf (seeds 0/1/4) vs adfg574_interval_conformal (seeds 0/1, seed 4 collapsed and never replaced).

Outputs  figures/paper/interval_direction.pdf / .png
         paper/data/interval_direction_{adfg574,adfg11k}.csv   (the per-bin fish and the totals; unchanged format)

The bins come from the frozen split's CVe totals (data/splits/tier_full.json). If that file is unreadable
(the splits live on $LADS_SCRATCH) and the CSVs of the last build exist, the figure is redrawn from them;
--from-csv asks for that explicitly.

Run:
  python figures/code/fig_interval_direction.py [--from-csv]
  figures/code/make_figures.py interval_direction   also publishes
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
from matplotlib.patches import Patch  # noqa: E402

import arms as V  # noqa: E402  (puts the repo root and the notebooks dir on sys.path)
import v2_runs  # noqa: E402
from error_bins import MINUS, check_titles, error_panel, limits, place_labels  # noqa: E402
from paper_style import DATA_DIR, MODEL_COLORS, panel_title, paper_frame, save  # noqa: E402

STEM = "interval_direction"
SPLIT = Path(f"{LADS_REPO}/data/splits/tier_full.json")
SETS = {   # column order of the figure
    "adfg574": dict(title="ADFG-574", count="adfg574_count_tailfill", interval="adfg574_interval_conformal_prior"),   # 2026-11-18 count = TailFill counter, as Figs 31/32; was adfg574_count_ttf_prior
    "adfg11k": dict(title="ADFG-11k", count="adfg11k_count_tailfill", interval="adfg11k_interval_conformal"),   # 2026-11-18 was adfg11k_count_ttf
}
SERIES = ("count loss", "interval loss")
COLORS = {"count loss": V.TRAINSET_COLORS[V.ADFG11K], "interval loss": MODEL_COLORS["chosen"]}
BINS, LABELS = V.DENSITY_BINS               # true fish per clip: 0 | 1-5 | 6-25 | 26-100 | 100+ (the paper's bins)
TITLES = {   # plain panel labels; the findings are in the caption
    ("adfg574", "up"): "ADFG-574, upstream",
    ("adfg11k", "up"): "ADFG-11k, upstream",
    ("adfg574", "dn"): "ADFG-574, downstream",
    ("adfg11k", "dn"): "ADFG-11k, downstream",
}
MINUS = "−"


# ----------------------------------------------------------------------------------------------- data
def split_totals() -> pd.Series:
    """CVe total per test clip from the frozen split (older runs' truth columns predate the CSV revision)."""
    test = json.loads(SPLIT.read_text())["test"]
    return pd.Series({r["video_file"][:-5]: r["cve_up"] + r["cve_dn"] for r in test})


def clip_mean(arm: str) -> tuple[pd.DataFrame, list[int]]:
    """Per-clip mean over the arm's kept seeds."""
    reg = v2_runs.for_means(v2_runs.discover(V.RUNS, family="v3"))   # 2026-11-02: the same run root as
    # arms (results/training_runs); v2_runs.RUNS_DIR (analysis/hpc_runs) lacks the _prior reruns
    g = reg[reg.arm == arm]
    if g.empty:
        raise SystemExit(f"no kept run on disk for {arm}")
    fr = [pd.read_csv(Path(r.dir) / "test_predictions_final.csv").set_index("stem").sort_index() for r in g.itertuples()]
    d = fr[0][["true_up", "true_dn"]].copy()
    for c in ("pred_up", "pred_dn"):
        d[c] = np.mean([f.loc[d.index, c] for f in fr], axis=0)
    return d, sorted(int(s) for s in g.seed)


def table(key: str, split_total: pd.Series):
    """One training set: per true-count bin, truth / count / interval fish by direction."""
    cfg = SETS[key]
    tabs, seeds = {}, {}
    for name in SERIES:
        tabs[name], seeds[name] = clip_mean(cfg[name.split()[0]])
    base = tabs["count loss"]
    bins = pd.cut(split_total.reindex(base.index), BINS, labels=LABELS)
    rows = []
    for b in LABELS:
        idx = base.index[bins == b]
        r = dict(bin=b, clips=len(idx),
                 truth_up=base.loc[idx, "true_up"].sum(), truth_dn=base.loc[idx, "true_dn"].sum())
        for name in SERIES:
            t = tabs[name].loc[idx]
            r[f"{name}_up"] = t.pred_up.sum(); r[f"{name}_dn"] = t.pred_dn.sum()
        rows.append(r)
    T = pd.DataFrame(rows)
    tot = {"CVe truth": (base.true_up.sum(), base.true_dn.sum()),
           **{n: (tabs[n].pred_up.sum(), tabs[n].pred_dn.sum()) for n in SERIES}}
    return T, tot, seeds


def write_csv(key: str, T, tot, seeds) -> None:
    cfg = SETS[key]
    out = T.copy()
    for n, (u, d) in tot.items():
        out[f"total_{n.replace(' ', '_')}_up"], out[f"total_{n.replace(' ', '_')}_dn"] = u, d
    out["trainset"], out["count_arm"], out["interval_arm"] = f"{cfg['title']}-trained", cfg["count"], cfg["interval"]
    out["seeds_count"], out["seeds_interval"] = str(seeds["count loss"]), str(seeds["interval loss"])
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(DATA_DIR) / f"{STEM}_{key}.csv", index=False)


def read_csv(key: str):
    """The last build's numbers, in the shape table() returns."""
    df = pd.read_csv(Path(DATA_DIR) / f"{STEM}_{key}.csv")
    T = df[["bin", "clips", "truth_up", "truth_dn"] + [f"{n}_{d}" for n in SERIES for d in ("up", "dn")]].copy()
    tot = {"CVe truth": (df.total_CVE_truth_up[0], df.total_CVE_truth_dn[0]),
           **{n: (df[f"total_{n.replace(' ', '_')}_up"][0], df[f"total_{n.replace(' ', '_')}_dn"][0]) for n in SERIES}}
    seeds = {"count loss": df.seeds_count[0], "interval loss": df.seeds_interval[0]}
    return T, tot, seeds


def load(from_csv: bool) -> dict:
    if not from_csv:
        try:
            split_total = split_totals()
        except OSError as e:
            if not all((Path(DATA_DIR) / f"{STEM}_{k}.csv").is_file() for k in SETS):
                raise
            print(f"!! {SPLIT} unreadable ({e.__class__.__name__}): redrawing from the CSVs of the last build")
            from_csv = True
    if from_csv:
        return {k: read_csv(k) for k in SETS}
    tabs = {k: table(k, split_total) for k in SETS}
    for k, (T, tot, seeds) in tabs.items():
        write_csv(k, T, tot, seeds)
    return tabs


# ----------------------------------------------------------------------------------------------- drawing
def build(tabs: dict) -> None:
    label_pt = None   # matplotlib default text size
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), layout="constrained", sharex="col", sharey="row",
                             gridspec_kw={"height_ratios": [1.0, 0.62]})
    frames = [T for T, _, _ in tabs.values()]
    ylims = {"up": limits(frames, "up", SERIES, head=0.06, foot=0.06), "dn": limits(frames, "dn", SERIES, head=0.12, foot=0.12)}
    letters = iter("abcd")
    for r, direction in enumerate(("up", "dn")):
        for c, key in enumerate(SETS):
            ax = axes[r, c]
            T, _tot, _seeds = tabs[key]
            error_panel(ax, T, direction, SERIES, COLORS, ylims[direction], label_pt)
            paper_frame(ax, xlab="true fish per clip\n# clips" if r == 1 else None,
                        ylab=f"{'upstream' if direction == 'up' else 'downstream'} fish\npredicted {MINUS} true" if c == 0 else None,
                        grid_axis="y")
            panel_title(ax, f"({next(letters)}) {TITLES[(key, direction)]}")
    handles = [Patch(facecolor=COLORS[n], label=n) for n in SERIES]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    place_labels(fig)
    check_titles(fig)
    save(fig, STEM)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", action="store_true", help="redraw from paper/data/*.csv instead of the runs")
    a = ap.parse_args()
    tabs = load(a.from_csv)
    build(tabs)
    for key, (T, tot, seeds) in tabs.items():
        print(SETS[key]["title"], {k: (round(u), round(d)) for k, (u, d) in tot.items()}, seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
