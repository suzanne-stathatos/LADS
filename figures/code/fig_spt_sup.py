"""Count+$xyt$ (spatiotemporal supervision) against the count loss on all three training sets: where it
helps, where it hurts, and what it does on the empty clips.

Sibling of fig_per_frame_sup.py (count+time, Figure 30) and fig_interval_direction.py (count+interval,
Figure 31); same bins, same panel helper, same "mean over seeds" convention. Written 2026-11-02 at the user's request
so that each extra supervision has its own per-bin figure in sec:supervision_supp.

Results (main.tex, "Where each fish crossed helps the weak labels on 574 clips ..."): count+$xyt$ cuts the ADFG-574
undercount from 16 % to 10 % and its nMAE from 0.44 to 0.31, changes nothing on CVe-574, and deepens the ADFG-11k
undercount from 4 % to 10 % at the same nMAE. Six panels since 2026-11-02 (the empty-clips-by-camera panel (d) was
dropped at the user's request): (a, b, c) upstream and (d, e, f) downstream
(predicted - true) fish per true-count bin (the paper's bins, arms.DENSITY_BINS) for the count loss and
count+$xyt$, one column per training set; (d) fish predicted on the 224 empty test clips per camera by the three
count+$xyt$ counters, the count-loss counter's value as a black tick. Kept seeds, clip-wise mean over seeds.

  CVe-574    cve574_count_prior      vs cve574_count_xyt_prior   (seeds 0/1/2 both; prior-init reruns, arms.PRIOR_INIT_574)
  ADFG-574   adfg574_count_ttf_prior  vs adfg574_count_xyt_ttf_prior   (seeds 0/1/2 both)
  ADFG-11k   adfg11k_count_ttf          vs adfg11k_count_xyt_ttf         (seeds 0/1/2 vs 1/2/3; spt without mass sampling)

Count+$xyt$ stacks the spatial term on the per-frame click loss (experiments/crosscount_count_xyt.sh), so the count-loss
bar is the same control Figure 30 draws; the click loss alone is in that figure.

Colours: the count loss is grey here, not the orange of the two sibling figures, because panel (d) colours its bars
by training set and ADFG-11k's colour is that orange. Count+$xyt$ is olive, a colour neither sibling uses.

Outputs  figures/paper/spt_sup.pdf / .png
         paper/data/spt_sup.csv            (panels a, b, c, e, f, g: bars and totals; same format as per_frame_sup.csv)
         paper/data/spt_sup_empty.csv      (panel d)

The bins and the empty clips come from the frozen split (data/splits/tier_full.json). If that file is unreadable
and the CSVs of the last build exist, the figure is redrawn from them; --from-csv asks for that explicitly.

Run:
  python figures/code/fig_spt_sup.py [--from-csv]
  figures/code/make_figures.py spt_sup   also publishes the PDF to the paper repo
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
from paper_style import (  # noqa: E402
    CAMERA_ORDER, CAMERA_SHORT, DATA_DIR, MODEL_COLORS, panel_title, paper_frame, save,
)

STEM = "spt_sup"
SPLIT = Path(f"{LADS_REPO}/data/splits/tier_full.json")
# 2026-11-14 (user): the ADFG sets show the reported TailFill counters. Count loss = whole-clip count (TailFill mean
# on the F-cap clips; ADFG-574 is the zero-init run of tab:baselines, seeds 0/1/4). Count+time / count+xyt = the same
# count loss with the time / xyt loss up to t_F. As in Figure 5 and Table 7, the two collapsed ADFG-574 count+time seeds
# (1, 2; test nMAE 0.92 / 0.91) are removed and not replaced, so that series is seed 0 alone.
DROP_SEEDS = {"adfg574_count_time_tailfill_prior": {1, 2}}
SETS = [("CVe-574-trained", "cve574_count_prior", "cve574_count_xyt_prior"),
        ("ADFG-574-trained", "adfg574_count_tailfill", "adfg574_count_xyt_tailfill_prior"),
        ("ADFG-11k-trained", "adfg11k_count_tailfill", "adfg11k_count_xyt_tailfill")]
SHORT = {"CVe-574-trained": V.CVE574, "ADFG-574-trained": V.ADFG574, "ADFG-11k-trained": V.ADFG11K}
SERIES = ("count", "spt")
COLORS = {"count": MODEL_COLORS["null"], "spt": "#bcbd22"}
LEGEND = {"count": "count loss", "spt": f"{V.SPT} loss"}
C_SET = {t: V.DISTINCT_TRAINSET_COLORS[SHORT[t]] for t, *_ in SETS}
BINS, LABELS = V.DENSITY_BINS               # true fish per clip: 0 | 1-5 | 6-25 | 26-100 | 100+ (the paper's bins)
TITLES = {   # plain panel labels; the findings are in the caption
    **{(t, "up"): f"{SHORT[t]}, upstream" for t, *_ in SETS},
    **{(t, "dn"): f"{SHORT[t]}, downstream" for t, *_ in SETS},
    "empty": "empty clips,\nby camera",
}


# ----------------------------------------------------------------------------------------------- data
def split_totals() -> pd.Series:
    test = json.loads(SPLIT.read_text())["test"]
    return pd.Series({r["video_file"][:-5]: r["cve_up"] + r["cve_dn"] for r in test})


def clip_mean(arm: str) -> tuple[pd.DataFrame, list[int]]:
    """Per-clip mean over the arm's kept seeds, with camera."""
    reg = v2_runs.for_means(v2_runs.discover(V.RUNS, family="v3"))
    g = reg[(reg.arm == arm) & ~reg.seed.astype(int).isin(DROP_SEEDS.get(arm, ()))]
    if g.empty:
        raise SystemExit(f"no kept run on disk for {arm}")
    fr = [pd.read_csv(Path(r.dir) / "test_predictions_final.csv").set_index("stem").sort_index() for r in g.itertuples()]
    d = fr[0][["camera", "true_up", "true_dn"]].copy()
    for c in ("pred_up", "pred_dn"):
        d[c] = np.mean([f.loc[d.index, c] for f in fr], axis=0)
    d["truth"], d["pred"] = d.true_up + d.true_dn, d.pred_up + d.pred_dn
    return d, sorted(int(s) for s in g.seed)


def tables(split_total: pd.Series) -> tuple[dict, pd.DataFrame]:
    """Per training set: bins table, totals, seeds; plus the empty-clip frame by camera."""
    empty = set(split_total.index[split_total == 0])
    data, rows, empty_rows = {}, [], []
    for title, count_arm, spt_arm in SETS:
        cnt, s_c = clip_mean(count_arm)
        spt, s_s = clip_mean(spt_arm)
        bins = pd.cut(split_total.reindex(cnt.index), BINS, labels=LABELS)
        T = []
        for b in LABELS:
            idx = cnt.index[bins == b]
            T.append(dict(bin=b, clips=len(idx),
                          truth_up=cnt.loc[idx, "true_up"].sum(), truth_dn=cnt.loc[idx, "true_dn"].sum(),
                          count_up=cnt.loc[idx, "pred_up"].sum(), count_dn=cnt.loc[idx, "pred_dn"].sum(),
                          spt_up=spt.loc[idx, "pred_up"].sum(), spt_dn=spt.loc[idx, "pred_dn"].sum()))
        T = pd.DataFrame(T)
        tot = {"truth": (cnt.true_up.sum(), cnt.true_dn.sum()), "count": (cnt.pred_up.sum(), cnt.pred_dn.sum()),
               "spt": (spt.pred_up.sum(), spt.pred_dn.sum())}
        data[title] = (T, tot, s_c, s_s)
        rows += [dict(trainset=title, count_arm=count_arm, spt_arm=spt_arm, seeds_count=str(s_c), seeds_spt=str(s_s),
                      **r, **{f"total_{k}_{d}": v[i] for k, v in tot.items() for i, d in enumerate(("up", "dn"))})
                 for r in T.to_dict("records")]
        e = cnt[cnt.index.isin(empty)]
        for cam in CAMERA_ORDER:
            m = e.camera == cam
            empty_rows.append(dict(trainset=title, camera=cam, empty_clips=int(m.sum()),
                                   count_pred=e.loc[m, "pred"].sum(), spt_pred=spt.loc[e.index[m], "pred"].sum()))
    E = pd.DataFrame(empty_rows)
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(DATA_DIR) / f"{STEM}.csv", index=False)
    E.to_csv(Path(DATA_DIR) / f"{STEM}_empty.csv", index=False)
    return data, E


def from_csv() -> tuple[dict, pd.DataFrame]:
    """The last build's numbers, in the shape tables() returns."""
    df = pd.read_csv(Path(DATA_DIR) / f"{STEM}.csv")
    E = pd.read_csv(Path(DATA_DIR) / f"{STEM}_empty.csv")
    data = {}
    for title, _c, _s in SETS:
        g = df[df.trainset == title].reset_index(drop=True)
        T = g[["bin", "clips", "truth_up", "truth_dn", "count_up", "count_dn", "spt_up", "spt_dn"]].copy()
        tot = {k: (g[f"total_{k}_up"][0], g[f"total_{k}_dn"][0]) for k in ("truth", "count", "spt")}
        data[title] = (T, tot, g.seeds_count[0], g.seeds_spt[0])
    return data, E


def load(use_csv: bool) -> tuple[dict, pd.DataFrame]:
    if not use_csv:
        try:
            return tables(split_totals())
        except OSError as e:
            if not all((Path(DATA_DIR) / f).is_file() for f in (f"{STEM}.csv", f"{STEM}_empty.csv")):
                raise
            print(f"!! {SPLIT} unreadable ({e.__class__.__name__}): redrawing from the CSVs of the last build")
    return from_csv()


# ----------------------------------------------------------------------------------------------- drawing
def build(data: dict, E: pd.DataFrame) -> None:
    """2026-11-02 (user): the empty-clips-by-camera panel was dropped ("more confusing than what it adds"); the
    empty clips are the 0 bin of the panels. E is still written to the CSV and printed, not drawn."""
    label_pt = None   # matplotlib default text size
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.6), layout="constrained", sharex="col", sharey="row",
                             gridspec_kw={"height_ratios": [1.0, 0.62]})
    frames = [T for T, *_ in data.values()]
    ylims = {"up": limits(frames, "up", SERIES, head=0.06, foot=0.06), "dn": limits(frames, "dn", SERIES, head=0.12, foot=0.12)}
    letters = iter("abcdef")
    for r, direction in enumerate(("up", "dn")):
        for c, (title, *_) in enumerate(SETS):
            ax = axes[r, c]
            error_panel(ax, data[title][0], direction, SERIES, COLORS, ylims[direction], label_pt)
            paper_frame(ax, xlab="true fish per clip\n# clips" if r == 1 else None,
                        ylab=f"{'upstream' if direction == 'up' else 'downstream'} fish\npredicted {MINUS} true" if c == 0 else None,
                        grid_axis="y")
            panel_title(ax, f"({next(letters)}) {TITLES[(title, direction)]}")
    handles = [Patch(facecolor=COLORS[n], label=LEGEND[n]) for n in SERIES]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    place_labels(fig)
    check_titles(fig)
    save(fig, STEM)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", action="store_true", help="redraw from paper/data/*.csv instead of the runs")
    a = ap.parse_args()
    data, E = load(a.from_csv)
    build(data, E)
    pd.set_option("display.width", 200)
    for title, (T, tot, s_c, s_s) in data.items():
        print(title, {k: (round(u), round(d)) for k, (u, d) in tot.items()}, "seeds count", s_c, "spt", s_s)
        print(T.round(0).to_string(index=False))
    print(E.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
