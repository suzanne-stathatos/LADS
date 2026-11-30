"""Box-budget result plot: nMNE (and nMANE, nMAE) vs the number of training boxes.

    python plots/cfc26_analysis/plot_nmne_vs_boxes.py

x-axis: boxes the detector trained on (box_budget_arms.csv, train rows; the full-label
endpoint is the all-boxes detector, 2 epochs on every CFC26 Kenai box).
y-axis: CFC26-literal nMNE (eval_count.cfc26_net_metrics: image-coordinate left/right
convention, CFC26.pdf Eq. 3) on the two test sets:
    CFC26 Kenai test (247 clips)  inference_results/<run>_on_CFC26test/per_clip_vs_crossings.csv
    v2 CVe-450                    inference_results/<run>_on_v2CVE450/count_eval/per_clip_vs_cve_csv_direction.csv
                                  (the all-boxes endpoint: inference_results/v2_allboxes_box_seed{S}/count_eval/...)
CVe-450 truth is re-read from the LIVE annotations CSV (CVe columns), so every arm is
scored on one label set whatever CSV was staged when a run was scored.

Pooled CFC26 Kenai test nMNE is ill-conditioned (the cameras' true nets nearly cancel:
sum(z_left - z_right) = +28 against sum|net| = 930), so the per-camera figure is the one
to read for that test set; the pooled panel is what was asked for and is drawn anyway.

Writes plots/cfc26_analysis/nmne_vs_boxes.{pdf,png}, nmne_vs_boxes_per_camera.{pdf,png},
nmne_vs_boxes.csv (one row per arm x seed x test set x camera|pooled). Plots whatever
has landed and lists what is missing.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_REPO

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.transforms import offset_copy

LAD = Path(f"{LADS_REPO}")
sys.path.insert(0, str(LAD))
from eval_count import KENAI_UPSTREAM_IS_LEFT, cfc26_net_metrics, nmae_overall, nmane_upstream  # noqa: E402

HERE = Path(__file__).resolve().parent
INFER = LAD / "inference_results"
ANNOT = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
# The 1 / 5 / 10-box arms, then the dense rungs (uniform20/50/100, CFC26 Kenai only, so they
# have no CVe-450 side), then the full-label endpoint
ARM_ORDER = ["crossing1", "around5", "uniform10", "uniform20", "uniform50", "uniform100", "all"]
E20_ARMS = {"uniform20", "uniform50", "uniform100"}
ARM_LABEL = {"crossing1": "1 / crossing\ntrack", "around5": "5 around\ncrossing",
             "uniform10": "10 / track", "uniform20": "20 / track", "uniform50": "50 / track",
             "uniform100": "100 / track", "all": "all boxes"}
SEEDS = (1, 2, 3)
CAMS = ["Channel", "LeftFar", "LeftNear", "RightFar", "RightNear"]

INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = {"CFC26 Kenai test": "#2a78d6", "CVe-450": "#eb6834"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.edgecolor": BASE, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})


def run_name(arm, seed):
    return f"cfc26_kenai_3ch_yolov5s_boxbudget_{arm}_seed{seed}"


def cfc26_path(arm, seed):
    r = f"cfc26kenai_2ep_seed{seed}" if arm == "all" else run_name(arm, seed)
    return INFER / f"{r}_on_CFC26test" / "per_clip_vs_crossings.csv"


def cve_path(arm, seed):
    d = f"v2_allboxes_box_seed{seed}" if arm == "all" else f"{run_name(arm, seed)}_on_v2CVE450"
    return INFER / d / "count_eval" / "per_clip_vs_cve_csv_direction.csv"


def live_cve_truth():
    csv.field_size_limit(1 << 26)
    out = {}
    with open(ANNOT, newline="") as f:
        for r in csv.DictReader(f):
            vf = (r.get("video_file") or "").strip()
            if not vf:
                continue
            try:
                out[vf] = (float(r["total_upstream_count_CVE"] or 0), float(r["total_downstream_count_CVE"] or 0))
            except (KeyError, ValueError):
                continue
    return out


def score(df, pu, gu, pd_, gd):
    rows = []
    for cam, g in [("pooled", df)] + [(c, df[df.camera == c]) for c in CAMS]:
        if not len(g):
            continue
        m = cfc26_net_metrics(g[pu], g[gu], g[pd_], g[gd], g.camera)
        rows.append({"camera": cam, "n_clips": len(g), "nmne": m["nmne_cfc26"],
                     "nmane": nmane_upstream(g[pu], g[gu], g[pd_], g[gd]),   # up/down per camera (2026-10-08)
                     "nmae": nmae_overall(g[pu], g[gu], g[pd_], g[gd]),
                     "gt_net_lr": float(np.sum(np.where([KENAI_UPSTREAM_IS_LEFT[c] for c in g.camera],
                                                        g[gu] - g[gd], g[gd] - g[gu])))})
    return rows


def main():
    budget = pd.read_csv(HERE / "box_budget_arms.csv")
    n_boxes = {r.arm: int(r.n_boxes) for r in budget[budget.split == "train"].itertuples()}
    dense = HERE / "dense_arm_budgets.csv"          # the 20 / 50 / 100-box arms (make_dense_box_macros.py)
    if dense.is_file():
        d = pd.read_csv(dense)
        n_boxes.update({r.arm: int(r.n_boxes) for r in d[d.split == "train"].itertuples()})
    arms = [a for a in ARM_ORDER if a in n_boxes]
    truth = live_cve_truth()
    rows, missing = [], []
    for arm in arms:
        for s in SEEDS:
            p = cfc26_path(arm, s)
            if p.exists():
                d = pd.read_csv(p)
                for r in score(d, "pred_up", "true_up", "pred_dn", "true_dn"):
                    rows.append({"arm": arm, "seed": s, "test": "CFC26 Kenai test", "n_boxes": n_boxes[arm], **r})
            else:
                missing.append(str(p.relative_to(LAD)))
            if arm in E20_ARMS:
                continue                            # the 20 / 50 / 100-box arms are CFC26 Kenai only, by design
            p = cve_path(arm, s)
            if p.exists():
                d = pd.read_csv(p)
                gt = d.video_file.map(truth)
                d["gt_up"] = [t[0] if isinstance(t, tuple) else np.nan for t in gt]
                d["gt_dn"] = [t[1] if isinstance(t, tuple) else np.nan for t in gt]
                d = d.dropna(subset=["gt_up", "gt_dn"])
                for r in score(d, "pred_up", "gt_up", "pred_dn", "gt_dn"):
                    rows.append({"arm": arm, "seed": s, "test": "CVe-450", "n_boxes": n_boxes[arm], **r})
            else:
                missing.append(str(p.relative_to(LAD)))
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "nmne_vs_boxes.csv", index=False)
    if missing:
        print(f"not landed yet ({len(missing)}):")
        for m in missing:
            print("   ", m)
    if res.empty:
        print("nothing to plot"); return 1

    def draw(ax, sub, metric, title):
        for test, col in SERIES.items():
            g = sub[sub.test == test]
            if g.empty:
                continue
            tr = offset_copy(ax.transData, fig=ax.figure, x=(4 if test == "CVe-450" else -4), y=0, units="points")
            ax.scatter(g.n_boxes, g[metric], s=22, color=col, alpha=0.55, edgecolor=SURF, linewidth=1,
                       zorder=3, transform=tr)
            mean = g.groupby("n_boxes")[metric].mean().sort_index()
            ax.plot(mean.index, mean.values, "-o", color=col, lw=2, ms=7, mec=SURF, mew=1.2, label=test, zorder=4)
        ax.axhline(0, color=BASE, lw=1, zorder=1)
        ax.set_xscale("log"); ax.set_title(title, fontsize=10, color=INK); ax.grid(axis="x", visible=False)
        lo, hi = min(n_boxes[a] for a in arms), max(n_boxes[a] for a in arms)
        ax.set_xlim(lo / 1.9, hi * 1.9)
        drawn = [a for a in arms if a in set(res.arm)]
        ax.set_xticks([n_boxes[a] for a in drawn])
        ax.set_xticklabels([f"{n_boxes[a]:,}\n{ARM_LABEL[a]}" for a in drawn], fontsize=7)
        ax.xaxis.set_minor_locator(mticker.NullLocator())

    pooled = res[res.camera == "pooled"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    for ax, metric, ttl in zip(axes, ["nmne", "nmane", "nmae"],
                               ["nMNE (CFC26 Eq. 3; pooled)", "nMANE (CFC26 Eq. 4; pooled)", "nMAE (magnitude; pooled)"]):
        draw(ax, pooled, metric, ttl)
        ax.set_xlabel("boxes in the training labels (CFC26 Kenai train)")
    axes[0].set_ylabel("value"); axes[0].legend(loc="best")
    fig.suptitle("Box pipeline vs annotation strength: small dots = seeds, line = seed mean", fontsize=10, color=INK2)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"nmne_vs_boxes.{ext}", bbox_inches="tight", dpi=160)

    fig, axes = plt.subplots(1, len(CAMS), figsize=(16, 3.6), sharey=True, constrained_layout=True)
    for ax, cam in zip(axes, CAMS):
        draw(ax, res[res.camera == cam], "nmne", cam)
        ax.set_xlabel("train boxes")
    axes[0].set_ylabel("nMNE"); axes[0].legend(loc="best")
    fig.suptitle("nMNE per camera (pooled CFC26 Kenai test nMNE is ill-conditioned: the cameras' true nets nearly cancel)",
                 fontsize=10, color=INK2)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"nmne_vs_boxes_per_camera.{ext}", bbox_inches="tight", dpi=160)

    print("\npooled, seed mean ± sd:")
    for (arm, test), g in pooled.groupby(["arm", "test"], sort=False):
        print(f"  {arm:10s} {n_boxes[arm]:>7,} boxes  {test:16s} n_seeds={len(g)}  "
              f"nMNE {g.nmne.mean():+.3f} ± {g.nmne.std(ddof=0):.3f}  nMANE {g.nmane.mean():+.3f}  nMAE {g.nmae.mean():.3f}")
    print(f"\nwrote {HERE / 'nmne_vs_boxes.pdf'}, nmne_vs_boxes_per_camera.pdf, nmne_vs_boxes.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
