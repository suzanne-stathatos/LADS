"""Macros + figures for the box-budget section (annotation strength: boxes per track) of experiments.tex.

Reads the investigation notebook's outputs
    plots/cfc26_analysis/box_budget_arms.csv       (boxes / images / tracks per arm and split)
    plots/cfc26_analysis/tracks_table.csv          (one row per CFC26 Kenai track)
the datasets the detectors trained on
    $LADS_WORK/yolo_datasets/cfc26_kenai_3ch{,_boxbudget_<arm>}/build_manifest.json
the trained runs (when present)
    yolo_train/cfc26_kenai_3ch_yolov5s_boxbudget_<arm>_seed<S>/{boxbudget_budget.json,weights/best.pt}
and the results (when landed; produced by plots/cfc26_analysis/plot_nmne_vs_boxes.py)
    plots/cfc26_analysis/nmne_vs_boxes.csv
and writes
    latex/experiments/macros_bb.tex                 one \\newcommand per number the section uses
    latex/experiments/figs/exf_boxbudget_budget.pdf       (A) ECDF of boxes per track, (B) budget per arm
    latex/experiments/figs/exf_boxbudget_result.pdf       copy of the nMNE-vs-boxes figure, when it exists

    python make_box_budget_macros.py
    pdflatex experiments.tex  (twice)

Macro names carry no digits (LaTeX forbids them). Every number in that section comes from here.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_WORK

import json
import math
import shutil
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PLOTS = REPO / "plots" / "cfc26_analysis"
DATASETS = Path(f"{LADS_WORK}/yolo_datasets")
YOLO = REPO / "yolo_train"
INFER = REPO / "inference_results"
OUT_TEX = HERE / "macros_bb.tex"
OUT_FIG = HERE / "figs" / "exf_boxbudget_budget.pdf"
OUT_RES = HERE / "figs" / "exf_boxbudget_result.pdf"
(HERE / "figs").mkdir(exist_ok=True)

ARMS = ["crossing1", "around5", "uniform10", "all"]
ARM_MACRO = {"crossing1": "CrossingOne", "around5": "AroundFive", "uniform10": "UniformTen", "all": "All"}
SEEDS = (1, 2, 3)
BATCH = 32

budget = pd.read_csv(PLOTS / "box_budget_arms.csv")
tracks = pd.read_csv(PLOTS / "tracks_table.csv")
B = budget.set_index(["arm", "split"])

NUM: dict[str, str] = {}


def m(name: str, val, fmt: str = "{:.3f}") -> None:
    assert not any(ch.isdigit() for ch in name), name
    NUM[name] = fmt.format(val) if not isinstance(val, str) else val


def pct(name: str, frac: float, fmt: str = "{:.1f}") -> None:
    m(name, 100.0 * frac, fmt)


# ---------------------------------------------------------------- corpus
for sp, tag in (("train", "Train"), ("val", "Val"), ("test", "Test")):
    g = tracks[tracks.split == sp]
    m(f"bbNClips{tag}", g.stem.nunique(), "{:d}")
    m(f"bbNTracks{tag}", len(g), "{:,d}")
    m(f"bbNCross{tag}", int(g.crosses.sum()), "{:,d}")
    pct(f"bbPctCross{tag}", g.crosses.mean(), "{:.0f}")
    m(f"bbMedBoxes{tag}", g.n_boxes.median(), "{:.0f}")
    m(f"bbMeanBoxes{tag}", g.n_boxes.mean(), "{:.0f}")
    m(f"bbMedDur{tag}", g.duration_s.median(), "{:.1f}")
tr = tracks[tracks.split == "train"]
m("bbPTenBoxesTrain", np.percentile(tr.n_boxes, 10), "{:.0f}")
m("bbPNinetyBoxesTrain", np.percentile(tr.n_boxes, 90), "{:.0f}")
m("bbMaxBoxesTrain", tr.n_boxes.max(), "{:d}")
pct("bbPctLtFiveTrain", (tr.n_boxes < 5).mean())
pct("bbPctLeTenTrain", (tr.n_boxes <= 10).mean())
crt = tr[tr.crosses]
m("bbNCrossLtFiveTrain", int((crt.n_boxes < 5).sum()), "{:d}")
pct("bbPctCrossLtFiveTrain", (crt.n_boxes < 5).mean())
pct("bbPctCentredTrain", crt.around5_centred.mean(), "{:.0f}")
m("bbSpacingMedTrain", tr.duration_s.median() / 9.0, "{:.2f}")
m("bbSpacingTwentySec", 20.0 / 9.0, "{:.1f}")
m("bbFpsList", ", ".join(f"{f:g}" for f in sorted({round(float(f), 1) for f in tracks.fps.dropna().unique()})))
m("bbNTestClips", tracks[tracks.split == "test"].stem.nunique(), "{:d}")
cl = tracks.stem.str.extract(r"_(\d+)_(\d+)$").astype(int); tracks["clip_len"] = cl[1] - cl[0]
nc = tracks[~tracks.crosses.astype(bool)]; whole = nc[nc.n_boxes >= nc.clip_len - 1]
m("bbNNonCross", len(nc), "{:,d}"); m("bbNWholeClipNC", len(whole), "{:d}")
pct("bbPctWholeClipNC", len(whole) / max(len(nc), 1), "{:.0f}")
m("bbNWholeClipNCChannel", int((whole.camera == "Channel").sum()), "{:d}")

# ---------------------------------------------------------------- per-arm budgets
full_manifest = DATASETS / "cfc26_kenai_3ch" / "build_manifest.json"
n_full_train_images = json.load(open(full_manifest))["splits"]["train"]["images"] if full_manifest.exists() \
    else int(B.loc[("all", "train"), "n_images"])
STEPS = 2 * math.ceil(n_full_train_images / BATCH)
m("bbStepsBudget", STEPS, "{:,d}")
m("bbFullTrainImages", n_full_train_images, "{:,d}")
full_boxes = int(B.loc[("all", "train"), "n_boxes"])
for a in ARMS:
    A = ARM_MACRO[a]
    nb_ = int(B.loc[(a, "train"), "n_boxes"]); ni = int(B.loc[(a, "train"), "n_images"])
    m(f"bbBoxes{A}", nb_, "{:,d}")
    m(f"bbImages{A}", ni, "{:,d}")
    m(f"bbValBoxes{A}", int(B.loc[(a, "val"), "n_boxes"]), "{:,d}")
    m(f"bbValImages{A}", int(B.loc[(a, "val"), "n_images"]), "{:,d}")
    m(f"bbTracksUsed{A}", int(B.loc[(a, "train"), "n_tracks_used"]), "{:,d}")
    m(f"bbPerTrack{A}", float(B.loc[(a, "train"), "boxes_per_used_track"]), "{:.2f}")
    pct(f"bbPctFull{A}", nb_ / full_boxes, "{:.2f}" if nb_ / full_boxes < 0.05 else "{:.1f}")
    spe = math.ceil(ni / BATCH)
    epochs = 2 if a == "all" else math.ceil(STEPS / spe)
    bj = sorted(YOLO.glob(f"cfc26_kenai_3ch_yolov5s_boxbudget_{a}_seed*/boxbudget_budget.json"))
    if bj:
        epochs = json.load(open(bj[0]))["epochs"]
    m(f"bbEpochs{A}", epochs, "{:d}")
    m(f"bbSteps{A}", epochs * spe, "{:,d}")

# ---------------------------------------------------------------- status
trained = [a for a in ARMS[:-1] for s in SEEDS
           if (YOLO / f"cfc26_kenai_3ch_yolov5s_boxbudget_{a}_seed{s}" / "weights" / "best.pt").exists()]
cfc = [a for a in ARMS[:-1] for s in SEEDS
       if (INFER / f"cfc26_kenai_3ch_yolov5s_boxbudget_{a}_seed{s}_on_CFC26test" / "per_clip_vs_crossings.csv").exists()]
cve = [a for a in ARMS[:-1] for s in SEEDS
       if (INFER / f"cfc26_kenai_3ch_yolov5s_boxbudget_{a}_seed{s}_on_v2CVE450" / "count_eval" /
           "per_clip_vs_cve_csv_direction.csv").exists()]
m("bbNTrained", len(trained), "{:d}"); m("bbNCfcScored", len(cfc), "{:d}"); m("bbNCveScored", len(cve), "{:d}")
if len(cve) == 9:
    status = "landed --- 9 detectors, both test sets"
elif trained or cfc or cve:
    status = (f"launched 2026-09-18 on the local A6000s --- {len(trained)}/9 detectors trained, "
              f"{len(cfc)}/9 scored on the CFC26 Kenai test, {len(cve)}/9 on CVe-450 (as of {date.today().isoformat()})")
else:
    status = "launched 2026-09-18 on the local A6000s (9 detector runs)"
m("bbStatus", status)

# ---------------------------------------------------------------- results table (when landed)
res_csv = PLOTS / "nmne_vs_boxes.csv"
rows_tex = []
if res_csv.exists():
    res = pd.read_csv(res_csv)
    pooled = res[res.camera == "pooled"]
    for a in ARMS:
        cells = [f"\\file{{{a}}}", f"{int(B.loc[(a, 'train'), 'n_boxes']):,}"]
        for test in ("CFC26 Kenai test", "CVe-450"):
            g = pooled[(pooled.arm == a) & (pooled.test == test)]
            if g.empty:
                cells += ["---", "---", "---"]
            else:
                sd = g.nmne.std(ddof=0)
                cells += [f"${g.nmne.mean():+.3f} \\pm {sd:.3f}$ ({len(g)})",
                          f"${g.nmane.mean():+.3f}$", f"{g.nmae.mean():.3f}"]
        rows_tex.append(" & ".join(cells) + "\\\\")
if rows_tex:
    table = ("\\begin{table}[H]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
             "\\caption{Box-budget results, pooled, seed mean $\\pm$ sd (number of seeds); CFC26-literal nMNE and "
             "nMANE, nMAE as the magnitude column. Pooled CFC26 Kenai test nMNE is ill-conditioned; "
             "read that test set per camera in \\file{plots/cfc26_analysis/nmne_vs_boxes_per_camera.pdf}.}\n"
             "\\label{tab:boxbudget_results}\n"
             "\\begin{tabular}{lrrrrrrr}\\toprule\n"
             "arm & train boxes & \\multicolumn{3}{c}{CFC26 Kenai test (247)} & \\multicolumn{3}{c}{CVe-450}\\\\\n"
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
             " & & nMNE & nMANE & nMAE & nMNE & nMANE & nMAE\\\\\\midrule\n"
             + "\n".join(rows_tex) + "\n\\bottomrule\\end{tabular}\\end{table}")
else:
    table = ("\\noindent\\emph{No box-budget run has been scored yet; the table is generated by "
             "\\file{make_box_budget_macros.py} from \\file{plots/cfc26_analysis/nmne_vs_boxes.csv} "
             "once \\file{plot_nmne_vs_boxes.py} has run.}")
NUM["bbResultsTable"] = table
if (PLOTS / "nmne_vs_boxes.pdf").exists():
    shutil.copyfile(PLOTS / "nmne_vs_boxes.pdf", OUT_RES)

# ---------------------------------------------------------------- figure: ECDF + budget
INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SPLIT_COLOR = dict(zip(["train", "val", "test"], SERIES))
plt.rcParams.update({"font.size": 9, "figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.edgecolor": BASE, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), constrained_layout=True)
ax = axes[0]
for sp in ["train", "val", "test"]:
    x = np.sort(tracks[tracks.split == sp].n_boxes.values)
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=2, color=SPLIT_COLOR[sp],
            label=f"{sp} ({len(x):,} tracks)")
for k in (5, 10):
    ax.axvline(k, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.text(k * 1.08, 0.03, f"{k} boxes", color=INK2, fontsize=8, rotation=90, va="bottom")
ax.set_xscale("log"); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
ax.set_xlabel("boxes per track"); ax.set_ylabel("fraction of tracks $\\leq x$")
ax.set_title("(A) how long the CFC26 Kenai tracks are", fontsize=9.5, color=INK, loc="left")
ax.legend(loc="lower right", fontsize=8)
ax = axes[1]
x = np.arange(len(ARMS)); w = 0.26
for i, sp in enumerate(["train", "val", "test"]):
    v = [int(B.loc[(a, sp), "n_boxes"]) for a in ARMS]
    ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=SPLIT_COLOR[sp], label=sp)
    if sp == "train":
        for xi, vi in zip(x + (i - 1) * w, v):
            ax.text(xi, vi * 1.12, f"{vi:,}", ha="center", va="bottom", fontsize=7.5, color=INK2)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(ARMS); ax.grid(axis="x", visible=False)
ax.set_ylabel("boxes kept"); ax.legend(loc="upper left", fontsize=8)
ax.set_title("(B) annotation budget per arm (train values labelled)", fontsize=9.5, color=INK, loc="left")
fig.savefig(OUT_FIG, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- write macros
with open(OUT_TEX, "w") as f:
    f.write("% generated by make_box_budget_macros.py from\n"
            "%   plots/cfc26_analysis/box_budget_arms.csv, tracks_table.csv, nmne_vs_boxes.csv (when present)\n")
    for k, v in NUM.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {OUT_TEX} ({len(NUM)} macros), {OUT_FIG}" + (f", {OUT_RES}" if OUT_RES.exists() else ""))
print(f"status: {status}")
