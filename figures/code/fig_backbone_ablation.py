"""Backbone x fusion ablation (from scratch and DINOv2-pretrained) against the paper's CNN, for the supplementary section.

One row per (training set, supervision) cell of the paper's grid, one marker per architecture variant.
  (a) nMANE (upstream-oriented, as everywhere in the paper): the lead net-error metric, zero = unbiased
  (b) nMAE
(The former panel (c), the paper's comparisons as nMAE differences, was dropped on 2026-10-26; the
differences are readable from the nMAE block of the table.)
The CNN is the paper's own arm for each cell at the same seed (seed 1) and is drawn in black; the grey
band behind it is the min-max over its kept seeds. The variants are one-seed screens.

Also writes the LaTeX table the section reads (tables/backbone_ablation.tex in the paper repo) and
paper/data/backbone_ablation.csv.

Run:
  python figures/code/fig_backbone_ablation.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_PAPER, LADS_REPO

import glob
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as S  # noqa: E402

LAD = Path(f"{LADS_REPO}")
RUNS = LAD / "results" / "training_runs"
PAPER = Path(f"{LADS_PAPER}")
sys.path.insert(0, str(LAD)); sys.path.insert(0, str(LAD / "models"))
import eval_count as ec  # noqa: E402

# ---------------------------------------------------------------- the grid
# cell key -> (paper training-set name, supervision, CNN control arm)
CELLS = [
    # 2026-11-11 (user): the three count cells' CNN is the run tab:baselines (Table 2) reports -- the prior-init reruns
    # for CVe-574 and the TailFill-mean counters for ADFG-574 and ADFG-11k -- not the zero-init / T/t_F controls the
    # ablation variants were paired with (cve574_count, adfg574_count_ttf, adfg11k_count_ttf). The other cells are unchanged.
    ("cve574_count", "CVe-574",  "count",          "cve574_count_prior"),
    ("adfg574_count", "ADFG-574", "count",          "adfg574_count_tailfill"),   # TailFill-mean labels, zero-init, seeds 0/1/4
    ("adfg11k_count", "ADFG-11k", "count",          "adfg11k_count_tailfill"),
    ("cve574_count_time", "CVe-574",  "count+frame",    "cve574_count_time"),
    ("adfg574_count_time", "ADFG-574", "count+frame",    "adfg574_count_time_ttf"),
    ("adfg11k_count_time", "ADFG-11k", "count+frame",    "adfg11k_count_time_ttf"),
    ("adfg574_interval",    "ADFG-574", "count+interval", "adfg574_interval_conformal"),
    ("adfg11k_interval",    "ADFG-11k", "count+interval", "adfg11k_interval_conformal"),
]
# variant key -> (label, arm pattern, colour, marker). Colours: the dataviz reference categorical
# order (validated); the CNN reference is black, not a series colour.
VARIANTS = [
    ("cnn",    "CNN (paper) 0.8M, scratch",   "{ctrl}",                  "black",   "D"),
    ("vit1m",  "ViT 1M, scratch",             "backbone_vit1m_{cell}",     "#2a78d6", "o"),
    ("vit21m", "ViT-S 22M, scratch",          "backbone_vit21m_{cell}",    "#eb6834", "s"),
    ("dino",   "ViT-S 22M, DINOv2 pretrained","backbone_dino_{cell}",      "#1baf7a", "^"),
    ("cnx21m", "ConvNeXt 22M, scratch",       "backbone_cnx21m_{cell}",    "#eda100", "v"),
    ("concat", "CNN, concat fusion",          "backbone_concat_{cell}",    "#e87ba4", "P"),
    ("early",  "CNN, height-stacked fusion",  "backbone_early_{cell}",     "#008300", "X"),
]
# seeds: every entry at seed 1 except the one collapsed screen, replaced by seed 2, and the
# CVe-574 count+frame CNN, which was never trained at seed 1 (seeds 0/2/3 exist) and is shown at seed 2 too
SEED_OVERRIDE = {"backbone_vit1m_adfg11k_count_time": 2, "cve574_count_time": 2}
# CNN seeds that the paper excludes as collapsed
CNN_EXCLUDED = {("adfg11k_interval_conformal", 0), ("cve574_count", 2), ("cve574_count", 3), ("adfg574_count_time_ttf", 0),
                ("adfg574_interval_conformal", 4)}   # as tab:all_results (2 seeds for ADFG-574 lo-conf95hi)


def score(run_dir: Path) -> dict:
    m = json.loads((run_dir / "metrics.json").read_text())
    P = pd.read_csv(run_dir / "test_predictions_final.csv")
    return dict(nMAE=float(m["test_nmae_overall_final"]),
                nMANE=float(ec.nmane_upstream(P.pred_up, P.true_up, P.pred_dn, P.true_dn)),
                nMNE=float(ec.nmne_upstream(P.pred_up, P.true_up, P.pred_dn, P.true_dn)),
                sel=m.get("selected_epoch"), epochs=m.get("epochs_run"))


def run_dir(arm: str, seed: int) -> "Path | None":
    hits = sorted(glob.glob(str(RUNS / f"*_v3_{arm}_seed{seed}")))
    return Path(hits[0]) if hits else None


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """rows: one per (cell, variant) at its seed; ctrl: CNN stats over kept seeds per cell."""
    rows, ctrl = [], []
    for cell, ts, sup, ctrl_arm in CELLS:
        for vkey, vlab, pat, col, mk in VARIANTS:
            arm = pat.format(cell=cell, ctrl=ctrl_arm)
            seed = SEED_OVERRIDE.get(arm, 1)
            d = run_dir(arm, seed)
            rec = dict(cell=cell, trainset=ts, supervision=sup, variant=vkey, arm=arm, seed=seed)
            rows.append({**rec, **(score(d) if d else dict(nMAE=np.nan, nMANE=np.nan, nMNE=np.nan))})
        # CNN spread over kept seeds
        vals = []
        for d in sorted(glob.glob(str(RUNS / f"*_v3_{ctrl_arm}_seed[0-9]"))):
            s_ = int(d[-1])
            if (ctrl_arm, s_) in CNN_EXCLUDED:
                continue
            vals.append({**score(Path(d)), "seed": s_})
        v = pd.DataFrame(vals)
        ctrl.append(dict(cell=cell, n=len(v), **{f"{k}_{f}": getattr(v[k], f)() for k in ("nMAE", "nMANE") for f in ("mean", "min", "max")}))
    return pd.DataFrame(rows), pd.DataFrame(ctrl).set_index("cell")


ROW_LABEL = {c: f"{ts}, {sup}" for c, ts, sup, _ in CELLS}   # one line per row


def main() -> None:
    rows, ctrl = load()
    cells = [c for c, *_ in CELLS]
    y = {c: i for i, c in enumerate(cells)}
    # (a) nMANE and (b) nMAE side by side over the 8 cells; the legend sits below the x labels.
    LEFT, RIGHT = 0.285, 0.985   # LEFT clears the longest one-line row label at the default 10 pt
    fig = plt.figure(figsize=(S.FULL_WIDTH_IN, 4.6))
    gs = fig.add_gridspec(1, 2, wspace=0.08, left=LEFT, right=RIGHT, top=0.935, bottom=0.33)
    ax_bias, ax_mae = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    for ax, met, title in ((ax_bias, "nMANE", "(a) nMANE"), (ax_mae, "nMAE", "(b) nMAE")):
        # CNN kept-seed range behind every row
        for c in cells:
            r = ctrl.loc[c]
            if r["n"] > 1:
                ax.plot([r[f"{met}_min"], r[f"{met}_max"]], [y[c]] * 2, color="0.75", lw=6, solid_capstyle="butt", zorder=1)
        for vkey, vlab, pat, col, mk in VARIANTS:
            sub = rows[rows.variant == vkey]
            ax.scatter([sub.set_index("cell").loc[c, met] for c in cells], [y[c] for c in cells],
                       marker=mk, s=46 if vkey != "cnn" else 60, color=col, edgecolor="white", linewidth=0.8,
                       zorder=4 if vkey == "cnn" else 3, label=vlab)
        if met == "nMANE":
            ax.axvline(0, color="0.3", lw=0.8, zorder=2)
        for yy in (2.5, 5.5):           # block separators between supervision forms
            ax.axhline(yy, color="0.85", lw=0.8, zorder=0)
        ax.set_yticks(range(len(cells)))
        ax.set_ylim(len(cells) - 0.5, -0.5)
        ax.set_title(title, fontsize=S.FONT["panel_title"])
        ax.set_xlabel(met)
    ax_bias.set_yticklabels([ROW_LABEL[c] for c in cells])
    ax_mae.set_yticklabels([])

    handles, labels = ax_bias.get_legend_handles_labels()
    # two columns (four rows): three columns of these labels overhang the text width at 10 pt
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=((LEFT + RIGHT) / 2, 0.0), frameon=False,
               columnspacing=1.2, handletextpad=0.4)
    S.save(fig, "backbone_ablation")
    for ext in (".pdf", ".png"):
        shutil.copy(Path(S.FIGURES_DIR) / f"backbone_ablation{ext}", PAPER / "figures" / f"backbone_ablation{ext}")

    # ---- data + LaTeX table -------------------------------------------------------------------
    Path(S.DATA_DIR).mkdir(parents=True, exist_ok=True)
    rows.to_csv(Path(S.DATA_DIR) / "backbone_ablation.csv", index=False)
    ctrl.to_csv(Path(S.DATA_DIR) / "backbone_ablation_cnn_seeds.csv")
    piv_mae = rows.pivot(index="cell", columns="variant", values="nMAE").reindex(cells)
    piv_bias = rows.pivot(index="cell", columns="variant", values="nMANE").reindex(cells)
    order = [v[0] for v in VARIANTS]
    heads = {"cnn": "CNN", "vit1m": "ViT 1M", "vit21m": "ViT-S", "dino": "ViT-S DINOv2", "cnx21m": "ConvNeXt", "concat": "CNN concat", "early": "CNN early"}
    L = []
    L.append("\\begin{table*}[t]")
    L.append("\\color{orange}   % the whole float, body and caption: a new supplementary section, marked for review")
    L.append("\\centering")
    L.append("\\footnotesize")
    L.append("\\caption{\\textbf{Backbone and fusion ablation: convolution wins at 574 clips, the gap closes at 11k, and")
    L.append("every variant reproduces the ADFG-574 and interval under-counts.} nMAE (top) and nMANE (bottom; negative is a")
    L.append("net under-count) on the 597-clip test set, one run per entry at seed~1 with each cell's flags fixed. The CNN")
    L.append("column is the paper's seed-1 run (seed~2 for CVe-574 count\\,+\\,frame, which has no seed-1 run); brackets give")
    L.append("its mean over kept seeds (spread 0.02--0.08 nMAE).}")
    L.append("\\label{tab:backbone_ablation}")
    L.append("\\setlength{\\tabcolsep}{4pt}")
    L.append("\\begin{tabular}{@{}ll" + "r" * len(order) + "@{}}")
    L.append("\\toprule")
    L.append("Training set & Supervision & " + " & ".join(heads[o] for o in order) + " \\\\")
    L.append("\\midrule")
    for met, piv in (("nMAE", piv_mae), ("nMANE", piv_bias)):
        L.append(f"\\multicolumn{{{2 + len(order)}}}{{@{{}}l}}{{\\emph{{{met}}}}} \\\\")
        for c, ts, sup, _ in CELLS:
            vals = []
            for o in order:
                v = piv.loc[c, o]
                if pd.isna(v):
                    vals.append("--")
                elif o == "cnn":
                    m = ctrl.loc[c, f"{met}_mean"]
                    br = f"[{m:.2f}]" if met == "nMANE" else f"[{m:.2f}]"
                    if sup == "count":            # 2026-11-11: the seed means of the count rows are Table 2's numbers
                        br = "\\tabtwo{" + br + "}"
                    vals.append((f"{v:.2f} " if met == "nMANE" else f"{v:.2f} ") + br)
                else:
                    vals.append(f"{v:.2f}" if met == "nMANE" else f"{v:.2f}")
            L.append(f"{ts} & {sup} & " + " & ".join(vals) + " \\\\")
        if met == "nMAE":
            L.append("\\midrule")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append("\\end{table*}")
    (PAPER / "tables" / "backbone_ablation.tex").write_text("\n".join(L) + "\n")
    print("wrote", PAPER / "tables" / "backbone_ablation.tex")
    print(piv_mae.round(3).to_string()); print(piv_bias.round(3).to_string())
    print(ctrl[["n", "nMAE_mean", "nMANE_mean"]].round(3).to_string())


if __name__ == "__main__":
    main()
