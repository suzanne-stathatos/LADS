#!/usr/bin/env python
"""Supplement table tab:echogram_supp: Henry Gaston's echogram / TARDIS runs on the 369-clip test SUBSET.

SUPERSEDED FOR TABLE 2 (2026-11-05): the echogram / TARDIS rows of tab:baselines and tab:all_results are now scored
on ALL 597 test clips. Those values were typed by hand (CVe-574 -0.04+-0.04 / -0.07+-0.03 / 0.35+-0.00, CFC26 Kenai
counter -0.14+-0.14 / -0.14+-0.13 / 0.79+-0.12, TARDIS Kenai -0.08+-0.03 / -0.09+-0.03 / 0.39+-0.02); no per-clip source
for the other 228 clips is on disk, so this script cannot reproduce them and the "Table 2 cells" it prints are the
SUBSET values. tab_all_results.py keeps the full-test values as constants (HENRY_FULL_TEST). This script still writes
tab:echogram_supp, which the paper presents as a subset comparison of inputs and training sets.

Source: Henry Gaston's echogram experiments, reported in "Michael / Kai Echograms Count LADS Experiment" (PDF handed
over 2026-11-05) and pulled from the HPC (<collaborator HPC dir>/{lads_kymo_counts, lads_echogram_eval,
michael_echoseg, kai_michael_echogram_counts, echogram_examples}) into results/baselines/henry_echogram/ on the same
day (per-clip predictions, metrics, logs and his scripts; no checkpoints).

Every run is scored on the SAME 369 of the 597 v3 test clips: the clips that have a colour, a raw and a
background-subtracted yt kymograph. None of the 369 is empty; the 228 left out are 223 empty clips and 5 clips with at
most 4 fish. Numbers on this subset are therefore NOT comparable with the 597-clip rows of tab:baselines, which is why
the table also scores the paper's own CrossCount arms on the same clips.

Metrics are the paper's (eval_count.nmne_upstream / nmane_upstream / nmae_overall) against the paper's per-clip truth
(true_up / true_dn of a CrossCount test_predictions_final.csv), mean and sample s.d. (ddof=1) over three seeds, like
tab_all_results.py. The PDF prints the nMAE only, against the split JSON's cve_up / cve_dn (6 clips differ from the
paper truth by 1-3 fish) and with the population s.d. (ddof=0); the means agree with the PDF to the printed digit
(--check prints both).

Runs used (the PDF's final summary table and its "paths to models"):
  lads_kymo_counts/runs/{colour,raw,bs}_{cve574,adfg_nofcap}_seed{0,1,2}/pred_test.csv   100-epoch runs
      (runs_matched/ = the PDF's first-version numbers, an epoch-budget-matched retraining; not used)
  lads_echogram_eval/cross_eval/kai2ch_{kenai,cfc26}_seed{0,1,2}__kai2ch/pred_test.csv  CFC26-trained, 2-channel echogram
  michael_echoseg/runs/echoseg_{kenai,cfc26}_seed{0,1,2}/eval/lads_test_clips.csv       TARDIS echo_seg (YOLO26-m seg)
NOT in the PDF and not reported: lads_kymo_counts/runs/colour_all_cve574_seed* (all 597 test clips, 150 epochs;
nMAE 0.89-0.94 because a few empty clips get >1,000 predicted fish).

    ~/miniconda3/envs/sam3/bin/python -I figures/code/tab_echogram_henry.py [--check] [--out PATH]
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_PAPER
import argparse
import glob
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import eval_count as ec  # noqa: E402

PAPER = Path(f"{LADS_PAPER}")
SRC = ROOT / "results/baselines/henry_echogram"
TR = ROOT / "results/training_runs"
CAMS = ["LeftNear", "RightNear", "Channel", "LeftFar", "RightFar"]


def load_henry(p: Path) -> pd.DataFrame:
    return pd.read_csv(p).rename(columns={"pred_down": "pred_dn", "gt_down": "gt_dn"}).set_index("clip")


def load_paper(p: Path) -> pd.DataFrame:
    return pd.read_csv(p).set_index("stem")


def score(P: pd.DataFrame, truth: pd.DataFrame, up="true_up", dn="true_dn") -> list[float]:
    """[nMNE_up, nMANE_up, nMAE, nMAE per camera x5] of one run on the clips of `truth`."""
    P = P.loc[truth.index]
    a = (P.pred_up.values, truth[up].values, P.pred_dn.values, truth[dn].values)
    out = [ec.nmne_upstream(*a), ec.nmane_upstream(*a), ec.nmae_overall(*a)]
    for c in CAMS:
        k = (truth.camera == c).values
        out.append(ec.nmae_overall(*(x[k] for x in a)))
    return out


def pm(m: float, s: float, signed: bool) -> str:
    return (f"${m:.2f} \\pm {s:.2f}$" if signed else f"${m:.2f} \\pm {s:.2f}$")


def cam(v: float) -> str:
    return f"{v:.1f}" if v >= 9.995 else f"{v:.2f}"


def summary(src: Path = SRC):
    """(truth, rest, blocks) of Henry's runs on the 369-clip subset.

    truth / rest: paper truth of the 369 scored test clips / of the 228 test clips left out.
    blocks: [(key, title, [row])], row = dict(inp, tr, tag, runs, m, s) with m, s = mean and sample s.d. over the three
    seeds of [nMNE_up, nMANE_up, nMAE, nMAE per camera x5]. tab_all_results.py reads the same rows for Table 7.
    """
    S = src
    full = load_paper(sorted(glob.glob(str(TR / "*_adfg11k_count_ttf_seed0/test_predictions_final.csv")))[0])
    clips = pd.read_csv(S / "lads_kymo_counts/windows/colour/clips.csv")
    sub = list(clips[clips["split"] == "test"]["clip"])
    truth = full.loc[sub, ["true_up", "true_dn", "camera"]]
    rest = full.drop(index=sub)[["true_up", "true_dn", "camera"]]

    L, X, M = S / "lads_kymo_counts/runs", S / "lads_echogram_eval/cross_eval", S / "michael_echoseg/runs"
    g = lambda arm: sorted(glob.glob(str(TR / f"*_{arm}_seed[012]/test_predictions_final.csv")))  # noqa: E731
    seeds = range(3)
    BLOCKS = [
        ("cfc26_counter", r"Echogram counter~\cite{vanbrunt2024echogram}, trained on CFC26 (2018)", [
            ("two-channel echogram", "Kenai, counts", [X / f"kai2ch_kenai_seed{k}__kai2ch/pred_test.csv" for k in seeds], load_henry, "t2_cfc26"),
            ("two-channel echogram", "all rivers, counts", [X / f"kai2ch_cfc26_seed{k}__kai2ch/pred_test.csv" for k in seeds], load_henry, None)]),
        ("cfc26_tardis", r"TARDIS~\cite{tardis}, trained on CFC26 (2018)", [
            ("TARDIS echogram", "Kenai", [M / f"echoseg_kenai_seed{k}/eval/lads_test_clips.csv" for k in seeds], load_henry, "t2_tardis"),
            ("TARDIS echogram", "all rivers", [M / f"echoseg_cfc26_seed{k}/eval/lads_test_clips.csv" for k in seeds], load_henry, None)]),
        ("yt", r"Echogram counter~\cite{vanbrunt2024echogram}, trained on \Dataset $yt$ images", [
            (lab, tr, [L / f"{v}_{t}_seed{k}/pred_test.csv" for k in seeds], load_henry, tag)
            for t, tr in (("cve574", "CVe-574"), ("adfg_nofcap", "CVe-574 + uncapped ADFG"))
            for v, lab, tag in (("colour", "posterior", None), ("raw", "raw", None),
                                ("bs", "background-subtracted", "t2_cve" if t == "cve574" else "t2_adfg"))]),
        ("crosscount", r"\Method on the same clips", [
            ("$xt$ and $yt$ posterior", "CVe-574", g("cve574_count_prior"), load_paper, "ref_cve"),
            ("$xt$ and $yt$ posterior", "ADFG-574", g("adfg574_count_ttf_prior"), load_paper, None),
            ("$xt$ and $yt$ posterior", "ADFG-11k", g("adfg11k_count_ttf"), load_paper, "ref_11k")]),
    ]
    out = []
    for key, title, rows in BLOCKS:
        rr = []
        for inp, tr, files, loader, tag in rows:
            assert len(files) == 3 and all(Path(f).exists() for f in files), (inp, tr, files)
            runs = [loader(Path(f)) for f in files]
            a = np.array([score(P, truth) for P in runs])
            rr.append({"inp": inp, "tr": tr, "tag": tag, "runs": runs, "henry": loader is load_henry,
                       "m": a.mean(0), "s": a.std(0, ddof=1)})
        out.append((key, title, rr))
    return truth, rest, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=PAPER / "tables/echogram_supp.tex")
    ap.add_argument("--check", action="store_true", help="also print the nMAE against Henry's own GT with ddof=0 (the PDF's numbers)")
    args = ap.parse_args()

    truth, rest, blocks = summary(args.src)
    sub = list(truth.index)
    tot, rtot = truth.true_up + truth.true_dn, rest.true_up + rest.true_dn
    print(f"subset {len(sub)} clips: {int(truth.true_up.sum())} up / {int(truth.true_dn.sum())} dn, empty {(tot == 0).sum()}; "
          f"left out {len(rest)}: empty {(rtot == 0).sum()}, non-empty {(rtot > 0).sum()} (max {int(rtot.max())} fish)")

    lines = [r"\begin{table*}[t]",
             r"\color{orange} % new table 2026-11-05 (tab_echogram_henry.py); delete this line to accept the edit",
             r"\centering", r"\footnotesize",
             # caption shortened 2026-11-05 on request (was seven sentences)
             r"\caption{\edit{\textbf{Echogram models on 369 non-empty test clips.}",
             r"Full-test numbers are in \cref{tab:baselines}. Mean $\pm$ s.d.\ over three seeds.",
             r"The echogram counter's CVe-574 rows train on 371 of the 574 clips.",
             r"Uncapped ADFG adds 3{,}854 ADFG clips that did not reach the $F$-cap.}",
             r"}",
             r"\label{tab:echogram_supp}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
             r" & & & & & \multicolumn{5}{c}{nMAE per camera} \\", r"\cmidrule(l){6-10}",
             r"Input & Trained on & nMNE & nMANE & nMAE & LeftNear & RightNear & Channel & LeftFar & RightFar \\"]
    tags = {}
    for _, title, rows in blocks:
        lines += [r"\midrule", rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for r in rows:
            inp, tr, m, s = r["inp"], r["tr"], r["m"], r["s"]
            lines.append(f"{inp} & {tr} & {pm(m[0], s[0], True)} & {pm(m[1], s[1], True)} & {pm(m[2], s[2], False)} & "
                         + " & ".join(cam(v) for v in m[3:]) + r" \\")
            if r["tag"]:
                tags[r["tag"]] = f"{pm(m[0], s[0], True)} & {pm(m[1], s[1], True)} & {pm(m[2], s[2], False)}"
            if args.check and r["henry"]:
                h = np.array([score(P, P.loc[sub].assign(camera=truth.camera.values), "gt_up", "gt_dn")[2] for P in r["runs"]])
                print(f"  check {inp:24s} {tr:26s} Henry-GT nMAE {h.mean() * 100:5.1f} +- {h.std(ddof=0) * 100:4.1f} (PDF) | paper truth {m[2]:.3f} +- {s[2]:.3f}")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} ({len(lines)} lines)")
    print("369-clip SUBSET cells (nMNE & nMANE & nMAE); tab:baselines holds full-test values typed by hand since 2026-11-05:")
    for k, v in tags.items():
        print(f"  {k:10s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
