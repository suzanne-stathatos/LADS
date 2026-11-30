"""Every counter on the 597-clip v3 test set, as one plain LaTeX table for the supplement.

Rows: every CrossCount arm of arms.ARMS, read with
arms.load(prior_init_574=True), i.e. the ten 574-clip arms that have a prior-init rerun come from their <arm>_prior
run dirs, exactly like Figure 5 and the three CrossCount rows of tab:baselines (Table 2). 574-clip arms WITHOUT a rerun
keep the plain zero-init runs and get a dagger. Since 2026-11-11 the script no longer reads paper/data/arm_overview.csv
(that CSV is the plain-init overview figure's). Variant names are plain-language (VARIANT below), not the run names.
Then the baselines, every row of tab:baselines included (YOLOv5 + ByteTrack, the foreground posterior + ByteTrack and
CountGD on xt tiles were added 2026-11-11):
Henry Gaston's three-seed echogram counter / TARDIS runs on all 597 test clips (the three rows of tab:baselines,
HENRY_FULL_TEST; since 2026-11-05 they REPLACE the single-seed two-channel runs under
results/baselines/vanbrunt_echogram/<trainset>_seed*/, which the paper no longer reports),
CSRNet on xt (results/baselines/density_xt/<trainset>_seed*/), CountGD + ByteTrack and CountVid
(results/baselines/countvid_bytetrack/{cve574_tunedcam,text_raw,cve574_tuned}/; the CountVid row IS
cve574_tuned, see the comment in main()), and SAM 3 + ByteTrack (results/baselines/sam3_bytetrack/sam3_raw/).
Baseline rows are recomputed from their test_predictions_final.csv with the same eval_count
functions arms.metrics() uses, so nMNE and nMANE are upstream-oriented everywhere
(arms switched nMANE to the upstream orientation on 2026-10-08).

Cells are mean +- s.d. over seeds (no +- when one seed), two decimals.
Output: <paper repo>/tables/all_results.tex, \\input by sec/X_suppl.tex.

  python figures/code/tab_all_results.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_PAPER

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import eval_count as ec  # noqa: E402
from paper_style import DATA_DIR  # noqa: E402
import tab_echogram_henry as teh  # noqa: E402

# Henry Gaston's echogram / TARDIS rows on ALL 597 test clips: (nMNE_up, nMANE, nMAE) mean and s.d. over three seeds,
# as typed into tab:baselines by hand on 2026-11-05 (source; not reproducible from results/baselines/henry_echogram,
# whose per-clip files cover the 369-clip subset only). Replace by a computation once the 597-clip predictions are pulled.
HENRY_FULL_TEST = {
    "t2_cve":    ((-0.04, -0.07, 0.35), (0.04, 0.03, 0.00)),   # CVe-574, background-subtracted yt (subset: 0.28)
    "t2_cfc26":  ((-0.14, -0.14, 0.79), (0.14, 0.13, 0.12)),   # CFC26 Kenai counts, two-channel echogram (subset: -0.12 / -0.14 / 0.79 +- 0.15)
    "t2_tardis": ((-0.14, -0.15, 0.39), (0.03, 0.03, 0.02)),   # CFC26 Kenai, TARDIS echo_seg (subset: -0.08 / -0.09 / 0.29)
}

import arms as V  # noqa: E402

PAPER = Path(f"{LADS_PAPER}")
TRAINSETS = [("cve574", "CVe-574"), ("adfg574", "ADFG-574"), ("adfg11k", "ADFG-11k")]
SUP_LABEL = {"count": "count", "count+frame": "count + frame", "spt": "count + spatiotemporal",
             "count+interval": "count + interval"}


SUP_HEADER = {V.POINT: r"\Method, count loss", V.FRAME: r"\Method, count + time loss",
              V.SPT: r"\Method, count + $xyt$ loss",
              V.INTERVAL: r"\Method, count + interval loss (variant names the band used on $F$-cap clips)"}
DEFAULT = r"default (\cref{tab:baselines})"
MASS = "dense clips sampled more often"
RAW = "raw ADFG count to $t_F$"
KINGS = "raw ADFG count to $t_F$ + later large fish"
LIN = "linear error weighted over log error"
CONF, TLO = "conformal band", r"flat-prior lower edge, clustered 95\% upper edge"
# No bare "default" on ADFG rows: each names the label used on F-cap clips.
TAILFILL = r"\Correction\ count on $F$-cap clips (\cref{tab:baselines})"
# 2026-11-12 (user, later): the +time / +xyt DEFAULT on the ADFG sets is the runs that stop at t_F (count loss stops at t_F too, target = the F
# recorded marks); the older arms (T/t_F count over the whole clip) are the variant. The stop-at-t_F row is printed first.
TTF_AUX = {V.FRAME: "$T/t_F$ count on the whole clip, time loss to $t_F$", V.SPT: "$T/t_F$ count on the whole clip, $xyt$ loss to $t_F$"}
MASKED = {V.FRAME: "default, count and time loss to $t_F$", V.SPT: "default, count and $xyt$ loss to $t_F$"}
# what each arm changes relative to the default counter of its block, in the paper's words (caption explains them)
VARIANT = {
    "cve574_count": DEFAULT, "adfg574_count_ttf": DEFAULT, "adfg11k_count_ttf": DEFAULT,
    "cve574_count_mass": MASS, "adfg574_count_tailfill_mass": MASS, "adfg11k_count_tailfill_mass": MASS,
    "adfg574_count_to_tf": RAW, "adfg11k_count_to_tf": RAW,
    "adfg574_count_to_tf_largefloor": KINGS, "adfg11k_count_to_tf_largefloor": KINGS,
    "adfg574_count_ttf_linear": LIN, "adfg11k_count_ttf_linear": LIN,
    "cve574_count_time": "default", "adfg574_count_time_ttf": TTF_AUX[V.FRAME], "adfg11k_count_time_ttf": TTF_AUX[V.FRAME],
    "cve574_count_xyt": "default", "adfg574_count_xyt_ttf": TTF_AUX[V.SPT], "adfg11k_count_xyt_ttf": TTF_AUX[V.SPT],
    "adfg11k_count_xyt_tailfill_mass": MASS,
    "adfg574_interval_conformal": CONF, "adfg11k_interval_conformal": CONF,
    "adfg574_interval_flat_clustered95": TLO, "adfg11k_interval_flat_clustered95": TLO,
    "adfg11k_interval_flat_clustered9999": r"flat-prior lower edge, clustered 99.99\% upper edge",
    "adfg11k_interval_bernoulli_flat": "flat-prior Bernoulli band",
    "adfg11k_interval_bernoulli_mle": "Bernoulli band, MLE prior",
    "adfg11k_interval_flat_mle95": "flat-prior lower edge, MLE-prior upper edge",
    "adfg11k_interval_clustered": r"clustered (\Correction) band",
    "adfg11k_interval_conformal_neff": "conformal band, effective-mark direction prior",
    "adfg11k_interval_conformal_additive": "conformal band, hinge added to the count loss",
    "adfg11k_interval_conformal_negbin": "conformal band, negative-binomial likelihood",
}
DAGGER = r"$^\dagger$"
# 2026-11-11 (user): the paper's ADFG counters (tab:baselines) are the ones trained on the TailFill mean of the F-cap
# clips, not the T/t_F-label arms of arms. That run is not in arms.ARMS, so it is scored here and the T/t_F arm
# stays as a variant row. NOTE adfg574_count_tailfill exists only in the zero-init recipe (kept seeds 0/1/4).
TAILFILL_OF = {"adfg11k_count_ttf": "adfg11k_count_tailfill", "adfg574_count_ttf": "adfg574_count_tailfill"}
TTF = "$T/t_F$ count on $F$-cap clips"
# The mass-sampled and density-matched ADFG arms train on TailFill mean counts.
TO_TF = {V.FRAME: {"ADFG-574": "adfg574_count_time_to_tf_prior", "ADFG-11k": "adfg11k_count_time_to_tf"},
       V.SPT:   {"ADFG-574": "adfg574_count_xyt_to_tf_prior",  "ADFG-11k": "adfg11k_count_xyt_to_tf"}}


def seed_metrics(csv: Path) -> tuple[float, float, float]:
    """(upstream nMNE, upstream nMANE, nMAE) of one run's test predictions."""
    P = pd.read_csv(csv)
    up = ec.nmne_upstream(P["pred_up"], P["true_up"], P["pred_dn"], P["true_dn"])
    ma = ec.nmane_upstream(P["pred_up"], P["true_up"], P["pred_dn"], P["true_dn"])
    ae = ec.nmae_overall(P["pred_up"], P["true_up"], P["pred_dn"], P["true_dn"])
    return float(up), float(ma), float(ae)


def stats(csvs: list[Path]) -> dict:
    m = np.array([seed_metrics(c) for c in csvs])
    sd = m.std(axis=0, ddof=1) if len(m) > 1 else np.zeros(3)
    return {"n": len(m), "nMNE_up": m[0 if False else slice(None)][:, 0].mean(), "nMNE_up_sd": sd[0],
            "nMANE": m[:, 1].mean(), "nMANE_sd": sd[1], "nMAE": m[:, 2].mean(), "nMAE_sd": sd[2]}


def cell(mean: float, sd: float, n: int, signed: bool = True) -> str:
    if not np.isfinite(mean):
        return "--"
    s = f"{mean:.2f}"                 # 2026-11-11: no leading + (tab:baselines format); -0.00 prints as 0.00
    s = "0.00" if s == "-0.00" else s
    return s if n <= 1 else f"{s} $\\pm$ {sd:.2f}"


def metric_cells(r: dict) -> str:
    n = int(r["n"])
    return " & ".join([cell(r["nMNE_up"], r["nMNE_up_sd"], n), cell(r["nMANE"], r["nMANE_sd"], n),
                       cell(r["nMAE"], r["nMAE_sd"], n, signed=False)])


def variant_name(name: str, trainset: str) -> str:
    v = name[len(trainset) + 1:] if name.startswith(trainset + "-") else name
    return "--" if v == name and name == trainset else v


def mark_table2(lines):
    """2026-11-11 (user): numbers that are also results of tab:baselines (Table 2) are printed in green (\\tabtwo,
    preamble.tex): the three default count-loss rows and every row of the existing-counters block."""
    out, existing = [], False
    for l in lines:
        if "Existing counters" in l:
            existing = True
        elif (DEFAULT in l or TAILFILL in l or existing) and " & " in l and l.rstrip().endswith(r"\\"):
            cells = l.rstrip()[:-2].rstrip().split(" & ")
            cells[-3:] = [r"\tabtwo{" + re.sub(r"^\\edit\{(.*)\}$", r"\1", c.strip()) + "}" for c in cells[-3:]]
            l = " & ".join(cells) + r" \\"
        out.append(l)
    return out


def mark_edits(new: list[str], old: list[str]) -> list[str]:
    """Wrap in \edit{} every cell of `new` that is not in `old` (a previous copy of this table)."""
    def rows(ls):
        return [l for l in ls if l.count("&") == 5 and not l.lstrip().startswith(("%", "Training set"))]

    def norm(c):
        return c.replace("+", "").replace(r"\\", "").strip()

    def is_base(l):
        return "Echogram counter" in l or "Existing counters" in l
    cut_o = next(i for i, l in enumerate(old) if is_base(l))
    old_cc, old_rest = rows(old[:cut_o]), rows(old[cut_o:])
    old_metrics = {tuple(norm(c) for c in l.split("&")[3:]) for l in old_rest}
    old_headers = {l.strip() for l in old if l.lstrip().startswith(r"\multicolumn")}
    out, k, in_cc = [], 0, True
    cap_end = new.index("}")                       # the caption's closing brace is on its own line
    old_text = " ".join(old)
    for i, l in enumerate(new):
        if 0 < i < cap_end and l not in old_text and not l.startswith("negative is net undercount"):
            out.append(r"\edit{" + l + "}")           # a caption sentence the previous table did not have
            continue
        if is_base(l):
            in_cc = False
        if l.lstrip().startswith(r"\multicolumn") and l.strip() not in old_headers:
            head, body = l.split(r"\emph{", 1)
            l = head + r"\emph{\edit{" + body.rsplit("}}", 1)[0] + "}}}" + body.rsplit("}}", 1)[1]
        elif in_cc and "pending" in l and not any(m in l for m in MASKED.values()):
            k += 1                                     # a rerun row shown as pending replaces one old row
        elif l.count("&") == 5 and not l.startswith("Training set"):
            c = [x.strip() for x in l.rstrip("\\ ").split("&")]
            if in_cc and c[1] == TTF:                 # the old default row, now a variant: compare with that old row
                o = [norm(x) for x in old_cc[k - 1].split("&")]
                c = [c[0], r"\edit{" + c[1] + "}"] + [x if norm(x) == o[i + 2] else r"\edit{" + x + "}" for i, x in enumerate(c[2:])]
            elif in_cc and c[1] == TAILFILL and c[0] in ("ADFG-574", "ADFG-11k"):   # the TailFill-mean row: new, consumes the old default row
                k += 1
                c = [c[0]] + [r"\edit{" + x + "}" for x in c[1:]]
            elif in_cc:
                o = [norm(x) for x in old_cc[k].split("&")] if k < len(old_cc) else [""] * 6
                k += 1
                c = [c[0] if DAGGER not in c[0] else c[0].replace(DAGGER, r"\edit{" + DAGGER + "}"), r"\edit{" + c[1] + "}"] + \
                    [x if norm(x) == o[i + 2] else r"\edit{" + x + "}" for i, x in enumerate(c[2:])]
            elif tuple(norm(x) for x in c[3:]) not in old_metrics:
                c = [r"\edit{" + x + "}" for x in c]
            l = " & ".join(c) + r" \\"
        out.append(l)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PAPER / "tables" / "all_results.tex")
    ap.add_argument("--mark-edits-against", type=Path, default=None,
                    help="a previous copy of the table: cells that differ from it are wrapped in \\edit{} (the paper's "
                         "orange review macro). Rows are matched by position inside the CrossCount blocks and by their "
                         "three metric cells elsewhere; new caption sentences are wrapped too.")
    args = ap.parse_args()

    L = V.load(prior_init_574=True)
    tab = V.summary_table(L)
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
             r"\caption{\textbf{Every counter on the 597-clip test set.} Mean $\pm$ s.d.\ over seeds",
             # 2026-11-11: short caption, the variant glossary moved to the prose of sec:all_results in main.tex
             r"(no $\pm$ for one seed). Negative nMNE and nMANE (\cref{sec:methods-metrics}) mean a net undercount.",
             r"Numbers in \tabtwo{green} are the results of \cref{tab:baselines}.",
             r"\Cref{sec:all_results} explains the variants.",
             r"}",
             r"\label{tab:all_results}",
             r"\setlength{\tabcolsep}{4pt}",
             r"\renewcommand{\arraystretch}{0.84}",  # the float is taller than the page at 1.0 since the 2026-11-05 echogram rows
             r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Training set & Variant & Seeds & nMNE & nMANE & nMAE \\"]
    small = {V.CVE574, V.ADFG574}
    for sup in V.SUPERVISION_ORDER:
        g = tab[tab["supervision"] == sup]
        if g.empty:
            continue
        lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{SUP_HEADER[sup]}}}}} \\"]
        pending_after = {}
        if sup in TO_TF:        # stop-at-t_F runs (queued 2026-11-11): count masked after t_F too; a row per ADFG set, "pending" until it lands
            for ts, run in TO_TF[sup].items():
                g40 = L.reg[L.reg["arm"] == run]
                cells_ = (f"{len(g40)} & " + metric_cells(stats([Path(d) / "test_predictions_final.csv" for d in g40["dir"]]))
                          if len(g40) else r"-- & \multicolumn{3}{c}{\TODO{pending}}")
                pending_after[ts] = f"{ts} & {MASKED[sup]} & {cells_} \\\\"
        last_of = {ts: i for i, ts in enumerate(g["train_set"])}
        for i_row, (_, r) in enumerate(g.iterrows()):
            rr = {"n": r["seeds"], "nMNE_up": r["nMNE_up"], "nMNE_up_sd": r["nMNE_up_sd"],
                  "nMANE": r["nMANE"], "nMANE_sd": r["nMANE_sd"], "nMAE": r["nMAE"], "nMAE_sd": r["nMAE_sd"]}
            seeds = str(int(r["seeds"])) if int(r["seeds"]) else "--"
            if sup in TTF_AUX and VARIANT[r["arm"]] == TTF_AUX[sup] and r["train_set"] in pending_after:
                lines.append(pending_after.pop(r["train_set"]))        # the stop-at-t_F default row goes above its T/t_F variant
            if r["arm"] in TAILFILL_OF:
                g37 = L.reg[L.reg["arm"] == TAILFILL_OF[r["arm"]]]
                r37 = stats([Path(d) / "test_predictions_final.csv" for d in g37["dir"]])
                lines.append(f"{r['train_set']} & {TAILFILL} & {r37['n']} & {metric_cells(r37)} \\\\")
                lines.append(f"{r['train_set']} & {TTF} & {seeds} & {metric_cells(rr)} \\\\")
                continue
            lines.append(f"{r['train_set']} & {VARIANT[r['arm']]} & {seeds} & {metric_cells(rr)} \\\\")
            if pending_after.get(r["train_set"]) and last_of[r["train_set"]] == i_row:
                lines.append(pending_after[r["train_set"]])

    # Henry Gaston's three-seed echogram runs: the echogram counter trained on CVe-574 and on CFC26 Kenai counts,
    # and TARDIS echo_seg trained on CFC26 Kenai. Row labels follow tab:baselines. They replaced the single-seed
    # two-channel runs (results/baselines/vanbrunt_echogram) on 2026-11-05. The three rows of tab:baselines are scored
    # on ALL 597 test clips. Those values were typed into Table 2 by hand; no per-clip predictions for the
    # 228 clips outside the 369-clip subset are on disk, so they are constants here (HENRY_FULL_TEST), not recomputed.
    # The 369-clip subset numbers (tab_echogram_henry.summary(), results/baselines/henry_echogram/), the other
    # inputs, the uncapped-ADFG training set and the all-rivers models are in tab:echogram_supp only.
    def hcells(tag: str) -> str:
        m, sd = HENRY_FULL_TEST[tag]
        return metric_cells({"n": 3, "nMNE_up": m[0], "nMNE_up_sd": sd[0], "nMANE": m[1],
                             "nMANE_sd": sd[1], "nMAE": m[2], "nMAE_sd": sd[2]})

    # 2026-11-11: ONE block for the existing counters, method and training set together in the first column. One header
    # per method made the float 95 pt taller than the page once every tab:baselines row was in.
    CGD = ROOT / "results/baselines/countvid_bytetrack"
    B = ROOT / "results/baselines"

    def one(csv: Path) -> str:
        return metric_cells(stats([csv]))

    def yolo_csv(seed: int) -> pd.DataFrame:
        P = pd.read_csv(ROOT / f"inference_results/v3_allboxes_box_seed{seed}/count_eval/per_clip_vs_cve_csv_direction.csv")
        return P.rename(columns={"gt_up": "true_up", "gt_dn": "true_dn"})
    ym = np.array([[float(f(P["pred_up"], P["true_up"], P["pred_dn"], P["true_dn"]))
                    for f in (ec.nmne_upstream, ec.nmane_upstream, ec.nmae_overall)] for P in map(yolo_csv, (1, 2, 3))])
    ysd = ym.std(axis=0, ddof=1)
    yr = {"n": 3, "nMNE_up": ym[:, 0].mean(), "nMNE_up_sd": ysd[0], "nMANE": ym[:, 1].mean(), "nMANE_sd": ysd[1],
          "nMAE": ym[:, 2].mean(), "nMAE_sd": ysd[2]}
    BT = " + ByteTrack"      # no \\cite here: the row is already the widest of the first column
    # (method, training set, variant, seeds, cells), in tab:baselines order: video detect-track, text-prompted, space-time.
    # CountVid proper (SAM 2 on the CountGD boxes): at the global threshold the calibration chose no test clip has a box,
    # so its prediction is zero everywhere = countvid_bytetrack/cve574_tuned (sec:baselines_results_supp).
    # SAM 3 = CFC22 LoRA fine-tune at the CFC22 score gates (sam3_raw; sam3_cal is INVALID, never report it).
    # Qwen3-VL-8B: prompt v3, 596 clips (one probability video is truncated).
    # Second column = training data, then prompt / threshold, worded as the row labels of tab:baselines.
    NT = "no training"
    base = [
        (r"YOLOv5~\cite{yolov5}" + BT, "CFC26 boxes (Kenai-2018)", "3", metric_cells(yr)),
        (r"CountGD~\cite{countgd}" + BT, f"{NT}, exemplars, per-camera threshold", "--", one(CGD / "cve574_tunedcam/test_predictions_final.csv")),
        (r"CountVid~\cite{countvid}", f"{NT}, exemplars, global threshold", "--", one(CGD / "cve574_tuned/test_predictions_final.csv")),
        ("Foreground posterior" + BT, f"{NT}, per-camera threshold", "--", one(B / "blob_bytetrack/blob_tunedcam/test_predictions_final.csv")),
        (r"CountGD~\cite{countgd}" + BT, f"{NT}, ``white blob'' text prompt", "--", one(CGD / "text_raw/test_predictions_final.csv")),
        (r"SAM~3~\cite{sam3}" + BT, "CFC22 boxes (Kenai-2018), ``white blob'' text prompt", "1", one(B / "sam3_bytetrack/sam3_raw/test_predictions_final.csv")),
        (r"Qwen3-VL-8B~\cite{qwen3vl}", f"{NT}, ``white blob'' text prompt", "--", one(B / "vlm/qwen3vl8b_v3_raw/test_predictions_final.csv")),
        (r"Echogram counter~\cite{vanbrunt2024echogram}", "CFC26 counts (Kenai-2018)", "3", hcells("t2_cfc26")),
        (r"Echogram counter~\cite{vanbrunt2024echogram}", "CVe-574 counts", "3", hcells("t2_cve")),
        (r"TaRDIS~\cite{tardis}", "CFC26 (2018)", "3", hcells("t2_tardis")),
    ]
    for key, label in TRAINSETS:
        csvs = sorted(Path(q) for q in glob.glob(str(B / "density_xt" / f"{key}_seed*" / "test_predictions_final.csv")))
        r = stats(csvs)
        base.append((r"CSRNet~\cite{csrnet} density map", f"{label} clicks", str(r["n"]), metric_cells(r)))
    base.append((r"CountGD~\cite{countgd} on $xt$ images", f"{NT}, streak exemplars, per-camera threshold", "--",
                 one(B / "countgd_xt/xtdir_tunedcam/test_predictions_final.csv")))
    lines += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Existing counters, with the method in the first column and its training data and prompt in the second}} \\"]
    lines += [f"{m} & {v} & {n} & {c} \\\\" for m, v, n, c in base]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]

    if args.mark_edits_against:
        prev = [re.sub(r"\\tabtwo\{([^{}]*)\}", r"\1", l) for l in args.mark_edits_against.read_text().splitlines()]
        lines = mark_edits(lines, prev)
    lines = mark_table2(lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
