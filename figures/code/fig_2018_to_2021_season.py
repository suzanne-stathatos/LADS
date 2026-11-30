"""Does stronger box supervision survive a change of season? 2018 (CFC26) models scored on 2021.

Every model in this figure is trained on the SAME 951 CFC26 Kenai clips from the 2018 season, and
only the STRENGTH of its training label changes: from clip-level counts (the kymograph density
counter, no boxes at all) through 1 / 5 / 10 boxes per track and 20 / 50 / 100 to
every box in every frame (the all-boxes detector). Each is then scored twice:

  IN DISTRIBUTION     the 247-clip CFC26 Kenai test bucket. Same river, same season, same
                      annotation protocol as its training clips.
  OUT OF DISTRIBUTION the 597-clip v3 test bucket: the same river three years later (2021), with
                      its own equipment placement, run timing and fish density, labelled by CVe
                      clicks. It is the bucket every v3 arm is scored on, taken WHOLE -- no
                      intersection, no subset.

Four panels. (a), (c) and (d) are the CFC26-literal family every other v3_ figure reports
(eval_count.cfc26_net_metrics: image left/right per camera, then nMNE / nMANE) plus the
per-direction nMAE. (b) is nMNE with every clip oriented by UPSTREAM instead of image left/right
(eval_count.nmne_upstream): the same statistic with a denominator that does not cancel between the
two banks, and a numerator in which an over-count on both banks adds up instead of cancelling.
Each panel carries both buckets across the ladder; error bars are the standard deviation over the
three training seeds. The grey line is the reference this dataset exists to
provide: the same counter architecture trained on 2021 clips (ADFG-11k, adfg11k_count_ttf), scored on
the same 597 clips.

READ (a) WITH CARE. Pooled image-oriented nMNE divides by the SIGNED sum of the true nets, and on
the 2018 test bucket the two banks' nets nearly cancel (about +28 fish against 930 of |net|), so
the 2018 curve in (a) is the residue of that cancellation and swings by whole units between seeds.
(b) is the same quantity oriented by upstream (denominator 924 on 2018, 6,269 on 2021); on 2018 it
agrees with (c) to two decimals, and on 2021 it exposes the counter's upstream over-count on both
banks (+1.46) that image pooling hides (-0.42). The denominators are in the CSV beside the figure
(true_net_lr, true_abs_net).

WHERE THE PREDICTIONS COME FROM. 2018: each model's own CFC26 Kenai test pass. 2021: the counter
and the full-box detector were run on the whole bucket earlier (eval_checkpoint_cross_test.py
--test-source lad; experiments/box_pipeline_on_lads.sh); the box-budget detectors go through
experiments/box_budget_on_lads.sh, which symlinks the 194 tracks the v2 pass already produced and
infers the rest (plus the few the v2 pass lost to CUDA OOM, which the v2 CSVs carry as 0/0).

EACH BUCKET OF A RUNG IS DRAWN AS SOON AS IT IS COMPLETE: the 2018 point once all three seeds have
a CFC26 test table over the same 247 clips, the 2021 point once all three seeds cover all 597 clips
with a track file behind every box-pipeline row. A slot with a missing half is shaded and says
which half: "2021 pending" (2018 drawn, v3 predictions still landing), "pending" (checkpoints
exist, neither bucket complete) or "not run" (no checkpoint).

Inputs   ID   <run root>/...cfc26kenai_count_seed{s}/test_predictions_final.csv          (counter)
              inference_results/<run>_on_CFC26test/per_clip_vs_crossings.csv             (boxes)
         OOD  <run root>/...cfc26_id_seed{s}_on_v3test/test_predictions_final.csv             (counter)
              inference_results/cfc26_kenai_3ch_yolov5s_boxbudget_<arm>_seed{s}_on_v3test/
                                    count_eval/per_clip_vs_cve_csv_direction.csv             (budgets)
              inference_results/v3_allboxes_box_seed{s}/count_eval/per_clip_vs_cve_csv_direction.csv (all)
         ref  results/training_runs/*_v3_adfg11k_count_ttf_seed*/test_predictions_final.csv
Outputs  figures/paper/2018_to_2021_season.pdf / .png
         paper/data/2018_to_2021_season.csv   (per rung, per seed, per bucket, with the nMNE
                                                  denominator of every row; missing halves as
                                                  status rows)

Run:
  python \
      figures/code/fig_2018_to_2021_season.py
  figures/code/make_figures.py 2018_to_2021_season   also publishes the PDF to the paper repo
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_AUX, LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)

import arms as V  # noqa: E402  (also puts the repo root on sys.path)
from eval_count import KENAI_UPSTREAM_IS_LEFT, cfc26_net_metrics, nmae_overall, nmane_upstream, nmne_upstream  # noqa: E402
from paper_style import (  # noqa: E402
    DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save,
)

STEM = "2018_to_2021_season"
LAD = Path(f"{LADS_REPO}")
INFER = LAD / "inference_results"
YOLO = LAD / "yolo_train"
RUN_ROOTS = [Path(f"{LADS_AUX}/hpc_results/shift_matrix/runs"), LAD / "results" / "training_runs"]
COUNTER_RUN = ("kymograph_density_scaleup_951train_221val_100epochs_3e-04lr"
               "_cfc26kenai_count_seed{seed}")
V3_SPLIT = LAD / "data" / "splits" / "daysplit_seed42.json"   # every v3 family shares this test bucket
REFERENCE_ARM = "adfg11k_count_ttf"          # the same architecture trained on 2021 clips
SEEDS = (1, 2, 3)

# weak -> strong. `boxes` is the tick; "all" means every box in every frame.
RUNGS = [("kymograph", "0"), ("crossing1", "1"), ("around5", "5"), ("uniform10", "10"),
         ("uniform20", "20"), ("uniform50", "50"), ("uniform100", "100"), ("all", "all")]
TICK = dict(RUNGS)
ID, OOD = "2018 (CFC26 Kenai test)", "2021 (LADS v3 test)"
C_ID, C_OOD, C_REF = MODEL_COLORS["linear"], MODEL_COLORS["chosen"], MODEL_COLORS["null"]
REF_KEY = "trained on 2021 (ADFG-11k), same clips"
XLAB = "boxes per track   (0 = the counter, no boxes)"   # on the bottom row of the 2x2 grid
# Three panels, named by metric (user 2026-09-29): the pooled image-left-right nMNE is dropped --
# on these buckets its denominator is mostly cancellation between the banks -- and the signed panel
# is the upstream-oriented nMNE, whose banks add instead.
PANELS = [("nMNE_up", "(a) nMNE (upstream)"),
          ("nMANE", "(b) nMANE"),
          ("nMAE", "(c) nMAE")]
YLAB = {"nMNE": "nMNE", "nMNE_up": "nMNE (upstream)", "nMANE": "nMANE", "nMAE": "nMAE"}
LAYOUT, FIG_H = (1, 3), 2.75         # one row of three panels
LANDED, PENDING, NOT_RUN = "landed", "pending", "not run"


# ----------------------------------------------------------------- loading
def _counter_dir(seed: int, suffix: str = "") -> Path | None:
    """The CFC26-trained counter's run dir; seed 3 sits under a different root than 1 and 2."""
    for root in RUN_ROOTS:
        p = root / (COUNTER_RUN.format(seed=seed) + suffix)
        if (p / "test_predictions_final.csv").is_file():
            return p
    return None


def _read(path: Path, gt_names: bool) -> pd.DataFrame:
    """One prediction table in the columns every scorer here wants (+ adfg_exists where present).

    The box pipelines write the truth as gt_up / gt_dn and the counter as true_up / true_dn; they
    are the same CVe counts, verified clip by clip in load().
    """
    d = pd.read_csv(path)
    if gt_names:
        d = d.rename(columns={"gt_up": "true_up", "gt_dn": "true_dn"})
    cols = ["stem", "camera", "pred_up", "pred_dn", "true_up", "true_dn"]
    return d[cols + (["adfg_exists"] if "adfg_exists" in d.columns else [])]


def checkpoint(rung: str, seed: int) -> bool:
    """Whether this rung's model exists at all: pending (yes) versus not run (no)."""
    if rung == "kymograph":
        return _counter_dir(seed) is not None
    run = f"cfc26_kenai_3ch_yolov5s_2ep_seed{seed}" if rung == "all" \
        else f"cfc26_kenai_3ch_yolov5s_boxbudget_{rung}_seed{seed}"
    return (YOLO / run / "weights" / "best.pt").is_file()


def id_frame(rung: str, seed: int) -> pd.DataFrame | None:
    """2018: the CFC26 Kenai test bucket, the bucket each of these models was built for."""
    if rung == "kymograph":
        d = _counter_dir(seed)
        return None if d is None else _read(d / "test_predictions_final.csv", False)
    run = f"cfc26kenai_2ep_seed{seed}" if rung == "all" \
        else f"cfc26_kenai_3ch_yolov5s_boxbudget_{rung}_seed{seed}"
    p = INFER / f"{run}_on_CFC26test" / "per_clip_vs_crossings.csv"
    return _read(p, False) if p.is_file() else None


def ood_path(rung: str, seed: int) -> Path | None:
    if rung == "kymograph":
        d = _counter_dir(seed, "_on_v3test")
        return None if d is None else d / "test_predictions_final.csv"
    if rung == "all":
        return INFER / f"v3_allboxes_box_seed{seed}" / "count_eval" / "per_clip_vs_cve_csv_direction.csv"
    return (INFER / f"cfc26_kenai_3ch_yolov5s_boxbudget_{rung}_seed{seed}_on_v3test"
            / "count_eval" / "per_clip_vs_cve_csv_direction.csv")


def ood_frame(rung: str, seed: int, v3: set[str]) -> pd.DataFrame | None:
    """2021: the same model on the v3 test bucket, truth = the CVe clicks.

    None unless the table covers every one of the bucket's clips with a real prediction: a box
    run that lost a clip to an inference failure scores it 0/0, and that row would move the rung.
    """
    p = ood_path(rung, seed)
    if p is None or not p.is_file():
        return None
    d = _read(p, rung != "kymograph")
    if set(d["stem"]) != v3:
        print(f"   {rung} seed{seed}: {len(set(d['stem']) & v3)}/{len(v3)} test clips -- not complete")
        return None
    if "adfg_exists" in d.columns and not d["adfg_exists"].astype(bool).all():
        n = int((~d["adfg_exists"].astype(bool)).sum())
        print(f"   {rung} seed{seed}: {n} clips without a track file -- not complete")
        return None
    return d.drop(columns="adfg_exists", errors="ignore")


def v3_test_stems() -> set[str]:
    return {r["video_file"].rsplit(".", 1)[0]
            for r in json.loads(V3_SPLIT.read_text())["test"]}


def score(d: pd.DataFrame) -> dict:
    m = cfc26_net_metrics(d.pred_up, d.true_up, d.pred_dn, d.true_dn, d.camera)
    left = np.array([KENAI_UPSTREAM_IS_LEFT[c] for c in d.camera])
    net_lr = np.where(left, d.true_up - d.true_dn, d.true_dn - d.true_up)   # the nMNE denominator
    return dict(n=len(d), nMNE=m["nmne_cfc26"],
                nMNE_up=nmne_upstream(d.pred_up, d.true_up, d.pred_dn, d.true_dn),
                nMANE=nmane_upstream(d.pred_up, d.true_up, d.pred_dn, d.true_dn),   # upstream-oriented (2026-10-08)
                nMAE=nmae_overall(d.pred_up, d.true_up, d.pred_dn, d.true_dn),
                true_net_lr=float(net_lr.sum()), true_abs_net=float(np.abs(net_lr).sum()))


def reference_rows(v3: set[str]) -> list[dict]:
    """The 2021-trained counter on the same 597 clips: what labelling the season itself buys."""
    L = V.load()
    rows = []
    for r in L.reg[L.reg["arm"] == REFERENCE_ARM].itertuples():
        d = pd.read_csv(Path(r.dir) / "test_predictions_final.csv")
        d = d[d["stem"].isin(v3)]
        assert set(d["stem"]) == v3, f"{REFERENCE_ARM} seed{r.seed}: not the whole v3 test bucket"
        rows.append(dict(rung="reference", tick="2021-trained", seed=int(r.seed), bucket=OOD,
                         status=LANDED, **score(d)))
    return rows


def load() -> tuple[pd.DataFrame, dict[tuple[str, str], str]]:
    """Every (rung, bucket) that is complete, scored per seed; the rest as status rows.

    The two buckets of a rung are independent: a detector's own test lands long before its 2021
    pass, and the figure should say so rather than hide the half it has.
    """
    v3 = v3_test_stems()
    status: dict[tuple[str, str], str] = {}
    frames: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for rung, _ in RUNGS:
        has_ckpt = all(checkpoint(rung, s) for s in SEEDS)
        for bucket in (ID, OOD):
            fs = [id_frame(rung, s) if bucket == ID else ood_frame(rung, s, v3) for s in SEEDS]
            if all(f is not None for f in fs):
                status[(rung, bucket)], frames[(rung, bucket)] = LANDED, fs
            else:
                status[(rung, bucket)] = PENDING if has_ckpt else NOT_RUN
    assert frames, "no rung has a complete prediction set on either bucket"

    rows, truth_ref = [], {}
    for (rung, bucket), fs in frames.items():
        for seed, d in zip(SEEDS, fs):
            d = d.sort_values("stem")
            # one 2018 bucket and one 2021 bucket for every rung, or the ladder compares models
            # on different data and its shape means nothing
            truth = d.set_index("stem")[["true_up", "true_dn"]]
            ref = truth_ref.setdefault(bucket, truth)
            assert set(truth.index) == set(ref.index), f"{rung} seed{seed}: a different {bucket} bucket"
            assert np.allclose(truth.loc[ref.index], ref), \
                f"{rung} seed{seed}: {bucket} truth disagrees with the other rungs"
            rows.append(dict(rung=rung, tick=TICK[rung], seed=seed, bucket=bucket, status=LANDED,
                             **score(d)))
    rows += reference_rows(v3)
    for (rung, bucket), st in status.items():
        if st != LANDED:
            rows.append(dict(rung=rung, tick=TICK[rung], seed=np.nan, bucket=bucket, status=st))
    return pd.DataFrame(rows), status


def slot_state(status: dict[tuple[str, str], str], rung: str) -> str:
    """What the shaded slot under a rung should say; LANDED when both halves are drawn."""
    si, so = status[(rung, ID)], status[(rung, OOD)]
    if si == LANDED and so == LANDED:
        return LANDED
    if si == NOT_RUN and so == NOT_RUN:
        return NOT_RUN
    if si == LANDED:
        return "2021 pending"
    if so == LANDED:
        return "2018 pending"
    return PENDING


# ----------------------------------------------------------------- drawing
def _series(ax, mean, sd, ticks, landed, key, metric, color, label):
    """One bucket's curve across the ladder, dashed where it steps over a rung not yet drawn."""
    x = [i for i, t in enumerate(ticks) if t in landed]
    y = [mean.loc[(t, key), metric] for t in landed]
    e = [sd.loc[(t, key), metric] for t in landed]
    for a, b in zip(range(len(x) - 1), range(1, len(x))):
        gap = x[b] - x[a] > 1
        ax.plot([x[a], x[b]], [y[a], y[b]], color=color, lw=1.4, zorder=3,
                ls=(0, (2.5, 2)) if gap else "-", alpha=0.55 if gap else 1.0)
    if x:
        ax.errorbar(x, y, yerr=e, fmt="o", ms=4.6, color=color, ecolor=color, elinewidth=0.9,
                    capsize=2.4, markeredgecolor="black", markeredgewidth=0.35, zorder=4,
                    label=label)


def _ladder_axis(ax, ticks, tick_status):
    for i, t in enumerate(ticks):
        if tick_status[t] != LANDED:
            ax.axvspan(i - 0.42, i + 0.42, color=V.PENDING_FILL, zorder=0)
    ax.set_xticks(range(len(ticks)))
    ax.set_xticklabels(ticks, fontsize=FONT["tick"])
    ax.set_xlim(-0.6, len(ticks) - 0.4)


def _slot_labels(ax, ticks, tick_status):
    lo, hi = ax.get_ylim()
    for i, t in enumerate(ticks):
        if tick_status[t] != LANDED:
            # at the top of the slot: the mid-height is where the drawn half's points sit
            ax.text(i, hi - 0.03 * (hi - lo), tick_status[t], rotation=90, ha="center", va="top",
                    fontsize=FONT["tick"] - 1.5, color=V.PENDING_GREY)


def main() -> int:
    """Since 2026-09-28 the paper figure IS draft variant C (user's call): the ladder plus BOTH
    directions of the LADS-trained counter (ADFG-11k-mass-sampled, one seed), drawn by
    draft_2018_to_2021_season_variants.draw(..., paper=True). The four-panel layout that
    preceded it is archived in figures/paper/archive/*_2026-09-26_4panel.*; its drawing code is
    kept below as _main_4panel_archived for reference and is no longer called."""
    import draft_2018_to_2021_season_variants as D
    tab, status = load()
    lads_on_lads = D.lads_counter_on_lads(v3_test_stems()).assign(
        rung="lads_counter", tick="LADS-trained", bucket=OOD, status=LANDED)
    id_truth = id_frame("kymograph", 1).sort_values("stem").set_index("stem")[["true_up", "true_dn"]]
    lads_on_cfc26 = D.lads_counter_on_cfc26(id_truth).assign(
        rung="lads_counter", tick="LADS-trained", bucket=ID, status=LANDED)
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    pd.concat([tab, lads_on_lads, lads_on_cfc26], ignore_index=True).to_csv(
        Path(DATA_DIR) / f"{STEM}.csv", index=False)
    # 2026-09-28: the figure was split in two; this one is the box ladder alone (variant D), and the
    # LADS-trained counter's two directions moved to fig_cross_season.py. Variant C archived.
    D.draw("D", tab, status, paper=True)
    return 0


def _main_4panel_archived() -> int:
    tab, status = load()
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    tab.to_csv(Path(DATA_DIR) / f"{STEM}.csv", index=False)

    ticks = [t for _, t in RUNGS]
    tick_status = {TICK[r]: slot_state(status, r) for r, _ in RUNGS}
    landed = {b: [TICK[r] for r, _ in RUNGS if status[(r, b)] == LANDED] for b in (ID, OOD)}
    drawn = tab[(tab.status == LANDED) & (tab.rung != "reference")]
    g = drawn.groupby(["tick", "bucket"])
    mean, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
    ref = tab[tab.rung == "reference"]
    n = {b: (int(drawn[drawn.bucket == b]["n"].iloc[0]) if landed[b] else 0) for b in (ID, OOD)}

    fig, axes = plt.subplots(*LAYOUT, figsize=(FULL_WIDTH_IN + 0.02, FIG_H), layout="constrained")
    axes = axes.ravel()
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05, hspace=0.06)

    for i, (ax, (metric, title)) in enumerate(zip(axes, PANELS)):
        bottom = i >= len(PANELS) - LAYOUT[1]
        _ladder_axis(ax, ticks, tick_status)
        for bucket, color in ((ID, C_ID), (OOD, C_OOD)):
            _series(ax, mean, sd, ticks, landed[bucket], bucket, metric, color, bucket)
        m, s = ref[metric].mean(), ref[metric].std()
        ax.axhspan(m - s, m + s, color=C_REF, alpha=0.13, lw=0, zorder=1)
        ax.axhline(m, color=C_REF, lw=1.2, ls="--", zorder=2, label=REF_KEY)
        if metric != "nMAE":
            ax.axhline(0, color="black", lw=0.8, zorder=1)
        mid = (i == len(PANELS) // 2) if LAYOUT[0] == 1 else bottom   # one row: label the middle only
        paper_frame(ax, ylab=f"test {YLAB[metric]}", grid_axis="y", xlab=XLAB if mid else None)
        panel_title(ax, title)
        _slot_labels(ax, ticks, tick_status)

    # weakest evidence last: the two buckets, then the reference. matplotlib returns plain lines
    # before errorbar containers, so the order is set here rather than taken from the axis.
    # (one row: three entries at this size fit the column only with short labels and tight
    # spacing -- the legend, not the panels, set the print scale before)
    h, lab = axes[0].get_legend_handles_labels()
    by = dict(zip(lab, h))
    want = [(ID, f"2018 CFC26 Kenai test · {n[ID]} clips"),
            (OOD, f"2021 LADS v3 test · {n[OOD]} clips"),
            (REF_KEY, "counter trained on 2021")]
    want = [(k, v) for k, v in want if k in by]
    fig.legend([by[k] for k, _ in want], [v for _, v in want], loc="outside lower center", ncol=3,
               fontsize=FONT["legend"], frameon=False, handlelength=1.8, columnspacing=1.2,
               handletextpad=0.5)

    scale = save(fig, STEM, FULL_WIDTH_IN)
    plt.close(fig)
    print(f"  2018 bucket {n[ID]} clips ({len(landed[ID])} rungs), "
          f"2021 bucket {n[OOD]} clips ({len(landed[OOD])} rungs)")
    print("   " + " " * 12 + "".join(f"{'2018 ' + m:>12}{'2021 ' + m:>12}" for m, _ in PANELS))
    for r, t in RUNGS:
        cells = ""
        for m, _ in PANELS:
            for b in (ID, OOD):
                cells += f"{mean.loc[(t, b), m]:>12.3f}" if t in landed[b] else f"{status[(r, b)]:>12}"
        print(f"   {t:>4} boxes   {cells}")
    print("   2021-trained reference (mean ± sd over seeds): " + "  ".join(
        f"{m} {ref[m].mean():+.3f} ± {ref[m].std():.3f}" for m, _ in PANELS))
    return 0 if scale else 0


if __name__ == "__main__":
    sys.exit(main())
