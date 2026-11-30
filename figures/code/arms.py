"""Shared loader, taxonomy and palette for the v3 result figures (fig_*.py).

One place decides which v3 arms exist, how they are GROUPED, and what each one is called in a
figure, so every panel in the results discussion orders and colours them identically.

THE TAXONOMY. The arms vary along two axes that the paper reads separately:

  supervision   what the clip-level loss is built from
                  point            a count loss on point targets
                  point + frame    the same, plus a per-frame click loss
                  point + interval an interval hinge on the F-capped clips, whose totals are
                                   bounds rather than targets (point loss elsewhere)
                  flow             a signed net-flow objective instead of the count loss
  train set     which clips and which labels
                  CVe-574    the 574 v3 CVe clips, exact CVe counts
                  ADFG-574    the SAME 574 clips with ADFG (F-cap extrapolated) labels
                  ADFG-11k    the 10,568-clip weak-label corpus, ADFG extrapolated

Every arm is one (supervision, train set) cell plus a variant name. Figures group by supervision
first and train set second, because that is the order the results discussion argues in: what does
the annotation buy, then what does the corpus buy.

Test metrics are the CFC26-literal nMNE / nMANE (image left/right per camera,
eval_count.cfc26_net_metrics) plus the registry's per-direction nMAE, as everywhere else.

Arms that have not landed are returned with no seeds so a figure can draw a placeholder rather
than silently dropping a column. WHY it has not landed comes from a cluster snapshot,
results/hpc_logs/v3_jobs/inflight.json (written by scripts/hpc_experiments/v3_inflight_snapshot.sh):
an arm whose jobs are queued or running is drawn as PENDING, and one whose only job failed is drawn
as such, because those two say different things to a reader. The figures never touch the cluster
themselves, so they render identically whether or not the snapshot is fresh; `Loaded.asof` carries
its age and every figure prints it.

    from arms import load, ARMS, SUPERVISION_ORDER, TRAINSET_COLORS

PRIOR-INIT 574-CLIP RERUNS. load(prior_init_574=True) reads every 574-clip arm that has one from its
<arm>_prior run dirs (PRIOR_INIT_574 below) under the PLAIN key, so a figure switches recipe without
renaming, recolouring or re-marking a single arm. Loaded.run_arm says which run id each key was read
from, and summary_table() writes it beside the key.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LAD = Path(f"{LADS_REPO}")
RUNS = LAD / "results" / "training_runs"
for _p in (LAD, LAD / "results" / "analysis" / "notebooks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import eval_count as ec  # noqa: E402
import v2_runs  # noqa: E402

# ---------------------------------------------------------------- the taxonomy
# Block labels as the figures print them. "count" is the clip-count supervision the code calls
# "point" (--v2-loss point): a point estimate of the clip's count, not a point annotation.
# 2026-11-02 (user): the block names are the paper's names for the losses. "count+time" is the per-frame click loss
# (the code's count+frame / click arms), "count+$xyt$" the spatiotemporal supervision (-spt-sup); the $...$ is
# matplotlib mathtext, so xyt prints in math italic as in the text. Scripts compare these by constant, never by literal.
POINT, FRAME, INTERVAL = "count", "count+time", "count+interval"
SPT = "count+$xyt$"                    # spatiotemporal supervision (-spt-sup)
SUPERVISION_ORDER = [POINT, FRAME, SPT, INTERVAL]
CVE574, ADFG574, ADFG11K = "CVe-574", "ADFG-574", "ADFG-11k"
TRAINSET_ORDER = [CVE574, ADFG574, ADFG11K]


@dataclass(frozen=True)
class Arm:
    key: str                  # the run-dir arm id
    supervision: str
    trainset: str
    variant: str              # what distinguishes it inside its cell
    tag: str                  # the launcher in experiments/ that trains it
    control: str | None = None


# NAMING. Every arm's name is "<training set>" plus what its supervision adds, so a name states
# the two axes the results discussion argues along and nothing else. A plain point arm is just its
# training set. An interval arm names the two edges of the band its hinge reads, lower then upper:
#   lo / hi        the analytic bounds
#   MLE95lo/hi     the 95 % interval under the fitted-Beta (MLE) prior
#   t95lo/hi       the Thomas clustered-arrivals 95 % band
#   t9999hi        the same process at 99.99 %
#   conf95lo/hi    the split-conformal 95 % band
# The `tag` field names the launcher that trains the arm; it is also written to the CSVs beside each figure.
_DECLARED: list[Arm] = [
    # ---- point ----
    Arm("cve574_count",                 POINT,    CVE574, "CVe-574",                    "crosscount_count"),
    Arm("adfg574_count_ttf",             POINT,    ADFG574, "ADFG-574",                    "crosscount_count", "cve574_count"),
    Arm("adfg11k_count_ttf",               POINT,    ADFG11K, "ADFG-11k",                    "crosscount_count"),
    Arm("adfg11k_count_to_tf",    POINT,    ADFG11K, "ADFG-11k-raw-prefix",         "crosscount_count", "adfg11k_count_ttf"),
    # ---- point + frame ----
    Arm("adfg11k_count_time_ttf",         FRAME,    ADFG11K, "ADFG-11k-count+frame",        "crosscount_count_time", "adfg11k_count_ttf"),
    # ---- point + interval, ordered by the median width in fish of the band the hinge reads:
    #      27, 29, 31, 43, 45, 54, 112, and 54 again for the n_eff variant of the conformal arm.
    Arm("adfg11k_interval_bernoulli_flat",       INTERVAL, ADFG11K, "ADFG-11k-lo-hi",              "crosscount_count_interval", "adfg11k_interval_conformal"),
    Arm("adfg11k_interval_bernoulli_mle",          INTERVAL, ADFG11K, "ADFG-11k-MLE95lo-MLE95hi",    "crosscount_count_interval", "adfg11k_interval_conformal"),
    Arm("adfg11k_interval_flat_mle95", INTERVAL, ADFG11K, "ADFG-11k-lo-MLE95hi",         "crosscount_count_interval", "adfg11k_interval_conformal"),
    Arm("adfg11k_interval_flat_clustered95",     INTERVAL, ADFG11K, "ADFG-11k-lo-t95hi",           "crosscount_count_interval", "adfg11k_interval_conformal"),
    Arm("adfg11k_interval_clustered",       INTERVAL, ADFG11K, "ADFG-11k-t95lo-t95hi",        "crosscount_count_interval", "adfg11k_interval_conformal"),
    Arm("adfg11k_interval_conformal",            INTERVAL, ADFG11K, "ADFG-11k-lo-conf95hi",        "crosscount_count_interval", "adfg11k_count_ttf"),
    Arm("adfg11k_interval_flat_clustered9999", INTERVAL, ADFG11K, "ADFG-11k-lo-t9999hi",         "crosscount_count_interval", "adfg11k_interval_conformal"),
    Arm("adfg11k_interval_conformal_neff",       INTERVAL, ADFG11K, "ADFG-11k-lo-conf95hi-neff",   "crosscount_count_interval", "adfg11k_interval_conformal"),
    # ---- point + interval on the 574-clip tier: the two best ADFG-11k interval arms, retried
    #      where the corpus is small and the labels nearly exact. Controlled against the ADFG-574
    #      POINT arm, since that is the cell they have to beat.
    Arm("adfg574_interval_conformal",        INTERVAL, ADFG574, "ADFG-574-lo-conf95hi", "crosscount_count_interval", "adfg574_count_ttf"),
    Arm("adfg574_interval_flat_clustered95", INTERVAL, ADFG574, "ADFG-574-lo-t95hi",    "crosscount_count_interval", "adfg574_count_ttf"),
    # ---- variants of the ADFG-11k objective; blocks() files each one under its supervision block ----
    Arm("adfg11k_count_ttf_linear",            POINT,    ADFG11K, "ADFG-11k-linear",             "crosscount_count", "adfg11k_count_ttf"),
    Arm("adfg11k_count_to_tf_largefloor", POINT,  ADFG11K, "ADFG-11k-raw-prefix-kings",   "crosscount_count", "adfg11k_count_to_tf"),
    Arm("adfg11k_count_tailfill_mass", POINT,   ADFG11K, "ADFG-11k-mass-sampled",       "mass_sampling", "adfg11k_count_ttf"),   # TailFill counts on F-cap clips
    Arm("adfg11k_interval_conformal_additive",        INTERVAL, ADFG11K, "ADFG-11k-lo-conf95hi+point",  "crosscount_count_interval", "adfg11k_interval_conformal"),
    Arm("adfg11k_interval_conformal_negbin",         INTERVAL, ADFG11K, "ADFG-11k-NB-lo-conf95hi",     "crosscount_count_interval", "adfg11k_interval_conformal"),
    # ---- the ADFG-574 counterparts ----
    Arm("adfg574_count_to_tf",       POINT, ADFG574, "ADFG-574-raw-prefix",       "crosscount_count", "adfg574_count_ttf"),
    Arm("adfg574_count_ttf_linear",              POINT, ADFG574, "ADFG-574-linear",           "crosscount_count", "adfg574_count_ttf"),
    Arm("adfg574_count_to_tf_largefloor", POINT, ADFG574, "ADFG-574-raw-prefix-kings", "crosscount_count", "adfg574_count_to_tf"),
    Arm("adfg574_count_tailfill_mass",    POINT, ADFG574, "ADFG-574-mass-sampled",     "mass_sampling", "adfg574_count_ttf"),   # TailFill counts on F-cap clips
    # ---- count+xyt (spatiotemporal) supervision ----
    Arm("cve574_count_xyt",       SPT, CVE574, "CVe-574-spt-sup",               "crosscount_count_xyt", "cve574_count"),
    Arm("adfg574_count_xyt_ttf",       SPT, ADFG574, "ADFG-574-spt-sup",               "crosscount_count_xyt", "adfg574_count_ttf"),
    Arm("adfg11k_count_xyt_tailfill_mass", SPT, ADFG11K, "ADFG-11k-mass-sampled-spt-sup", "mass_sampling", "adfg11k_count_tailfill_mass"),
    # ---- count+frame controls for the 574-clip sets ----
    Arm("cve574_count_time",   FRAME, CVE574, "CVe-574-count+frame",         "crosscount_count_time", "cve574_count"),
    Arm("adfg574_count_time_ttf",   FRAME, ADFG574, "ADFG-574-count+frame",         "crosscount_count_time", "adfg574_count_ttf"),
    # ---- CVe-574 with mass-weighted sampling ----
    Arm("cve574_count_mass",   POINT, CVE574, "CVe-574-mass-sampled",        "mass_sampling", "cve574_count"),
    # ---- ADFG-11k spt-sup without mass sampling; F-cap window = last small mark ----
    Arm("adfg11k_count_xyt_ttf",       SPT,   ADFG11K, "ADFG-11k-spt-sup",             "crosscount_count_xyt", "adfg11k_count_time_ttf"),
]
# ---- backbone x fusion ablation. Kept OUT of _DECLARED / ARMS on purpose: forty
#      one-seed arms would swamp every overview figure. They have their own list, the same Arm
#      shape, each controlled against the CNN arm of its cell; a dedicated ablation figure reads
#      ARMS + E35_ARMS. Variant tags: vit1m / vit21m / cnx21m (backbone, cross-attention fusion),
#      concat / early (the CNN with mlp_concat / input-level fusion). ----
E35_VARIANT_LABEL = {"vit1m": "ViT 128x4 (~1M/view)", "vit21m": "ViT-S 384x12 (~22M/view)", "cnx21m": "iso-ConvNeXt 384x18 (~22M/view)", "concat": "CNN, concat fusion", "early": "CNN, early (input) fusion"}
E35_ARMS: list[Arm] = [
    Arm("backbone_vit1m_cve574_count", POINT, CVE574, "CVe-574-count-vit1m", "backbone_fusion_ablation", "cve574_count"),
    Arm("backbone_vit1m_adfg574_count", POINT, ADFG574, "ADFG-574-count-vit1m", "backbone_fusion_ablation", "adfg574_count_ttf"),
    Arm("backbone_vit1m_adfg11k_count", POINT, ADFG11K, "ADFG-11k-count-vit1m", "backbone_fusion_ablation", "adfg11k_count_ttf"),
    Arm("backbone_vit1m_cve574_count_time", FRAME, CVE574, "CVe-574-click-vit1m", "backbone_fusion_ablation", "cve574_count_time"),
    Arm("backbone_vit1m_adfg574_count_time", FRAME, ADFG574, "ADFG-574-click-vit1m", "backbone_fusion_ablation", "adfg574_count_time_ttf"),
    Arm("backbone_vit1m_adfg11k_count_time", FRAME, ADFG11K, "ADFG-11k-click-vit1m", "backbone_fusion_ablation", "adfg11k_count_time_ttf"),
    Arm("backbone_vit1m_adfg574_interval", INTERVAL, ADFG574, "ADFG-574-iv-vit1m", "backbone_fusion_ablation", "adfg574_interval_conformal"),
    Arm("backbone_vit1m_adfg11k_interval", INTERVAL, ADFG11K, "ADFG-11k-iv-vit1m", "backbone_fusion_ablation", "adfg11k_interval_conformal"),
    Arm("backbone_vit21m_cve574_count", POINT, CVE574, "CVe-574-count-vit21m", "backbone_fusion_ablation", "cve574_count"),
    Arm("backbone_vit21m_adfg574_count", POINT, ADFG574, "ADFG-574-count-vit21m", "backbone_fusion_ablation", "adfg574_count_ttf"),
    Arm("backbone_vit21m_adfg11k_count", POINT, ADFG11K, "ADFG-11k-count-vit21m", "backbone_fusion_ablation", "adfg11k_count_ttf"),
    Arm("backbone_vit21m_cve574_count_time", FRAME, CVE574, "CVe-574-click-vit21m", "backbone_fusion_ablation", "cve574_count_time"),
    Arm("backbone_vit21m_adfg574_count_time", FRAME, ADFG574, "ADFG-574-click-vit21m", "backbone_fusion_ablation", "adfg574_count_time_ttf"),
    Arm("backbone_vit21m_adfg11k_count_time", FRAME, ADFG11K, "ADFG-11k-click-vit21m", "backbone_fusion_ablation", "adfg11k_count_time_ttf"),
    Arm("backbone_vit21m_adfg574_interval", INTERVAL, ADFG574, "ADFG-574-iv-vit21m", "backbone_fusion_ablation", "adfg574_interval_conformal"),
    Arm("backbone_vit21m_adfg11k_interval", INTERVAL, ADFG11K, "ADFG-11k-iv-vit21m", "backbone_fusion_ablation", "adfg11k_interval_conformal"),
    Arm("backbone_cnx21m_cve574_count", POINT, CVE574, "CVe-574-count-cnx21m", "backbone_fusion_ablation", "cve574_count"),
    Arm("backbone_cnx21m_adfg574_count", POINT, ADFG574, "ADFG-574-count-cnx21m", "backbone_fusion_ablation", "adfg574_count_ttf"),
    Arm("backbone_cnx21m_adfg11k_count", POINT, ADFG11K, "ADFG-11k-count-cnx21m", "backbone_fusion_ablation", "adfg11k_count_ttf"),
    Arm("backbone_cnx21m_cve574_count_time", FRAME, CVE574, "CVe-574-click-cnx21m", "backbone_fusion_ablation", "cve574_count_time"),
    Arm("backbone_cnx21m_adfg574_count_time", FRAME, ADFG574, "ADFG-574-click-cnx21m", "backbone_fusion_ablation", "adfg574_count_time_ttf"),
    Arm("backbone_cnx21m_adfg11k_count_time", FRAME, ADFG11K, "ADFG-11k-click-cnx21m", "backbone_fusion_ablation", "adfg11k_count_time_ttf"),
    Arm("backbone_cnx21m_adfg574_interval", INTERVAL, ADFG574, "ADFG-574-iv-cnx21m", "backbone_fusion_ablation", "adfg574_interval_conformal"),
    Arm("backbone_cnx21m_adfg11k_interval", INTERVAL, ADFG11K, "ADFG-11k-iv-cnx21m", "backbone_fusion_ablation", "adfg11k_interval_conformal"),
    Arm("backbone_concat_cve574_count", POINT, CVE574, "CVe-574-count-concat", "backbone_fusion_ablation", "cve574_count"),
    Arm("backbone_concat_adfg574_count", POINT, ADFG574, "ADFG-574-count-concat", "backbone_fusion_ablation", "adfg574_count_ttf"),
    Arm("backbone_concat_adfg11k_count", POINT, ADFG11K, "ADFG-11k-count-concat", "backbone_fusion_ablation", "adfg11k_count_ttf"),
    Arm("backbone_concat_cve574_count_time", FRAME, CVE574, "CVe-574-click-concat", "backbone_fusion_ablation", "cve574_count_time"),
    Arm("backbone_concat_adfg574_count_time", FRAME, ADFG574, "ADFG-574-click-concat", "backbone_fusion_ablation", "adfg574_count_time_ttf"),
    Arm("backbone_concat_adfg11k_count_time", FRAME, ADFG11K, "ADFG-11k-click-concat", "backbone_fusion_ablation", "adfg11k_count_time_ttf"),
    Arm("backbone_concat_adfg574_interval", INTERVAL, ADFG574, "ADFG-574-iv-concat", "backbone_fusion_ablation", "adfg574_interval_conformal"),
    Arm("backbone_concat_adfg11k_interval", INTERVAL, ADFG11K, "ADFG-11k-iv-concat", "backbone_fusion_ablation", "adfg11k_interval_conformal"),
    Arm("backbone_early_cve574_count", POINT, CVE574, "CVe-574-count-early", "backbone_fusion_ablation", "cve574_count"),
    Arm("backbone_early_adfg574_count", POINT, ADFG574, "ADFG-574-count-early", "backbone_fusion_ablation", "adfg574_count_ttf"),
    Arm("backbone_early_adfg11k_count", POINT, ADFG11K, "ADFG-11k-count-early", "backbone_fusion_ablation", "adfg11k_count_ttf"),
    Arm("backbone_early_cve574_count_time", FRAME, CVE574, "CVe-574-click-early", "backbone_fusion_ablation", "cve574_count_time"),
    Arm("backbone_early_adfg574_count_time", FRAME, ADFG574, "ADFG-574-click-early", "backbone_fusion_ablation", "adfg574_count_time_ttf"),
    Arm("backbone_early_adfg11k_count_time", FRAME, ADFG11K, "ADFG-11k-click-early", "backbone_fusion_ablation", "adfg11k_count_time_ttf"),
    Arm("backbone_early_adfg574_interval", INTERVAL, ADFG574, "ADFG-574-iv-early", "backbone_fusion_ablation", "adfg574_interval_conformal"),
    Arm("backbone_early_adfg11k_interval", INTERVAL, ADFG11K, "ADFG-11k-iv-early", "backbone_fusion_ablation", "adfg11k_interval_conformal"),
]
assert len({a.variant for a in E35_ARMS}) == len(E35_ARMS)
# ---- DINOv2-pretrained variant: the ablation's ViT-S shape initialised from DINOv2 ViT-S/14 and fine-tuned; each cell
#      controlled against the from-scratch twin (backbone_vit21m_*), which in turn points at the CNN. ----
E36_ARMS: list[Arm] = [
    Arm("backbone_dino_cve574_count", POINT, CVE574, "CVe-574-count-dino", "backbone_fusion_ablation", "backbone_vit21m_cve574_count"),
    Arm("backbone_dino_adfg574_count", POINT, ADFG574, "ADFG-574-count-dino", "backbone_fusion_ablation", "backbone_vit21m_adfg574_count"),
    Arm("backbone_dino_adfg11k_count", POINT, ADFG11K, "ADFG-11k-count-dino", "backbone_fusion_ablation", "backbone_vit21m_adfg11k_count"),
    Arm("backbone_dino_cve574_count_time", FRAME, CVE574, "CVe-574-click-dino", "backbone_fusion_ablation", "backbone_vit21m_cve574_count_time"),
    Arm("backbone_dino_adfg574_count_time", FRAME, ADFG574, "ADFG-574-click-dino", "backbone_fusion_ablation", "backbone_vit21m_adfg574_count_time"),
    Arm("backbone_dino_adfg11k_count_time", FRAME, ADFG11K, "ADFG-11k-click-dino", "backbone_fusion_ablation", "backbone_vit21m_adfg11k_count_time"),
    Arm("backbone_dino_adfg574_interval", INTERVAL, ADFG574, "ADFG-574-iv-dino", "backbone_fusion_ablation", "backbone_vit21m_adfg574_interval"),
    Arm("backbone_dino_adfg11k_interval", INTERVAL, ADFG11K, "ADFG-11k-iv-dino", "backbone_fusion_ablation", "backbone_vit21m_adfg11k_interval"),
]
E35_VARIANT_LABEL["dino"] = "DINOv2 ViT-S/14 pretrained"
BACKBONE_ABLATION_ARMS: list[Arm] = E35_ARMS + E36_ARMS
assert len({a.variant for a in BACKBONE_ABLATION_ARMS}) == len(BACKBONE_ABLATION_ARMS)

ARMS: list[Arm] = list(_DECLARED)
assert len({a.variant for a in ARMS}) == len(ARMS), "arm names must be unique"
BY_KEY = {a.key: a for a in ARMS}

# ---- prior-init reruns of the 574-clip arms (user decision 2026-10-08). Plain 574-clip training sits in
# the all-zero basin on some seeds (v2_runs.COLLAPSED lists them; each was replaced by a fresh seed number,
# which is why the plain arms report seeds 0/1/4 and the like). The reruns start the output bias at the
# logit of the mean training rate (train_density_counter.py --output-bias-init prior) and converge on every
# seed, so the paper's 574-clip numbers come from seeds 0/1/2 with nothing replaced. tab:count_results and
# tab:mass_sampling were typed from them 2026-10-15; fig_arm_subset draws them since 2026-11-02. The
# ADFG-11k arms never collapsed and have no rerun, so they are read from their plain dirs either way.
PRIOR_INIT_574 = {k: f"{k}_prior" for k in (
    "cve574_count", "adfg574_count_ttf", "cve574_count_mass", "adfg574_count_tailfill_mass",
    "cve574_count_time", "adfg574_count_time_ttf", "adfg574_interval_conformal",
    "adfg574_interval_flat_clustered95", "cve574_count_xyt", "adfg574_count_xyt_ttf")}
assert set(PRIOR_INIT_574) <= {a.key for a in ARMS}, "PRIOR_INIT_574 names an arm that is not declared"

# The five arms the per-camera, per-density and ladder figures draw (user's choice 2026-09-28): the
# plain count arm of each training set, ADFG-11k with the frame loss, ADFG-11k with mass sampling.
LINE_FIGURE_ARMS = ["cve574_count", "adfg574_count_ttf", "adfg11k_count_ttf", "adfg11k_count_time_ttf",
                    "adfg11k_count_tailfill_mass", "adfg11k_count_xyt_tailfill_mass"]


def line_figure_arms(L: "Loaded") -> "list[Arm]":
    """LINE_FIGURE_ARMS that have landed, in that order."""
    return [BY_KEY[k] for k in LINE_FIGURE_ARMS if k in L.preds]

# Colour carries the TRAIN SET (the axis a reader tracks across panels); the supervision block is
# carried by position and by the block label, so no colour is wasted on it.
TRAINSET_COLORS = {CVE574: "#2ca02c", ADFG574: "#98df8a", ADFG11K: "#ff7f0e"}
# What each training set IS, without repeating its name: figures that print the name already
# have it, and a legend reading "CVe-574: CVe labels, 574 clips" says the same thing twice.
TRAINSET_LONG = {CVE574: "exact CVe counts, 574 clips",
                 ADFG574: "ADFG labels, the same 574 clips",
                 ADFG11K: "ADFG extrapolated, 10,568 clips"}
# A SECOND palette, for the figures that draw one line per arm rather than one bar per arm.
# There the training-set colouring above collapses nine series onto three colours, and the two
# 574-clip arms end up as two greens that a reader cannot separate on a crowded panel. So:
#   * the two exact-label training sets get opposed hues, green and blue, and
#   * every ADFG-11k arm gets its own warm colour, assigned by its position in the declaration
#     order above so that a colour never moves when a new arm lands.
# Marker shape still identifies the arm across both palettes; colour is the secondary cue.
DISTINCT_TRAINSET_COLORS = {CVE574: "#2ca02c", ADFG574: "#1f77b4", ADFG11K: "#ff7f0e"}
WARM_RAMP = ["#ff7f0e", "#b3446c", "#8c564b", "#e6ab02", "#fdb462", "#d62728", "#a63603",
             "#e377c2", "#cc6600", "#99000d", "#f4511e", "#5c2e0e", "#ff1493",
             # slots for the count-loss variants
             "#c71585", "#b8860b", "#e9967a", "#800000", "#ff4500",
             # count+xyt slot
             "#d2691e"]
_ADFG11K_KEYS = [a.key for a in _DECLARED if a.trainset == ADFG11K]
ARM_COLORS = {a.key: (WARM_RAMP[_ADFG11K_KEYS.index(a.key) % len(WARM_RAMP)]
                      if a.trainset == ADFG11K else DISTINCT_TRAINSET_COLORS[a.trainset])
              for a in ARMS}

DENSITY_BINS = ([-1, 0, 5, 25, 100, 10 ** 9], ["0", "1-5", "6-25", "26-100", "100+"])
PENDING_GREY, PENDING_FILL = "#8a919d", "#f0f0f0"
# A slot whose job FAILED is not a slot that is waiting: it is warmer grey, so the two states are
# separable at a glance and not only by reading the word.
FAILED_GREY, FAILED_FILL = "#a2675e", "#f7ebe7"

# ------------------------------------------------- what the cluster is still holding
INFLIGHT_PATH = LAD / "results" / "hpc_logs" / "v3_jobs" / "inflight.json"
# The word a figure prints for each state, and the order the states are reported in. A job that
# ended without a run dir is reported by what it now NEEDS -- somebody to queue it again -- rather
# than by what happened to it, because that is the part a reader of the figure can act on.
STATE_WORDS = {"running": "running", "queued": "queued", "failed": "needs to be queued"}


def read_inflight() -> tuple[str | None, dict[str, dict[str, list[int]]]]:
    """The last cluster snapshot: arm -> {running, queued, failed} seed lists, plus its timestamp.

    Missing or unreadable is not an error: every figure still draws, it just cannot distinguish a
    queued arm from one nobody has submitted, and says "not landed" for both.
    """
    try:
        import json
        d = json.loads(INFLIGHT_PATH.read_text())
        return d.get("asof"), d.get("arms", {})
    except (OSError, ValueError):
        return None, {}


@dataclass
class Loaded:
    reg: pd.DataFrame                      # every kept run
    preds: dict[str, pd.DataFrame]         # arm -> its kept seeds' test predictions, concatenated
    per_seed: pd.DataFrame                 # arm, seed, nMNE, nMANE, nMAE
    seeds: dict[str, list[int]]            # arm -> kept seed numbers ([] when not landed)
    truth: pd.DataFrame                    # the reference run's test clips (stem, camera, truth, band)
    landed: list[Arm] = field(default_factory=list)
    pending: list[Arm] = field(default_factory=list)
    inflight: dict = field(default_factory=dict)   # arm -> {running, queued, failed} seeds STILL owed
    asof: str | None = None                        # when the cluster snapshot was taken
    run_arm: dict[str, str] = field(default_factory=dict)   # arm key -> the run-dir arm id it was read from


def metrics(P: pd.DataFrame) -> tuple[float, float, float]:
    """(CFC26 image-oriented nMNE, UPSTREAM-oriented nMANE, UPSTREAM-oriented nMNE). The figures plot
    the last two: oriented by the river, the two banks' net movements add instead of cancelling
    (eval_count.nmne_upstream / nmane_upstream; nMANE switched from image L/R 2026-10-08)."""
    s = ec.cfc26_net_metrics(P["pred_up"], P["true_up"], P["pred_dn"], P["true_dn"], P["camera"])
    up = ec.nmne_upstream(P["pred_up"], P["true_up"], P["pred_dn"], P["true_dn"])
    ma = ec.nmane_upstream(P["pred_up"], P["true_up"], P["pred_dn"], P["true_dn"])
    return s["nmne_cfc26"], (ma if np.isfinite(ma) else np.nan), (up if np.isfinite(up) else np.nan)


def group_metrics(P: pd.DataFrame, key: str) -> pd.DataFrame:
    """nMNE / nMANE / mean |count error| per group, plus the conditioning of the nMNE denominator.

    `net_ratio` is (sum of net movement) / (sum of |net movement|). Within one camera every clip
    shares an upstream direction so it is +-1 and nMNE is a bias; a group that pools cameras of
    opposite orientation (any density band) can have a denominator that is mostly cancellation,
    and a ratio near 0 says its nMNE must not be read as one.
    """
    d = P.copy()
    left = d["camera"].map(ec.KENAI_UPSTREAM_IS_LEFT).astype(bool).values
    d["zl"], d["zr"] = ec.cfc26_left_right(d["true_up"], d["true_dn"], left)
    d["hl"], d["hr"] = ec.cfc26_left_right(d["pred_up"], d["pred_dn"], left)
    d["truth"] = d["true_up"] + d["true_dn"]
    d["predt"] = d["pred_up"] + d["pred_dn"]
    if key == "band":
        d["band"] = pd.cut(d["truth"], DENSITY_BINS[0], labels=DENSITY_BINS[1])
    rows = []
    for g, gg in d.groupby(key, observed=True):
        nmne, _ = ec.cfc26_nmne_nmane(gg["zl"], gg["zr"], gg["hl"], gg["hr"])
        nmane = ec.nmane_upstream(gg["pred_up"], gg["true_up"], gg["pred_dn"], gg["true_dn"])
        net = (gg["zl"] - gg["zr"]).to_numpy(float)
        net_up = (gg["true_up"] - gg["true_dn"]).to_numpy(float)
        nmne_up = ec.nmne_upstream(gg["pred_up"], gg["true_up"], gg["pred_dn"], gg["true_dn"])
        tot = float(gg["truth"].sum())
        # NOTE only ratios and per-clip means are meaningful here: `gg` holds every kept seed's
        # copy of each clip, so sums scale with the seed count. Group SIZES (clips, fish, net
        # movement) come from group_sizes() below, which reads one seed's frame.
        rows.append({key: g,
                     "nMNE": nmne if np.isfinite(nmne) else np.nan,
                     "nMNE_up": nmne_up if np.isfinite(nmne_up) else np.nan,
                     "net_up_ratio": (float(net_up.sum() / np.abs(net_up).sum())
                                      if np.abs(net_up).sum() else np.nan),
                     "nMANE": nmane if np.isfinite(nmane) else np.nan,
                     "abs_err": float((gg["predt"] - gg["truth"]).abs().mean()),
                     "pred_over_true": float(gg["predt"].sum() / tot) if tot > 0 else np.nan,
                     "net_ratio": float(net.sum() / np.abs(net).sum()) if np.abs(net).sum() else np.nan})
    return pd.DataFrame(rows).set_index(key)


def group_sizes(L: "Loaded", key: str) -> pd.DataFrame:
    """clips, fish, and the nMNE denominator per group, from ONE seed's frame (the reference run),
    so nothing scales with how many seeds an arm happens to have."""
    d = L.truth.copy()
    left = d["camera"].map(ec.KENAI_UPSTREAM_IS_LEFT).astype(bool).values
    zl, zr = ec.cfc26_left_right(d["true_up"], d["true_dn"], left)
    d["net"] = np.asarray(zl) - np.asarray(zr)
    d["net_up"] = d["true_up"] - d["true_dn"]          # upstream-oriented net movement
    g = d.groupby(key, observed=True).agg(clips=("stem", "size"), fish=("truth", "sum"),
                                          net=("net", "sum"),
                                          abs_net=("net", lambda s: s.abs().sum()),
                                          net_up=("net_up", "sum"),
                                          abs_net_up=("net_up", lambda s: s.abs().sum()))
    g["fish"] = g["fish"].astype(int)
    g["fish_share"] = g["fish"] / g["fish"].sum()
    g["net_ratio"] = g["net"] / g["abs_net"].where(g["abs_net"] > 0)
    g["net_up_ratio"] = g["net_up"] / g["abs_net_up"].where(g["abs_net_up"] > 0)
    return g


def load(prior_init_574: bool = False) -> Loaded:
    """Every live arm's kept seeds. `prior_init_574=True` reads the arms in PRIOR_INIT_574 from their
    <arm>_prior run dirs (same key, same name); False keeps the plain, seed-replaced runs."""
    reg = v2_runs.for_means(v2_runs.discover(RUNS, family="v3"))
    run_arm = {a.key: (PRIOR_INIT_574.get(a.key, a.key) if prior_init_574 else a.key) for a in ARMS}
    preds, per_seed, seeds = {}, [], {}
    for a in ARMS:
        g = reg[reg["arm"] == run_arm[a.key]]
        seeds[a.key] = sorted(g["seed"].tolist())
        if g.empty:
            continue
        frames = []
        for r in g.itertuples():
            P = pd.read_csv(Path(r.dir) / "test_predictions_final.csv")
            nmne, nmane, nmne_up = metrics(P)
            per_seed.append(dict(arm=a.key, seed=r.seed, nMNE=nmne, nMANE=nmane, nMAE=r.test_nMAE,
                                 nMNE_up=nmne_up))
            frames.append(P)
        preds[a.key] = pd.concat(frames, ignore_index=True)
    ps = pd.DataFrame(per_seed, columns=["arm", "seed", "nMNE", "nMANE", "nMAE", "nMNE_up"])

    ref_key = next(a.key for a in ARMS if a.key in preds)
    n_ref = max(len(seeds[ref_key]), 1)
    ref = preds[ref_key].iloc[: len(preds[ref_key]) // n_ref].copy()
    ref["truth"] = ref["true_up"] + ref["true_dn"]
    ref["band"] = pd.cut(ref["truth"], DENSITY_BINS[0], labels=DENSITY_BINS[1])
    ref["day"] = ref["stem"].str.extract(r"_(\d{4}-\d{2}-\d{2})_")[0]

    out = Loaded(reg=reg, preds=preds, per_seed=ps, seeds=seeds, truth=ref, run_arm=run_arm)
    out.landed = [a for a in ARMS if a.key in preds]
    out.pending = [a for a in ARMS if a.key not in preds]

    # A ledger keeps every job it ever submitted for a seed, so a seed that failed once and then
    # succeeded appears in both the snapshot and on disk. Disk wins: what landed is not owed.
    asof, snap = read_inflight()
    out.asof = asof
    by_run = {v: k for k, v in run_arm.items()}    # the snapshot is keyed by run id, like the ledgers
    for run_key, st in snap.items():
        key = by_run.get(run_key)                  # None: a retired or renamed arm no figure draws, or the
        if key is None:                            # plain run of an arm that is being read from its rerun
            continue
        got = set(seeds.get(key, []))
        owed = {k: sorted(set(v) - got) for k, v in st.items() if k in STATE_WORDS}
        if any(owed.values()):
            out.inflight[key] = owed
    return out


def arm_stats(L: Loaded, arm: str) -> dict:
    """mean and standard deviation over the arm's kept seeds; NaN when it has not landed."""
    g = L.per_seed[L.per_seed["arm"] == arm]
    if g.empty:
        return {f"{m}{s}": np.nan for m in ("nMNE", "nMANE", "nMAE", "nMNE_up")
                for s in ("", "_sd")} | {"n": 0}
    out = {"n": len(g)}
    for m in ("nMNE", "nMANE", "nMAE", "nMNE_up"):
        out[m] = float(g[m].mean())
        out[f"{m}_sd"] = float(g[m].std()) if len(g) > 1 else 0.0
    return out


def owed(L: Loaded, key: str) -> dict[str, list[int]]:
    """The seeds this arm is still owed, by state; empty when it owes nothing."""
    return {k: v for k, v in L.inflight.get(key, {}).items() if v}


def state_phrase(L: Loaded, key: str, verbose: bool = True) -> str:
    """What is outstanding on one arm, in words: "2 running", "3 queued", "1 failed", "".

    States are joined rather than collapsed, because an arm with one seed running and one failed is
    two different pieces of news.
    """
    o = owed(L, key)
    if not o:
        return ""
    parts = []
    for k in STATE_WORDS:
        n = len(o.get(k, []))
        if not n:
            continue
        if k == "failed":
            parts.append(STATE_WORDS[k] if n == 1 else f"{n} seeds to be queued")
        else:
            parts.append(f"{n} {STATE_WORDS[k]}")
    return ", ".join(parts)


def pending_phrase(L: Loaded, key: str) -> str:
    """The placeholder text for an arm with NO seeds: what it is waiting on, or that it is not.

    An arm the snapshot says nothing about is "not landed", not "pending": claiming it is queued
    when no job exists would be a statement the snapshot does not support.
    """
    o = owed(L, key)
    if not o:
        return "not landed"
    if list(o) == ["failed"]:
        return STATE_WORDS["failed"]
    n = sum(len(v) for k, v in o.items() if k != "failed")
    word = "running" if o.get("running") else "queued"
    return f"pending: {n} {word}"


def placeholder_style(L: Loaded, key: str) -> tuple[str, str]:
    """(fill, ink) for an arm with no seeds: waiting on the cluster, or waiting on a person."""
    o = owed(L, key)
    return (FAILED_FILL, FAILED_GREY) if list(o) == ["failed"] else (PENDING_FILL, PENDING_GREY)


def inflight_report(L: Loaded, among: "list[Arm] | None" = None,
                    only_drawn: bool = False) -> list[str]:
    """What the cluster still owes, grouped by state, as a few short phrases.

    Grouped rather than one line per arm because five arms each waiting on one seed is one fact,
    not five.

    `among` is the arms the figure draws. Arms with no results at all are reported as absent from
    the figure; arms that are drawn from part of their seeds are reported as unfinished, because
    those lines will move. `only_drawn` keeps just the second group, for a figure whose arm set is
    a deliberate choice (the three plain point arms of fig_camera_day) rather than whatever has
    landed -- there the arms it leaves out are not missing from it.
    """
    drawn = {a.key for a in (among if among is not None else ARMS)}
    missing, filling = {}, []
    for a in ARMS:
        if not owed(L, a.key):
            continue
        n = len(L.seeds[a.key])
        if n:
            if a.key in drawn:
                filling.append(f"{display_name(a)} (has {n}, {state_phrase(L, a.key)})")
        elif not only_drawn:
            missing.setdefault(state_phrase(L, a.key), []).append(display_name(a))
    # running first, then queued, then failed: what is coming before what is broken
    order = list(STATE_WORDS)
    keys = sorted(missing, key=lambda k: next((i for i, w in enumerate(order) if w in k),
                                              len(order)))
    out = []
    if missing:
        head = "No results yet" if among is None else "Not drawn here"
        out.append(f"{head} — " + "; ".join(f"{k}: {', '.join(missing[k])}" for k in keys))
    if filling:
        out.append("Drawn, more seeds coming — " + "; ".join(filling))
    return out


def blocks(arms: list[Arm]) -> list[tuple[str, list[Arm]]]:
    """arms grouped into supervision blocks, each block ordered by train set then declaration."""
    out = []
    for sup in SUPERVISION_ORDER:
        got = [a for a in arms if a.supervision == sup]
        if got:
            out.append((sup, sorted(got, key=lambda a: (TRAINSET_ORDER.index(a.trainset)
                                                      if a.trainset in TRAINSET_ORDER else len(TRAINSET_ORDER)))))
    return out


def summary_table(L: Loaded) -> pd.DataFrame:
    rows = []
    for sup, group in blocks(ARMS):
        for a in group:
            st = arm_stats(L, a.key)
            rows.append(dict(supervision=sup, train_set=a.trainset, name=display_name(a),
                             tag=a.tag, arm=a.key, run_arm=L.run_arm.get(a.key, a.key), seeds=st["n"],
                             outstanding=state_phrase(L, a.key),
                             nMNE_up=st["nMNE_up"], nMNE_up_sd=st["nMNE_up_sd"],
                             nMNE=st["nMNE"], nMNE_sd=st["nMNE_sd"],
                             nMANE=st["nMANE"], nMANE_sd=st["nMANE_sd"],
                             nMAE=st["nMAE"], nMAE_sd=st["nMAE_sd"]))
    return pd.DataFrame(rows)


# ------------------------------------------------- shared drawing helpers
# One marker per arm, held fixed across every figure so a reader who learns "the star is the
# t99 ceiling" in one panel keeps it in the next. Colour still carries the training set, so
# marker and colour are read together.
# Every entry is a FILLED shape: an unfilled marker (matplotlib's "1"/"2"/"3" tri markers) reads
# as a stray line segment at the sizes these figures draw at. The last three are polygon tuples
# because the named filled markers run out at fourteen and no two arms may share a shape.
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "8", "p", "d",
           (7, 0, 0), (5, 0, 180), (6, 1, 0),
           # slots for the count-loss variants
           (4, 0, 0), (3, 0, 180), (8, 0, 22.5), (5, 1, 0), (4, 1, 0),
           # slots for the 574-clip and count+xyt arms
           (6, 0, 0), (7, 1, 0), (9, 0, 0), (3, 1, 0), (5, 0, 90), (8, 1, 0), (10, 0, 0),
           (6, 1, 30), (12, 0, 0), (7, 0, 45), (9, 1, 0), (11, 0, 0),
           # further slots
           (3, 0, 90), (4, 0, 45), (5, 1, 36)]
MARKER_OF = {a.key: MARKERS[i % len(MARKERS)] for i, a in enumerate(ARMS)}
assert len(MARKERS) >= len(ARMS), "add markers: two arms would share a shape"


def display_name(arm: Arm, among: "list[Arm] | None" = None) -> str:
    """THE name of an arm. Every figure in this set calls this and prints nothing else.

    It is the arm's variant, which is what fig_arm_overview writes under its columns. The
    run id is deliberately not part of it: the run id is how the runs are
    tracked in the CSVs beside each figure, not how a reader of the paper
    identifies a bar.

    A variant is only unique INSIDE its supervision block -- the overview separates the three
    signed-flow arms (--output-mode flow) from their point-label partners by the block header above them, not by their names,
    and all three pairs share a variant. A figure that draws arms from several blocks on one axis
    therefore passes `among` (the arms it is about to draw) and gets the block appended to the
    names that would otherwise collide, and only to those.
    """
    if among is not None and sum(1 for a in among if a.variant == arm.variant) > 1:
        return f"{arm.variant} ({arm.supervision})"
    return arm.variant


def arm_label(L: "Loaded", arm: Arm, among: "list[Arm] | None" = None) -> str:
    """display_name, with what the arm has and what it is still owed appended.

    A line drawn from one seed and a line drawn from three are not the same evidence, and a
    one-seed line that has two more seeds running will move. Both belong in the legend, so a
    reader does not have to hold the run table in their head: "[1 seed, 2 running]".
    """
    n = len(L.seeds[arm.key])
    bits = [] if n >= 3 else [f"{n} seed{'s' if n != 1 else ''}"]
    ph = state_phrase(L, arm.key)
    if ph:
        bits.append(ph)
    return display_name(arm, among) + (f"  [{', '.join(bits)}]" if bits else "")


def series_kw(L: "Loaded", arm: Arm, distinct: bool = False,
              among: "list[Arm] | None" = None) -> dict:
    """Line style for one arm: marker = arm, dashed = fewer than 3 seeds, colour by palette.

    `distinct=False` colours by training set (three colours), which is what the bar figures want
    because their x position already separates the arms. `distinct=True` gives every arm its own
    colour from ARM_COLORS, which is what a line figure needs because there nine series share
    one axis and only colour and marker tell them apart. `among` is passed straight to
    display_name so a legend spanning several supervision blocks stays unambiguous.
    """
    n = len(L.seeds[arm.key])
    return dict(marker=MARKER_OF[arm.key], ms=4.4, lw=1.3,
                ls="-" if n >= 3 else (0, (4, 1.6)),
                color=ARM_COLORS[arm.key] if distinct else TRAINSET_COLORS[arm.trainset],
                markeredgecolor="black", markeredgewidth=0.35,
                label=arm_label(L, arm, among))


def inflight_note(fig, L: Loaded, among: "list[Arm] | None" = None, only_drawn: bool = False,
                  width: int = 140, pad_in: float = 0.07, fontsize: float = 6.6):
    """List what the cluster still owes, under everything else the figure has drawn.

    Four of these figures draw only the arms that have landed, so without this line a reader cannot
    tell a set of arms that is complete from one that is half reported -- and the missing ones are
    exactly the arms an experiments discussion is about to claim something about. The two figures
    that keep a slot per arm carry it as well, because a slot says an arm has no seeds and not that
    three of them are running.

    Pass `among` (the arms the figure draws) so the note separates what is absent from what is
    merely unfinished; omit it on a figure that already gives every arm a slot. `only_drawn` is
    passed straight to inflight_report.

    Placed by measuring: the note goes below the figure's own tight bounding box, so it clears a
    legend of any height, and save() writes with bbox_inches="tight" so the figure grows to hold
    it. Call it LAST, after tight_layout / subplots_adjust, or the measurement is stale.
    """
    import textwrap
    lines = inflight_report(L, among, only_drawn)
    if not lines:
        return None
    asof = (L.asof or "").replace("T", " ")[:16]
    body = ". ".join(lines) + (f". Queue read {asof}." if asof else ".")
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    y = (bb.y0 - pad_in) / fig.get_figheight()
    return fig.text(0.5, y, textwrap.fill(body, width), ha="center", va="top",
                    fontsize=fontsize, color=PENDING_GREY, linespacing=1.35)


def legend_below(fig, ax, ncol: int = 3, y: float = -0.42, fontsize: float = 7.6, source=None):
    """One legend for the whole figure, under the bottom panel.

    Full-width figures here are two or three stacked panels sharing a series set; a legend beside
    the axes would take a third of the drawing width away from the data, and one legend per panel
    would repeat the same nine entries.

    `ax` is what the legend is positioned under; `source` is where its entries come from, which is
    a different axis whenever the bottom panel is an annotation strip rather than one of the
    series panels (an empty handle list draws nothing at all, silently).
    """
    h, lab = (source or ax).get_legend_handles_labels()
    if not h:
        raise ValueError("legend_below: the source axis has no labelled artists")
    leg = fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, y),
                     bbox_transform=ax.transAxes, ncol=ncol, fontsize=fontsize,
                     frameon=False, handlelength=2.2, columnspacing=1.4, handletextpad=0.5,
                     borderaxespad=0.0)
    return leg
