#!/usr/bin/env bash
# Shared submitter for every CrossCount training run in the paper. The launchers in this folder call it;
# it can also be run directly for one run id.
#
# It submits one Slurm job per seed of scripts/train_density_counter.py through
# scripts/hpc_experiments/submit_train.sh, and records the job ids in results/hpc_logs/v3_jobs/<arm>.jobids.
# A finished run is results/training_runs/<...>_v3_<arm>_seed<N>/.
#
# Run ids, by the paper's names: <training set>_<loss>[_<label on F-cap clips>][_<variant>].
# tailfill = TailFill count, ttf = T/t_F count, to_tf = loss stops at t_F. The 574-clip sets train on
# data/splits/tier_cve*.json for up to 120 epochs, ADFG-11k on data/splits/tier_full*.json for up
# to 7 epochs. * = the paper's run uses --prior-init (the run is then named <id>_prior).
#
#   Count loss (Fig. 5 "count", Tab. 7; first block of Tab. 6)
#     cve574_count *                                                           CVe-574, exact CVe counts
#     adfg574_count_tailfill *  adfg11k_count_tailfill                         TailFill count on F-cap clips
#     adfg574_count_ttf *  adfg11k_count_ttf                                   T/t_F count on F-cap clips
#     adfg574_count_to_tf  adfg11k_count_to_tf                                 count up to t_F
#     adfg574_count_to_tf_largefloor  adfg11k_count_to_tf_largefloor           count up to t_F, later large fish as a floor
#     adfg574_count_ttf_linear  adfg11k_count_ttf_linear                       T/t_F count, linear over log error
#   Count + time loss (Fig. 5 "count+time")
#     cve574_count_time *                                                      CVe-574
#     adfg574_count_time_tailfill *  adfg11k_count_time_tailfill               TailFill count, time loss up to t_F
#     adfg574_count_time_ttf *  adfg11k_count_time_ttf                         T/t_F count, time loss up to t_F
#     adfg574_count_time_to_tf *  adfg11k_count_time_to_tf                     count and time loss up to t_F
#   Count + xyt loss (Fig. 5 "count+xyt")
#     cve574_count_xyt *                                                       CVe-574
#     adfg574_count_xyt_tailfill *  adfg11k_count_xyt_tailfill                 TailFill count, xyt loss up to t_F
#     adfg574_count_xyt_ttf *  adfg11k_count_xyt_ttf                           T/t_F count, xyt loss up to t_F
#     adfg574_count_xyt_to_tf *  adfg11k_count_xyt_to_tf                       count and xyt loss up to t_F
#   Count + interval loss (Fig. 5 "count+interval"; Supp. "F-cap estimates: comparing four approaches")
#     adfg574_interval_flat_clustered95 *  adfg11k_interval_flat_clustered95   flat-prior lower edge, clustered 95% upper edge (Fig. 5)
#     adfg574_interval_clustered  adfg11k_interval_clustered                   clustered (TailFill) band
#     adfg574_interval_bernoulli_mle  adfg11k_interval_bernoulli_mle           Bernoulli band, MLE prior
#     adfg574_interval_conformal *  adfg11k_interval_conformal                 conformal band
#     adfg11k_interval_flat_clustered9999                                      flat-prior lower edge, clustered 99.99% upper edge
#     adfg11k_interval_bernoulli_flat                                          flat-prior Bernoulli band
#     adfg11k_interval_flat_mle95                                              flat-prior lower edge, MLE-prior upper edge
#     adfg11k_interval_conformal_neff                                          conformal band, effective-mark direction prior
#     adfg11k_interval_conformal_additive                                      conformal band, hinge added to the T/t_F count loss
#     adfg11k_interval_conformal_negbin                                        conformal band, negative-binomial likelihood
#   Sampling during training (Supp. "Sampling during training")
#     cve574_count_mass *                                                      mass sampling, count loss
#     adfg574_count_tailfill_mass *  adfg11k_count_tailfill_mass               mass sampling, count loss, TailFill count
#     adfg11k_count_xyt_tailfill_mass                                          mass sampling, count + xyt loss
#     adfg11k_count_tailfill_densitymatch                                      density-matched sampling (Supp. "Matching CFC26's density in training")
#   Label budget (Supp. "Training labels vs. upstream error")
#     nofcap8k_count                                                           CVe-574 + the 7,483 non-F-cap ADFG clips (8,057 clips), count loss
#   Calibration budget (Supp. "How many CVe clips are needed to calibrate TailFill?")
#     adfg11k_count_tailfill_cal<x>  adfg11k_interval_clustered_cal<x>         x in 0 10 30 100 300 1155
#   Backbone and fusion ablation (Supp. "Does the architecture change the conclusions?")
#     backbone_<variant>_<trainset>_<loss>                                     variant vit1m | vit21m | dino | cnx21m | concat | early
#                                                                              trainset cve574 | adfg574 | adfg11k,  loss count | count_time | interval
#
# Seeds already recorded in the ledger are skipped; --force resubmits them (scancel the old job yourself).
#
# Usage:
#   experiments/_submit_counter.sh <run id> [--seeds N,M,...] [--force] [--prior-init]
set -euo pipefail

usage() { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d'; }
if [ "$#" -lt 1 ]; then usage >&2; exit 2; fi
case "$1" in -h|--help) usage; exit 0 ;; esac
ARM="$1"; shift
FAMILY="v3"          # split family: run suffix _v3_<arm>, ledger results/hpc_logs/v3_jobs/
DEFAULT_SEEDS=""     # arm-specific default seeds (space-separated); empty = 0 1 2
SEEDS_ARG=""
FORCE=0
PRIOR=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --prior-init) PRIOR=1; shift ;;
        --seeds) SEEDS_ARG="$2"; shift 2 ;;
        --seeds=*) SEEDS_ARG="${1#--seeds=}"; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

# The recipe every arm shares (Supp. "CrossCount training details").
COMMON="--lr 3e-4 --fusion-type cross_attention --loss-scale log \
--linear-log-mix 0.5:1.0 --mv-consistency-weight 0.1 --tv-weight 0.05 \
--select-metric nMAE --early-stop-metric nMAE --deterministic"
# ADFG-11k cadence: up to 7 epochs, validation every 1,000 iterations, patience 16 validations.
CAD_R2="--epochs 7 --eval-every-iters 1000 --early-stop-patience 16"
# 574-clip cadence: up to 120 epochs, validation every epoch, patience 25, no stopping before epoch 40.
CAD_CVE_R2="--epochs 120 --early-stop-patience 25 --early-stop-min-epochs 40"

# Backbone and fusion ablation. Each cell's flags are those of the CNN arm for that cell:
#   cve574_count cve574_count   adfg574_count adfg574_count_ttf   adfg11k_count adfg11k_count_ttf
#   cve574_count_time cve574_count_time   adfg574_count_time adfg574_count_time_ttf
#   adfg11k_count_time adfg11k_count_time_ttf   adfg574_interval adfg574_interval_conformal   adfg11k_interval adfg11k_interval_conformal
# One seed (1). The token backbones run under bf16 autocast to fit the 36 h wall.
BB_CELL=""
if [[ "$ARM" =~ ^backbone_(vit1m|vit21m|cnx21m|concat|early|dino)_(cve574|adfg574|adfg11k)_(count|count_time|interval)$ ]]; then
    BB_V="${BASH_REMATCH[1]}"; BB_TS="${BASH_REMATCH[2]}"; BB_SUP="${BASH_REMATCH[3]}"
    FAMILY="v3"; DEFAULT_SEEDS="1"
    case "$BB_V" in
        vit1m)  BB_ARCH="--backbone vit_d128x4 --backbone-amp bf16" ;;
        vit21m) BB_ARCH="--backbone vit_d384x12 --backbone-amp bf16" ;;
        cnx21m) BB_ARCH="--backbone convnext_d384x18 --backbone-amp bf16" ;;
        concat) BB_ARCH="--fusion-type mlp_concat" ;;
        early)  BB_ARCH="--fusion-type early_concat --mv-consistency-weight 0" ;;
        dino)   BB_ARCH="--backbone dinov2_vits14 --backbone-amp bf16 --backbone-lr-mult 0.1" ;;
    esac
    case "${BB_TS}_${BB_SUP}" in
        cve574_count) SPLIT="data/splits/tier_cve.json";       CADENCE="$CAD_CVE_R2"; BB_CELL="--test-every-n-epochs 5" ;;
        adfg574_count) SPLIT="data/splits/tier_cve.json";       CADENCE="$CAD_CVE_R2"; BB_CELL="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve" ;;
        adfg11k_count) SPLIT="data/splits/tier_full.json";      CADENCE="$CAD_R2";     BB_CELL="--v2-loss point" ;;
        cve574_count_time) SPLIT="data/splits/tier_cve.json";       CADENCE="$CAD_CVE_R2"; BB_CELL="--test-every-n-epochs 5 --frame-loss-weight 1.0 --truth cve_else_adfg" ;;
        adfg574_count_time) SPLIT="data/splits/tier_cve.json";       CADENCE="$CAD_CVE_R2"; BB_CELL="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --frame-loss-weight 1.0 --truth adfg" ;;
        adfg11k_count_time) SPLIT="data/splits/tier_full.json";      CADENCE="$CAD_R2";     BB_CELL="--v2-loss point --frame-loss-weight 1.0 --truth cve_else_adfg" ;;
        adfg574_interval)    SPLIT="data/splits/tier_cve_bands.json"; CADENCE="$CAD_CVE_R2"; BB_CELL="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric --v2-direction hybrid" ;;
        adfg11k_interval)    SPLIT="data/splits/tier_full.json";      CADENCE="$CAD_R2";     BB_CELL="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric --v2-direction hybrid" ;;
    esac
    [ -n "$BB_CELL" ] || { echo "backbone ablation: no such cell ${BB_TS}_${BB_SUP} (cve574_interval does not exist)" >&2; exit 2; }
    EXTRA="$BB_CELL $BB_ARCH"
fi

case "$ARM" in
    cve574_count) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; EXTRA="--test-every-n-epochs 5" ;;
    adfg574_count_ttf) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 4"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve" ;;
    adfg11k_count_ttf) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; EXTRA="--v2-loss point" ;;
    adfg574_count_tailfill) FAMILY="v3"; SPLIT="data/splits/tier_cve_bands_thomas.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 4"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss point --fcap-point thomas_mean" ;;
    adfg11k_count_tailfill) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --fcap-point thomas_mean" ;;
    cve574_count_time) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0"; EXTRA="--test-every-n-epochs 5 --frame-loss-weight 1.0 --truth cve_else_adfg" ;;
    adfg574_count_time_ttf) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --frame-loss-weight 1.0 --truth adfg" ;;
    adfg11k_count_time_ttf) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; EXTRA="--v2-loss point --frame-loss-weight 1.0 --truth cve_else_adfg" ;;
    adfg574_count_time_tailfill) FAMILY="v3"; SPLIT="data/splits/tier_cve_bands_thomas.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss point --fcap-point thomas_mean --frame-loss-weight 1.0 --truth adfg --prefix-end last_small --count-prefix-margin-s 2.5" ;;
    adfg11k_count_time_tailfill) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --fcap-point thomas_mean --frame-loss-weight 1.0 --truth cve_else_adfg --prefix-end last_small --count-prefix-margin-s 2.5" ;;
    adfg574_count_time_to_tf) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--test-every-n-epochs 5 --label-source adfg_raw_all --test-label-source cve --truth adfg --count-prefix-mask --prefix-end last_small --count-prefix-margin-s 2.5 --frame-loss-weight 1.0" ;;
    adfg11k_count_time_to_tf) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --label-source adfg_raw --test-label-source cve --truth cve_else_adfg --count-prefix-mask --prefix-end last_small --count-prefix-margin-s 2.5 --frame-loss-weight 1.0" ;;
    cve574_count_xyt) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0"; EXTRA="--test-every-n-epochs 5 --frame-loss-weight 1.0 --truth cve_else_adfg --spt-sup --spt-weight 1.0 --spt-sigma-m 0.3" ;;
    adfg574_count_xyt_ttf) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --frame-loss-weight 1.0 --truth adfg --spt-sup --spt-weight 1.0 --spt-sigma-m 0.3" ;;
    adfg11k_count_xyt_ttf) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1 2 3"; EXTRA="--v2-loss point --frame-loss-weight 1.0 --truth cve_else_adfg --prefix-end last_small --count-prefix-margin-s 2.5 --spt-sup --spt-weight 1.0 --spt-sigma-m 0.3" ;;
    adfg574_count_xyt_tailfill) FAMILY="v3"; SPLIT="data/splits/tier_cve_bands_thomas.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss point --fcap-point thomas_mean --frame-loss-weight 1.0 --truth adfg --prefix-end last_small --count-prefix-margin-s 2.5 --spt-sup --spt-weight 1.0 --spt-sigma-m 0.3" ;;
    adfg11k_count_xyt_tailfill) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --fcap-point thomas_mean --frame-loss-weight 1.0 --truth cve_else_adfg --prefix-end last_small --count-prefix-margin-s 2.5 --spt-sup --spt-weight 1.0 --spt-sigma-m 0.3" ;;
    adfg574_count_xyt_to_tf) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--test-every-n-epochs 5 --label-source adfg_raw_all --test-label-source cve --truth adfg --count-prefix-mask --prefix-end last_small --count-prefix-margin-s 2.5 --frame-loss-weight 1.0 --spt-sup --spt-weight 1.0 --spt-sigma-m 0.3" ;;
    adfg11k_count_xyt_to_tf) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --label-source adfg_raw --test-label-source cve --truth cve_else_adfg --count-prefix-mask --prefix-end last_small --count-prefix-margin-s 2.5 --frame-loss-weight 1.0 --spt-sup --spt-weight 1.0 --spt-sigma-m 0.3" ;;
    adfg574_interval_clustered) FAMILY="v3"; SPLIT="data/splits/tier_cve_bands_all.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 4"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds thomas --v2-direction hybrid" ;;
    adfg11k_interval_clustered) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds thomas --v2-direction hybrid" ;;
    adfg574_interval_bernoulli_mle) FAMILY="v3"; SPLIT="data/splits/tier_cve_bands_all.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 4"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds mle95 --v2-direction hybrid" ;;
    adfg11k_interval_bernoulli_mle) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds mle95 --v2-direction hybrid" ;;
    adfg574_interval_conformal) FAMILY="v3"; SPLIT="data/splits/tier_cve_bands.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 4"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric --v2-direction hybrid" ;;
    adfg11k_interval_conformal) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric --v2-direction hybrid" ;;
    adfg574_interval_flat_clustered95) FAMILY="v3"; SPLIT="data/splits/tier_cve_bands_thomas.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 4"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric_thomas --v2-direction hybrid" ;;
    adfg11k_interval_flat_clustered95) FAMILY="v3"; SPLIT="data/splits/tier_full_thomas.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1 2 3"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric_thomas --v2-direction hybrid" ;;
    adfg11k_interval_flat_clustered9999) FAMILY="v3"; SPLIT="data/splits/tier_full_thomas.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1 2 3"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric_thomas9999 --v2-direction hybrid" ;;
    adfg11k_interval_bernoulli_flat) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds analytic --v2-direction hybrid" ;;
    adfg11k_interval_flat_mle95) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric_mle95 --v2-direction hybrid" ;;
    adfg11k_interval_conformal_neff) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1 2 3"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric --v2-direction hybrid_neff" ;;
    adfg11k_interval_conformal_additive) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1"; EXTRA="--v2-loss interval --v2-interval-additive --interval-weight 0.2 --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric --v2-direction hybrid" ;;
    adfg11k_interval_conformal_negbin) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1"; EXTRA="--v2-loss interval --clip-likelihood negbin --nb-dispersion-init 10 --interval-weight 1.0 --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds asymmetric --v2-direction hybrid" ;;
    adfg574_count_to_tf) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0"; EXTRA="--test-every-n-epochs 5 --label-source adfg_raw_all --test-label-source cve --truth adfg --count-prefix-mask --prefix-end last_small --count-prefix-margin-s 2.5" ;;
    adfg11k_count_to_tf) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; EXTRA="--v2-loss point --label-source adfg_raw --test-label-source cve --truth cve_else_adfg --count-prefix-mask --prefix-end last_small --count-prefix-margin-s 2.5" ;;
    adfg574_count_to_tf_largefloor) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0"; EXTRA="--test-every-n-epochs 5 --label-source adfg_raw_all --test-label-source cve --truth adfg --count-prefix-mask --prefix-end last_small --count-prefix-margin-s 2.5 --prefix-kings floor --prefix-kings-weight 1.0" ;;
    adfg11k_count_to_tf_largefloor) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1"; EXTRA="--v2-loss point --label-source adfg_raw --test-label-source cve --truth cve_else_adfg --count-prefix-mask --prefix-end last_small --count-prefix-margin-s 2.5 --prefix-kings floor --prefix-kings-weight 1.0" ;;
    adfg574_count_ttf_linear) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --linear-log-mix 1.0:0.5" ;;
    adfg11k_count_ttf_linear) FAMILY="v3"; SPLIT="data/splits/tier_full.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="1"; EXTRA="--v2-loss point --linear-log-mix 1.0:0.5" ;;
    cve574_count_mass) FAMILY="v3"; SPLIT="data/splits/tier_cve.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0"; EXTRA="--test-every-n-epochs 5 --sample-weight mass --sample-weight-power 0.5" ;;
    adfg574_count_tailfill_mass) FAMILY="v3"; SPLIT="data/splits/tier_cve_bands_thomas.json"; CADENCE="$CAD_CVE_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--test-every-n-epochs 5 --label-source adfg_extrap --test-label-source cve --v2-loss point --fcap-point thomas_mean --sample-weight mass --sample-weight-power 0.5" ;;
    adfg11k_count_tailfill_mass) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --fcap-point thomas_mean --sample-weight mass --sample-weight-power 0.5" ;;
    adfg11k_count_xyt_tailfill_mass) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --fcap-point thomas_mean --sample-weight mass --sample-weight-power 0.5 --frame-loss-weight 1.0 --truth cve_else_adfg --spt-sup --spt-weight 1.0 --spt-sigma-m 0.3" ;;
    adfg11k_count_tailfill_densitymatch) FAMILY="v3"; SPLIT="data/splits/tier_full_bands.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --fcap-point thomas_mean --sample-weight density_match --sample-weight-ref data/splits/cfc26kenai_density_ref.json" ;;
    nofcap8k_count) FAMILY="v3"; SPLIT="data/splits/tier_full_nofcap.json"; CADENCE="--epochs 9 --eval-every-iters 1000 --early-stop-patience 16"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point" ;;
    adfg11k_count_tailfill_cal*) FAMILY="v3"; X="${ARM##*_cal}"; SPLIT="data/splits/tier_full_thomas_cal${X}.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss point --fcap-point thomas_mean" ;;
    adfg11k_interval_clustered_cal*) FAMILY="v3"; X="${ARM##*_cal}"; SPLIT="data/splits/tier_full_thomas_cal${X}.json"; CADENCE="$CAD_R2"; DEFAULT_SEEDS="0 1 2"; EXTRA="--v2-loss interval --frame-loss-weight 1.0 --truth cve_else_adfg --band-bounds thomas --v2-direction hybrid" ;;
    backbone_*) [ -n "$BB_CELL" ] || { echo "unknown backbone/fusion arm: $ARM" >&2; exit 2; } ;;
    *) echo "unknown arm: $ARM (run $0 --help for the list)" >&2; exit 2 ;;
esac
# --prior-init: initialise the output bias from the training-set mean count. The run and its ledger are
# named <arm>_prior, and seeds default to 0 1 2.
if [ "$PRIOR" -eq 1 ]; then
    EXTRA="$EXTRA --output-bias-init prior"
    ARM="${ARM}_prior"
    DEFAULT_SEEDS=""
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
[ -f "$SPLIT" ] || { echo "split not found: $SPLIT (regenerate with the builders in setup/splits/)" >&2; exit 3; }
SUBMIT="scripts/hpc_experiments/submit_train.sh"
[ -x "$SUBMIT" ] || { echo "submit script not executable: $SUBMIT" >&2; exit 4; }

JOB_DIR="results/hpc_logs/${FAMILY}_jobs"
mkdir -p "$JOB_DIR"
JOB_FILE="$JOB_DIR/${ARM}.jobids"
touch "$JOB_FILE"

if [ -n "$SEEDS_ARG" ]; then
    IFS=',' read -r -a SEEDS <<< "$SEEDS_ARG"
elif [ -n "$DEFAULT_SEEDS" ]; then
    read -r -a SEEDS <<< "$DEFAULT_SEEDS"
else
    SEEDS=(0 1 2)
fi

RUN_SUFFIX="_${FAMILY}_${ARM}"

recorded_job_for_seed() {
    awk -F '\t' -v a="$ARM" -v s="$1" '$2==a && $3==s {print $1; exit}' "$JOB_FILE"
}
drop_recorded_seed() {
    local dropped tmp
    dropped=$(awk -F '\t' -v a="$ARM" -v s="$1" '$2==a && $3==s {print $1}' "$JOB_FILE")
    if [ -n "$dropped" ]; then
        tmp=$(mktemp)
        awk -F '\t' -v a="$ARM" -v s="$1" '!($2==a && $3==s)' "$JOB_FILE" > "$tmp"
        mv "$tmp" "$JOB_FILE"
    fi
    printf '%s' "$dropped"
}

n_submitted=0; n_skipped=0
for SEED in "${SEEDS[@]}"; do
    EXISTING=$(recorded_job_for_seed "$SEED")
    if [ -n "$EXISTING" ] && [ "$FORCE" -eq 0 ]; then
        echo "skip: ${ARM} seed=${SEED} already recorded (job ${EXISTING}) — pass --force to resubmit"
        n_skipped=$((n_skipped+1)); continue
    fi
    if [ -n "$EXISTING" ] && [ "$FORCE" -eq 1 ]; then
        echo "!! --force: dropping recorded job ${EXISTING} for seed ${SEED} (may still be alive — scancel manually)"
        drop_recorded_seed "$SEED" >/dev/null
    fi
    echo
    echo "=== [$(date -u '+%FT%TZ')] submit ${ARM}  seed=${SEED} ==="
    # shellcheck disable=SC2086
    OUT=$(SBATCH_SCRIPT=train_density_counter_long.sbatch \
        bash "$SUBMIT" "$SPLIT" \
        $COMMON $CADENCE $EXTRA \
        --seed "$SEED" \
        --run-suffix "$RUN_SUFFIX" 2>&1 | tee /dev/stderr)
    JOB_ID=$(printf '%s\n' "$OUT" | awk '/^submitted job / {print $3; exit}')
    if [ -z "${JOB_ID:-}" ]; then
        echo "!! failed to parse job id from submit_train.sh output" >&2
        exit 5
    fi
    printf '%s\t%s\t%s\n' "$JOB_ID" "$ARM" "$SEED" >> "$JOB_FILE"
    n_submitted=$((n_submitted+1))
done

echo
echo "=== ${ARM}: submitted ${n_submitted}, skipped ${n_skipped} ==="
cat "$JOB_FILE"
