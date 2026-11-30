#!/usr/bin/env bash
# Cross-season transfer, 2021 -> 2018: score LADS-trained CrossCount checkpoints on the 247-clip
# CFC26 Kenai test set. The 2021 row of Fig. 35 (the ADFG-11k counter) and panel (b) of
# Fig. 37 (uniform, mass and density-matched sampling).
#
#   arm                                     trained by
#   adfg11k_count_tailfill               experiments/crosscount_count.sh           (default)
#   adfg11k_count_tailfill_mass            experiments/mass_sampling.sh
#   adfg11k_count_tailfill_densitymatch    experiments/density_matched_sampling.sh
#
# Nothing is trained. Each run directory under results/training_runs/ must hold its checkpoint
# (data/model_best_nMAE.pt), so pull the full run first. Predictions are written next to it as
#   results/training_runs/<...>_v3_<arm>_on_CFC26kenai_seed<S>/test_predictions_final.csv
# Needs CFC26_DATA (kymographs_lad_layout/, crossings_all.csv, metadata_jsons/) and
# data/splits/cfc26kenai_id.json.
#
# Usage: experiments/cross_season_2021_to_2018.sh [--arms adfg11k_count_tailfill,...] [--seeds 0,1,2] [--gpu 0]
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -euo pipefail
cd "$LADS_REPO"
PY=${LADS_CONDA_ENVS}/fisheye-conda/bin/python   # its torch reads the cluster's checkpoints; lads_env's older torch does not
ARMS="adfg11k_count_tailfill"; SEEDS="0,1,2"; GPU=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --arms) ARMS="$2"; shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
PREFIX="results/training_runs/kymograph_density_scaleup_10568train_246val_7epochs_3e-04lr_v3"
mkdir -p results/local_logs
for ARM in ${ARMS//,/ }; do
    for SEED in ${SEEDS//,/ }; do
        RUN_DIR="${PREFIX}_${ARM}_seed${SEED}"
        OUT="${PREFIX}_${ARM}_on_CFC26kenai_seed${SEED}"
        [ -f "$RUN_DIR/data/model_best_nMAE.pt" ] || { echo "skip $ARM seed $SEED: no checkpoint in $RUN_DIR" >&2; continue; }
        [ -f "$OUT/test_predictions_final.csv" ] && { echo "exists: $OUT"; continue; }
        echo "=== $ARM seed $SEED -> $OUT ==="
        CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/hpc_experiments/eval_checkpoint_cross_test.py \
            --ckpt-dir "$RUN_DIR" --checkpoint model_best_nMAE.pt \
            --train-kymo-root "${LADS_DATA}/kymographs" \
            --test-aris-jsons-root "${LADS_DATA}/aris_jsons" \
            --test-split data/splits/cfc26kenai_id.json --test-split-key test \
            --test-source cfc26 --test-kymo-root "${CFC26_DATA}/kymographs_lad_layout" \
            --test-crossings-csv "${CFC26_DATA}/crossings_all.csv" --test-metadata-root "${CFC26_DATA}/metadata_jsons" \
            --out-dir "$OUT" --no-plots > "results/local_logs/${ARM}_seed${SEED}_cfc26.log" 2>&1
    done
done
