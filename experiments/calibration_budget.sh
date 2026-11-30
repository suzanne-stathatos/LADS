#!/usr/bin/env bash
# How many CVe clips are needed to calibrate TailFill? Supp. "How many CVe clips are needed to calibrate TailFill?"
# (Fig. 39).
#
# The paper's F-cap band is a clustered-arrivals model with one fitted parameter, pi(lambda), fitted on the
# CVe clips (899 with >= 2 fish). This sweep refits it on x CVe clips drawn from the 1,155 non-test CVe clips
# (scripts/calibration_budget_pi.py), rebuilds the band on every ADFG-11k band-tier train clip from that fit
# (experiments/calibration_budget_build_splits.sh -> data/splits/tier_full_thomas_cal<x>.json), and retrains the paper's
# two Correction-label counters on it, 3 seeds each, everything else as their controls:
#     adfg11k_count_tailfill_cal<x>      count loss on the band's mean       (recipe of adfg11k_count_tailfill)
#     adfg11k_interval_clustered_cal<x>  interval hinge over the 95 % band   (recipe of adfg11k_interval_clustered)
# x in {0 (Poisson band, no calibration), 10, 30, 100, 300, 1155}. Scored on the 76 cap-hit CVe clips of the
# v3 test (and on all 597) by figures/code/fig_calibration_budget.py: nMNE (upstream) and nMAE vs x.
# Label-level companion (no training, 20 draws per x): scripts/calibration_budget_labels.py.
#
# Usage:
#   experiments/calibration_budget.sh submit [--sizes 0,10,30,100,300,1155] [--arms mean,interval] [--seeds 0,1,2] [--force]
#   experiments/calibration_budget.sh watch          nohup'd screen_watch loop: pulls landed runs, relaunches
#                                                        failed / collapsed seeds, rebuilds the figure
#   experiments/calibration_budget.sh report         ledger + state, no actions
#   experiments/calibration_budget.sh figure         figures/code/fig_calibration_budget.py
# Ledgers: results/hpc_logs/v3_jobs/adfg11k_{count_tailfill,interval_clustered}_cal<x>.jobids
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
PY=${LADS_CONDA_ENVS}/lads_env/bin/python
CMD="${1:-}"; shift || true
SIZES="0,10,30,100,300,1155"; ARMS="mean,interval"; PASS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --sizes) SIZES="$2"; shift 2 ;;
        --arms) ARMS="$2"; shift 2 ;;
        *) PASS+=("$1"); shift ;;
    esac
done
IFS=',' read -r -a XS <<< "$SIZES"; IFS=',' read -r -a AS <<< "$ARMS"
ARM_LIST=()
declare -A ARM_OF=([mean]=adfg11k_count_tailfill [interval]=adfg11k_interval_clustered)
for x in "${XS[@]}"; do for a in "${AS[@]}"; do ARM_LIST+=("${ARM_OF[$a]}_cal${x}"); done; done
case "$CMD" in
    submit)
        for x in "${XS[@]}"; do
            [ -f "data/splits/tier_full_thomas_cal${x}.json" ] || { echo "missing split for x=${x}: run experiments/calibration_budget_build_splits.sh" >&2; exit 3; }
        done
        for arm in "${ARM_LIST[@]}"; do bash experiments/_submit_counter.sh "$arm" ${PASS[@]+"${PASS[@]}"}; done ;;
    watch)
        mkdir -p results/hpc_logs/v3_jobs
        nohup bash experiments/_watch_runs.sh --tag calibration_budget --loop "${ARM_LIST[@]}" \
            > results/hpc_logs/v3_jobs/calibration_budget_watch.nohup 2>&1 &
        echo "watcher pid $! (log results/hpc_logs/v3_jobs/calibration_budget_watch.log)" ;;
    report) bash experiments/_watch_runs.sh --tag calibration_budget --report "${ARM_LIST[@]}" ;;
    figure) "$PY" figures/code/fig_calibration_budget.py ;;
    *) sed -n '2,22p' "$0" >&2; exit 2 ;;
esac
