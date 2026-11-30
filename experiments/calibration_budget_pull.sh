#!/usr/bin/env bash
# Calibration budget: pull EVERY ledgered run that is not on disk yet (the watcher follows only the last ledger line per arm
# unless started with --min-job, so seeds 0 and 1 of every arm were never pulled), then rebuild the figure.
# Needs a live ssh ControlMaster to the cluster login node (open one interactive `ssh $LADS_HPC_HOST` first;
# ControlPersist keeps it for 24 h).
#   experiments/calibration_budget_pull.sh            pull what is COMPLETED on the cluster and missing locally
#   experiments/calibration_budget_pull.sh --dry-run  list only
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
REMOTE="${LADS_HPC_HOST}"
PY=${LADS_CONDA_ENVS}/lads_env/bin/python
PREFIX="kymograph_density_scaleup_10568train_246val_7epochs_3e-04lr"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
ssh -n -o BatchMode=yes -o ConnectTimeout=15 "$REMOTE" true 2>/dev/null || { echo "ssh to $REMOTE refused (no ControlMaster socket): open an interactive ssh session first" >&2; exit 3; }
n_pulled=0; n_missing=0
for f in results/hpc_logs/v3_jobs/adfg11k_*_cal*.jobids; do
    while IFS=$'\t' read -r job arm seed; do
        [ -n "$job" ] || continue
        run="${PREFIX}_v3_${arm}_seed${seed}"
        if [ -f "results/training_runs/$run/test_predictions_final.csv" ]; then continue; fi
        st=$(timeout 60 ssh -n -o BatchMode=yes "$REMOTE" "sacct -j $job -X -n -o State" 2>/dev/null | awk 'NF{print $1; exit}')
        printf '%-26s seed %s job %s  %s\n' "$arm" "$seed" "$job" "${st:-unknown}"
        case "$st" in
            COMPLETED)
                n_missing=$((n_missing+1))
                if [ "$DRY" -eq 0 ]; then
                    bash scripts/hpc_experiments/pull_results.sh "$job" "$run" > "results/hpc_logs/v3_jobs/pull_${job}.log" 2>&1 \
                        && n_pulled=$((n_pulled+1)) || echo "  !! pull failed (results/hpc_logs/v3_jobs/pull_${job}.log)"
                fi ;;
            *) ;;
        esac
    done < "$f"
done
echo "missing-but-completed: $n_missing, pulled now: $n_pulled"
if [ "$DRY" -eq 0 ] && [ "$n_pulled" -gt 0 ]; then
    "$PY" figures/code/fig_calibration_budget.py 2>&1 | grep -vE "Warning|warn" | tail -30
fi
