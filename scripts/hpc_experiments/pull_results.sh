#!/usr/bin/env bash
# Pull the training run artifacts back from HPC → local
# results/training_runs/{run_name}/. Also fetches the slurm log for the given
# job id.
#
# Usage:
#   scripts/hpc_experiments/pull_results.sh <job_id>            # slurm log only
#   scripts/hpc_experiments/pull_results.sh <job_id> <run_name> # log + full run dir
#
# If <run_name> is omitted we tail the slurm log first (contains the run dir
# path in one of the first few lines) and echo the exact command to re-run
# with the resolved run_name.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -euo pipefail

if [ "$#" -lt 1 ]; then
    sed -n '2,15p' "$0" >&2
    exit 2
fi

JOB_ID="$1"
RUN_NAME="${2:-}"

REMOTE="${LADS_HPC_HOST}"
LAD_ROOT_REMOTE="${LADS_HPC_ROOT}/kenai/lads_release"
LAD_ROOT_LOCAL="${LADS_REPO}"
LOG_REMOTE="${LADS_HPC_ROOT}/kenai/slurm/logs"

mkdir -p "$LAD_ROOT_LOCAL/results/training_runs" "$LAD_ROOT_LOCAL/results/hpc_logs"

echo "=== fetching slurm log for job $JOB_ID ==="
rsync -lt --no-perms --no-owner --no-group \
    "$REMOTE:$LOG_REMOTE/lad_train_${JOB_ID}.out" \
    "$LAD_ROOT_LOCAL/results/hpc_logs/" 2>/dev/null || \
    echo "  (out log not found yet — job may still be pending)"
rsync -lt --no-perms --no-owner --no-group \
    "$REMOTE:$LOG_REMOTE/lad_train_${JOB_ID}.err" \
    "$LAD_ROOT_LOCAL/results/hpc_logs/" 2>/dev/null || \
    echo "  (err log not found yet)"

if [ -z "$RUN_NAME" ]; then
    LOG="$LAD_ROOT_LOCAL/results/hpc_logs/lad_train_${JOB_ID}.out"
    if [ -f "$LOG" ]; then
        RUN_LINE=$(grep -m1 -E "^Output: " "$LOG" || true)
        echo
        echo "log preview:"
        head -30 "$LOG"
        if [ -n "$RUN_LINE" ]; then
            RUN_NAME=$(basename "${RUN_LINE#Output: }")
            echo
            echo "detected run name: $RUN_NAME"
            echo "re-run with:  $0 $JOB_ID $RUN_NAME"
        fi
    fi
    exit 0
fi

echo
echo "=== fetching run dir: $RUN_NAME ==="
rsync -rlt --no-perms --no-owner --no-group \
    "$REMOTE:$LAD_ROOT_REMOTE/results/training_runs/$RUN_NAME/" \
    "$LAD_ROOT_LOCAL/results/training_runs/$RUN_NAME/"

echo
echo "done. artifacts:"
ls -la "$LAD_ROOT_LOCAL/results/training_runs/$RUN_NAME/"
