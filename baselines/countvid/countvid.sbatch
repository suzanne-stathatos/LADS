#!/bin/bash
#SBATCH --job-name=countvid
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=/path/to/LADS_HPC_ROOT/kenai/slurm/logs/countvid_%A_%a.out
# One CountVid shard: every N_TASKS-th row of the variant's worklist (resumable).
# Env from submit.sh: VARIANT, N_TASKS, ROLES, LIMIT, EXTRA, OUT_NAME, INPUT_TEXT (all but VARIANT optional)
: "${LADS_REPO:?source envs.sh before calling sbatch}"
set -eo pipefail
LAD=${LADS_HPC_ROOT}/kenai/lads_release
KENAI=${LADS_HPC_ROOT}/kenai
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate countvid
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export TMPDIR="${TMPDIR:-/tmp}"
python "$LAD/baselines/countvid/run_countvid.py" \
    --variant "$VARIANT" \
    --worklist "$LAD/baselines/countvid/worklists/$VARIANT.tsv" \
    --exemplar-root "$LAD/baselines/countvid/exemplars" \
    --mp4-root "$KENAI/processed/mp4" \
    --out-root "$LAD/results/baselines/${OUT_NAME:-countvid}" \
    --countvid-root "$KENAI/code/CountVid" \
    --task-id "${SLURM_ARRAY_TASK_ID:-0}" --n-tasks "${N_TASKS:-1}" \
    ${ROLES:+--roles "$ROLES"} ${LIMIT:+--limit "$LIMIT"} \
    ${INPUT_TEXT:+--input-text "$INPUT_TEXT"} $EXTRA
