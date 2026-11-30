#!/bin/bash
#SBATCH --job-name=kymo-variants
#SBATCH --partition=expansion
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --output=/path/to/LADS_HPC_ROOT/kenai/slurm/logs/kymo_%A_%a.out
#SBATCH --error=/path/to/LADS_HPC_ROOT/kenai/slurm/logs/kymo_%A_%a.err

# Env vars expected (export before sbatch, or pass via --export):
#   VARIANT       one of: raw | bs | rawbs | rawbsl1
#   CLIP_LIST     absolute path to text file, one 'camera/stem' per line
#   NUM_SHARDS    total array size (must match --array=0-(NUM_SHARDS-1))
#   OUT_ROOT      destination root, e.g. $LADS_HPC_ROOT/kenai/processed/kymographs_bs

: "${LADS_REPO:?source envs.sh before calling sbatch}"
set -eo pipefail
set -x

cd ${LADS_HPC_ROOT}/kenai
PYTHON=${LADS_HPC_HOME}/miniconda3/envs/kenai/bin/python

: "${VARIANT:?VARIANT env var required}"
: "${CLIP_LIST:?CLIP_LIST env var required}"
: "${NUM_SHARDS:?NUM_SHARDS env var required}"
: "${OUT_ROOT:?OUT_ROOT env var required}"

MP4_ROOT=${LADS_HPC_ROOT}/kenai/processed/mp4

"$PYTHON" code/setup/make_kymographs.py \
    --variant "$VARIANT" \
    --view both \
    --mp4-root "$MP4_ROOT" \
    --clip-list-file "$CLIP_LIST" \
    --out-root "$OUT_ROOT" \
    --shard-index "${SLURM_ARRAY_TASK_ID}" \
    --num-shards "${NUM_SHARDS}"
