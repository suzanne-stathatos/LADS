#!/bin/bash
#SBATCH --job-name=lad_frames
#SBATCH --partition=expansion
#SBATCH --array=0-39
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/LADS_HPC_ROOT/kenai/lads_release/results/hpc_logs/lad_frames_%A_%a.out
# Build CFC26-channel-order frames for the CVe-TE-533 clips from mp4.
#
# Each array task takes every 40th line of the clip list, so a task that dies
# leaves a uniform hole rather than a contiguous block of one camera.
#
# Frames are built in node-local /tmp (each clip needs ~20 GB of intermediates)
# and only the final ~164 MB/clip lands on scratch.
#
# The stock background_subtract_frames.py builds a float32 (T, H, W) stack per
# clip; that OOM-killed 60 of 120 tasks even at 96G on the larger cameras. The
# driver now calls setup/bs_l1_frames_lean.py, which streams over uint8, so 48G
# is comfortable.
: "${LADS_REPO:?source envs.sh before calling sbatch}"
set -euo pipefail

LAD_ROOT=${LADS_HPC_ROOT}/kenai/lads_release
KENAI=${LADS_HPC_ROOT}/kenai
CLIP_LIST_ALL="$LAD_ROOT/data/te533_all.txt"
OUT_ROOT=${LADS_HPC_SCRATCH}/${LADS_HPC_USER}/lad_te533_frames
NTASKS=40

module load ffmpeg/6.0-gcc-13.2.0-hs6bh5u 2>/dev/null || module load ffmpeg/4.4.1-gcc-13.2.0-prcutti
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate fisheye_infer

mkdir -p "$OUT_ROOT" "$LAD_ROOT/results/hpc_logs"
MYLIST=$(mktemp)
awk -v n="$NTASKS" -v t="$SLURM_ARRAY_TASK_ID" 'NR % n == t' "$CLIP_LIST_ALL" > "$MYLIST"
echo "task $SLURM_ARRAY_TASK_ID: $(wc -l < "$MYLIST") clips"

WORK="${TMPDIR:-/tmp}/lad_frames_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT

cd "$LAD_ROOT"
CLIP_LIST="$MYLIST" MP4_ROOT="$KENAI/processed/mp4" OUT="$OUT_ROOT" WORK="$WORK" \
    PY="$(which python)" PYTHONPATH="$LAD_ROOT" \
    bash setup/build_lad_frames_faithful.sh
echo "task $SLURM_ARRAY_TASK_ID done"
