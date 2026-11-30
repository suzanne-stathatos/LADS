#!/bin/bash
#SBATCH --job-name=lad-train-long
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --time=36:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Runs one training run of scripts/train_density_counter.py on an HPC GPU. submit_train.sh passes the
# log paths (--output / --error) and LADS_HPC_ROOT on the sbatch command line.
#
# Required env vars (pass via --export or set in submit_train.sh):
#   RUN_ARGS   quoted string of args to append after `python train_density_counter.py`
#              e.g. RUN_ARGS='--split data/splits/10train_shared_100val.json
#                             --epochs 100 --lr 3e-4 --fusion-type cross_attention ...'
#
# Optional overrides:
#   LAD_ROOT   default $LADS_HPC_ROOT/kenai/lads_release
#   DATA_ROOT  default $LADS_HPC_ROOT/kenai/lads_release_data

: "${LADS_HPC_ROOT:?submit through scripts/hpc_experiments/submit_train.sh, which exports it}"
set -eo pipefail
set -x

LAD_ROOT="${LAD_ROOT:-${LADS_HPC_ROOT}/kenai/lads_release}"
DATA_ROOT="${DATA_ROOT:-${LADS_HPC_ROOT}/kenai/lads_release_data}"
KYMO_ROOT="${LAD_KYMO_ROOT:-${LADS_HPC_ROOT}/kenai/processed/kymographs}"

: "${RUN_ARGS:?RUN_ARGS env var required — see header}"

# Configure the same env vars our code paths honor. All four together let
# hungarian_match / annotation_style_comparison / density_counter find data
# without any local $LADS_SCRATCH mount.
# paths.py reads these two; on the cluster the dataset is the staged copy under DATA_ROOT.
export LADS_DATA="${LADS_DATA:-$DATA_ROOT}"
export CFC26_DATA="${CFC26_DATA:-${LADS_HPC_ROOT}/kenai/cfc26}"
export LAD_KYMO_ROOT="$KYMO_ROOT"
export LAD_ARIS_JSONS_ROOT="$DATA_ROOT/aris_jsons"
export LAD_KENAI_CSV="$DATA_ROOT/annotations/Kenai_2021_Full_Season.csv"
export LAD_SAMPLES_ROOT="$DATA_ROOT/kenai_samples"

# Source conda's shell hook directly (not ~/.bashrc — under `set -e` some
# interactive-only bashrc lines abort the shell silently on HPC).
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate vid2count

# Defense against fragmentation-induced OOM on long clips.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi | head -20 || true
cd "$LAD_ROOT"

# eval "" so RUN_ARGS' spaces/quotes expand naturally.
eval "python scripts/train_density_counter.py $RUN_ARGS \
    --kymo-root '$KYMO_ROOT' \
    --aris-jsons-root '$LAD_ARIS_JSONS_ROOT' \
    --cm-err-path '$LAD_ROOT/scripts/hpc_experiments/cm_err.json' \
    --out-root '$LAD_ROOT/results/training_runs'"
