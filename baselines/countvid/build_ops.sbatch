#!/bin/bash
#SBATCH --job-name=countvid_ops
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/LADS_HPC_ROOT/kenai/lads_release/results/hpc_logs/countvid_ops_%j.out
# Build + test CountVid's GroundingDINO MultiScaleDeformableAttention ops on a GPU node
# (their setup.py raises "Cuda is not available" on a login node).
: "${LADS_REPO:?source envs.sh before calling sbatch}"
set -eo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate countvid
module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
export CC=/usr/bin/gcc CXX=/usr/bin/g++ TORCH_CUDA_ARCH_LIST="9.0"
cd ${LADS_HPC_ROOT}/kenai/code/CountVid/models/GroundingDINO/ops
python setup.py build install
python test.py
python -c "import torch, MultiScaleDeformableAttention; print('ops import ok')"
