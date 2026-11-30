#!/usr/bin/env bash
# One-time CountVid install on the HPC cluster (run on a LOGIN node: it needs
# internet for git/pip/HF/Google Drive; the CUDA ops are cross-compiled for H200).
#
#   bash baselines/countvid/hpc_setup.sh   (on HPC, from $LAD_ROOT)
#   sbatch baselines/countvid/build_ops.sbatch   (then: GPU build + test of the CUDA ops)
#
# Deviations from the CountVid README, all inference-neutral:
#   * torch 2.5.1+cu121 instead of 2.3.1: current SAM 2 requires torch >= 2.5.1
#   * no detectron2: only its logger/benchmark/training code imports it
#   * GroundingDINO ops built with the cluster's CUDA 12.2 + system gcc 11.5 for sm_90
# CountVid is pinned to the commit the wrapper (run_countvid.py) was written against.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -euo pipefail
CODE=${LADS_HPC_ROOT}/kenai/code
COUNTVID_COMMIT=690ca3e
ENV=countvid

source "$HOME/miniconda3/etc/profile.d/conda.sh"
mkdir -p "$CODE" && cd "$CODE"
[ -d CountVid ] || git clone https://github.com/niki-amini-naieni/CountVid.git
git -C CountVid checkout -q "$COUNTVID_COMMIT"
[ -d sam2 ] || git clone https://github.com/facebookresearch/sam2.git

conda env list | grep -qE "^${ENV}\b" || conda create -y -n "$ENV" python=3.10
conda activate "$ENV"
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
grep -vE '^(torch|torchvision)==' CountVid/requirements.txt > /tmp/countvid_req_$$.txt
pip install -r /tmp/countvid_req_$$.txt gdown
rm -f /tmp/countvid_req_$$.txt
SAM2_BUILD_CUDA=0 pip install -e sam2        # the optional CUDA post-proc op is not needed

# GroundingDINO's ops/setup.py refuses to build without a visible GPU, so the ops are
# built (and tested) by a GPU job: baselines/countvid/build_ops.sbatch

cd CountVid
mkdir -p checkpoints
[ -d checkpoints/bert-base-uncased ] || python download_bert.py
[ -f checkpoints/countgd_box.pth ] || gdown --id 1bw-YIS-Il5efGgUqGVisIZ8ekrhhf_FD -O checkpoints/countgd_box.pth
[ -f checkpoints/sam2.1_hiera_large.pt ] || wget -q -P checkpoints \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
ls -la checkpoints
python -c "import torch, sam2; print('torch', torch.__version__, 'ok')"
echo "CountVid setup done; now: sbatch baselines/countvid/build_ops.sbatch"
